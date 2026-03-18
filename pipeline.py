#!/usr/bin/env python3
"""
CoordLabeler Diffusion Pipeline
================================
Converts a single animation frame into drone show coordinates.

Pipeline:
  1. Load input frame
  2. Run ControlNet Canny + SD img2img to posterize/simplify into clean color regions
     (falls back to pure CV if diffusion model unavailable)
  3. Extract silhouette + inner-edge contours from simplified image
  4. Arc-length distribute N drone positions along contours
  5. Assign visible drone colors (non-dark neighbor search)
  6. Write JSON result

Usage:
  python pipeline.py --frame input.png --config '{"N":200,...}' --out result.json
  python pipeline.py --frame input.png --config config.json   --out result.json

Config keys:
  N              int   total drones (default 200)
  outer_pct      int   % for outer silhouette (0=auto, default 0)
  spacing_px     int   spacing mode: pixels between drones (0=use N, default 0)
  inner_thr      int   Sobel threshold (0=auto, default 0)
  smart          bool  auto-derive params from complexity (default true)
  use_diffusion  bool  use SD pipeline if available (default true)
  model_id       str   HuggingFace model id or local path
                       (default "runwayml/stable-diffusion-v1-5")
  controlnet_id  str   ControlNet model id
                       (default "lllyasviel/sd-controlnet-canny")
  strength       float img2img denoising strength 0-1 (default 0.45)
  prompt         str   positive prompt (default "clean flat color illustration,
                       bold outlines, simple shapes, drone show art style")
  neg_prompt     str   negative prompt
  simplified_out str   optional path to save the simplified/processed frame
"""

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

# ── Graceful imports ──────────────────────────────────────────────────────────

DIFFUSION_AVAILABLE = False
try:
    import torch
    from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
    import cv2
    DIFFUSION_AVAILABLE = True
except ImportError:
    pass

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


# ── Config defaults ───────────────────────────────────────────────────────────

DEFAULTS = {
    "N": 200,
    "outer_pct": 0,          # 0 = auto
    "spacing_px": 0,          # 0 = use N
    "inner_thr": 0,           # 0 = auto
    "smart": True,
    "use_diffusion": True,
    "model_id": "runwayml/stable-diffusion-v1-5",
    "controlnet_id": "lllyasviel/sd-controlnet-canny",
    "strength": 0.45,
    "prompt": (
        "clean flat color cartoon illustration, bold black outlines, "
        "simple distinct color regions, vector art style, "
        "bright vivid colors, drone light show art"
    ),
    "neg_prompt": (
        "photorealistic, noisy, gradient, complex texture, "
        "blur, shadow, low contrast, dark background"
    ),
    "simplified_out": None,
}


# ── Image complexity analysis ─────────────────────────────────────────────────

def analyze_complexity(rgba: np.ndarray, sil_mask: np.ndarray,
                       sobel: np.ndarray, is_bg: np.ndarray) -> dict:
    """
    Returns complexity score [0-1] and derived parameters.
    Mirrors the C++ analyze_image_complexity logic exactly.
    """
    content_mask = ~is_bg
    content_px   = content_mask.sum()
    sil_count    = sil_mask.sum()

    # Metric 1: inner edge density (at loose threshold 20)
    inner_mask = (~is_bg) & (~sil_mask) & (sobel >= 20)
    raw_inn    = inner_mask.sum()
    inner_ratio = min(raw_inn / max(sil_count, 1), 8.0) / 8.0

    # Metric 2: hue variety — count distinct hue bins (ignore low-saturation pixels)
    r = rgba[:, :, 0].astype(float) / 255.0
    g = rgba[:, :, 1].astype(float) / 255.0
    b = rgba[:, :, 2].astype(float) / 255.0
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = np.where(mx > 1e-5, (mx - mn) / (mx + 1e-9), 0.0)
    colorful = content_mask & (sat > 0.12)
    hue_used = set()
    if colorful.any():
        cx_r = r[colorful]; cx_g = g[colorful]; cx_b = b[colorful]
        cx_mx = mx[colorful]; cx_mn = mn[colorful]
        diff = cx_mx - cx_mn + 1e-9
        hue = np.where(cx_mx == cx_r,
               60.0 * ((cx_g - cx_b) / diff % 6),
               np.where(cx_mx == cx_g,
               60.0 * ((cx_b - cx_r) / diff + 2),
               60.0 * ((cx_r - cx_g) / diff + 4)))
        hue = hue % 360.0
        bins = (hue / 360.0 * 32).astype(int) % 32
        hue_used = set(bins.tolist())
    hue_buckets = len(hue_used)
    color_score = min(hue_buckets, 18) / 18.0

    # Metric 3: roughness
    rough_raw = sil_count / math.sqrt(max(content_px, 1))
    roughness = min(rough_raw / 2.2, 1.0)

    score = float(np.clip(0.40 * inner_ratio + 0.35 * color_score + 0.25 * roughness, 0, 1))
    c = score
    outer_pct  = int(round(92.0 - c * (92.0 - 55.0)))
    inner_thr  = int(round(70.0 - c * (70.0 - 22.0)))
    min_chain  = 8.0 + c * 20.0

    return {
        "score": score,
        "outer_pct": outer_pct,
        "inner_thr": inner_thr,
        "min_chain": min_chain,
        "hue_buckets": hue_buckets,
        "inner_ratio": float(inner_ratio),
        "roughness": float(roughness),
    }


# ── Background detection ──────────────────────────────────────────────────────

def detect_background(rgba: np.ndarray) -> np.ndarray:
    """
    Returns boolean mask (True = background).
    PNG with alpha: use alpha channel.
    Opaque (JPEG): sample border pixels, flag similar colors as background.
    """
    alpha = rgba[:, :, 3]
    has_alpha = (alpha < 200).any()
    if has_alpha:
        return alpha < 10

    h, w = rgba.shape[:2]
    bord = max(3, min(8, min(w, h) // 6))
    border_mask = np.zeros((h, w), bool)
    border_mask[:bord,  :] = True
    border_mask[-bord:, :] = True
    border_mask[:, :bord]  = True
    border_mask[:, -bord:] = True

    border_px = rgba[border_mask, :3].astype(float)
    if len(border_px) == 0:
        return np.zeros((h, w), bool)
    bg_mean = border_px.mean(axis=0)

    rgb = rgba[:, :, :3].astype(float)
    diff = rgb - bg_mean
    dist2 = (diff * diff).sum(axis=2)
    return dist2 < (50.0 ** 2)


# ── Sobel gradient ────────────────────────────────────────────────────────────

def sobel_magnitude(rgba: np.ndarray) -> np.ndarray:
    """Per-channel Sobel, take max across channels. Returns float array."""
    rgb = rgba[:, :, :3].astype(np.float32)
    result = np.zeros(rgb.shape[:2], dtype=np.float32)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1,-2,-1], [ 0, 0, 0], [ 1, 2, 1]], dtype=np.float32)
    for ch in range(3):
        c = rgb[:, :, ch]
        # Manual convolution via numpy (avoid cv2 dependency for basic case)
        from scipy.ndimage import convolve
        gx = convolve(c, kx, mode='nearest')
        gy = convolve(c, ky, mode='nearest')
        mag = np.sqrt(gx*gx + gy*gy)
        result = np.maximum(result, mag)
    return result


def sobel_magnitude_cv2(rgba: np.ndarray) -> np.ndarray:
    """Faster Sobel using cv2 if available."""
    rgb = rgba[:, :, :3]
    result = np.zeros(rgb.shape[:2], dtype=np.float32)
    for ch in range(3):
        c = rgb[:, :, ch].astype(np.float32)
        gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3)
        result = np.maximum(result, np.sqrt(gx*gx + gy*gy))
    return result


# ── Contour chaining + arc-length distribution ────────────────────────────────

def chain_pixels(pixel_list: list, w: int, max_jump: float = 2.5) -> list:
    """
    Greedy nearest-neighbour chain walk. Returns list of ordered chains.
    Each chain is a list of (x, y) tuples.
    """
    if not pixel_list:
        return []

    # Build spatial grid for fast nearest-neighbour lookup
    pts = [(p % w, p // w) for p in pixel_list]
    xy_to_idx = {(x, y): i for i, (x, y) in enumerate(pts)}
    visited = [False] * len(pts)

    mj2 = max_jump * max_jump
    CELL = 3  # bucket size

    if not pts:
        return []

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    gcols = (max_x - min_x) // CELL + 2
    grows = (max_y - min_y) // CELL + 2

    buckets: dict = {}
    for i, (x, y) in enumerate(pts):
        gc = (x - min_x) // CELL
        gr = (y - min_y) // CELL
        buckets.setdefault((gr, gc), []).append(i)

    chains = []
    order = sorted(range(len(pts)), key=lambda i: (pts[i][1], pts[i][0]))

    for start in order:
        if visited[start]:
            continue
        chain = []
        cur = start
        while True:
            if visited[cur]:
                break
            visited[cur] = True
            cx, cy = pts[cur]
            chain.append((cx, cy))
            gc0 = max(0, (cx - min_x) // CELL - 1)
            gc1 = min(gcols - 1, (cx - min_x) // CELL + 1)
            gr0 = max(0, (cy - min_y) // CELL - 1)
            gr1 = min(grows - 1, (cy - min_y) // CELL + 1)
            best = -1
            best_d2 = mj2 + 1.0
            for gr in range(gr0, gr1 + 1):
                for gc in range(gc0, gc1 + 1):
                    for ni in buckets.get((gr, gc), []):
                        if visited[ni]:
                            continue
                        nx, ny = pts[ni]
                        d2 = (nx - cx)**2 + (ny - cy)**2
                        if d2 < best_d2:
                            best_d2, best = d2, ni
            if best < 0:
                break
            cur = best
        if len(chain) >= 2:
            chains.append(chain)
    return chains


def arc_length_chain(chain: list) -> list:
    """Returns cumulative arc-length table for a chain of (x,y) tuples."""
    arc = [0.0]
    for i in range(1, len(chain)):
        dx = chain[i][0] - chain[i-1][0]
        dy = chain[i][1] - chain[i-1][1]
        arc.append(arc[-1] + math.sqrt(dx*dx + dy*dy))
    return arc


def arc_distribute(chains: list, N: int, min_chain_px: float = 8.0) -> list:
    """
    Hamilton's largest-remainder arc-length distribution.
    Returns exactly N (x, y) positions distributed proportionally across chains.
    """
    valid = [(ch, arc_length_chain(ch)) for ch in chains
             if len(ch) >= 2 and arc_length_chain(ch)[-1] >= min_chain_px]
    if not valid:
        return []

    lengths = [arc[-1] for _, arc in valid]
    total = sum(lengths)
    if total < 1.0:
        return []

    # Hamilton's method — exact N total
    quotas = [N * l / total for l in lengths]
    allocs = [int(q) for q in quotas]
    remainder = N - sum(allocs)
    fracs = sorted(range(len(quotas)), key=lambda i: -(quotas[i] - allocs[i]))
    for i in range(remainder):
        allocs[fracs[i]] += 1

    result = []
    for (chain, arc), n_chain in zip(valid, allocs):
        if n_chain <= 0:
            continue
        L = arc[-1]
        step = L / n_chain
        for k in range(n_chain):
            t = (k + 0.5) * step  # centre-of-interval
            # Binary search
            lo, hi = 0, len(chain) - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if arc[mid] <= t:
                    lo = mid
                else:
                    hi = mid - 1
            hi2 = min(lo + 1, len(chain) - 1)
            seg = arc[hi2] - arc[lo]
            alpha = (t - arc[lo]) / seg if seg > 1e-6 else 0.0
            result.append(chain[lo] if alpha < 0.5 else chain[hi2])
    return result


# ── Drone color resolution ────────────────────────────────────────────────────

def resolve_drone_color(rgba: np.ndarray, x: int, y: int,
                        is_bg: np.ndarray) -> tuple:
    """
    Returns (r, g, b) for a drone at (x, y).
    Dark pixels search outward for nearest vivid colored neighbor.
    """
    h, w = rgba.shape[:2]
    r, g, b = int(rgba[y, x, 0]), int(rgba[y, x, 1]), int(rgba[y, x, 2])
    is_dark = r < 70 and g < 70 and b < 70
    if not is_dark and not is_bg[y, x]:
        return (r, g, b)
    # Expanding ring search
    for rad in range(1, 33):
        best_col = None
        best_score = -1.0
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                if abs(dx) != rad and abs(dy) != rad:
                    continue
                nx, ny = x + dx, y + dy
                if nx < 0 or ny < 0 or nx >= w or ny >= h:
                    continue
                if is_bg[ny, nx]:
                    continue
                nr, ng, nb = int(rgba[ny, nx, 0]), int(rgba[ny, nx, 1]), int(rgba[ny, nx, 2])
                if nr < 70 and ng < 70 and nb < 70:
                    continue
                mx = max(nr, ng, nb) / 255.0
                mn = min(nr, ng, nb) / 255.0
                sat = (mx - mn) / (mx + 1e-9)
                lum = (nr + ng + nb) / (3.0 * 255.0)
                score = sat * 0.7 + lum * 0.3
                if score > best_score:
                    best_score, best_col = score, (nr, ng, nb)
        if best_col is not None:
            return best_col
    return (r, g, b)


# ── Diffusion simplification ──────────────────────────────────────────────────

_pipeline_cache = {}  # model_id -> loaded pipeline (avoid reloading per frame)

def simplify_with_diffusion(frame: Image.Image, cfg: dict) -> Image.Image:
    """
    Run ControlNet Canny + SD img2img to convert a complex frame into a clean,
    flat-color illustration suitable for drone position extraction.
    Returns simplified PIL Image (RGB).
    """
    global _pipeline_cache

    model_id      = cfg["model_id"]
    controlnet_id = cfg["controlnet_id"]
    strength      = float(cfg["strength"])
    prompt        = cfg["prompt"]
    neg_prompt    = cfg["neg_prompt"]

    # Build ControlNet Canny conditioning image
    img_np = np.array(frame.convert("RGB"))
    gray   = np.mean(img_np, axis=2).astype(np.uint8)
    # Use cv2 Canny if available, else simple gradient threshold
    if CV2_AVAILABLE:
        canny = cv2.Canny(gray, 100, 200)
    else:
        # Approximate Canny with Sobel threshold
        from scipy.ndimage import sobel as sp_sobel
        sx = sp_sobel(gray.astype(float), axis=1)
        sy = sp_sobel(gray.astype(float), axis=0)
        mag = np.sqrt(sx**2 + sy**2)
        canny = ((mag > 40) * 255).astype(np.uint8)
    canny_rgb = Image.fromarray(np.stack([canny, canny, canny], axis=2))

    # Target size (SD works at 512×512 or 768×768)
    w, h = frame.size
    scale = min(512 / w, 512 / h)
    tw, th = int(w * scale) // 8 * 8, int(h * scale) // 8 * 8

    frame_resized = frame.convert("RGB").resize((tw, th), Image.LANCZOS)
    canny_resized = canny_rgb.resize((tw, th), Image.NEAREST)

    # Load or retrieve cached pipeline
    cache_key = (model_id, controlnet_id)
    if cache_key not in _pipeline_cache:
        print(f"[pipeline] Loading ControlNet: {controlnet_id}", file=sys.stderr)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype  = torch.float16 if device == "cuda" else torch.float32

        controlnet = ControlNetModel.from_pretrained(
            controlnet_id, torch_dtype=dtype)
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            model_id, controlnet=controlnet, torch_dtype=dtype,
            safety_checker=None)
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        pipe = pipe.to(device)
        pipe.enable_attention_slicing()
        if device == "cuda":
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
        _pipeline_cache[cache_key] = pipe
        print(f"[pipeline] Pipeline loaded on {device}", file=sys.stderr)

    pipe = _pipeline_cache[cache_key]

    result = pipe(
        prompt=prompt,
        negative_prompt=neg_prompt,
        image=frame_resized,
        control_image=canny_resized,
        strength=strength,
        num_inference_steps=20,
        guidance_scale=7.5,
        controlnet_conditioning_scale=0.9,
    ).images[0]

    # Upscale back to original resolution
    result = result.resize((w, h), Image.LANCZOS)
    return result


def simplify_fallback(frame: Image.Image) -> Image.Image:
    """
    Pure-CV fallback when diffusion is unavailable.
    Posterizes to 8 colors, applies median blur to clean edges.
    Returns simplified PIL Image.
    """
    img = frame.convert("RGB")
    arr = np.array(img)

    if CV2_AVAILABLE:
        # Bilateral filter to smooth texture while preserving edges
        smooth = cv2.bilateralFilter(arr, d=9, sigmaColor=75, sigmaSpace=75)
        # k-means posterization to ~8 colors
        Z = smooth.reshape((-1, 3)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(Z, 8, None, criteria, 5, cv2.KMEANS_RANDOM_CENTERS)
        centers = np.uint8(centers)
        result_arr = centers[labels.flatten()].reshape(arr.shape)
        return Image.fromarray(result_arr)
    else:
        # Quantize to 16 colors using PIL
        quantized = img.quantize(colors=16, method=Image.Quantize.MEDIANCUT)
        return quantized.convert("RGB")


# ── Main extraction pipeline ──────────────────────────────────────────────────

def process_frame(frame_path: str, cfg: dict) -> dict:
    """
    Full pipeline for one frame.
    Returns dict: {points: [{x,y,r,g,b}], width, height, complexity, params_used}
    """
    frame = Image.open(frame_path)
    w_orig, h_orig = frame.size

    # ── Step 1: Simplify ──────────────────────────────────────────────────────
    simplified = None
    if cfg["use_diffusion"] and DIFFUSION_AVAILABLE:
        try:
            print(f"[pipeline] Running diffusion on {Path(frame_path).name}…",
                  file=sys.stderr)
            simplified = simplify_with_diffusion(frame, cfg)
        except Exception as e:
            print(f"[pipeline] Diffusion failed ({e}), using fallback", file=sys.stderr)
    if simplified is None:
        simplified = simplify_fallback(frame)

    # Save simplified frame if requested
    if cfg.get("simplified_out"):
        simplified.save(cfg["simplified_out"])
        print(f"[pipeline] Saved simplified frame → {cfg['simplified_out']}",
              file=sys.stderr)

    # ── Step 2: Convert to RGBA numpy ────────────────────────────────────────
    rgba = np.array(simplified.convert("RGBA"))
    h, w = rgba.shape[:2]

    # ── Step 3: Background + edge detection ──────────────────────────────────
    is_bg = detect_background(rgba)

    if CV2_AVAILABLE:
        sobel = sobel_magnitude_cv2(rgba)
    else:
        try:
            sobel = sobel_magnitude(rgba)
        except ImportError:
            # Last resort: zero sobel — only silhouette will be used
            sobel = np.zeros((h, w), dtype=np.float32)

    # Silhouette: content pixel with background in 8-neighbourhood
    content = ~is_bg
    sil_mask = np.zeros((h, w), bool)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            if dx == 0 and dy == 0:
                continue
            rolled = np.roll(np.roll(is_bg, dy, axis=0), dx, axis=1)
            sil_mask |= (content & rolled)

    # ── Step 4: Smart parameter derivation ───────────────────────────────────
    smart    = bool(cfg.get("smart", True))
    N        = int(cfg.get("N", 200))
    spacing  = int(cfg.get("spacing_px", 0))

    if smart:
        cp = analyze_complexity(rgba, sil_mask, sobel, is_bg)
        outer_pct = cp["outer_pct"]
        inner_thr = cp["inner_thr"]
        min_chain = cp["min_chain"]
        complexity = cp["score"]
    else:
        outer_pct = int(cfg.get("outer_pct", 70))
        inner_thr = int(cfg.get("inner_thr", 40))
        min_chain = 10.0
        complexity = -1.0
        cp = {}

    # ── Step 5: Inner edge NMS ────────────────────────────────────────────────
    inn_raw = (~is_bg) & (~sil_mask) & (sobel >= inner_thr)
    # Local maximum in 3×3 neighbourhood
    inn_mask = np.zeros_like(inn_raw)
    ys, xs = np.where(inn_raw[1:-1, 1:-1])
    ys += 1; xs += 1
    for y, x in zip(ys, xs):
        patch = sobel[y-1:y+2, x-1:x+2]
        if sobel[y, x] >= patch.max():
            inn_mask[y, x] = True

    # ── Step 6: Collect pixel indices ────────────────────────────────────────
    sil_idx = list(np.where(sil_mask.ravel())[0])
    inn_idx = list(np.where(inn_mask.ravel())[0])

    # ── Step 7: Budget split ──────────────────────────────────────────────────
    if spacing > 0:
        # Spacing mode: derive N from contour length / spacing
        def count_from_spacing(idx_list):
            if not idx_list:
                return 0
            chains = chain_pixels(idx_list, w)
            length = sum(
                math.sqrt((c[k][0]-c[k-1][0])**2 + (c[k][1]-c[k-1][1])**2)
                for c in chains for k in range(1, len(c))
            )
            return max(1, int(round(length / spacing)))
        n_sil = count_from_spacing(sil_idx)
        n_inn = count_from_spacing(inn_idx)
    else:
        op    = max(10, min(95, outer_pct))
        n_sil = max(1, N * op // 100)
        n_inn = N - n_sil
        if not inn_idx: n_sil, n_inn = N, 0
        if not sil_idx: n_inn, n_sil = N, 0

    # ── Step 8: Chain + arc-length distribute ────────────────────────────────
    points = []

    def place(idx_list, budget):
        if not idx_list or budget <= 0:
            return
        chains = chain_pixels(idx_list, w)
        chosen = arc_distribute(chains, budget, min_chain_px=min_chain)
        seen = set()
        for (px, py) in chosen:
            if (px, py) in seen:
                continue
            seen.add((px, py))
            col = resolve_drone_color(rgba, px, py, is_bg)
            # Scale coordinates back to original frame resolution
            ox = int(round(px * w_orig / w))
            oy = int(round(py * h_orig / h))
            points.append({"x": ox, "y": oy,
                           "r": col[0], "g": col[1], "b": col[2]})

    place(sil_idx, n_sil)
    place(inn_idx, n_inn)

    print(f"[pipeline] Placed {len(points)} drones "
          f"(outer={n_sil} inner={n_inn} complexity={complexity:.2f})",
          file=sys.stderr)

    return {
        "points": points,
        "width":  w_orig,
        "height": h_orig,
        "complexity": complexity,
        "params_used": {
            "outer_pct": outer_pct,
            "inner_thr": inner_thr,
            "min_chain": min_chain,
            **cp,
        },
    }


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CoordLabeler Diffusion Pipeline")
    parser.add_argument("--frame",  required=True,  help="Input frame image path")
    parser.add_argument("--config", required=True,  help="JSON config string or path to .json file")
    parser.add_argument("--out",    required=True,  help="Output JSON path")
    args = parser.parse_args()

    # Load config
    cfg_raw = args.config.strip()
    if cfg_raw.endswith(".json") and os.path.isfile(cfg_raw):
        with open(cfg_raw) as f:
            user_cfg = json.load(f)
    else:
        user_cfg = json.loads(cfg_raw)

    cfg = {**DEFAULTS, **user_cfg}

    # Run pipeline
    result = process_frame(args.frame, cfg)

    # Write output
    with open(args.out, "w") as f:
        json.dump(result, f)

    print(f"[pipeline] → {args.out}  ({len(result['points'])} points)",
          file=sys.stderr)


if __name__ == "__main__":
    main()