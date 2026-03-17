// ============================================================================
//  CoordLabeler — Image Coordinate Annotation Tool
//  SDL3 + Dear ImGui | for generating ML training datasets
// ============================================================================

#include <SDL3/SDL.h>
#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_sdlrenderer3.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ── Constants ────────────────────────────────────────────────────────────────

static constexpr float MIN_ZOOM        = 0.05f;
static constexpr float MAX_ZOOM        = 24.0f;
static constexpr float HOVER_RADIUS_PX = 10.0f;  // screen pixels for pick/hover

// ── Data Structures ───────────────────────────────────────────────────────────

struct LabelClass {
    std::string name;
    bool        visible = true;   // hide/show all points of this class on canvas
};

struct AnnotPoint {
    float x = 0, y = 0;   // image-space pixel coordinates (origin = top-left)
    int   class_id = 0;
    ImU32 color = IM_COL32(200, 200, 200, 255);  // sampled from nearby image pixels
};

struct ImageEntry {
    fs::path                path;
    int                     w = 0, h = 0;
    SDL_Texture*            tex    = nullptr;
    std::vector<uint8_t>    pixels; // raw RGBA, row-major, always kept for sampling
    std::vector<AnnotPoint> pts;
};

struct App {
    // SDL / Renderer
    SDL_Window*   window   = nullptr;
    SDL_Renderer* renderer = nullptr;
    bool          running  = true;

    // Image list
    std::vector<ImageEntry> images;
    int  cur         = -1;   // index of currently viewed image
    bool pending_fit = false; // fit image into canvas on next valid frame

    // Label classes
    std::vector<LabelClass> classes    = { {"point"} };
    int                     active_cls = 0;
    char                    cls_buf[64] = {};

    // Canvas viewport (updated every frame in draw_canvas)
    ImVec2 canvas_pos  = {};
    ImVec2 canvas_size = {};

    // Pan / Zoom
    float zoom = 1.0f;
    float pan_x = 0.0f;
    float pan_y = 0.0f;
    bool  is_panning = false;
    ImVec2 pan_start_mouse = {};
    float  pan_start_x = 0;
    float  pan_start_y = 0;

    // Selection & hover
    int hovered_pt = -1;
    int selected_pt = -1;

    // Mouse cursor in image-space (updated when hovering canvas)
    float  img_cursor_x = 0;
    float  img_cursor_y = 0;
    bool   cursor_in_canvas = false;

    // File dialog — only one open at a time
    std::mutex               dialog_mtx;
    std::vector<std::string> pending_files;
    bool                     dialog_open          = false;
    bool                     csv_dialog_open      = false;
    bool                     folder_dialog_open   = false;   // export folder
    bool                     img_folder_dialog_open = false; // open-images folder
    std::string              pending_csv_load;
    std::string              pending_export_dir;
    std::string              pending_img_folder;   // folder to recursively scan for images

    // Export
    char export_stem[256] = "annotations";
    char export_dir[512]  = "";

    // Multi-image selection for batch operations
    std::vector<bool> img_selected;

    // ── Auto-place settings ───────────────────────────────────────────────────
    int  dist_perimeter_n  = 200;
    int  outer_pct         = 70;
    bool spacing_mode      = false;
    int  drone_spacing_px  = 12;
    int  inner_threshold   = 40;
    // Smart Mode — auto-derives all parameters from image analysis
    bool smart_mode        = true;
    // Live preview
    bool live_preview      = false;
    int  last_preview_n    = -1;
    int  last_preview_sil  = -1;
    int  last_preview_sp   = -1;
    int  last_preview_thr  = -1;
    bool last_preview_smart = false;
    // Last auto-analysis result (shown in UI)
    float last_complexity   = -1.0f;  // -1 = not yet analyzed
    int   last_auto_outer   = 70;
    int   last_auto_thr     = 40;
    float last_auto_chain   = 10.0f;
    int   last_hue_buckets  = 0;
    float last_inner_ratio  = 0.0f;
    float last_roughness    = 0.0f;

    // Filesystem
    std::string base_path;
};

// ── Pixel sampling ────────────────────────────────────────────────────────────

// Sample the color at an image pixel coordinate.
// radius=0 (default): exact single pixel — maximum color fidelity for point placement.
// radius>0: circular average — used for the cursor preview dot (noise-resistant display).
static ImU32 sample_nearby_color(const ImageEntry& img, float px, float py, int radius = 0) {
    if (img.pixels.empty()) return IM_COL32(200, 200, 200, 255);
    int cx = (int)roundf(px);
    int cy = (int)roundf(py);

    // ── Exact single-pixel path ──────────────────────────────────────────────
    if (radius <= 0) {
        if (cx < 0 || cy < 0 || cx >= img.w || cy >= img.h)
            return IM_COL32(200, 200, 200, 255);
        int idx = (cy * img.w + cx) * 4;
        if (img.pixels[idx + 3] == 0) return IM_COL32(200, 200, 200, 255);
        return IM_COL32(img.pixels[idx + 0],
                        img.pixels[idx + 1],
                        img.pixels[idx + 2], 255);
    }

    // ── Averaging path (radius > 0) ──────────────────────────────────────────
    long long sr = 0, sg = 0, sb = 0, count = 0;
    int r2 = radius * radius;
    for (int dy = -radius; dy <= radius; ++dy) {
        int iy = cy + dy;
        if (iy < 0 || iy >= img.h) continue;
        for (int dx = -radius; dx <= radius; ++dx) {
            if (dx * dx + dy * dy > r2) continue;
            int ix = cx + dx;
            if (ix < 0 || ix >= img.w) continue;
            int idx = (iy * img.w + ix) * 4;
            if (img.pixels[idx + 3] == 0) continue;
            sr += img.pixels[idx + 0];
            sg += img.pixels[idx + 1];
            sb += img.pixels[idx + 2];
            ++count;
        }
    }
    if (count == 0) return IM_COL32(200, 200, 200, 255);
    return IM_COL32((uint8_t)(sr / count),
                   (uint8_t)(sg / count),
                   (uint8_t)(sb / count), 255);
}

// Resample colors for all points in an entry (called after pixels are loaded).
static void resample_point_colors(ImageEntry& entry) {
    for (auto& pt : entry.pts)
        pt.color = sample_nearby_color(entry, pt.x, pt.y);
}

// ── File Dialog Callback ──────────────────────────────────────────────────────

static void SDLCALL on_file_dialog(void* userdata, const char* const* list, int /*filter*/) {
    App* app = static_cast<App*>(userdata);
    std::lock_guard<std::mutex> lk(app->dialog_mtx);
    app->dialog_open = false;
    if (!list) return;
    for (int i = 0; list[i] != nullptr; ++i)
        app->pending_files.emplace_back(list[i]);
}

static void SDLCALL on_folder_dialog(void* userdata, const char* const* list, int /*filter*/) {
    App* app = static_cast<App*>(userdata);
    std::lock_guard<std::mutex> lk(app->dialog_mtx);
    app->folder_dialog_open = false;
    if (list && list[0])
        app->pending_export_dir = list[0];
}

static void SDLCALL on_img_folder_dialog(void* userdata, const char* const* list, int /*filter*/) {
    App* app = static_cast<App*>(userdata);
    std::lock_guard<std::mutex> lk(app->dialog_mtx);
    app->img_folder_dialog_open = false;
    if (list && list[0])
        app->pending_img_folder = list[0];
}

static void SDLCALL on_csv_dialog(void* userdata, const char* const* list, int /*filter*/) {
    App* app = static_cast<App*>(userdata);
    std::lock_guard<std::mutex> lk(app->dialog_mtx);
    app->csv_dialog_open = false;
    if (list && list[0])
        app->pending_csv_load = list[0];
}

// ── Image Utilities ───────────────────────────────────────────────────────────

static SDL_Texture* load_texture(SDL_Renderer* ren, const char* path,
                                  int* w, int* h, std::vector<uint8_t>& out_pixels) {
    int comp = 0;
    unsigned char* data = stbi_load(path, w, h, &comp, 4);
    if (!data) return nullptr;
    // Keep a CPU-side copy for pixel sampling before handing to GPU
    out_pixels.assign(data, data + (size_t)(*w) * (*h) * 4);
    SDL_Surface* surf = SDL_CreateSurfaceFrom(*w, *h, SDL_PIXELFORMAT_RGBA32, data, *w * 4);
    SDL_Texture* tex  = surf ? SDL_CreateTextureFromSurface(ren, surf) : nullptr;
    SDL_DestroySurface(surf);
    stbi_image_free(data);
    return tex;
}

static bool is_image_ext(const fs::path& p) {
    std::string e = p.extension().string();
    for (char& c : e) c = (char)tolower((unsigned char)c);
    return e==".jpg"||e==".jpeg"||e==".png"||e==".bmp"||e==".tga"||e==".gif";
}

// Recursively collect all image files under a directory
static void add_images_from_folder(App& app, const std::string& folder) {
    std::error_code ec;
    for (auto& entry : fs::recursive_directory_iterator(folder,
                            fs::directory_options::skip_permission_denied, ec)) {
        if (entry.is_regular_file(ec) && is_image_ext(entry.path())) {
            std::lock_guard<std::mutex> lk(app.dialog_mtx);
            app.pending_files.push_back(entry.path().string());
        }
    }
}

// Forward declaration — defined after export helpers below
static void load_points_from_csv(App& app, ImageEntry& entry);

static void add_image(App& app, const std::string& path_str) {
    fs::path p(path_str);
    if (!is_image_ext(p)) return;
    // Deduplicate
    for (const auto& img : app.images)
        if (img.path == p) return;

    ImageEntry entry;
    entry.path = p;
    entry.tex  = load_texture(app.renderer, path_str.c_str(), &entry.w, &entry.h, entry.pixels);
    if (!entry.tex) { SDL_Log("Failed to load: %s", path_str.c_str()); return; }

    // Restore previously saved points from CSV, then resample their colors from pixels
    load_points_from_csv(app, entry);
    resample_point_colors(entry);

    bool first = app.images.empty();
    app.images.push_back(std::move(entry));
    app.img_selected.push_back(false);   // new image starts unselected
    if (first || app.cur < 0) {
        app.cur = 0;
        app.pending_fit = true;
    }
}

static void remove_image(App& app, int idx) {
    if (idx < 0 || idx >= (int)app.images.size()) return;
    SDL_DestroyTexture(app.images[idx].tex);
    app.images.erase(app.images.begin() + idx);
    if (idx < (int)app.img_selected.size())
        app.img_selected.erase(app.img_selected.begin() + idx);
    app.cur = std::min(app.cur, (int)app.images.size() - 1);
    app.selected_pt = -1;
    app.pending_fit  = true;
}

// ── Coordinate Transforms ─────────────────────────────────────────────────────

// Image pixel → screen pixel
static ImVec2 img_to_screen(const App& app, float ix, float iy) {
    return { app.canvas_pos.x + app.pan_x + ix * app.zoom,
             app.canvas_pos.y + app.pan_y + iy * app.zoom };
}

// Screen pixel → image pixel
static ImVec2 screen_to_img(const App& app, float sx, float sy) {
    return { (sx - app.canvas_pos.x - app.pan_x) / app.zoom,
             (sy - app.canvas_pos.y - app.pan_y) / app.zoom };
}

// ── Fit / Reset View ──────────────────────────────────────────────────────────

static void fit_image(App& app) {
    if (app.cur < 0 || app.images.empty() || app.canvas_size.x <= 0) return;
    const auto& img = app.images[app.cur];
    float sx = app.canvas_size.x / (float)img.w;
    float sy = app.canvas_size.y / (float)img.h;
    app.zoom  = std::min(sx, sy) * 0.94f;
    app.pan_x = (app.canvas_size.x - img.w * app.zoom) * 0.5f;
    app.pan_y = (app.canvas_size.y - img.h * app.zoom) * 0.5f;
}

// ── CSV helpers ───────────────────────────────────────────────────────────────

// Split a single CSV line into fields (handles no quoting — our format is simple)
static std::vector<std::string> csv_split(const std::string& line) {
    std::vector<std::string> fields;
    std::istringstream ss(line);
    std::string f;
    while (std::getline(ss, f, ','))
        fields.push_back(f);
    return fields;
}

// ── Export ────────────────────────────────────────────────────────────────────

// Upsert-append: keep all rows from existing CSV whose filename is NOT among
// the currently-loaded images, then write fresh rows for every loaded image.
// This means re-exporting updates in place and preserves unrelated rows.
static void export_csv(const App& app) {
    // Build the output path: absolute stem wins; then export_dir; then base_path.
    fs::path stem(app.export_stem);
    std::string path;
    if (stem.is_absolute()) {
        path = stem.string() + ".csv";
    } else {
        std::string dir = (app.export_dir[0] != '\0') ? app.export_dir : app.base_path;
        path = (fs::path(dir) / stem).string() + ".csv";
    }

    // Build a set of filenames we own so we can filter stale rows
    std::vector<std::string> owned;
    for (const auto& img : app.images)
        owned.push_back(img.path.filename().string());

    // Read existing rows that belong to OTHER images
    std::vector<std::string> kept_rows;
    {
        std::ifstream in(path);
        if (in) {
            std::string line;
            std::getline(in, line); // skip header
            while (std::getline(in, line)) {
                if (line.empty()) continue;
                auto fields = csv_split(line);
                if (fields.empty()) continue;
                const std::string& row_file = fields[0];
                bool ours = false;
                for (const auto& o : owned)
                    if (o == row_file) { ours = true; break; }
                if (!ours)
                    kept_rows.push_back(line);
            }
        }
    }

    // Write header + kept rows + fresh rows for all loaded images
    std::ofstream f(path, std::ios::trunc);
    if (!f) { SDL_Log("Cannot write %s", path.c_str()); return; }

    f << "file,width,height,x,y,class,r,g,b\n";

    for (const auto& row : kept_rows)
        f << row << '\n';

    for (const auto& img : app.images) {
        for (const auto& pt : img.pts) {
            std::string cls = pt.class_id < (int)app.classes.size()
                ? app.classes[pt.class_id].name : "unknown";
            // Unpack sampled color
            uint8_t r = (pt.color >>  0) & 0xFF;
            uint8_t g = (pt.color >>  8) & 0xFF;
            uint8_t b = (pt.color >> 16) & 0xFF;
            f << img.path.filename().string() << ','
              << img.w << ',' << img.h << ','
              << pt.x  << ',' << pt.y << ','
              << cls   << ','
              << (int)r << ',' << (int)g << ',' << (int)b << '\n';
        }
    }

    SDL_Log("Exported CSV → %s  (%d existing rows kept, %d loaded images written)",
            path.c_str(), (int)kept_rows.size(), (int)app.images.size());
}

// ── CSV import: load points for one image from the CSV (if it exists) ─────────

static void load_points_from_csv(App& app, ImageEntry& entry) {
    fs::path stem(app.export_stem);
    std::string csv_path;
    if (stem.is_absolute()) {
        csv_path = stem.string() + ".csv";
    } else {
        std::string dir = (app.export_dir[0] != '\0') ? app.export_dir : app.base_path;
        csv_path = (fs::path(dir) / stem).string() + ".csv";
    }
    std::ifstream in(csv_path);
    if (!in) return;  // no CSV yet — silently skip

    std::string target = entry.path.filename().string();
    std::string line;
    std::getline(in, line); // skip header

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto fields = csv_split(line);
        // expected: file, width, height, x, y, class  (6 fields minimum)
        // new format also has r,g,b (9 fields) — we ignore them here, colors are resampled
        if (fields.size() < 6) continue;
        if (fields[0] != target) continue;

        float x = 0, y = 0;
        try { x = std::stof(fields[3]); y = std::stof(fields[4]); }
        catch (...) { continue; }

        const std::string& cls_name = fields[5];

        // Find or register the class (no color — purely named)
        int cls_id = 0;
        bool found = false;
        for (int i = 0; i < (int)app.classes.size(); ++i) {
            if (app.classes[i].name == cls_name) { cls_id = i; found = true; break; }
        }
        if (!found) {
            cls_id = (int)app.classes.size();
            app.classes.push_back({cls_name, true});
        }

        // color is IM_COL32 default — will be replaced by resample_point_colors()
        entry.pts.push_back({ x, y, cls_id });
    }

    if (!entry.pts.empty())
        SDL_Log("Loaded %d point(s) from CSV for %s", (int)entry.pts.size(), target.c_str());
}

// Load any CSV file and distribute its rows to already-loaded images by filename.
static void apply_csv_to_images(App& app, const std::string& csv_path) {
    std::ifstream in(csv_path);
    if (!in) { SDL_Log("Cannot open CSV: %s", csv_path.c_str()); return; }

    std::string line;
    std::getline(in, line); // skip header
    int total = 0;

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto fields = csv_split(line);
        if (fields.size() < 6) continue;

        const std::string& row_file = fields[0];
        float x = 0, y = 0;
        try { x = std::stof(fields[3]); y = std::stof(fields[4]); } catch (...) { continue; }
        const std::string& cls_name = fields[5];

        // Find matching image
        ImageEntry* target_img = nullptr;
        for (auto& img : app.images)
            if (img.path.filename().string() == row_file) { target_img = &img; break; }
        if (!target_img) continue;

        // Find or register class
        int cls_id = 0; bool found = false;
        for (int i = 0; i < (int)app.classes.size(); ++i)
            if (app.classes[i].name == cls_name) { cls_id = i; found = true; break; }
        if (!found) { cls_id = (int)app.classes.size(); app.classes.push_back({cls_name, true}); }

        target_img->pts.push_back({ x, y, cls_id });
        ++total;
    }

    // Resample colors for all affected images
    for (auto& img : app.images) resample_point_colors(img);
    SDL_Log("Loaded CSV '%s': %d point(s) matched to loaded images", csv_path.c_str(), total);
}

// ── Color resolution for drone display ───────────────────────────────────────
// Drones must be visible in a dark sky, so black/very-dark pixels are resolved
// to the nearest surrounding colored (non-dark, non-background) pixel.
// For a pixel that touches background (silhouette), we walk inward first so the
// drone shows the body color it belongs to.  Fallback: expanding ring search.
static ImU32 drone_color(const ImageEntry& img, int px, int py,
                          float bg_r, float bg_g, float bg_b,
                          bool has_alpha, float bg_tol2)
{
    const uint8_t* raw = img.pixels.data();
    const int w = img.w, h = img.h;

    auto is_bg_pt = [&](int x, int y) -> bool {
        if (x < 0 || y < 0 || x >= w || y >= h) return true;
        int i = (y * w + x) * 4;
        if (has_alpha) return raw[i+3] < 10;
        float dr = raw[i] - bg_r, dg = raw[i+1] - bg_g, db = raw[i+2] - bg_b;
        return dr*dr + dg*dg + db*db < bg_tol2;
    };

    auto is_colored = [&](int x, int y) -> bool {
        if (is_bg_pt(x, y)) return false;
        int i = (y * w + x) * 4;
        // Must not be dark (all channels < 70) — dark pixels are separators
        return !(raw[i] < 70 && raw[i+1] < 70 && raw[i+2] < 70);
    };

    // If this pixel is already colored, return it directly
    if (is_colored(px, py)) {
        int i = (py * w + px) * 4;
        return IM_COL32(raw[i], raw[i+1], raw[i+2], 255);
    }

    // Search outward: prefer content pixels over bg, prefer lighter/more-saturated
    ImU32   best_col = IM_COL32(180, 180, 180, 255);
    float   best_score = -1.0f;
    bool    found = false;

    for (int rad = 1; rad <= 32 && !found; ++rad) {
        for (int dy = -rad; dy <= rad; ++dy) {
            for (int dx = -rad; dx <= rad; ++dx) {
                if (std::abs(dx) != rad && std::abs(dy) != rad) continue;
                int nx = px + dx, ny = py + dy;
                if (!is_colored(nx, ny)) continue;
                int ni = (ny * w + nx) * 4;
                uint8_t nr = raw[ni], ng = raw[ni+1], nb = raw[ni+2];
                // Score: prefer vivid + bright (visible in dark sky)
                float sat = (float)(std::max({nr,ng,nb}) - std::min({nr,ng,nb})) / 255.0f;
                float lum = (nr + ng + nb) / (3.0f * 255.0f);
                float score = sat * 0.7f + lum * 0.3f;
                if (score > best_score) {
                    best_score = score;
                    best_col   = IM_COL32(nr, ng, nb, 255);
                    found = true; // will still check rest of ring for best score
                }
            }
        }
        if (found) break; // use best of the nearest ring
    }
    return best_col;
}



// ── Contour tracing + arc-length distribution (state-of-the-art) ──────────────
//
// Instead of random Poisson sampling, we:
//   1. Build a binary content mask (background detection same as before)
//   2. Compute a Sobel gradient image (3×3, per channel, take max) — noise-resistant
//   3. Threshold to get silhouette pixels and inner-edge pixels
//   4. Chain them into ordered contours via greedy nearest-neighbor walk
//   5. Arc-length distribute N points UNIFORMLY along the contours
//      → every drone is at exactly equal distance from its neighbors
//   6. Assign visible color via the nearest non-dark colored pixel
//
// Result: deterministic, uniform, complete coverage — no random gaps.

// Sobel 3×3 gradient magnitude at (x,y), per-channel max, 0–255 range
static float sobel_mag(const uint8_t* raw, int w, int h, int x, int y) {
    // Kernels: Gx = [[-1,0,1],[-2,0,2],[-1,0,1]], Gy = [[-1,-2,-1],[0,0,0],[1,2,1]]
    float max_mag = 0.0f;
    for (int ch = 0; ch < 3; ++ch) {
        float gx = 0, gy = 0;
        for (int ky = -1; ky <= 1; ++ky) for (int kx = -1; kx <= 1; ++kx) {
            int nx = std::clamp(x+kx, 0, w-1);
            int ny = std::clamp(y+ky, 0, h-1);
            float v = raw[(ny*w+nx)*4 + ch];
            float wx = (kx == 0) ? 0.0f : (kx < 0 ? -1.0f : 1.0f) * (ky == 0 ? 2.0f : 1.0f);
            float wy = (ky == 0) ? 0.0f : (ky < 0 ? -1.0f : 1.0f) * (kx == 0 ? 2.0f : 1.0f);
            gx += v * wx; gy += v * wy;
        }
        float mag = sqrtf(gx*gx + gy*gy);
        if (mag > max_mag) max_mag = mag;
    }
    return max_mag;
}

// Chain unordered pixels into ordered contours via greedy nearest-neighbor walk.
// Returns a list of contours; each contour is an ordered list of pixel indices.
// max_jump: max pixel distance between consecutive points in a chain (controls
//           whether gaps bridge or start a new chain). 2.0 = pixel-adjacent only.
static std::vector<std::vector<int>> chain_pixels(
    const std::vector<int>& pixels, int w, float max_jump = 2.5f)
{
    if (pixels.empty()) return {};

    // Build a simple spatial hash for fast nearest-unvisited lookup
    int min_x = INT_MAX, max_x = 0, min_y = INT_MAX, max_y = 0;
    for (int p : pixels) {
        int x = p % w, y = p / w;
        min_x = std::min(min_x, x); max_x = std::max(max_x, x);
        min_y = std::min(min_y, y); max_y = std::max(max_y, y);
    }
    int bw = max_x - min_x + 1, bh = max_y - min_y + 1;
    // Bucket size 3 → search 3×3 cells covers ≤ 9px radius, far more than max_jump
    const int BS = 3;
    int gcols = (bw + BS - 1) / BS + 1, grows = (bh + BS - 1) / BS + 1;
    std::vector<std::vector<int>> buckets(gcols * grows);
    for (int p : pixels) {
        int x = p%w, y = p/w;
        int gc = (x-min_x)/BS, gr = (y-min_y)/BS;
        buckets[gr*gcols+gc].push_back(p);
    }

    int max_pidx = pixels.empty() ? 0 : *std::max_element(pixels.begin(), pixels.end());
    std::vector<bool> visited(max_pidx + 1, false);
    // Sort start candidates top-left first
    std::vector<int> sorted_pix = pixels;
    std::sort(sorted_pix.begin(), sorted_pix.end());

    float mj2 = max_jump * max_jump;

    std::vector<std::vector<int>> chains;
    for (int start : sorted_pix) {
        if (visited[start]) continue;
        std::vector<int> chain;
        int cur = start;
        while (true) {
            if (visited[cur]) break;
            visited[cur] = true;
            chain.push_back(cur);
            int cx = cur%w, cy = cur/w;
            // Search 3×3 bucket neighbourhood
            int gc0 = std::max(0, (cx-min_x)/BS - 1);
            int gc1 = std::min(gcols-1, (cx-min_x)/BS + 1);
            int gr0 = std::max(0, (cy-min_y)/BS - 1);
            int gr1 = std::min(grows-1, (cy-min_y)/BS + 1);
            int best = -1; float best_d2 = mj2 + 1.0f;
            for (int gr = gr0; gr <= gr1; ++gr) for (int gc = gc0; gc <= gc1; ++gc) {
                for (int np : buckets[gr*gcols+gc]) {
                    if (visited[np]) continue;
                    int nx=np%w, ny=np/w;
                    float dx=nx-cx, dy=ny-cy;
                    float d2=dx*dx+dy*dy;
                    if (d2 < best_d2) { best_d2=d2; best=np; }
                }
            }
            if (best < 0) break;
            cur = best;
        }
        if (chain.size() >= 2) chains.push_back(std::move(chain));
    }
    return chains;
}

// Arc-length distribute exactly N points across a set of contours proportionally
// by arc length. Uses Hamilton's largest-remainder method to guarantee the total
// is exactly N (no off-by-rounding errors).
// min_chain_px: chains shorter than this arc length are skipped (noise filter).
static std::vector<int> arc_distribute(
    const std::vector<std::vector<int>>& chains, int N, int w,
    float min_chain_px = 8.0f)
{
    if (chains.empty() || N <= 0) return {};

    // Compute per-chain arc length, skip short chains
    struct ChainInfo { int idx; float len; };
    std::vector<ChainInfo> valid;
    float total_len = 0.0f;
    for (int ci = 0; ci < (int)chains.size(); ++ci) {
        const auto& ch = chains[ci];
        float l = 0.0f;
        for (int k = 1; k < (int)ch.size(); ++k) {
            float dx = (float)(ch[k]%w - ch[k-1]%w);
            float dy = (float)(ch[k]/w - ch[k-1]/w);
            l += sqrtf(dx*dx + dy*dy);
        }
        if (l >= min_chain_px) { valid.push_back({ci, l}); total_len += l; }
    }
    if (valid.empty() || total_len < 1.0f) return {};

    // Hamilton's largest-remainder allocation: guarantees sum == N
    std::vector<float> quota(valid.size());
    std::vector<int>   alloc(valid.size());
    int assigned = 0;
    for (int i = 0; i < (int)valid.size(); ++i) {
        quota[i] = (float)N * valid[i].len / total_len;
        alloc[i] = (int)quota[i];
        assigned += alloc[i];
    }
    // Distribute remaining seats to chains with largest fractional parts
    int remainder = N - assigned;
    std::vector<int> order(valid.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b){
        return (quota[a] - alloc[a]) > (quota[b] - alloc[b]);
    });
    for (int i = 0; i < remainder && i < (int)order.size(); ++i)
        alloc[order[i]]++;

    // Arc-length distribute within each chain
    std::vector<int> result;
    result.reserve(N);

    for (int vi = 0; vi < (int)valid.size(); ++vi) {
        int n_chain = alloc[vi];
        if (n_chain <= 0) continue;
        const auto& ch = chains[valid[vi].idx];

        std::vector<float> arc(ch.size(), 0.0f);
        for (int k = 1; k < (int)ch.size(); ++k) {
            float dx = (float)(ch[k]%w - ch[k-1]%w);
            float dy = (float)(ch[k]/w - ch[k-1]/w);
            arc[k] = arc[k-1] + sqrtf(dx*dx+dy*dy);
        }
        float L = arc.back();
        if (L < 1.0f) continue;

        // Place first point at t=0 (start of chain), last at t=L*(1-1/n)
        // so drones are evenly spaced and the chain ends don't double-stack
        float step = L / (float)n_chain;
        for (int k = 0; k < n_chain; ++k) {
            float t = (k + 0.5f) * step;    // centre-of-interval avoids endpoints
            int lo = 0, hi = (int)ch.size()-1;
            while (lo < hi) {
                int mid = (lo+hi+1)/2;
                if (arc[mid] <= t) lo = mid; else hi = mid-1;
            }
            int idx_hi = std::min(lo+1, (int)ch.size()-1);
            float seg = arc[idx_hi] - arc[lo];
            float alpha = (seg > 1e-6f) ? (t - arc[lo]) / seg : 0.0f;
            int chosen = (alpha < 0.5f) ? ch[lo] : ch[idx_hi];
            result.push_back(chosen);
        }
    }
    return result;
}

// ── Image complexity analysis ─────────────────────────────────────────────────
// Returns a complexity score [0=simple, 1=very complex] and derived parameters.
// Metrics:
//   inner_ratio  — inner edge pixel count / silhouette pixel count
//                  High = lots of internal structure (armor, fins, spikes)
//   color_score  — number of distinct hue buckets in colorful content pixels
//                  High = many separate colored regions
//   roughness    — silhouette pixel count / sqrt(content pixels)
//                  High = spiky/jagged outline (weapons, spines, leaves)
//
// All three are normalized 0–1 and weighted into a single composite score.
// Derived parameters are tuned to give drone-show-optimal results per tier.
struct ComplexityResult {
    float score;       // 0.0 = simple, 1.0 = very complex
    int   outer_pct;   // recommended outer boundary %
    int   thr;         // recommended Sobel threshold
    float min_chain;   // recommended min chain length (px)
    // Debug breakdown
    int   hue_buckets;
    float inner_ratio;
    float roughness;
};

static ComplexityResult analyze_image_complexity(
    const uint8_t* raw, int w, int h,
    const std::vector<int>& sil_pixels,
    const std::vector<float>& sobel_map,
    const std::vector<bool>& is_sil,
    std::function<bool(int,int)> is_bg)
{
    ComplexityResult R{};

    // ── Metric 1: inner edge density at a fixed low threshold ────────────────
    // Count raw inner edge pixels (before NMS) at threshold 20 —
    // representative of how much internal structure the image has.
    long long raw_inn = 0, content_px = 0;
    for (int y = 1; y < h-1; ++y) for (int x = 1; x < w-1; ++x) {
        if (is_bg(x, y)) continue;
        ++content_px;
        if (!is_sil[y*w+x] && sobel_map[y*w+x] >= 20.0f) ++raw_inn;
    }
    long long sil_count = (long long)sil_pixels.size();
    R.inner_ratio = (sil_count > 0)
        ? std::min((float)raw_inn / (float)sil_count, 8.0f) / 8.0f
        : 0.0f;

    // ── Metric 2: distinct hue variety ────────────────────────────────────────
    // Quantize hue to 32 bins; only count pixels that are actually colorful
    // (saturation > 12% in HSV — eliminates grey armor, black outlines, white)
    std::vector<bool> hue_used(32, false);
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        if (is_bg(x, y)) continue;
        int i = (y*w+x)*4;
        float r = raw[i]/255.0f, g = raw[i+1]/255.0f, b = raw[i+2]/255.0f;
        float mx = std::max({r,g,b}), mn = std::min({r,g,b});
        float sat = (mx > 1e-5f) ? (mx-mn)/mx : 0.0f;
        if (sat < 0.12f) continue;  // skip grey/white/black pixels
        // Hue angle 0–360 → bin 0–31
        float hue = 0.0f;
        if (mx == r)      hue = 60.0f * fmodf((g-b)/(mx-mn+1e-7f), 6.0f);
        else if (mx == g) hue = 60.0f * ((b-r)/(mx-mn+1e-7f) + 2.0f);
        else              hue = 60.0f * ((r-g)/(mx-mn+1e-7f) + 4.0f);
        if (hue < 0.0f) hue += 360.0f;
        int bin = (int)(hue / 360.0f * 32.0f) % 32;
        hue_used[bin] = true;
    }
    R.hue_buckets = 0;
    for (bool b : hue_used) if (b) ++R.hue_buckets;
    float color_score = std::min(R.hue_buckets, 18) / 18.0f;

    // ── Metric 3: silhouette roughness ────────────────────────────────────────
    // sil_count / sqrt(content_px): smooth blobs score low, spiky/leafy score high
    float rough_raw = (content_px > 0)
        ? (float)sil_count / sqrtf((float)content_px)
        : 0.0f;
    R.roughness = std::min(rough_raw / 2.2f, 1.0f);

    // ── Composite score ───────────────────────────────────────────────────────
    R.score = std::clamp(
        0.40f * R.inner_ratio +
        0.35f * color_score   +
        0.25f * R.roughness,
        0.0f, 1.0f);

    // ── Derive parameters ─────────────────────────────────────────────────────
    float c = R.score;
    // outer_pct: simple=92%, complex=55%
    R.outer_pct = (int)roundf(92.0f - c * (92.0f - 55.0f));
    // Sobel threshold: simple=70 (strict, few inner edges), complex=22 (sensitive)
    R.thr       = (int)roundf(70.0f - c * (70.0f - 22.0f));
    // Min chain length: simple images keep shorter chains (preserve fine detail),
    // complex images drop short chains aggressively (eliminate texture noise)
    R.min_chain = 8.0f + c * 20.0f;   // 8px → 28px

    return R;
}


// Compute contour total arc length from a set of chains
static float contour_total_length(const std::vector<std::vector<int>>& chains, int w) {
    float total = 0.0f;
    for (const auto& ch : chains) {
        for (int k = 1; k < (int)ch.size(); ++k) {
            float dx = (float)(ch[k]%w - ch[k-1]%w);
            float dy = (float)(ch[k]/w - ch[k-1]/w);
            total += sqrtf(dx*dx+dy*dy);
        }
    }
    return total;
}

static void auto_place_drones_for(App& app, int img_idx) {
    if (img_idx < 0 || img_idx >= (int)app.images.size()) return;
    auto& img = app.images[img_idx];
    if (img.pixels.empty()) return;

    const int      w   = img.w, h = img.h;
    const uint8_t* raw = img.pixels.data();

    // ── Background detection ──────────────────────────────────────────────────
    bool has_alpha = false;
    for (int i = 3; i < w*h*4; i+=4) if (raw[i]<200){has_alpha=true;break;}

    float bg_r=0,bg_g=0,bg_b=0; int bg_n=0;
    if (!has_alpha) {
        int bord = std::max(3, std::min(8, std::min(w,h)/6));
        for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
            if (x>=bord&&x<w-bord&&y>=bord&&y<h-bord) continue;
            int i=(y*w+x)*4;
            bg_r+=raw[i]; bg_g+=raw[i+1]; bg_b+=raw[i+2]; ++bg_n;
        }
        if (bg_n>0){bg_r/=bg_n; bg_g/=bg_n; bg_b/=bg_n;}
    }
    const float BG_TOL2 = 50.0f*50.0f;

    auto is_bg = [&](int x, int y) -> bool {
        if (x<0||y<0||x>=w||y>=h) return true;
        int i=(y*w+x)*4;
        if (has_alpha) return raw[i+3]<10;
        float dr=raw[i]-bg_r, dg=raw[i+1]-bg_g, db=raw[i+2]-bg_b;
        return dr*dr+dg*dg+db*db < BG_TOL2;
    };

    // ── Silhouette + Sobel pass ───────────────────────────────────────────────
    std::vector<int>   sil_pixels;
    std::vector<float> sobel_map(w*h, 0.0f);
    std::vector<bool>  is_sil(w*h, false);

    for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
        if (is_bg(x,y)) continue;
        bool touches_bg = false;
        for (int dy=-1;dy<=1&&!touches_bg;++dy)
            for (int dx=-1;dx<=1&&!touches_bg;++dx)
                if ((dx||dy) && is_bg(x+dx,y+dy)) touches_bg=true;
        if (touches_bg) { is_sil[y*w+x]=true; sil_pixels.push_back(y*w+x); }
        else            { sobel_map[y*w+x] = sobel_mag(raw,w,h,x,y); }
    }

    // ── Smart mode: analyze image and derive all parameters ───────────────────
    int   use_outer_pct    = app.outer_pct;
    float use_inner_thresh = (float)app.inner_threshold;
    float use_min_chain    = 10.0f;

    if (app.smart_mode) {
        // Wrap is_bg as std::function for the analyzer
        std::function<bool(int,int)> is_bg_fn = [&](int x, int y){ return is_bg(x,y); };
        ComplexityResult cr = analyze_image_complexity(
            raw, w, h, sil_pixels, sobel_map, is_sil, is_bg_fn);

        use_outer_pct    = cr.outer_pct;
        use_inner_thresh = (float)cr.thr;
        use_min_chain    = cr.min_chain;

        // Store for UI display (only when analyzing current image)
        if (img_idx == app.cur) {
            app.last_complexity  = cr.score;
            app.last_auto_outer  = cr.outer_pct;
            app.last_auto_thr    = cr.thr;
            app.last_auto_chain  = cr.min_chain;
            app.last_hue_buckets = cr.hue_buckets;
            app.last_inner_ratio = cr.inner_ratio;
            app.last_roughness   = cr.roughness;
        }

        SDL_Log("Smart [%s]: complexity=%.2f  outer=%d%%  thr=%d  chain=%.0fpx"
                "  hue=%d  inner_ratio=%.2f  rough=%.2f",
                img.path.filename().string().c_str(),
                cr.score, cr.outer_pct, cr.thr, cr.min_chain,
                cr.hue_buckets, cr.inner_ratio * 8.0f, cr.roughness * 2.2f);
    }

    // ── Inner edge pixels (NMS at derived threshold) ──────────────────────────
    std::vector<int> inn_pixels;
    for (int y=1;y<h-1;++y) for (int x=1;x<w-1;++x) {
        float mag = sobel_map[y*w+x];
        if (mag < use_inner_thresh || is_bg(x,y) || is_sil[y*w+x]) continue;
        bool lm = true;
        for (int dy=-1;dy<=1&&lm;++dy) for (int dx=-1;dx<=1&&lm;++dx)
            if ((dx||dy) && sobel_map[(y+dy)*w+(x+dx)] > mag) lm=false;
        if (lm) inn_pixels.push_back(y*w+x);
    }

    if (sil_pixels.empty() && inn_pixels.empty()) {
        SDL_Log("Auto place [%d]: no edge pixels", img_idx); return;
    }

    // ── Build ordered contours ────────────────────────────────────────────────
    auto sil_chains = chain_pixels(sil_pixels, w, 2.5f);
    auto inn_chains = chain_pixels(inn_pixels, w, 2.5f);
    float sil_len = contour_total_length(sil_chains, w);
    float inn_len = contour_total_length(inn_chains, w);

    // ── Determine N per tier ──────────────────────────────────────────────────
    int n_sil = 0, n_inn = 0;
    if (app.spacing_mode) {
        float sp = (float)std::max(1, app.drone_spacing_px);
        n_sil = (sil_len > 0.0f) ? std::min(9999, std::max(1, (int)roundf(sil_len/sp))) : 0;
        n_inn = (inn_len > 0.0f) ? std::min(9999, std::max(0, (int)roundf(inn_len/sp))) : 0;
    } else {
        int N  = std::max(2, app.dist_perimeter_n);
        int op = std::clamp(use_outer_pct, 10, 95);
        n_sil  = std::max(1, N * op / 100);
        n_inn  = N - n_sil;
        if (inn_pixels.empty()) { n_sil = N; n_inn = 0; }
        if (sil_pixels.empty()) { n_inn = N; n_sil = 0; }
    }

    // ── Arc-length place ──────────────────────────────────────────────────────
    auto place_from_chains = [&](
        const std::vector<std::vector<int>>& chains, int budget)
    {
        if (chains.empty() || budget <= 0) return;
        auto chosen = arc_distribute(chains, budget, w, use_min_chain);
        std::vector<bool> used(w*h, false);
        for (int pidx : chosen) {
            if (pidx<0||pidx>=w*h||used[pidx]) continue;
            used[pidx] = true;
            int px_i=pidx%w, py_i=pidx/w;
            ImU32 col = drone_color(img, px_i, py_i, bg_r,bg_g,bg_b, has_alpha, BG_TOL2);
            img.pts.push_back({(float)px_i,(float)py_i, app.active_cls, col});
        }
    };

    place_from_chains(sil_chains, n_sil);
    place_from_chains(inn_chains, n_inn);

    app.selected_pt = -1;
    SDL_Log("Auto place [%s]: outer=%d inner=%d  sil=%.0fpx inn=%.0fpx",
            img.path.filename().string().c_str(), n_sil, n_inn, sil_len, inn_len);
}

static void auto_place_drones(App& app) { auto_place_drones_for(app, app.cur); }

static void auto_place_drones_batch(App& app) {
    int count = 0;
    for (int i = 0; i < (int)app.images.size(); ++i)
        if (i < (int)app.img_selected.size() && app.img_selected[i])
            { auto_place_drones_for(app, i); ++count; }
    if (count == 0 && app.cur >= 0) auto_place_drones_for(app, app.cur);
    SDL_Log("Batch auto-place: %d image(s)", count);
}





static void draw_panel_images(App& app) {
    ImGui::Begin("Images");

    bool any_dialog = app.dialog_open || app.csv_dialog_open ||
                      app.folder_dialog_open || app.img_folder_dialog_open;

    // ── Open Files / Open Folder row ─────────────────────────────────────────
    {
        float hw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
        if (any_dialog) ImGui::BeginDisabled();

        if (ImGui::Button("Open Files...", ImVec2(hw, 0))) {
            SDL_DialogFileFilter filters[] = {
                { "Images", "jpg;jpeg;png;bmp;tga;gif" },
                { "All Files", "*" }
            };
            app.dialog_open = true;
            SDL_ShowOpenFileDialog(on_file_dialog, &app, app.window,
                                   filters, 2, nullptr, true);
        }
        ImGui::SameLine();
        if (ImGui::Button("Open Folder...", ImVec2(-1, 0))) {
            app.img_folder_dialog_open = true;
            SDL_ShowOpenFolderDialog(on_img_folder_dialog, &app, app.window, nullptr, false);
        }
        if (any_dialog) {
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("A dialog is already open");
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Recursively scans a folder for all images.");
    }

    // ── Select All / None / Clear Selected ───────────────────────────────────
    if (!app.images.empty()) {
        int sel_count = 0;
        for (bool s : app.img_selected) if (s) ++sel_count;

        float bw = (ImGui::GetContentRegionAvail().x
                    - ImGui::GetStyle().ItemSpacing.x * 2) / 3.0f;
        if (ImGui::Button("All", ImVec2(bw, 0)))
            std::fill(app.img_selected.begin(), app.img_selected.end(), true);
        ImGui::SameLine();
        if (ImGui::Button("None", ImVec2(bw, 0)))
            std::fill(app.img_selected.begin(), app.img_selected.end(), false);
        ImGui::SameLine();
        // Clear Points on all selected images
        bool has_sel = sel_count > 0;
        if (!has_sel) ImGui::BeginDisabled();
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(130, 35, 35, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(180, 50, 50, 255));
        if (ImGui::Button("Clear Pts", ImVec2(-1, 0))) {
            for (int i = 0; i < (int)app.images.size(); ++i)
                if (i < (int)app.img_selected.size() && app.img_selected[i])
                    app.images[i].pts.clear();
            app.selected_pt = -1;
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Clear annotation points on all checked images.");
        ImGui::PopStyleColor(2);
        if (!has_sel) ImGui::EndDisabled();

        if (sel_count > 0)
            ImGui::TextDisabled("%d / %d selected", sel_count, (int)app.images.size());
    }

    ImGui::Separator();
    ImGui::Spacing();

    if (app.images.empty()) {
        ImGui::TextDisabled("  No images loaded.\n\n"
                            "  Drop files here or\n"
                            "  use Open Files.");
    }

    // Ensure img_selected is always in sync
    while ((int)app.img_selected.size() < (int)app.images.size()) app.img_selected.push_back(false);

    for (int i = 0; i < (int)app.images.size(); ++i) {
        ImGui::PushID(i);
        const auto& img = app.images[i];
        bool is_cur = (i == app.cur);

        // Checkbox for batch selection
        bool sel = (i < (int)app.img_selected.size()) && app.img_selected[i];
        ImGui::PushStyleColor(ImGuiCol_CheckMark, IM_COL32(100, 200, 100, 255));
        if (ImGui::Checkbox("##sel", &sel))
            if (i < (int)app.img_selected.size()) app.img_selected[i] = sel;
        ImGui::PopStyleColor();
        ImGui::SameLine();

        // Image name button
        std::string name = img.path.filename().string();
        if (name.size() > 20) name = name.substr(0, 17) + "...";

        if (is_cur) {
            ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(60, 130, 230, 255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(80, 150, 255, 255));
        } else {
            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(45, 45, 48, 255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(65, 65, 70, 255));
        }
        std::string btn = name + (img.pts.empty() ? "" : " ●") + "##img";
        if (ImGui::Button(btn.c_str(), ImVec2(-28, 22))) {
            if (app.cur != i) {
                app.cur = i; app.selected_pt = -1; app.pending_fit = true;
                app.last_complexity = -1.0f;
            }
        }
        ImGui::PopStyleColor(2);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("%s\n%d × %d  |  %d point(s)",
                img.path.string().c_str(), img.w, img.h, (int)img.pts.size());

        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(160, 40, 40, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(200, 60, 60, 255));
        if (ImGui::SmallButton("×")) {
            remove_image(app, i);
            ImGui::PopStyleColor(2);
            ImGui::PopID();
            break;
        }
        ImGui::PopStyleColor(2);
        ImGui::PopID();
    }

    if (!app.images.empty()) {
        ImGui::Spacing();
        ImGui::Separator();
        ImGui::TextDisabled("← → navigate  |  checkbox = select for batch");
    }

    ImGui::End();
}

// ── Panel: Classes & Points ───────────────────────────────────────────────────

static void draw_panel_annotations(App& app) {
    ImGui::Begin("Annotations");

    // ── Classes ──────────────────────────────────────────────────────────────
    ImGui::SeparatorText("Label Classes");

    // Per-frame layout constants — compute once so every row is identical
    const ImGuiStyle& sty  = ImGui::GetStyle();
    // eye-toggle button is 14px wide (same slot that color picker used); keeps layout unchanged
    const float eye_w      = 14.0f + sty.ItemSpacing.x;
    const float del_w      = 18.0f + sty.ItemSpacing.x;
    const bool  show_del   = app.classes.size() > 1;
    const float sel_w      = ImGui::GetContentRegionAvail().x
                             - eye_w
                             - (show_del ? del_w : 0.0f);

    // Persistent inline-rename state (UI-only, static is fine here)
    static int  editing_cls  = -1;
    static char edit_buf[64] = {};
    static bool focus_edit   = false;

    for (int i = 0; i < (int)app.classes.size(); ++i) {
        ImGui::PushID(i);
        auto& cls = app.classes[i];

        // ── Visibility toggle (eye) ───────────────────────────────────────
        // Green "●" = visible, dim "○" = hidden — 14px slot
        if (cls.visible) {
            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32( 50, 180,  50, 220));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32( 80, 220,  80, 255));
            ImGui::PushStyleColor(ImGuiCol_Text,          IM_COL32(220, 255, 220, 255));
        } else {
            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32( 55,  55,  60, 200));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32( 80,  80,  88, 255));
            ImGui::PushStyleColor(ImGuiCol_Text,          IM_COL32(120, 120, 130, 255));
        }
        if (ImGui::SmallButton(cls.visible ? "v" : "-"))
            cls.visible = !cls.visible;
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(cls.visible ? "Click to hide points" : "Click to show points");
        ImGui::PopStyleColor(3);
        ImGui::SameLine();

        if (editing_cls == i) {
            // ── Inline rename field ───────────────────────────────────────
            if (focus_edit) { ImGui::SetKeyboardFocusHere(); focus_edit = false; }
            ImGui::SetNextItemWidth(sel_w);
            bool confirmed = ImGui::InputText("##rename", edit_buf, sizeof(edit_buf),
                ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
            if (confirmed) {
                std::string trimmed(edit_buf);
                size_t s = trimmed.find_first_not_of(' ');
                size_t e2 = trimmed.find_last_not_of(' ');
                trimmed = (s == std::string::npos) ? "" : trimmed.substr(s, e2 - s + 1);
                if (!trimmed.empty()) {
                    bool dup = false;
                    for (int j = 0; j < (int)app.classes.size(); ++j)
                        if (j != i && app.classes[j].name == trimmed) { dup = true; break; }
                    if (!dup) app.classes[i].name = trimmed;
                }
                editing_cls = -1;
            } else if (ImGui::IsItemDeactivated()) {
                editing_cls = -1;
            }
        } else {
            // ── Normal selectable row ─────────────────────────────────────
            bool active = (i == app.active_cls);
            // Push exactly one text color override: dim if hidden, highlight if active
            int pushed_colors = 0;
            if (!cls.visible) {
                ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(120, 120, 130, 255));
                pushed_colors = 1;
            } else if (active) {
                ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(255, 220, 80, 255));
                pushed_colors = 1;
            }

            if (ImGui::Selectable(cls.name.c_str(), active,
                                  ImGuiSelectableFlags_None, ImVec2(sel_w, 0)))
                app.active_cls = i;

            if (pushed_colors) ImGui::PopStyleColor();

            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Double-click to rename");

            if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                editing_cls = i;
                strncpy(edit_buf, cls.name.c_str(), sizeof(edit_buf) - 1);
                edit_buf[sizeof(edit_buf) - 1] = '\0';
                focus_edit = true;
            }
        }

        // ── Delete button — only when there are 2+ classes ────────────────
        if (show_del) {
            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(110, 35, 35, 220));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(200, 55, 55, 255));
            ImGui::PushStyleColor(ImGuiCol_Text,          IM_COL32(255, 160, 160, 255));
            if (ImGui::SmallButton("×")) {
                if (editing_cls == i) editing_cls = -1;
                for (auto& img : app.images)
                    for (auto& pt : img.pts) {
                        if (pt.class_id == i)     pt.class_id = 0;
                        else if (pt.class_id > i) pt.class_id--;
                    }
                app.classes.erase(app.classes.begin() + i);
                app.active_cls = std::min(app.active_cls, (int)app.classes.size() - 1);
                ImGui::PopStyleColor(3);
                ImGui::PopID();
                break;
            }
            ImGui::PopStyleColor(3);
        }

        ImGui::PopID();
    }

    // ── Add class row ─────────────────────────────────────────────────────────
    ImGui::Spacing();

    static bool focus_add = false;
    if (focus_add) { ImGui::SetKeyboardFocusHere(); focus_add = false; }

    ImGui::SetNextItemWidth(-62.0f);
    bool enter = ImGui::InputText("##newcls", app.cls_buf, sizeof(app.cls_buf),
                                  ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::SameLine();
    bool do_add = ImGui::Button("Add", ImVec2(-1, 0)) || enter;
    if (do_add && app.cls_buf[0] != '\0') {
        std::string name(app.cls_buf);
        size_t s = name.find_first_not_of(' ');
        size_t e2 = name.find_last_not_of(' ');
        name = (s == std::string::npos) ? "" : name.substr(s, e2 - s + 1);
        if (!name.empty()) {
            bool dup = false;
            for (const auto& c : app.classes) if (c.name == name) { dup = true; break; }
            if (!dup) {
                app.classes.push_back({name, true});
                app.active_cls = (int)app.classes.size() - 1;
            }
        }
        app.cls_buf[0] = '\0';
        focus_add = true;
    }

    // ── Auto Place ────────────────────────────────────────────────────────────
    ImGui::Spacing();
    ImGui::SeparatorText("Auto Place");

    bool no_image = (app.cur < 0 || app.images.empty());

    // ── Smart Mode toggle ─────────────────────────────────────────────────────
    {
        bool was = app.smart_mode;
        ImGui::PushStyleColor(ImGuiCol_FrameBg,
            app.smart_mode ? IM_COL32(40,90,140,200) : IM_COL32(55,55,65,200));
        ImGui::Checkbox("Smart Mode", &app.smart_mode);
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(
                "Automatically analyzes each image and derives\n"
                "optimal parameters for the drone show.\n\n"
                "Measures:\n"
                "  • Inner structure density (armor, fins, eyes)\n"
                "  • Color region variety (hue count)\n"
                "  • Silhouette roughness (spikes, leaves)\n\n"
                "Simple image  → high outer %%, strict edges\n"
                "Complex image → balanced outer/inner,\n"
                "                sensitive edge detection,\n"
                "                aggressive noise filtering\n\n"
                "Disable to set parameters manually.");
        if (was && !app.smart_mode) {
            // Seed manual sliders with last auto values so user sees what they got
            if (app.last_complexity >= 0.0f) {
                app.outer_pct       = app.last_auto_outer;
                app.inner_threshold = app.last_auto_thr;
            }
        }
    }
    ImGui::Spacing();

    // ── Complexity readout (Smart Mode only) ──────────────────────────────────
    if (app.smart_mode && app.last_complexity >= 0.0f) {
        float c = app.last_complexity;
        // Colour progress bar: green=simple, yellow=medium, red=complex
        ImVec4 bar_col;
        if      (c < 0.35f) bar_col = ImVec4(0.2f, 0.75f, 0.2f, 1.0f);
        else if (c < 0.65f) bar_col = ImVec4(0.85f, 0.70f, 0.1f, 1.0f);
        else                bar_col = ImVec4(0.85f, 0.2f,  0.2f, 1.0f);

        const char* label = (c < 0.35f) ? "Simple"
                          : (c < 0.65f) ? "Moderate"
                          : "Complex";
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram, bar_col);
        char prog_lbl[32];
        snprintf(prog_lbl, sizeof(prog_lbl), "%s  %.0f%%", label, c * 100.0f);
        ImGui::ProgressBar(c, ImVec2(-1, 14), prog_lbl);
        ImGui::PopStyleColor();

        // Breakdown
        ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(170,170,190,255));
        ImGui::Text("  Hues %-2d  Inner %.2f  Rough %.2f",
                    app.last_hue_buckets,
                    app.last_inner_ratio * 8.0f,
                    app.last_roughness   * 2.2f);
        ImGui::PopStyleColor();

        // Derived params (read-only display)
        ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(140,210,140,255));
        ImGui::Text("  → Outer %d%%  Edge thr %d  Min chain %.0fpx",
                    app.last_auto_outer, app.last_auto_thr, app.last_auto_chain);
        ImGui::PopStyleColor();
        ImGui::Spacing();
    } else if (app.smart_mode && app.last_complexity < 0.0f && !no_image) {
        ImGui::TextDisabled("  Run Auto Place to analyze image.");
        ImGui::Spacing();
    }

    // ── Manual controls (shown greyed-out in Smart Mode) ─────────────────────
    if (app.smart_mode) ImGui::BeginDisabled();

    // Outer boundary %
    ImGui::Text("Outer boundary %%");
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderInt("##op", &app.outer_pct, 10, 95);
    app.outer_pct = std::clamp(app.outer_pct, 10, 95);

    // Inner edge sensitivity
    ImGui::Text("Inner edge sensitivity (threshold)");
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderInt("##thr", &app.inner_threshold, 15, 120);
    app.inner_threshold = std::clamp(app.inner_threshold, 10, 200);

    if (app.smart_mode) ImGui::EndDisabled();
    ImGui::Spacing();

    // ── Mode toggle: Count vs Spacing ─────────────────────────────────────────
    {
        float hw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
        if (!app.spacing_mode) ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(55,90,55,255));
        else                   ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(45,45,55,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(70,120,70,255));
        if (ImGui::Button("Count (N)", ImVec2(hw, 0))) app.spacing_mode = false;
        ImGui::PopStyleColor(2);
        ImGui::SameLine();
        if (app.spacing_mode) ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(55,90,145,255));
        else                  ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(45,45,55,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(70,115,185,255));
        if (ImGui::Button("Spacing (px)", ImVec2(-1, 0))) app.spacing_mode = true;
        ImGui::PopStyleColor(2);
    }
    ImGui::Spacing();

    if (!app.spacing_mode) {
        ImGui::Text("Total drones (N)");
        float sw = ImGui::GetContentRegionAvail().x - 62.0f;
        ImGui::SetNextItemWidth(sw > 40 ? sw : 40);
        ImGui::SliderInt("##N", &app.dist_perimeter_n, 10, 1000);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(-1);
        ImGui::InputInt("##Nv", &app.dist_perimeter_n, 0, 0);
        app.dist_perimeter_n = std::clamp(app.dist_perimeter_n, 2, 9999);
        // Show effective split using smart or manual outer_pct
        int eff_outer = app.smart_mode
            ? (app.last_complexity >= 0.0f ? app.last_auto_outer : app.outer_pct)
            : app.outer_pct;
        int n_s = app.dist_perimeter_n * eff_outer / 100;
        int n_i = app.dist_perimeter_n - n_s;
        ImGui::TextDisabled("  %d outer  +  %d inner  =  %d", n_s, n_i, app.dist_perimeter_n);
    } else {
        ImGui::Text("Drone spacing (image pixels)");
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderInt("##dsp", &app.drone_spacing_px, 2, 100);
        app.drone_spacing_px = std::clamp(app.drone_spacing_px, 1, 9999);
        ImGui::TextDisabled("  N = outline length / spacing");
    }
    ImGui::Spacing();

    // ── Live preview ──────────────────────────────────────────────────────────
    ImGui::Checkbox("Live preview", &app.live_preview);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Re-runs auto-place whenever any setting changes.\n"
                          "Clears existing points first.");
    ImGui::Spacing();

    // Detect changes and trigger live recompute
    if (app.live_preview && !no_image) {
        bool dirty = (app.dist_perimeter_n  != app.last_preview_n)
                  || (app.outer_pct         != app.last_preview_sil)
                  || (app.drone_spacing_px  != app.last_preview_sp)
                  || (app.inner_threshold   != app.last_preview_thr)
                  || (app.smart_mode        != app.last_preview_smart);
        if (dirty) {
            app.images[app.cur].pts.clear();
            app.selected_pt = -1;
            app.last_complexity = -1.0f;
            auto_place_drones(app);
            app.last_preview_n     = app.dist_perimeter_n;
            app.last_preview_sil   = app.outer_pct;
            app.last_preview_sp    = app.drone_spacing_px;
            app.last_preview_thr   = app.inner_threshold;
            app.last_preview_smart = app.smart_mode;
        }
    } else {
        app.last_preview_n     = app.dist_perimeter_n;
        app.last_preview_sil   = app.outer_pct;
        app.last_preview_sp    = app.drone_spacing_px;
        app.last_preview_thr   = app.inner_threshold;
        app.last_preview_smart = app.smart_mode;
    }

    // ── Buttons ───────────────────────────────────────────────────────────────
    {
        int sel_count = 0;
        for (bool s : app.img_selected) if (s) ++sel_count;

        if (no_image) ImGui::BeginDisabled();
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(70, 55, 140, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(95, 75, 185, 255));
        if (ImGui::Button("Auto Place (this image)", ImVec2(-1, 0))) {
            app.last_complexity = -1.0f;
            auto_place_drones(app);
            app.last_preview_n     = app.dist_perimeter_n;
            app.last_preview_sil   = app.outer_pct;
            app.last_preview_sp    = app.drone_spacing_px;
            app.last_preview_thr   = app.inner_threshold;
            app.last_preview_smart = app.smart_mode;
        }
        ImGui::PopStyleColor(2);
        if (no_image) ImGui::EndDisabled();

        if (sel_count >= 2) {
            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(55, 90, 145, 255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(75, 120, 185, 255));
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "Auto Place (%d selected)##batch", sel_count);
            if (ImGui::Button(lbl, ImVec2(-1, 0)))
                auto_place_drones_batch(app);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Runs Smart Auto Place on all checked images.\n"
                                  "Each image analyzed independently.");
            ImGui::PopStyleColor(2);
        }
    }
    ImGui::Spacing();

    // ── Points for current image ──────────────────────────────────────────────
    ImGui::Spacing();
    ImGui::SeparatorText("Points");

    if (app.cur < 0 || app.images.empty()) {
        ImGui::TextDisabled("No image selected.");
        ImGui::End();
        return;
    }

    auto& img = app.images[app.cur];

    // Summary row
    ImGui::Text("%d point(s)", (int)img.pts.size());
    ImGui::SameLine();
    if (img.pts.empty()) {
        ImGui::TextDisabled("— left-click canvas to add");
    } else {
        ImGui::SameLine(ImGui::GetContentRegionAvail().x - 60);
        ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(160,40,40,255));
        if (ImGui::SmallButton("Clear All")) {
            img.pts.clear();
            app.selected_pt = -1;
        }
        ImGui::PopStyleColor();
    }

    ImGui::Spacing();

    // Scrollable point list
    float list_h = ImGui::GetContentRegionAvail().y - 72;
    ImGui::BeginChild("pts_list", ImVec2(0, list_h > 40 ? list_h : 40), true);

    for (int i = 0; i < (int)img.pts.size(); ++i) {
        auto& pt = img.pts[i];
        ImGui::PushID(i);

        bool cls_hidden = (pt.class_id < (int)app.classes.size())
                          && !app.classes[pt.class_id].visible;

        // Dim the entire row if this point's class is hidden
        if (cls_hidden) ImGui::PushStyleVar(ImGuiStyleVar_Alpha, 0.35f);

        ImVec4 cv = ImGui::ColorConvertU32ToFloat4(pt.color);
        ImGui::ColorButton("##c", cv, ImGuiColorEditFlags_NoTooltip, ImVec2(12, 12));
        ImGui::SameLine();

        char label[80];
        snprintf(label, sizeof(label), "#%-3d  %7.1f, %-7.1f  %s",
                 i + 1, pt.x, pt.y,
                 pt.class_id < (int)app.classes.size()
                     ? app.classes[pt.class_id].name.c_str() : "?");

        bool sel = (i == app.selected_pt);
        if (ImGui::Selectable(label, sel))
            app.selected_pt = sel ? -1 : i;

        if (cls_hidden) ImGui::PopStyleVar();

        // Right-click context: reassign class or delete
        if (ImGui::BeginPopupContextItem("pt_ctx")) {
            ImGui::TextDisabled("Point #%d", i + 1);
            ImGui::Separator();
            for (int c = 0; c < (int)app.classes.size(); ++c) {
                // No color tint — classes no longer have colors
                if (ImGui::MenuItem(app.classes[c].name.c_str(), nullptr, pt.class_id == c))
                    pt.class_id = c;
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Delete")) {
                img.pts.erase(img.pts.begin() + i);
                app.selected_pt = -1;
                ImGui::EndPopup();
                ImGui::PopID();
                break;
            }
            ImGui::EndPopup();
        }

        ImGui::PopID();
    }

    ImGui::EndChild();

    // ── Export / Import ───────────────────────────────────────────────────────
    ImGui::Spacing();
    ImGui::SeparatorText("Export / Import");

    // Output folder row
    {
        bool any_dialog = app.dialog_open || app.csv_dialog_open || app.folder_dialog_open;
        char dir_display[64] = {};
        if (app.export_dir[0] != '\0') {
            // Show only the last path component for space
            fs::path dp(app.export_dir);
            std::string tail = dp.filename().string();
            if (tail.empty()) tail = dp.string(); // root
            if (tail.size() > 22) tail = "…" + tail.substr(tail.size() - 21);
            snprintf(dir_display, sizeof(dir_display), "%s", tail.c_str());
        } else {
            snprintf(dir_display, sizeof(dir_display), "(exe dir)");
        }

        ImGui::Text("Dir:"); ImGui::SameLine();
        ImGui::TextDisabled("%s", dir_display);
        if (app.export_dir[0] != '\0' && ImGui::IsItemHovered())
            ImGui::SetTooltip("%s", app.export_dir);
        ImGui::SameLine();
        if (any_dialog) ImGui::BeginDisabled();
        if (ImGui::SmallButton("Browse…")) {
            app.folder_dialog_open = true;
            SDL_ShowOpenFolderDialog(on_folder_dialog, &app, app.window, nullptr, false);
        }
        if (app.export_dir[0] != '\0') {
            ImGui::SameLine();
            if (ImGui::SmallButton("Reset")) app.export_dir[0] = '\0';
        }
        if (any_dialog) ImGui::EndDisabled();
    }

    // Filename stem
    ImGui::SetNextItemWidth(-1);
    ImGui::InputText("##stem", app.export_stem, sizeof(app.export_stem));
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Filename stem (no extension).\nFull path: <dir>/<stem>.csv");

    // Export button
    ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(60, 80, 140, 255));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(80, 110, 180, 255));
    if (ImGui::Button("Export CSV", ImVec2(-1, 0))) export_csv(app);
    ImGui::PopStyleColor(2);

    // Load CSV button
    {
        bool any_dialog = app.dialog_open || app.csv_dialog_open || app.folder_dialog_open;
        if (any_dialog) ImGui::BeginDisabled();
        ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(50, 100, 80, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(65, 135, 105, 255));
        if (ImGui::Button("Load CSV onto Images", ImVec2(-1, 0))) {
            app.csv_dialog_open = true;
            SDL_DialogFileFilter filters[] = { { "CSV files", "csv" }, { "All Files", "*" } };
            SDL_ShowOpenFileDialog(on_csv_dialog, &app, app.window, filters, 2, nullptr, false);
        }
        ImGui::PopStyleColor(2);
        if (any_dialog) ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Open any CSV file and match its rows to\ncurrently-loaded images by filename.");
    }

    ImGui::End();
}

// ── Panel: Canvas ─────────────────────────────────────────────────────────────

static void draw_canvas(App& app) {
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::Begin("Canvas##view",
                 nullptr,
                 ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleVar();

    app.canvas_pos  = ImGui::GetCursorScreenPos();
    app.canvas_size = ImGui::GetContentRegionAvail();

    // Deferred fit (needs valid canvas_size)
    if (app.pending_fit && app.canvas_size.x > 0) {
        fit_image(app);
        app.pending_fit = false;
    }

    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 cBR = { app.canvas_pos.x + app.canvas_size.x,
                   app.canvas_pos.y + app.canvas_size.y };

    // Dark background with subtle grid
    dl->AddRectFilled(app.canvas_pos, cBR, IM_COL32(28, 28, 30, 255));
    {
        // Fine grid
        float grid = 20.0f;
        for (float x = fmodf(app.pan_x, grid); x < app.canvas_size.x; x += grid)
            dl->AddLine({ app.canvas_pos.x + x, app.canvas_pos.y },
                        { app.canvas_pos.x + x, cBR.y },
                        IM_COL32(40, 40, 44, 255));
        for (float y = fmodf(app.pan_y, grid); y < app.canvas_size.y; y += grid)
            dl->AddLine({ app.canvas_pos.x,     app.canvas_pos.y + y },
                        { cBR.x,                app.canvas_pos.y + y },
                        IM_COL32(40, 40, 44, 255));
    }

    bool has_image = (app.cur >= 0 && !app.images.empty());

    if (has_image) {
        const auto& img = app.images[app.cur];
        ImVec2 tl = img_to_screen(app, 0.0f,      0.0f);
        ImVec2 br = img_to_screen(app, (float)img.w, (float)img.h);

        // Clip to canvas
        dl->PushClipRect(app.canvas_pos, cBR, true);

        // Image
        dl->AddImage((ImTextureID)(uintptr_t)img.tex, tl, br);
        // Border
        dl->AddRect(tl, br, IM_COL32(90, 90, 100, 200), 0, 0, 1.0f);

        // ── Draw annotated points ──────────────────────────────────────────
        for (int i = 0; i < (int)img.pts.size(); ++i) {
            const auto& pt   = img.pts[i];

            // Skip points whose class is hidden
            bool cls_hidden = (pt.class_id < (int)app.classes.size())
                              && !app.classes[pt.class_id].visible;
            if (cls_hidden) continue;

            ImVec2      sp   = img_to_screen(app, pt.x, pt.y);
            ImU32       col  = pt.color;
            bool        sel  = (i == app.selected_pt);
            bool        hov  = (i == app.hovered_pt);
            float       rad  = sel ? 7.0f : 5.0f;

            // Shadow ring
            dl->AddCircleFilled(sp, rad + 2.0f, IM_COL32(0, 0, 0, 140));
            // Main dot
            dl->AddCircleFilled(sp, rad, col);

            // Crosshair lines
            float arm = rad + 5.0f;
            dl->AddLine({ sp.x - arm, sp.y }, { sp.x - rad, sp.y }, col, 1.5f);
            dl->AddLine({ sp.x + rad, sp.y }, { sp.x + arm, sp.y }, col, 1.5f);
            dl->AddLine({ sp.x, sp.y - arm }, { sp.x, sp.y - rad }, col, 1.5f);
            dl->AddLine({ sp.x, sp.y + rad }, { sp.x, sp.y + arm }, col, 1.5f);

            // Highlight rings
            if (hov)
                dl->AddCircle(sp, rad + 4.0f, IM_COL32(255, 255, 255, 160), 0, 1.5f);
            if (sel)
                dl->AddCircle(sp, rad + 4.0f, IM_COL32(255, 220, 60, 255), 0, 2.0f);

            // Index label (only when zoomed in enough)
            if (app.zoom > 0.4f) {
                char idx[8];
                snprintf(idx, sizeof(idx), "%d", i + 1);
                dl->AddText({ sp.x + rad + 3.0f, sp.y - 8.0f },
                             IM_COL32(255, 255, 255, 220), idx);
            }
        }

        dl->PopClipRect();

    } else {
        // Empty state
        const char* msg = "Drop images here  or  open with 'Open Files'";
        ImVec2 ts = ImGui::CalcTextSize(msg);
        dl->AddText({ app.canvas_pos.x + (app.canvas_size.x - ts.x) * 0.5f,
                      app.canvas_pos.y + (app.canvas_size.y - ts.y) * 0.5f },
                    IM_COL32(100, 100, 110, 255), msg);
    }

    // ── Crosshair cursor + color preview dot ─────────────────────────────────
    if (app.cursor_in_canvas) {
        ImVec2 mp = ImGui::GetMousePos();
        dl->AddLine({ app.canvas_pos.x, mp.y }, { cBR.x, mp.y },
                    IM_COL32(255, 255, 255, 30), 1.0f);
        dl->AddLine({ mp.x, app.canvas_pos.y }, { mp.x, cBR.y },
                    IM_COL32(255, 255, 255, 30), 1.0f);
        if (has_image) {
            const auto& cimg = app.images[app.cur];
            ImU32 col = sample_nearby_color(cimg, app.img_cursor_x, app.img_cursor_y, 2);
            dl->AddCircleFilled(mp, 5.5f, IM_COL32(0, 0, 0, 180));
            dl->AddCircleFilled(mp, 4.5f, col);
        }
    }

    // ── Input: InvisibleButton covers the canvas ───────────────────────────
    ImGui::SetCursorScreenPos(app.canvas_pos);
    ImGui::InvisibleButton("##canvas_input", app.canvas_size,
        ImGuiButtonFlags_MouseButtonLeft  |
        ImGuiButtonFlags_MouseButtonRight |
        ImGuiButtonFlags_MouseButtonMiddle);

    bool hovered = ImGui::IsItemHovered();
    app.cursor_in_canvas = hovered;

    ImVec2 mouse    = ImGui::GetMousePos();
    ImVec2 img_mp   = screen_to_img(app, mouse.x, mouse.y);

    if (hovered) {
        app.img_cursor_x = img_mp.x;
        app.img_cursor_y = img_mp.y;
    }

    // Scroll-wheel zoom (zoom toward cursor)
    if (hovered) {
        float wheel = ImGui::GetIO().MouseWheel;
        if (wheel != 0.0f) {
            float old_zoom = app.zoom;
            app.zoom = std::clamp(app.zoom * (wheel > 0 ? 1.12f : 0.89f),
                                  MIN_ZOOM, MAX_ZOOM);
            float scale  = app.zoom / old_zoom;
            float rel_x  = mouse.x - app.canvas_pos.x;
            float rel_y  = mouse.y - app.canvas_pos.y;
            app.pan_x = rel_x - scale * (rel_x - app.pan_x);
            app.pan_y = rel_y - scale * (rel_y - app.pan_y);
        }
    }

    // Pan: middle-mouse OR Space + drag
    const bool io_wants_text = ImGui::GetIO().WantTextInput;
    bool space_held = !io_wants_text && ImGui::IsKeyDown(ImGuiKey_Space);
    bool mid_held   = ImGui::IsMouseDown(ImGuiMouseButton_Middle);

    if ((hovered || app.is_panning) && (space_held || mid_held) && !app.is_panning) {
        app.is_panning      = true;
        app.pan_start_mouse = mouse;
        app.pan_start_x     = app.pan_x;
        app.pan_start_y     = app.pan_y;
    }
    if (!space_held && !mid_held) app.is_panning = false;
    if (app.is_panning) {
        app.pan_x = app.pan_start_x + (mouse.x - app.pan_start_mouse.x);
        app.pan_y = app.pan_start_y + (mouse.y - app.pan_start_mouse.y);
    }

    // Hover detection (find nearest point within snap radius)
    app.hovered_pt = -1;
    if (hovered && has_image) {
        const auto& img = app.images[app.cur];
        float best = HOVER_RADIUS_PX;
        for (int i = 0; i < (int)img.pts.size(); ++i) {
            // Can't hover points that aren't visible
            if (img.pts[i].class_id < (int)app.classes.size() &&
                !app.classes[img.pts[i].class_id].visible) continue;
            ImVec2 sp = img_to_screen(app, img.pts[i].x, img.pts[i].y);
            float  d  = std::hypotf(mouse.x - sp.x, mouse.y - sp.y);
            if (d < best) { best = d; app.hovered_pt = i; }
        }
    }

    // ── Left-click: add point ─────────────────────────────────────────────────
    if (ImGui::IsItemClicked(ImGuiMouseButton_Left) && !app.is_panning && has_image) {
        if (app.hovered_pt >= 0) {
            app.selected_pt = (app.selected_pt == app.hovered_pt) ? -1 : app.hovered_pt;
        } else {
            auto& cur_img = app.images[app.cur];
            float ix = std::clamp(img_mp.x, 0.0f, (float)cur_img.w);
            float iy = std::clamp(img_mp.y, 0.0f, (float)cur_img.h);
            ImU32 col = sample_nearby_color(cur_img, ix, iy);
            cur_img.pts.push_back({ ix, iy, app.active_cls, col });
            app.selected_pt = (int)cur_img.pts.size() - 1;
        }
    }

    // ── Right-click: delete hovered point ────────────────────────────────────
    if (ImGui::IsItemClicked(ImGuiMouseButton_Right) && !app.is_panning
        && app.hovered_pt >= 0 && has_image) {
        app.images[app.cur].pts.erase(
            app.images[app.cur].pts.begin() + app.hovered_pt);
        app.hovered_pt  = -1;
        app.selected_pt = -1;
    }

    // ── Keyboard shortcuts ────────────────────────────────────────────────────
    if (!io_wants_text) {
        if (ImGui::IsKeyPressed(ImGuiKey_F)) fit_image(app);

        if ((ImGui::IsKeyPressed(ImGuiKey_Delete) ||
             ImGui::IsKeyPressed(ImGuiKey_Backspace)) &&
             app.selected_pt >= 0 && has_image) {
            auto& pts = app.images[app.cur].pts;
            if (app.selected_pt < (int)pts.size()) {
                pts.erase(pts.begin() + app.selected_pt);
                app.selected_pt = -1;
            }
        }

        if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow) && app.cur > 0) {
            app.cur--; app.selected_pt = -1; app.pending_fit = true;
            app.last_complexity = -1.0f;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_RightArrow) &&
            app.cur < (int)app.images.size() - 1) {
            app.cur++; app.selected_pt = -1; app.pending_fit = true;
            app.last_complexity = -1.0f;
        }

        for (int k = 0; k < std::min((int)app.classes.size(), 8); ++k)
            if (ImGui::IsKeyPressed((ImGuiKey)(ImGuiKey_1 + k)))
                app.active_cls = k;
    }

    ImGui::End();
}

// ── Status Bar ────────────────────────────────────────────────────────────────

static void draw_statusbar(const App& app) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const float h = 22.0f;
    ImGui::SetNextWindowPos({ vp->WorkPos.x, vp->WorkPos.y + vp->WorkSize.y - h });
    ImGui::SetNextWindowSize({ vp->WorkSize.x, h });
    ImGui::SetNextWindowBgAlpha(0.88f);

    ImGuiWindowFlags flags =
        ImGuiWindowFlags_NoDecoration   | ImGuiWindowFlags_NoInputs     |
        ImGuiWindowFlags_NoMove         | ImGuiWindowFlags_NoScrollbar  |
        ImGuiWindowFlags_NoSavedSettings| ImGuiWindowFlags_NoBringToFrontOnFocus;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, { 8.0f, 4.0f });
    ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, { 0.0f, 0.0f });
    ImGui::Begin("##statusbar", nullptr, flags);
    ImGui::PopStyleVar(2);

    if (app.cur >= 0 && !app.images.empty()) {
        const auto& img = app.images[app.cur];
        const char* cls = app.active_cls < (int)app.classes.size()
            ? app.classes[app.active_cls].name.c_str() : "?";
        ImGui::Text(
            "Image %d / %d  ·  %s  ·  %d × %d  ·  Points: %d  ·  "
            "Zoom: %.0f%%  ·  Cursor: (%.1f, %.1f)  ·  Class: %s",
            app.cur + 1, (int)app.images.size(),
            img.path.filename().string().c_str(),
            img.w, img.h, (int)img.pts.size(),
            app.zoom * 100.0f,
            app.img_cursor_x, app.img_cursor_y,
            cls);
    } else {
        ImGui::TextDisabled(
            "Open or drop images to begin  ·  Left-click → add point  ·  "
            "Right-click → remove  ·  Scroll → zoom  ·  Space/MMB → pan  ·  F → fit");
    }

    ImGui::End();
}

// ── Main ──────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    SDL_SetAppMetadata("CoordLabeler", "1.0.0", "com.tools.coordlabeler");

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        SDL_Log("SDL_Init: %s", SDL_GetError());
        return 1;
    }

    App app;

    // Anchor the CSV directory to the executable's folder so the output never
    // lands in a random working directory regardless of how the app is launched.
    {
        const char* sdl_base = SDL_GetBasePath();
        app.base_path = sdl_base ? sdl_base : "";
    }

    app.window = SDL_CreateWindow(
        "CoordLabeler — Image Annotation Tool",
        1400, 860,
        SDL_WINDOW_RESIZABLE);
    if (!app.window) {
        SDL_Log("SDL_CreateWindow: %s", SDL_GetError());
        return 1;
    }


    app.renderer = SDL_CreateRenderer(app.window, nullptr);
    if (!app.renderer) {
        SDL_Log("SDL_CreateRenderer: %s", SDL_GetError());
        return 1;
    }
    SDL_SetRenderVSync(app.renderer, 1);

    // ── ImGui ────────────────────────────────────────────────────────────────
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.IniFilename = "coordlabeler.ini";

    // Dark theme + small tweaks
    ImGui::StyleColorsDark();
    ImGuiStyle& s = ImGui::GetStyle();
    s.WindowRounding     = 4.0f;
    s.FrameRounding      = 3.0f;
    s.GrabRounding       = 3.0f;
    s.ScrollbarRounding  = 3.0f;
    s.WindowBorderSize   = 0.0f;
    s.FramePadding       = { 6.0f, 4.0f };
    auto& c = s.Colors;
    c[ImGuiCol_WindowBg]       = ImVec4(0.11f, 0.11f, 0.12f, 1.00f);
    c[ImGuiCol_TitleBg]        = ImVec4(0.07f, 0.07f, 0.08f, 1.00f);
    c[ImGuiCol_TitleBgActive]  = ImVec4(0.13f, 0.13f, 0.15f, 1.00f);
    c[ImGuiCol_FrameBg]        = ImVec4(0.17f, 0.17f, 0.19f, 1.00f);
    c[ImGuiCol_Button]         = ImVec4(0.22f, 0.22f, 0.25f, 1.00f);
    c[ImGuiCol_ButtonHovered]  = ImVec4(0.32f, 0.32f, 0.36f, 1.00f);
    c[ImGuiCol_Header]         = ImVec4(0.24f, 0.24f, 0.28f, 1.00f);
    c[ImGuiCol_HeaderHovered]  = ImVec4(0.32f, 0.32f, 0.36f, 1.00f);
    c[ImGuiCol_Separator]      = ImVec4(0.30f, 0.30f, 0.34f, 1.00f);

    ImGui_ImplSDL3_InitForSDLRenderer(app.window, app.renderer);
    ImGui_ImplSDLRenderer3_Init(app.renderer);

    // CLI: pre-load any images passed as arguments
    for (int i = 1; i < argc; ++i)
        add_image(app, argv[i]);

    // ── Main Loop ─────────────────────────────────────────────────────────────
    // Use SDL_WaitEventTimeout so the thread blocks when idle instead of
    // spinning at thousands of fps.  Two render cadences:
    //   • Continuous  (≤16 ms)  — cursor hovering canvas (live color preview),
    //                             draw mode rubber-band, active pan.
    //   • Idle        (200 ms)  — everything else; re-render only on events.
    bool needs_redraw = true;   // always draw the very first frame

    while (app.running) {
        // ── Determine whether we need continuous updates this iteration ──────
        bool continuous = app.cursor_in_canvas   // live color preview
                       || app.is_panning;        // smooth pan feedback
        int wait_ms = continuous ? 16 : 200;

        // ── Wait for the next event (or timeout) ─────────────────────────────
        SDL_Event ev;
        bool got_event = SDL_WaitEventTimeout(&ev, wait_ms);

        if (got_event) {
            // Drain all pending events in one batch before rendering
            do {
                ImGui_ImplSDL3_ProcessEvent(&ev);
                switch (ev.type) {
                case SDL_EVENT_QUIT:
                    app.running = false;
                    break;
                case SDL_EVENT_KEY_DOWN:
                    if (ev.key.key == SDLK_ESCAPE)
                        app.running = false;
                    break;
                case SDL_EVENT_DROP_FILE:
                    if (ev.drop.data)
                        add_image(app, ev.drop.data);
                    break;
                }
            } while (SDL_PollEvent(&ev));
            needs_redraw = true;
        } else {
            // Timeout: only re-render if we're in a "continuous" mode
            if (continuous) needs_redraw = true;
        }

        // ── Flush dialog results ─────────────────────────────────────────────
        {
            std::lock_guard<std::mutex> lk(app.dialog_mtx);
            if (!app.pending_files.empty()) {
                for (const auto& p : app.pending_files)
                    add_image(app, p);
                app.pending_files.clear();
                needs_redraw = true;
            }
            if (!app.pending_img_folder.empty()) {
                // Scan runs here — pending_files may grow during the scan
                // so we do it outside the lock after copying the path
                std::string folder = app.pending_img_folder;
                app.pending_img_folder.clear();
                // unlock before scanning (scan can be slow on large trees)
                app.dialog_mtx.unlock();
                add_images_from_folder(app, folder);
                app.dialog_mtx.lock();
                // Now flush whatever the scan added
                for (const auto& p : app.pending_files) add_image(app, p);
                app.pending_files.clear();
                needs_redraw = true;
            }
            if (!app.pending_export_dir.empty()) {
                snprintf(app.export_dir, sizeof(app.export_dir),
                         "%s", app.pending_export_dir.c_str());
                app.pending_export_dir.clear();
                needs_redraw = true;
            }
            if (!app.pending_csv_load.empty()) {
                apply_csv_to_images(app, app.pending_csv_load);
                app.pending_csv_load.clear();
                needs_redraw = true;
            }
        }

        if (!needs_redraw) continue;   // nothing changed — skip the frame entirely
        needs_redraw = false;

        // ── Build and render the ImGui frame ─────────────────────────────────
        ImGui_ImplSDLRenderer3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        ImGui::DockSpaceOverViewport(0, ImGui::GetMainViewport(),
            ImGuiDockNodeFlags_PassthruCentralNode);

        draw_panel_images(app);
        draw_panel_annotations(app);
        draw_canvas(app);
        draw_statusbar(app);

        ImGui::Render();
        SDL_SetRenderDrawColor(app.renderer, 18, 18, 20, 255);
        SDL_RenderClear(app.renderer);
        ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), app.renderer);
        SDL_RenderPresent(app.renderer);
    }

    // Cleanup
    for (auto& img : app.images)
        SDL_DestroyTexture(img.tex);

    ImGui_ImplSDLRenderer3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    SDL_DestroyRenderer(app.renderer);
    SDL_DestroyWindow(app.window);
    SDL_Quit();
    return 0;
}