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
#include <mutex>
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
    // Freehand draw marks — visible only while draw mode is active, never exported
    std::vector<std::vector<ImVec2>> draw_strokes;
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
    bool                     dialog_open        = false;
    bool                     csv_dialog_open    = false;
    bool                     folder_dialog_open = false;
    std::string              pending_csv_load;     // path queued by csv dialog callback
    std::string              pending_export_dir;   // path queued by folder dialog callback

    // Export
    char export_stem[256] = "annotations";
    char export_dir[512]  = "";  // if non-empty, overrides base_path for CSV output

    // Multi-image selection for batch operations
    std::vector<bool> img_selected;  // one entry per image, synced by add/remove_image

    // ── Freehand draw mode ────────────────────────────────────────────────────
    // Strokes are stored per-image (ImageEntry::draw_strokes).
    // They are visible on the canvas only while draw_mode_active is true.
    bool draw_mode_active = false;
    bool draw_is_drawing  = false;  // LMB currently held and painting a stroke
    bool eraser_mode      = false;  // LMB erases stroke points instead of drawing
    int  eraser_radius_px = 20;     // screen-pixel radius of the eraser circle
    int  dist_perimeter_n = 200;    // N total drones for auto-place
    bool auto_infill      = false;  // also place drones inside color regions
    int  fill_pct         = 20;     // % of N allocated to fill when auto_infill is on

    // Filesystem — CSV is anchored to export_dir (or base_path) unless stem is absolute
    std::string base_path;  // executable directory — fallback CSV location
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

// Forward declaration — defined after commit_draw_strokes
static ImU32 drone_color(const ImageEntry& img, int px, int py);

// ── Stroke commit ─────────────────────────────────────────────────────────────
// Arc-length distribute N points across ALL freehand strokes for the current image.
// Points are placed exactly on the stroke path, color sampled per-point.
// Strokes are cleared after commit.
static void commit_draw_strokes(App& app) {
    if (app.cur < 0 || app.images.empty()) return;
    auto& img = app.images[app.cur];
    if (img.draw_strokes.empty()) return;

    // Build a flat list of directed segments with cumulative arc-length offsets
    struct Seg { ImVec2 a, b; float arc_start; };
    std::vector<Seg> segs;
    float total_len = 0.0f;

    for (const auto& stroke : img.draw_strokes) {
        for (int i = 0; i + 1 < (int)stroke.size(); ++i) {
            float len = std::hypotf(stroke[i+1].x - stroke[i].x,
                                    stroke[i+1].y - stroke[i].y);
            if (len < 0.1f) continue;
            segs.push_back({ stroke[i], stroke[i+1], total_len });
            total_len += len;
        }
    }

    if (segs.empty() || total_len < 1.0f) return;

    int n = std::max(1, app.dist_perimeter_n);
    float step = total_len / (float)n;
    int placed = 0;

    for (int k = 0; k < n; ++k) {
        float t = k * step;
        int lo = 0, hi = (int)segs.size() - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) / 2;
            if (segs[mid].arc_start <= t) lo = mid; else hi = mid - 1;
        }
        float seg_len = std::hypotf(segs[lo].b.x - segs[lo].a.x,
                                    segs[lo].b.y - segs[lo].a.y);
        float alpha = (seg_len > 1e-7f) ? (t - segs[lo].arc_start) / seg_len : 0.0f;
        alpha = std::clamp(alpha, 0.0f, 1.0f);
        float px = segs[lo].a.x + alpha * (segs[lo].b.x - segs[lo].a.x);
        float py = segs[lo].a.y + alpha * (segs[lo].b.y - segs[lo].a.y);
        ImU32 col = drone_color(img, (int)roundf(px), (int)roundf(py));
        // Skip pure-background points (drone_color returns grey fallback for bg)
        uint8_t r = (col >>  0) & 0xFF;
        uint8_t g = (col >>  8) & 0xFF;
        uint8_t b = (col >> 16) & 0xFF;
        if (r >= 200 && g >= 200 && b >= 200) continue;
        img.pts.push_back({ px, py, app.active_cls, col });
        ++placed;
    }

    // Strokes are intentionally kept — user can re-apply with a different N or keep editing.
    app.selected_pt = -1;
    SDL_Log("Apply: %d candidate(s) → %d placed (white pixels skipped)", n, placed);
}



// ── Auto-detect perimeter ─────────────────────────────────────────────────────
// Scans the image for edge pixels (non-background touching background), then
// chains them into ordered strokes via an 8-connected greedy walk.
// "Background" = fully/near-transparent OR all channels ≥ 200 (white).
// Replaces any existing strokes for the current image.
// ── Auto-place drones: importance-weighted Poisson disk sampling ──────────────
// Directly places N annotation points — no intermediate strokes.
//
// Weight model (per pixel):
//   0                  — transparent or near-white background
//   base               — interior content pixel (saturation-weighted for color fills)
//   base × edge_boost  — near a color boundary (important for shape definition)
//   × outline_boost    — dark + strong edge = cartoon black outline (highest priority)
//
// Poisson disk constraint ensures drones are never stacked — minimum spacing is
// derived from the content area so N drones cover the whole figure evenly.
// ── Color helper: resolve display color for a drone ───────────────────────────
// Dark/black pixels become the color of the nearest non-black colored neighbor.
// This way a drone sitting on a cartoon outline shows the hue it's defining,
// which is visible against a dark sky.
static ImU32 drone_color(const ImageEntry& img, int px, int py) {
    const uint8_t* raw = img.pixels.data();
    int i = (py * img.w + px) * 4;
    uint8_t r = raw[i], g = raw[i+1], b = raw[i+2];

    bool is_dark = (r < 80 && g < 80 && b < 80);
    bool is_bg   = (r > 230 && g > 230 && b > 230) || raw[i+3] < 10;
    if (!is_dark && !is_bg) return IM_COL32(r, g, b, 255);

    // Expanding ring search for nearest non-black non-bg colored pixel
    for (int rad = 1; rad <= 24; ++rad) {
        for (int dy = -rad; dy <= rad; ++dy) {
            for (int dx = -rad; dx <= rad; ++dx) {
                if (std::abs(dx) != rad && std::abs(dy) != rad) continue; // ring only
                int nx = px + dx, ny = py + dy;
                if (nx < 0 || ny < 0 || nx >= img.w || ny >= img.h) continue;
                int ni = (ny * img.w + nx) * 4;
                uint8_t nr = raw[ni], ng = raw[ni+1], nb = raw[ni+2];
                if (raw[ni+3] < 10) continue;               // transparent
                if (nr > 230 && ng > 230 && nb > 230) continue; // background white
                if (nr < 80  && ng < 80  && nb < 80)  continue; // still dark
                return IM_COL32(nr, ng, nb, 255);
            }
        }
    }
    // Nothing found — keep actual color (still better than silent skip)
    return IM_COL32(r, g, b, 255);
}

// ── Auto-place drones: adaptive background + three-tier Poisson sampling ──────
//
// Background detection:
//   PNG (any transparent pixel): background = alpha < 10
//   JPEG (fully opaque): sample 6px border strip, compute mean → background =
//     Euclidean distance from that mean < 45
//
// Pixel tiers:
//   SILHOUETTE — content pixel whose 4-neighbor is background (outer boundary)
//   INNER      — content pixel adjacent to a different-colored content pixel (≥28 dist)
//   FILL       — all other content pixels
//
// Each tier uses its OWN Poisson min_dist derived from that tier's pixel count,
// so the silhouette is always densely covered regardless of image size.
// Passes share a combined set for mutual exclusion.

static void auto_place_drones_for(App& app, int img_idx) {
    if (img_idx < 0 || img_idx >= (int)app.images.size()) return;
    auto& img = app.images[img_idx];
    if (img.pixels.empty()) return;

    const int      w   = img.w, h = img.h;
    const uint8_t* raw = img.pixels.data();
    const int      N   = std::max(1, app.dist_perimeter_n);

    // ── Step 1: Background detection ─────────────────────────────────────────
    // Check if image has meaningful transparency
    bool has_alpha = false;
    for (int i = 3; i < w * h * 4; i += 4)
        if (raw[i] < 200) { has_alpha = true; break; }

    // For opaque images: estimate background from the 6px border
    float bg_r = 0, bg_g = 0, bg_b = 0;
    int   bg_n = 0;
    if (!has_alpha) {
        int bord = std::min(6, std::min(w, h) / 4);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                if (x >= bord && x < w - bord && y >= bord && y < h - bord) continue;
                int i = (y * w + x) * 4;
                bg_r += raw[i]; bg_g += raw[i+1]; bg_b += raw[i+2]; ++bg_n;
            }
        }
        if (bg_n > 0) { bg_r /= bg_n; bg_g /= bg_n; bg_b /= bg_n; }
    }
    const float BG_TOL2 = 45.0f * 45.0f;

    auto is_bg = [&](int x, int y) -> bool {
        if (x < 0 || y < 0 || x >= w || y >= h) return true;
        int i = (y * w + x) * 4;
        if (has_alpha) return raw[i+3] < 10;
        float dr = raw[i] - bg_r, dg = raw[i+1] - bg_g, db = raw[i+2] - bg_b;
        return dr*dr + dg*dg + db*db < BG_TOL2;
    };

    // ── Step 2: Classify pixels into three tiers ──────────────────────────────
    static const int DX4[] = {1,-1, 0, 0};
    static const int DY4[] = {0, 0, 1,-1};
    const float COLOR_EDGE2 = 28.0f * 28.0f;

    // Pixel index lists per tier
    std::vector<int> sil_idx, inn_idx, fil_idx;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (is_bg(x, y)) continue;
            int i = (y * w + x) * 4;

            bool touches_bg   = false;
            float max_cdist2  = 0.0f;
            for (int d = 0; d < 4; ++d) {
                int nx = x + DX4[d], ny = y + DY4[d];
                if (is_bg(nx, ny)) { touches_bg = true; continue; }
                int ni = (ny * w + nx) * 4;
                float dr = (float)raw[i]  - raw[ni];
                float dg = (float)raw[i+1]- raw[ni+1];
                float db = (float)raw[i+2]- raw[ni+2];
                float d2 = dr*dr + dg*dg + db*db;
                if (d2 > max_cdist2) max_cdist2 = d2;
            }

            int pidx = y * w + x;
            if (touches_bg)
                sil_idx.push_back(pidx);
            else if (max_cdist2 >= COLOR_EDGE2)
                inn_idx.push_back(pidx);
            else
                fil_idx.push_back(pidx);
        }
    }

    if (sil_idx.empty() && inn_idx.empty() && fil_idx.empty()) {
        SDL_Log("Auto place [%d]: no content found", img_idx); return;
    }

    // ── Step 3: Budget split ──────────────────────────────────────────────────
    int n_fil = 0;
    if (app.auto_infill && !fil_idx.empty()) {
        int fp = std::clamp(app.fill_pct, 5, 75);
        n_fil = std::max(1, N * fp / 100);
    }
    int n_edge = N - n_fil;
    // Split edge budget: 75% silhouette, 25% inner (adjust if one pool is tiny)
    int n_sil = std::max(1, n_edge * 75 / 100);
    int n_inn = n_edge - n_sil;
    if (inn_idx.empty()) { n_sil += n_inn; n_inn = 0; }
    if (sil_idx.empty()) { n_inn += n_sil; n_sil = 0; }

    // ── Step 4: Shared all-points list for cross-tier exclusion ──────────────
    // We rebuild the Poisson grid per tier with that tier's min_dist, but
    // register previously placed points to prevent stacking across tiers.
    struct PlacedPt { float x, y; };
    std::vector<PlacedPt> all_placed;
    all_placed.reserve(N);

    uint32_t rng = 0xABCD1234u;
    auto randf = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (float)(rng >> 8) * (1.0f / (float)(1 << 24));
    };

    auto place_tier = [&](const std::vector<int>& pool, int budget,
                          float weight_dark_boost) -> int
    {
        if (pool.empty() || budget <= 0) return 0;

        // Per-tier min_dist — tight for silhouette, proportional for others
        float md = sqrtf((float)pool.size() / (float)budget) * 0.75f;
        md = std::max(md, 1.0f);
        float cs = md / 1.4142f;
        int   gw2 = (int)ceilf((float)w / cs) + 2;
        int   gh2 = (int)ceilf((float)h / cs) + 2;
        std::vector<int> grid(gw2 * gh2, -1);

        auto cell_of = [&](float cx, float cy) -> int {
            return std::clamp((int)(cy / cs), 0, gh2-1) * gw2
                 + std::clamp((int)(cx / cs), 0, gw2-1);
        };

        // Register already-placed points from previous tiers
        for (auto& pp : all_placed) {
            int c = cell_of(pp.x, pp.y);
            if (c >= 0 && c < (int)grid.size()) grid[c] = 1;
        }

        float md2 = md * md;
        auto too_close = [&](int ix, int iy) -> bool {
            int gx = (int)((float)ix / cs);
            int gy = (int)((float)iy / cs);
            for (int dy2 = -2; dy2 <= 2; ++dy2) for (int dx2 = -2; dx2 <= 2; ++dx2) {
                int cx2 = gx+dx2, cy2 = gy+dy2;
                if (cx2<0||cy2<0||cx2>=gw2||cy2>=gh2) continue;
                if (grid[cy2*gw2+cx2] < 0) continue;
                // For cells holding exact pixel indices, check exact distance
                int gi = grid[cy2*gw2+cx2];
                if (gi == 1) {  // registered from previous tier (no exact coord)
                    // approximate: check all placed points (slow but correct)
                    for (auto& pp : all_placed) {
                        float ddx = pp.x - ix, ddy = pp.y - iy;
                        if (ddx*ddx + ddy*ddy < md2) return true;
                    }
                    return false;
                }
                float ddx = (float)(ix - gi % w);
                float ddy = (float)(iy - gi / w);
                if (ddx*ddx + ddy*ddy < md2) return true;
            }
            return false;
        };

        // Build weight vector for this tier
        // Dark pixels get boosted weight (outlines)
        std::vector<float> wv(pool.size());
        float cum = 0.0f;
        for (int k = 0; k < (int)pool.size(); ++k) {
            int pidx = pool[k];
            int i = pidx * 4;
            uint8_t r = raw[i], g = raw[i+1], b = raw[i+2];
            float dark = 1.0f - (r + g + b) / (3.0f * 255.0f);
            float sat = (float)(std::max({r,g,b}) - std::min({r,g,b})) / 255.0f;
            float wt = 0.4f + sat * 0.6f + dark * weight_dark_boost;
            cum += wt;
            wv[k] = cum;
        }
        if (cum <= 0.0f) return 0;

        int placed = 0;
        int max_tries = budget * 60;
        for (int att = 0; att < max_tries && placed < budget; ++att) {
            float rv = randf() * cum;
            int k = (int)(std::lower_bound(wv.begin(), wv.end(), rv) - wv.begin());
            if (k >= (int)pool.size()) k = (int)pool.size() - 1;
            int pidx = pool[k];
            int px_i = pidx % w, py_i = pidx / w;
            if (too_close(px_i, py_i)) continue;
            grid[cell_of((float)px_i, (float)py_i)] = pidx;
            all_placed.push_back({ (float)px_i, (float)py_i });
            ImU32 col = drone_color(img, px_i, py_i);
            img.pts.push_back({ (float)px_i, (float)py_i, app.active_cls, col });
            ++placed;
        }

        // Fallback: relax spacing if pool doesn't have enough spread
        if (placed < budget / 2 && !pool.empty()) {
            md *= 0.55f; cs = md / 1.4142f; md2 = md * md;
            gw2 = (int)ceilf((float)w / cs) + 2;
            gh2 = (int)ceilf((float)h / cs) + 2;
            grid.assign(gw2 * gh2, -1);
            for (auto& pp : all_placed) {
                int c = cell_of(pp.x, pp.y);
                if (c >= 0 && c < (int)grid.size()) grid[c] = 1;
            }
            int extra_tries = (budget - placed) * 30;
            for (int att = 0; att < extra_tries && placed < budget; ++att) {
                float rv = randf() * cum;
                int k = (int)(std::lower_bound(wv.begin(), wv.end(), rv) - wv.begin());
                if (k >= (int)pool.size()) k = (int)pool.size() - 1;
                int pidx = pool[k];
                int px_i = pidx % w, py_i = pidx / w;
                if (too_close(px_i, py_i)) continue;
                grid[cell_of((float)px_i, (float)py_i)] = pidx;
                all_placed.push_back({ (float)px_i, (float)py_i });
                ImU32 col = drone_color(img, px_i, py_i);
                img.pts.push_back({ (float)px_i, (float)py_i, app.active_cls, col });
                ++placed;
            }
        }
        return placed;
    };

    // ── Step 5: Place each tier ───────────────────────────────────────────────
    // Silhouette: dark boost 2.0 → outline pixels preferred over light edge pixels
    int ps = place_tier(sil_idx, n_sil, 2.0f);
    // Inner edges: moderate dark boost
    int pi = place_tier(inn_idx, n_inn, 1.2f);
    // Fill: no dark boost — prefer vivid colors
    int pf = place_tier(fil_idx, n_fil, 0.0f);

    app.selected_pt = -1;
    SDL_Log("Auto place [%d %s]: sil=%d inn=%d fill=%d  total=%d/%d",
            img_idx, img.path.filename().string().c_str(),
            ps, pi, pf, ps+pi+pf, N);
}

static void auto_place_drones(App& app) {
    auto_place_drones_for(app, app.cur);
}

static void auto_place_drones_batch(App& app) {
    int count = 0;
    for (int i = 0; i < (int)app.images.size(); ++i) {
        if (i < (int)app.img_selected.size() && app.img_selected[i]) {
            auto_place_drones_for(app, i);
            ++count;
        }
    }
    if (count == 0 && app.cur >= 0)   // fallback: current image
        auto_place_drones_for(app, app.cur);
    SDL_Log("Batch auto-place done: %d image(s)", count);
}

// ── Eraser ────────────────────────────────────────────────────────────────────
// Removes all stroke points within eraser_radius_px screen pixels of (mx, my).
// Strokes are split at erased gaps rather than deleted wholesale.
static void erase_strokes_at(App& app, float mx, float my) {
    if (app.cur < 0 || app.images.empty()) return;
    auto& img = app.images[app.cur];
    if (img.draw_strokes.empty()) return;

    float r = (float)app.eraser_radius_px;
    std::vector<std::vector<ImVec2>> new_strokes;

    for (const auto& stroke : img.draw_strokes) {
        std::vector<ImVec2> current;
        for (const auto& pt : stroke) {
            ImVec2 sp = img_to_screen(app, pt.x, pt.y);
            if (std::hypotf(sp.x - mx, sp.y - my) < r) {
                // Erased point — flush sub-stroke then start fresh
                if (current.size() >= 2)
                    new_strokes.push_back(std::move(current));
                current.clear();
            } else {
                current.push_back(pt);
            }
        }
        if (current.size() >= 2)
            new_strokes.push_back(std::move(current));
    }
    img.draw_strokes = std::move(new_strokes);
}



static void draw_panel_images(App& app) {
    ImGui::Begin("Images");

    // ── Open Files button ─────────────────────────────────────────────────────
    bool any_dialog = app.dialog_open || app.csv_dialog_open || app.folder_dialog_open;
    if (any_dialog) ImGui::BeginDisabled();
    if (ImGui::Button("Open Files...", ImVec2(-1, 0))) {
        SDL_DialogFileFilter filters[] = {
            { "Images", "jpg;jpeg;png;bmp;tga;gif" },
            { "All Files", "*" }
        };
        app.dialog_open = true;
        SDL_ShowOpenFileDialog(on_file_dialog, &app, app.window,
                               filters, 2, nullptr, true);
    }
    if (any_dialog) {
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("A file dialog is already open");
    }

    // ── Select All / None ─────────────────────────────────────────────────────
    if (!app.images.empty()) {
        int sel_count = 0;
        for (bool s : app.img_selected) if (s) ++sel_count;

        float hw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
        if (ImGui::Button("All", ImVec2(hw, 0)))
            std::fill(app.img_selected.begin(), app.img_selected.end(), true);
        ImGui::SameLine();
        if (ImGui::Button("None", ImVec2(-1, 0)))
            std::fill(app.img_selected.begin(), app.img_selected.end(), false);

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
            if (app.cur != i) { app.cur = i; app.selected_pt = -1; app.pending_fit = true; }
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

    // ── Draw Mode ─────────────────────────────────────────────────────────────
    ImGui::Spacing();
    ImGui::SeparatorText("Draw Mode");

    bool no_image = (app.cur < 0 || app.images.empty());

    // N slider — always visible
    ImGui::Text("Points (N)");
    float slider_w = ImGui::GetContentRegionAvail().x - 60.0f;
    ImGui::SetNextItemWidth(slider_w > 40 ? slider_w : 40);
    ImGui::SliderInt("##perim", &app.dist_perimeter_n, 2, 512);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(-1);
    ImGui::InputInt("##perimN", &app.dist_perimeter_n, 0, 0);
    app.dist_perimeter_n = std::clamp(app.dist_perimeter_n, 2, 4096);

    // Infill toggle + fill % slider (only when infill is on)
    ImGui::Checkbox("Include fill drones", &app.auto_infill);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("When on: part of N is placed inside color regions.\n"
                          "When off: all N go to edges, outlines, and borders.");
    if (app.auto_infill) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderInt("Fill %##fp", &app.fill_pct, 5, 80);
        app.fill_pct = std::clamp(app.fill_pct, 5, 80);
        int n_edge = app.dist_perimeter_n * (100 - app.fill_pct) / 100;
        int n_fill = app.dist_perimeter_n - n_edge;
        ImGui::TextDisabled("  %d perimeter  +  %d fill", n_edge, n_fill);
    }
    ImGui::Spacing();

    // Stroke state for current image
    int stroke_count = 0;
    if (!no_image) stroke_count = (int)app.images[app.cur].draw_strokes.size();

    if (app.draw_mode_active) {
        // Status line
        if (app.eraser_mode)
            ImGui::TextColored(ImVec4(0.6f, 0.85f, 1.0f, 1.0f), "◯ Eraser active");
        else
            ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.25f, 1.0f), "● Draw mode active");
        if (stroke_count > 0)
            ImGui::TextDisabled("%d stroke(s) on canvas", stroke_count);
        else
            ImGui::TextDisabled(app.eraser_mode ? "Drag LMB to erase marks"
                                                : "Hold LMB and drag to draw");
        ImGui::TextDisabled("Z / RMB = undo stroke  |  Enter = apply");
        ImGui::Spacing();

        // ── Auto Place ────────────────────────────────────────────────────────
        {
            int sel_count = 0;
            for (bool s : app.img_selected) if (s) ++sel_count;

            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32( 70,  55, 140, 255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32( 95,  75, 185, 255));
            if (ImGui::Button("Auto Place (this image)", ImVec2(-1, 0)))
                auto_place_drones(app);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip(
                    "Places N drones on the current image:\n"
                    " SILHOUETTE (75%%) — outer boundary, dark outlines\n"
                    "   colored from nearest surrounding region\n"
                    " INNER EDGES (25%%) — color region boundaries\n"
                    " FILL (optional) — interior of color regions\n\n"
                    "Per-tier spacing: silhouette always densely covered.\n"
                    "Background auto-detected (alpha for PNG,\n"
                    "border-color for JPEG).");
            ImGui::PopStyleColor(2);

            if (sel_count >= 2) {
                ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32( 55,  90, 145, 255));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32( 75, 120, 185, 255));
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "Auto Place (%d selected)", sel_count);
                if (ImGui::Button(lbl, ImVec2(-1, 0)))
                    auto_place_drones_batch(app);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Runs Auto Place on every checked image.\nSelect images with the checkboxes in the Images panel.");
                ImGui::PopStyleColor(2);
            }
        }
        ImGui::Spacing();

        // ── Draw / Eraser toggle ─────────────────────────────────────────────
        {
            float hw = (ImGui::GetContentRegionAvail().x
                        - ImGui::GetStyle().ItemSpacing.x) * 0.5f;

            // Draw button — highlighted when NOT in eraser mode
            if (!app.eraser_mode) ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(55, 100, 55, 255));
            else                  ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(45, 45, 55, 255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(75, 130, 75, 255));
            if (ImGui::Button("✏ Draw", ImVec2(hw, 0))) app.eraser_mode = false;
            ImGui::PopStyleColor(2);

            ImGui::SameLine();

            // Eraser button — highlighted when eraser IS active
            if (app.eraser_mode) ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(50, 110, 155, 255));
            else                 ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(45, 45, 55, 255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(65, 140, 185, 255));
            if (ImGui::Button("◯ Eraser", ImVec2(-1, 0))) app.eraser_mode = true;
            ImGui::PopStyleColor(2);
        }

        // Eraser radius slider — only shown when eraser is active
        if (app.eraser_mode) {
            ImGui::Text("Eraser radius (px)");
            ImGui::SetNextItemWidth(-1);
            ImGui::SliderInt("##erad", &app.eraser_radius_px, 4, 120);
        }
        ImGui::Spacing();

        // ── Apply ─────────────────────────────────────────────────────────────
        bool no_strokes = (stroke_count == 0);
        if (no_strokes) ImGui::BeginDisabled();
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32( 40, 120,  60, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32( 55, 160,  80, 255));
        if (ImGui::Button("Apply N Points", ImVec2(-1, 0)))
            commit_draw_strokes(app);
        ImGui::PopStyleColor(2);
        if (no_strokes) ImGui::EndDisabled();

        // Clear marks without placing points
        if (!no_strokes) {
            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(110, 40, 40, 255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(160, 60, 60, 255));
            if (ImGui::Button("Clear Marks", ImVec2(-1, 0)))
                app.images[app.cur].draw_strokes.clear();
            ImGui::PopStyleColor(2);
        }

        ImGui::Spacing();
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(70, 70, 80, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(95, 95, 108, 255));
        if (ImGui::Button("Exit Draw Mode", ImVec2(-1, 0))) {
            app.draw_mode_active = false;
            app.draw_is_drawing  = false;
        }
        ImGui::PopStyleColor(2);

    } else {
        // Not in draw mode — show enter button
        if (no_image) ImGui::BeginDisabled();
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(55, 85, 145, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(75, 115, 185, 255));
        if (ImGui::Button("Enter Draw Mode", ImVec2(-1, 0)))
            app.draw_mode_active = true;
        ImGui::PopStyleColor(2);
        if (no_image) ImGui::EndDisabled();

        // If there are stored strokes, let user apply or clear even outside draw mode
        if (stroke_count > 0) {
            ImGui::Spacing();
            ImGui::TextDisabled("%d stroke(s) stored", stroke_count);
            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32( 40, 120,  60, 255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32( 55, 160,  80, 255));
            if (ImGui::Button("Apply N Points##out", ImVec2(-1, 0)))
                commit_draw_strokes(app);
            ImGui::PopStyleColor(2);
            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(110, 40, 40, 255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(160, 60, 60, 255));
            if (ImGui::Button("Clear Marks##out", ImVec2(-1, 0)))
                app.images[app.cur].draw_strokes.clear();
            ImGui::PopStyleColor(2);
        } else {
            ImGui::TextDisabled("Draw marks → distribute N points");
        }
    }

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

        // ── Freehand stroke overlay (visible only in draw mode) ───────────────
        if (app.draw_mode_active && !img.draw_strokes.empty()) {
            for (int si = 0; si < (int)img.draw_strokes.size(); ++si) {
                const auto& stroke = img.draw_strokes[si];
                if (stroke.size() < 2) {
                    // Single dot — draw a small circle
                    if (!stroke.empty()) {
                        ImVec2 sp = img_to_screen(app, stroke[0].x, stroke[0].y);
                        dl->AddCircleFilled(sp, 2.5f, IM_COL32(255, 200, 50, 200));
                    }
                    continue;
                }
                // Polyline for this stroke
                for (int i = 0; i + 1 < (int)stroke.size(); ++i) {
                    ImVec2 a = img_to_screen(app, stroke[i].x,     stroke[i].y);
                    ImVec2 b = img_to_screen(app, stroke[i+1].x,   stroke[i+1].y);
                    dl->AddLine(a, b, IM_COL32(255, 200, 50, 210), 2.0f);
                }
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

    // ── Crosshair cursor / eraser circle — always visible when mouse is in canvas ──
    if (app.cursor_in_canvas) {
        ImVec2 mp = ImGui::GetMousePos();
        if (app.draw_mode_active && app.eraser_mode) {
            // Eraser: show a white circle at cursor, no crosshair
            float r = (float)app.eraser_radius_px;
            dl->AddCircle(mp, r, IM_COL32(255, 255, 255, 200), 0, 1.5f);
            dl->AddCircle(mp, r, IM_COL32(0, 0, 0, 100), 0, 3.0f); // dark outline
        } else {
            // Normal crosshair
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
    }

    // Draw-mode canvas border + corner label
    if (app.draw_mode_active) {
        ImU32 border_col = app.eraser_mode
            ? IM_COL32(100, 180, 255, 180)
            : IM_COL32(255, 200,  50, 180);
        dl->AddRect(app.canvas_pos, cBR, border_col, 0, 0, 2.5f);
        int sc = has_image ? (int)app.images[app.cur].draw_strokes.size() : 0;
        char lbl[80];
        if (app.eraser_mode)
            snprintf(lbl, sizeof(lbl), "  ERASER  ·  radius %dpx  ", app.eraser_radius_px);
        else if (app.draw_is_drawing)
            snprintf(lbl, sizeof(lbl), "  DRAWING…  ");
        else if (sc > 0)
            snprintf(lbl, sizeof(lbl), "  DRAW MODE  ·  %d stroke(s)  ", sc);
        else
            snprintf(lbl, sizeof(lbl), "  DRAW MODE  ·  hold LMB to draw  ");
        ImU32 lbl_col = app.eraser_mode
            ? IM_COL32(100, 200, 255, 255)
            : IM_COL32(255, 200,  50, 255);
        ImVec2 ls = ImGui::CalcTextSize(lbl);
        ImVec2 lp = { app.canvas_pos.x + 6.0f, app.canvas_pos.y + 6.0f };
        dl->AddRectFilled({ lp.x - 2, lp.y - 1 },
                          { lp.x + ls.x + 2, lp.y + ls.y + 1 },
                          IM_COL32(0, 0, 0, 160), 3.0f);
        dl->AddText(lp, lbl_col, lbl);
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

    // ── Freehand stroke input (draw mode) ────────────────────────────────────
    if (app.draw_mode_active && has_image && !app.is_panning) {
        auto& dimg = app.images[app.cur];
        bool lmb_down    = ImGui::IsMouseDown(ImGuiMouseButton_Left);
        bool lmb_clicked = ImGui::IsMouseClicked(ImGuiMouseButton_Left);

        if (app.eraser_mode) {
            // ── Eraser: drag erases stroke points near cursor ─────────────
            if (lmb_down && hovered)
                erase_strokes_at(app, mouse.x, mouse.y);
        } else {
            // ── Draw: drag paints a new stroke ────────────────────────────
            if (lmb_clicked && hovered) {
                dimg.draw_strokes.push_back({});
                app.draw_is_drawing = true;
            }

            if (app.draw_is_drawing && lmb_down) {
                if (!dimg.draw_strokes.empty()) {
                    auto& stroke = dimg.draw_strokes.back();
                    float cx = std::clamp(img_mp.x, 0.0f, (float)dimg.w);
                    float cy = std::clamp(img_mp.y, 0.0f, (float)dimg.h);
                    if (stroke.empty() ||
                        std::hypotf(cx - stroke.back().x, cy - stroke.back().y) >= 1.0f)
                        stroke.push_back({ cx, cy });
                }
            }

            if (!lmb_down && app.draw_is_drawing) {
                app.draw_is_drawing = false;
                if (!dimg.draw_strokes.empty() &&
                    dimg.draw_strokes.back().size() < 2)
                    dimg.draw_strokes.pop_back();
            }
        }
    }

    // ── Left-click: normal annotation mode only ───────────────────────────────
    if (!app.draw_mode_active &&
        ImGui::IsItemClicked(ImGuiMouseButton_Left) && !app.is_panning) {
        if (has_image) {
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
    }

    // ── Right-click ───────────────────────────────────────────────────────────
    if (ImGui::IsItemClicked(ImGuiMouseButton_Right) && !app.is_panning) {
        if (app.draw_mode_active && has_image) {
            // Undo last stroke
            auto& dimg = app.images[app.cur];
            if (!dimg.draw_strokes.empty())
                dimg.draw_strokes.pop_back();
        } else if (!app.draw_mode_active && app.hovered_pt >= 0 && has_image) {
            app.images[app.cur].pts.erase(
                app.images[app.cur].pts.begin() + app.hovered_pt);
            app.hovered_pt  = -1;
            app.selected_pt = -1;
        }
    }

    // Keyboard shortcuts (skip if typing in any text box)
    if (!io_wants_text) {
        if (app.draw_mode_active) {
            // ── Draw mode keys ────────────────────────────────────────────
            // Enter → apply strokes as annotation points
            if (ImGui::IsKeyPressed(ImGuiKey_Enter) && has_image)
                commit_draw_strokes(app);
            // Z → undo last stroke
            if (ImGui::IsKeyPressed(ImGuiKey_Z) && has_image) {
                auto& dimg = app.images[app.cur];
                if (!dimg.draw_strokes.empty())
                    dimg.draw_strokes.pop_back();
            }
        } else {
            // ── Normal mode keys ──────────────────────────────────────────
            // F → fit image
            if (ImGui::IsKeyPressed(ImGuiKey_F)) fit_image(app);

            // Delete / Backspace → remove selected point
            if ((ImGui::IsKeyPressed(ImGuiKey_Delete) ||
                 ImGui::IsKeyPressed(ImGuiKey_Backspace)) &&
                 app.selected_pt >= 0 && has_image) {
                auto& pts = app.images[app.cur].pts;
                if (app.selected_pt < (int)pts.size()) {
                    pts.erase(pts.begin() + app.selected_pt);
                    app.selected_pt = -1;
                }
            }

            // ← / → → navigate images
            if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow) && app.cur > 0) {
                app.cur--;
                app.selected_pt = -1;
                app.pending_fit  = true;
            }
            if (ImGui::IsKeyPressed(ImGuiKey_RightArrow) &&
                app.cur < (int)app.images.size() - 1) {
                app.cur++;
                app.selected_pt = -1;
                app.pending_fit  = true;
            }

            // Number keys 1-8 → switch active class
            for (int k = 0; k < std::min((int)app.classes.size(), 8); ++k) {
                if (ImGui::IsKeyPressed((ImGuiKey)(ImGuiKey_1 + k)))
                    app.active_cls = k;
            }
        }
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
        bool continuous = app.cursor_in_canvas   // live color preview under cursor
                       || app.draw_mode_active   // stroke rendering + status label
                       || app.draw_is_drawing    // actively painting a stroke
                       || (app.draw_mode_active && app.eraser_mode) // eraser circle tracks cursor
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
                    if (ev.key.key == SDLK_ESCAPE) {
                        if (app.draw_mode_active) {
                            // Exit draw mode — strokes are preserved, not cleared
                            app.draw_mode_active = false;
                            app.draw_is_drawing  = false;
                            app.eraser_mode      = false;
                        } else {
                            app.running = false;
                        }
                    }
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

        // ── Flush files received from the file-dialog callback ───────────────
        {
            std::lock_guard<std::mutex> lk(app.dialog_mtx);
            if (!app.pending_files.empty()) {
                for (const auto& p : app.pending_files)
                    add_image(app, p);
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