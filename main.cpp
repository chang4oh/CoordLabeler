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

    // ── Auto-place settings ───────────────────────────────────────────────────
    int  dist_perimeter_n = 200;  // total drones N
    int  sil_pct          = 70;   // % of N for silhouette; inner edges get (100-sil_pct)%

    // Filesystem — CSV anchored to export_dir (or base_path) unless stem is absolute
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



// ── Auto-place drones: silhouette + inner-edge two-tier Poisson sampling ──────
//
// SILHOUETTE tier (sil_pct % of N):
//   Pixels that directly touch background. Position stays on the boundary pixel,
//   color resolves to nearest visible colored neighbor (shows body color on outline).
//
// INNER EDGE tier ((100-sil_pct) % of N):
//   Pixels with a strong color gradient to a non-bg neighbor (threshold 40).
//   When the boundary pixel itself is dark, the position is shifted to the
//   lighter colored side so drones sit on the visible color region.
//   This captures eye rings, belly/body separations, fin edges, etc.
//
// Both tiers use per-tier Poisson spacing → silhouette is always dense.
// No fill drones — every drone is on a meaningful edge.
static void auto_place_drones_for(App& app, int img_idx) {
    if (img_idx < 0 || img_idx >= (int)app.images.size()) return;
    auto& img = app.images[img_idx];
    if (img.pixels.empty()) return;

    const int      w   = img.w, h = img.h;
    const uint8_t* raw = img.pixels.data();
    const int      N   = std::max(1, app.dist_perimeter_n);

    // ── Background detection ──────────────────────────────────────────────────
    bool has_alpha = false;
    for (int i = 3; i < w * h * 4; i += 4)
        if (raw[i] < 200) { has_alpha = true; break; }

    float bg_r = 0, bg_g = 0, bg_b = 0; int bg_n = 0;
    if (!has_alpha) {
        int bord = std::min(6, std::min(w, h) / 4);
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
            if (x >= bord && x < w-bord && y >= bord && y < h-bord) continue;
            int i = (y*w+x)*4;
            bg_r += raw[i]; bg_g += raw[i+1]; bg_b += raw[i+2]; ++bg_n;
        }
        if (bg_n > 0) { bg_r /= bg_n; bg_g /= bg_n; bg_b /= bg_n; }
    }
    const float BG_TOL2 = 45.0f * 45.0f;

    auto is_bg = [&](int x, int y) -> bool {
        if (x < 0 || y < 0 || x >= w || y >= h) return true;
        int i = (y*w+x)*4;
        if (has_alpha) return raw[i+3] < 10;
        float dr = raw[i]-bg_r, dg = raw[i+1]-bg_g, db = raw[i+2]-bg_b;
        return dr*dr + dg*dg + db*db < BG_TOL2;
    };

    auto is_dark = [&](int x, int y) -> bool {
        if (x < 0 || y < 0 || x >= w || y >= h) return false;
        int i = (y*w+x)*4;
        return raw[i] < 70 && raw[i+1] < 70 && raw[i+2] < 70;
    };

    // Luminance helper for choosing the lighter side of an edge
    auto luminance = [&](int x, int y) -> float {
        int i = (y*w+x)*4;
        return (raw[i] + raw[i+1] + raw[i+2]) / (3.0f * 255.0f);
    };

    static const int DX4[] = {1,-1, 0, 0};
    static const int DY4[] = {0, 0, 1,-1};

    // ── Build pixel pools ─────────────────────────────────────────────────────
    // Each element is a pixel index. For inner edges, we store the LIGHTER side
    // of the color boundary so drones land on colored regions, not dark outlines.
    std::vector<int> sil_pool, inn_pool;
    std::vector<bool> in_inn(w * h, false); // dedup inner pool

    const float INNER_THRESH2 = 40.0f * 40.0f;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (is_bg(x, y)) continue;
            int i = (y*w+x)*4;

            bool touches_bg = false;
            float max_cdist2 = 0.0f;
            int   best_lighter_neighbor = -1; // for inner edges: lighter side index
            float best_lum = luminance(x, y);

            for (int d = 0; d < 4; ++d) {
                int nx = x+DX4[d], ny = y+DY4[d];
                if (is_bg(nx, ny)) { touches_bg = true; continue; }
                int ni = (ny*w+nx)*4;
                float dr = (float)raw[i]  - raw[ni];
                float dg = (float)raw[i+1]- raw[ni+1];
                float db = (float)raw[i+2]- raw[ni+2];
                float d2 = dr*dr + dg*dg + db*db;
                if (d2 > max_cdist2) {
                    max_cdist2 = d2;
                    // Track the lighter side (prefer non-dark neighbor)
                    float nlum = luminance(nx, ny);
                    bool neighbor_dark  = is_dark(nx, ny);
                    bool self_dark      = is_dark(x, y);
                    if (!neighbor_dark && (self_dark || nlum > best_lum)) {
                        best_lighter_neighbor = ny*w + nx;
                        best_lum = nlum;
                    }
                }
            }

            if (touches_bg) {
                sil_pool.push_back(y*w + x);
            } else if (max_cdist2 >= INNER_THRESH2) {
                // Place on the lighter side of the boundary when possible
                int target_idx = (best_lighter_neighbor >= 0) ? best_lighter_neighbor : y*w+x;
                if (!in_inn[target_idx]) {
                    in_inn[target_idx] = true;
                    inn_pool.push_back(target_idx);
                }
            }
        }
    }

    if (sil_pool.empty() && inn_pool.empty()) {
        SDL_Log("Auto place [%d]: no edge pixels found", img_idx); return;
    }

    // ── Budget split ──────────────────────────────────────────────────────────
    int sp = std::clamp(app.sil_pct, 10, 95);
    int n_sil = std::max(1, N * sp / 100);
    int n_inn = N - n_sil;
    if (inn_pool.empty()) { n_sil = N; n_inn = 0; }
    if (sil_pool.empty()) { n_inn = N; n_sil = 0; }

    // ── Shared placement list for cross-tier exclusion ────────────────────────
    struct Placed { float x, y; };
    std::vector<Placed> all_placed;
    all_placed.reserve(N);

    uint32_t rng = 0xABCD1234u;
    auto randf = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (float)(rng >> 8) * (1.0f / (float)(1<<24));
    };

    // Place drones from a pool with per-tier Poisson spacing.
    // dark_boost: extra weight for dark boundary pixels (they define outline shape).
    auto place_tier = [&](const std::vector<int>& pool, int budget,
                          float dark_boost) -> int
    {
        if (pool.empty() || budget <= 0) return 0;

        // Per-tier min_dist: tighter than global → silhouette fills completely
        float md = sqrtf((float)pool.size() / (float)budget) * 0.70f;
        md = std::max(md, 1.5f);
        float cs = md / 1.4142f;
        int gw2  = (int)ceilf((float)w / cs) + 2;
        int gh2  = (int)ceilf((float)h / cs) + 2;
        std::vector<int> grid(gw2 * gh2, -1);

        auto cell_of = [&](float cx, float cy) -> int {
            return std::clamp((int)(cy/cs), 0, gh2-1)*gw2
                 + std::clamp((int)(cx/cs), 0, gw2-1);
        };
        // Register cross-tier points
        for (auto& pp : all_placed) {
            int c = cell_of(pp.x, pp.y);
            if (c >= 0 && c < (int)grid.size()) grid[c] = INT_MAX;
        }

        float md2 = md*md;
        auto too_close = [&](int ix, int iy) -> bool {
            int gx = (int)((float)ix/cs), gy = (int)((float)iy/cs);
            for (int dy2=-2; dy2<=2; ++dy2) for (int dx2=-2; dx2<=2; ++dx2) {
                int cx2=gx+dx2, cy2=gy+dy2;
                if (cx2<0||cy2<0||cx2>=gw2||cy2>=gh2) continue;
                int gi = grid[cy2*gw2+cx2];
                if (gi < 0) continue;
                if (gi == INT_MAX) {
                    for (auto& pp : all_placed) {
                        float ddx=pp.x-ix, ddy=pp.y-iy;
                        if (ddx*ddx+ddy*ddy < md2) return true;
                    }
                } else {
                    float ddx=(float)(ix - gi%w), ddy=(float)(iy - gi/w);
                    if (ddx*ddx+ddy*ddy < md2) return true;
                }
            }
            return false;
        };

        // Weight: favor dark boundary pixels (they mark the outline precisely)
        // and vivid colored pixels for inner edges
        std::vector<float> wv(pool.size()); float cum = 0.0f;
        for (int k = 0; k < (int)pool.size(); ++k) {
            int pi = pool[k]*4;
            uint8_t r=raw[pi], g=raw[pi+1], b=raw[pi+2];
            float dark_f = 1.0f - (r+g+b)/(3.0f*255.0f);
            float sat    = (float)(std::max({r,g,b})-std::min({r,g,b}))/255.0f;
            float wt     = 0.3f + sat*0.7f + dark_f*dark_boost;
            cum += wt; wv[k] = cum;
        }
        if (cum <= 0.0f) return 0;

        int placed = 0;
        auto do_pass = [&](int tries, int target) {
            for (int att = 0; att < tries && placed < target; ++att) {
                float rv = randf()*cum;
                int k = (int)(std::lower_bound(wv.begin(), wv.end(), rv) - wv.begin());
                if (k >= (int)pool.size()) k = (int)pool.size()-1;
                int pidx = pool[k];
                int px_i = pidx%w, py_i = pidx/w;
                if (too_close(px_i, py_i)) continue;
                grid[cell_of((float)px_i,(float)py_i)] = pidx;
                all_placed.push_back({(float)px_i,(float)py_i});
                ImU32 col = drone_color(img, px_i, py_i, bg_r, bg_g, bg_b, has_alpha, BG_TOL2);
                img.pts.push_back({(float)px_i,(float)py_i, app.active_cls, col});
                ++placed;
            }
        };

        do_pass(budget*60, budget);

        // Fallback: relax spacing if pool too sparse
        if (placed < budget/2) {
            md *= 0.6f; cs = md/1.4142f; md2 = md*md;
            gw2=(int)ceilf((float)w/cs)+2; gh2=(int)ceilf((float)h/cs)+2;
            grid.assign(gw2*gh2, -1);
            for (auto& pp : all_placed) {
                int c = cell_of(pp.x,pp.y);
                if (c>=0&&c<(int)grid.size()) grid[c]=INT_MAX;
            }
            do_pass((budget-placed)*30, budget-placed);
        }
        return placed;
    };

    // Silhouette: dark_boost=1.5 so outline pixels preferred over mid-tone edge pixels
    int ps = place_tier(sil_pool, n_sil, 1.5f);
    // Inner edges: dark_boost=0.5 so lighter/vivid side wins over dark separator pixels
    int pi = place_tier(inn_pool, n_inn, 0.5f);

    app.selected_pt = -1;
    SDL_Log("Auto place [%s]: sil=%d/%d  inner=%d/%d  total=%d",
            img.path.filename().string().c_str(), ps, n_sil, pi, n_inn, ps+pi);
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

    // ── Auto Place ────────────────────────────────────────────────────────────
    ImGui::Spacing();
    ImGui::SeparatorText("Auto Place");

    bool no_image = (app.cur < 0 || app.images.empty());

    // N — total drone count
    ImGui::Text("Total drones (N)");
    float sw = ImGui::GetContentRegionAvail().x - 62.0f;
    ImGui::SetNextItemWidth(sw > 40 ? sw : 40);
    ImGui::SliderInt("##N", &app.dist_perimeter_n, 10, 1000);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(-1);
    ImGui::InputInt("##Nv", &app.dist_perimeter_n, 0, 0);
    app.dist_perimeter_n = std::clamp(app.dist_perimeter_n, 2, 9999);

    // Silhouette % — controls split between outer boundary and inner color edges
    ImGui::Spacing();
    ImGui::Text("Silhouette %%");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Outer boundary of the character.\nHigher = more drones on the outer edge.");
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderInt("##sp", &app.sil_pct, 10, 95);
    app.sil_pct = std::clamp(app.sil_pct, 10, 95);
    {
        int n_sil = app.dist_perimeter_n * app.sil_pct / 100;
        int n_inn = app.dist_perimeter_n - n_sil;
        ImGui::TextDisabled("  %d outer  +  %d inner edges  =  %d total",
                            n_sil, n_inn, app.dist_perimeter_n);
    }
    ImGui::Spacing();

    // Auto place buttons
    {
        int sel_count = 0;
        for (bool s : app.img_selected) if (s) ++sel_count;

        if (no_image) ImGui::BeginDisabled();
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(70, 55, 140, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(95, 75, 185, 255));
        if (ImGui::Button("Auto Place (this image)", ImVec2(-1, 0)))
            auto_place_drones(app);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip(
                "Places N drones on the current image.\n\n"
                "SILHOUETTE (%d%% = %d drones):\n"
                "  Pixels on the outer boundary.\n"
                "  Position on outline, color from\n"
                "  nearest visible body region.\n\n"
                "INNER EDGES (%d%% = %d drones):\n"
                "  Pixels at color boundaries inside\n"
                "  the character (eyes, belly, fins…).\n"
                "  Placed on the lighter/colored side\n"
                "  so they are visible in the dark.\n\n"
                "No black drones. No random fill.",
                app.sil_pct,
                app.dist_perimeter_n * app.sil_pct / 100,
                100 - app.sil_pct,
                app.dist_perimeter_n - app.dist_perimeter_n * app.sil_pct / 100);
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
                ImGui::SetTooltip("Runs Auto Place on every checked image.\n"
                                  "Check images with the boxes in the Images panel.");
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
        }
        if (ImGui::IsKeyPressed(ImGuiKey_RightArrow) &&
            app.cur < (int)app.images.size() - 1) {
            app.cur++; app.selected_pt = -1; app.pending_fit = true;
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