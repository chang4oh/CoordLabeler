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
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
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
    int                     anim_frame_idx = -1; // -1 = static image, ≥0 = animation frame
    // Freehand draw marks — visible only in draw mode, never exported
    std::vector<std::vector<ImVec2>> draw_strokes;
};

// ── Animation support ─────────────────────────────────────────────────────────
// An animation is a sequence of ImageEntry indices (into App::images).
// Each frame is a normal ImageEntry with its own pts — the animation just
// adds playback state, pipeline config, and a frame → image_idx mapping.

struct AnimState {
    std::string              source_path;        // original file (GIF/video/folder)
    std::vector<int>         frame_img_idx;       // frame_number → images[] index
    int                      cur_frame    = 0;
    float                    fps          = 12.0f;
    bool                     playing      = false;
    double                   last_tick_ms = 0.0;

    // Pipeline settings
    std::string  pipeline_py;          // path to pipeline.py
    std::string  python_exe   = "python3";
    std::string  model_id     = "runwayml/stable-diffusion-v1-5";
    std::string  controlnet_id = "lllyasviel/sd-controlnet-canny";
    float        strength     = 0.45f;
    bool         use_diffusion = true;

    // Per-frame processing state
    std::vector<int>         frame_status; // 0=unprocessed,1=processing,2=done,3=error
    int                      processing_frame = -1;

    // Temp dir for intermediate files
    std::string              tmp_dir;

    int total_frames() const { return (int)frame_img_idx.size(); }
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

    // ── Freehand draw mode ────────────────────────────────────────────────────
    bool draw_mode_active = false;
    bool draw_is_drawing  = false;
    bool eraser_mode      = false;
    int  eraser_radius_px = 20;

    // ── Auto-place: core counts ───────────────────────────────────────────────
    int  dist_perimeter_n  = 200;   // total drones (Count mode)
    bool spacing_mode      = false; // use spacing instead of N
    int  drone_spacing_px  = 12;    // image-px between drones (Spacing mode)
    bool auto_infill       = false; // place drones inside color regions too
    int  fill_pct          = 25;    // % of N for fill when auto_infill is on

    // ── Manual edge detection parameters ────────────────────────────────────
    // These are exposed as sliders so you can tune per-image
    float bg_white_thresh    = 230.0f; // channels > this → background (white)
    float dark_thresh        = 80.0f;  // channels all < this → dark/outline pixel
    float edge_grad_thresh   = 35.0f;  // min color dist to neighbor to be "edge"
    float outline_hard_thresh= 18.0f;  // dark pixel gradient > this → hard outline
    float outline_boost      = 2.5f;   // weight × for dark outline pixels
    float bg_touch_boost     = 1.4f;   // weight × for pixels touching background
    float grad_weight_scale  = 40.0f;  // edge weight = 1 + grad/this
    float poisson_density    = 0.60f;  // min_dist = sqrt(content/N) × this
    float fill_sat_base      = 0.3f;   // fill weight = base + sat × (1-base)

    // Smart Mode
    bool smart_mode          = true;
    // Live preview
    bool live_preview        = false;
    int  last_preview_hash   = 0;
    // Last smart analysis result
    float last_complexity    = -1.0f;
    // Smart-derived values (shown in UI)
    int   smart_N            = 200;
    float smart_outline_boost = 2.5f;
    float smart_dark_thresh   = 80.0f;
    float smart_grad_thresh   = 35.0f;
    float smart_poisson       = 0.60f;
    bool  smart_infill        = false;
    int   smart_fill_pct      = 25;
    // Smart analysis breakdown
    float smart_outline_pct  = 0.0f;  // % of edge pixels that are dark outlines
    int   smart_hue_count    = 0;
    float smart_perim_density= 0.0f;  // perimeter / sqrt(area)

    // Filesystem
    std::string base_path;

    // ── Animation ─────────────────────────────────────────────────────────────
    bool                     anim_active  = false;  // animation loaded
    AnimState                anim;
    bool                     anim_dialog_open = false;
    std::string              pending_anim_path;  // queued by dialog callback
    // Pending pipeline result: frame_idx → json path
    std::mutex               pipeline_mtx;
    std::vector<std::pair<int,std::string>> pipeline_results;  // {frame_idx, json_path}
    std::string              pipeline_log;   // last log lines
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
    fs::path stem(app.export_stem);
    std::string path;
    if (stem.is_absolute()) {
        path = stem.string() + ".csv";
    } else {
        std::string dir = (app.export_dir[0] != '\0') ? app.export_dir : app.base_path;
        path = (fs::path(dir) / stem).string() + ".csv";
    }

    std::vector<std::string> owned;
    for (const auto& img : app.images)
        if (img.anim_frame_idx < 0)  // only static images own rows
            owned.push_back(img.path.filename().string());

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
                bool ours = false;
                for (const auto& o : owned)
                    if (o == fields[0]) { ours = true; break; }
                if (!ours)
                    kept_rows.push_back(line);
            }
        }
    }

    std::ofstream f(path, std::ios::trunc);
    if (!f) { SDL_Log("Cannot write %s", path.c_str()); return; }

    f << "file,width,height,x,y,class,r,g,b\n";
    for (const auto& row : kept_rows)
        f << row << '\n';

    for (const auto& img : app.images) {
        if (img.anim_frame_idx >= 0) continue; // animation frames exported separately
        for (const auto& pt : img.pts) {
            std::string cls = pt.class_id < (int)app.classes.size()
                ? app.classes[pt.class_id].name : "unknown";
            uint8_t r=(pt.color>>0)&0xFF, g=(pt.color>>8)&0xFF, b=(pt.color>>16)&0xFF;
            f << img.path.filename().string() << ','
              << img.w << ',' << img.h << ','
              << pt.x  << ',' << pt.y << ','
              << cls   << ','
              << (int)r << ',' << (int)g << ',' << (int)b << '\n';
        }
    }
    SDL_Log("Exported CSV → %s", path.c_str());
}

// Animation export: file,width,height,frame,x,y,class,r,g,b
static void export_anim_csv(const App& app) {
    if (!app.anim_active) return;
    fs::path stem(app.export_stem);
    std::string dir = (app.export_dir[0] != '\0') ? app.export_dir : app.base_path;
    std::string path = (fs::path(dir) / (stem.string() + "_anim")).string() + ".csv";

    std::ofstream f(path, std::ios::trunc);
    if (!f) { SDL_Log("Cannot write anim CSV %s", path.c_str()); return; }

    f << "file,width,height,frame,x,y,class,r,g,b\n";

    const std::string src_name = fs::path(app.anim.source_path).filename().string();
    for (int fi = 0; fi < (int)app.anim.frame_img_idx.size(); ++fi) {
        int ii = app.anim.frame_img_idx[fi];
        if (ii < 0 || ii >= (int)app.images.size()) continue;
        const auto& img = app.images[ii];
        for (const auto& pt : img.pts) {
            std::string cls = pt.class_id < (int)app.classes.size()
                ? app.classes[pt.class_id].name : "unknown";
            uint8_t r=(pt.color>>0)&0xFF, g=(pt.color>>8)&0xFF, b=(pt.color>>16)&0xFF;
            f << src_name << ','
              << img.w << ',' << img.h << ','
              << fi << ','
              << pt.x << ',' << pt.y << ','
              << cls << ','
              << (int)r << ',' << (int)g << ',' << (int)b << '\n';
        }
    }
    int total_pts = 0;
    for (int ii : app.anim.frame_img_idx)
        if (ii >= 0 && ii < (int)app.images.size())
            total_pts += (int)app.images[ii].pts.size();
    SDL_Log("Exported anim CSV → %s  (%d frames, %d total points)",
            path.c_str(), (int)app.anim.frame_img_idx.size(), total_pts);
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

// ── Drone color resolution ─────────────────────────────────────────────────
// Dark/black pixels resolve to nearest non-dark non-bg colored neighbor.
// Ensures drones placed on cartoon outlines show the hue they outline,
// visible against a dark sky.
static ImU32 drone_color(const ImageEntry& img, int px, int py) {
    const uint8_t* raw = img.pixels.data();
    int i = (py * img.w + px) * 4;
    uint8_t r = raw[i], g = raw[i+1], b = raw[i+2];
    bool is_dark = (r < 80 && g < 80 && b < 80);
    bool is_bg   = (r > 230 && g > 230 && b > 230) || raw[i+3] < 10;
    if (!is_dark && !is_bg) return IM_COL32(r, g, b, 255);
    for (int rad = 1; rad <= 24; ++rad)
        for (int dy = -rad; dy <= rad; ++dy)
            for (int dx = -rad; dx <= rad; ++dx) {
                if (std::abs(dx) != rad && std::abs(dy) != rad) continue;
                int nx = px+dx, ny = py+dy;
                if (nx<0||ny<0||nx>=img.w||ny>=img.h) continue;
                int ni = (ny*img.w+nx)*4;
                uint8_t nr=raw[ni],ng=raw[ni+1],nb=raw[ni+2];
                if (raw[ni+3]<10) continue;
                if (nr>230&&ng>230&&nb>230) continue;
                if (nr<80 &&ng<80 &&nb<80)  continue;
                return IM_COL32(nr,ng,nb,255);
            }
    return IM_COL32(r,g,b,255);
}

// ── Smart mode analysis ───────────────────────────────────────────────────────
// Derives optimal Poisson disk parameters from drone-show-relevant image metrics.
// Only criteria that affect how well a drone show reads at night are used.
//
//   outline_pct    — fraction of edge pixels that are dark outlines.
//                    High → boost outline weight so outline pixels win sampling.
//   hue_count      — distinct hue regions. High → be more sensitive to edges,
//                    consider infill when many color zones exist.
//   perim_density  — perimeter / sqrt(content): jaggedness.
//                    High → tighter Poisson spacing (spiky shapes need denser coverage).
//   avg_grad       — mean gradient strength: art crispness.
//                    Low (blurry) → lower gradient threshold to catch soft edges.
static void run_smart_analysis(App& app, int img_idx) {
    if (img_idx < 0 || img_idx >= (int)app.images.size()) return;
    const auto& img = app.images[img_idx];
    if (img.pixels.empty()) return;

    const int w = img.w, h = img.h;
    const uint8_t* raw = img.pixels.data();
    float bg_wt = app.bg_white_thresh;

    auto is_bg_px = [&](int x, int y) -> bool {
        if (x<0||y<0||x>=w||y>=h) return true;
        int i=(y*w+x)*4;
        return raw[i+3]<10||(raw[i]>bg_wt&&raw[i+1]>bg_wt&&raw[i+2]>bg_wt);
    };
    static const int DX4[]={1,-1,0,0}, DY4[]={0,0,1,-1};

    long long content_px=0, edge_px=0, dark_edge_px=0;
    float sum_grad=0.0f;
    for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
        if (is_bg_px(x,y)) continue;
        ++content_px;
        int i=(y*w+x)*4;
        uint8_t r=raw[i],g=raw[i+1],b=raw[i+2];
        float max_grad=0.0f; bool tbg=false;
        for (int d=0;d<4;++d) {
            int nx=x+DX4[d],ny=y+DY4[d];
            if (is_bg_px(nx,ny)){tbg=true;max_grad=255.f;continue;}
            int ni=(ny*w+nx)*4;
            float dr=(float)r-raw[ni],dg=(float)g-raw[ni+1],db=(float)b-raw[ni+2];
            float dist=sqrtf(dr*dr+dg*dg+db*db);
            if(dist>max_grad)max_grad=dist;
        }
        bool is_dk=(r<80&&g<80&&b<80);
        if(tbg||(max_grad>35.0f)){
            ++edge_px; sum_grad+=max_grad;
            if(is_dk&&max_grad>18.0f)++dark_edge_px;
        }
    }

    // Hue variety — only colorful (saturated) pixels counted
    std::vector<bool> hue_used(24,false);
    for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
        if (is_bg_px(x,y)) continue;
        int i=(y*w+x)*4;
        float rf=raw[i]/255.f,gf=raw[i+1]/255.f,bf=raw[i+2]/255.f;
        float mx=std::max({rf,gf,bf}),mn=std::min({rf,gf,bf});
        if(mx-mn<0.12f) continue;
        float hue=0.0f;
        if(mx==rf)       hue=60.f*fmodf((gf-bf)/(mx-mn+1e-7f),6.f);
        else if(mx==gf)  hue=60.f*((bf-rf)/(mx-mn+1e-7f)+2.f);
        else             hue=60.f*((rf-gf)/(mx-mn+1e-7f)+4.f);
        if(hue<0.0f)hue+=360.f;
        hue_used[(int)(hue/360.f*24.f)%24]=true;
    }
    int hue_count=0;
    for (bool b:hue_used) if(b)++hue_count;

    float outline_pct   = edge_px>0 ? (float)dark_edge_px/(float)edge_px : 0.0f;
    float color_score   = std::min(hue_count,12)/12.0f;
    float perim_density = content_px>0
        ? std::min((float)edge_px/sqrtf((float)content_px)/2.2f,1.0f) : 0.0f;
    float avg_grad      = edge_px>0 ? sum_grad/(float)edge_px : 80.0f;
    float grad_norm     = std::min(avg_grad/120.0f,1.0f);

    float complexity = std::clamp(
        0.30f*outline_pct + 0.30f*color_score +
        0.25f*perim_density + 0.15f*(1.0f-grad_norm),
        0.0f, 1.0f);

    // Derived parameters optimised for drone show legibility
    float s_outline_boost = 2.0f + outline_pct * 3.0f;   // 2.0 – 5.0
    float s_dark_thresh   = 90.0f - color_score * 25.0f; // 65 – 90
    float s_grad_thresh   = 20.0f + grad_norm * 30.0f;   // 20 – 50
    float s_poisson       = 0.50f + perim_density*0.25f; // 0.50 – 0.75
    bool  s_infill        = hue_count >= 5;
    int   s_fill_pct      = s_infill ? (int)(15.0f+color_score*20.0f) : 0;
    float ref_area        = (float)(w*h);
    int   s_N = (int)(100.0f+complexity*400.0f*
                      std::min(1.0f,sqrtf(ref_area/(512.0f*512.0f))));
    s_N = std::clamp(s_N, 80, 1200);

    app.last_complexity     = complexity;
    app.smart_N             = s_N;
    app.smart_outline_boost = s_outline_boost;
    app.smart_dark_thresh   = s_dark_thresh;
    app.smart_grad_thresh   = s_grad_thresh;
    app.smart_poisson       = s_poisson;
    app.smart_infill        = s_infill;
    app.smart_fill_pct      = s_fill_pct;
    app.smart_outline_pct   = outline_pct;
    app.smart_hue_count     = hue_count;
    app.smart_perim_density = perim_density;

    SDL_Log("Smart [%s]: complexity=%.2f outline=%.0f%% hues=%d jagged=%.2f "
            "N=%d boost=%.1f dthr=%.0f gthr=%.0f pois=%.2f infill=%s %d%%",
            img.path.filename().string().c_str(), complexity,
            outline_pct*100, hue_count, perim_density,
            s_N, s_outline_boost, s_dark_thresh, s_grad_thresh, s_poisson,
            s_infill?"on":"off", s_fill_pct);
}

// ── Two-pool importance-weighted Poisson disk auto-place ──────────────────────
//
// Restores the original CoordLabeler algorithm with fully controllable parameters.
// Smart mode auto-derives all tunable values from image analysis.
//
// Edge pool (always):
//   Silhouette pixels (touch bg) + color-boundary pixels (strong neighbor gradient)
//   + dark outline pixels (dark + gradient > outline_hard_thresh).
//   Weight = 1 + gradient/scale.  Outline pixels get outline_boost multiplier.
//   Bg-touching pixels get bg_touch_boost multiplier.
//
// Fill pool (optional, auto_infill only):
//   Interior content pixels; weight proportional to color saturation.
//
// Shared Poisson disk grid enforces min_dist = sqrt(content/N) * density.
static void auto_place_drones_for(App& app, int img_idx) {
    if (img_idx < 0 || img_idx >= (int)app.images.size()) return;
    auto& img = app.images[img_idx];
    if (img.pixels.empty()) return;

    if (app.smart_mode) run_smart_analysis(app, img_idx);

    // Resolve effective parameters
    float bg_wt   = app.bg_white_thresh;
    float dk_t    = app.smart_mode ? app.smart_dark_thresh   : app.dark_thresh;
    float eg_t    = app.smart_mode ? app.smart_grad_thresh   : app.edge_grad_thresh;
    float oh_t    = app.outline_hard_thresh;
    float o_boost = app.smart_mode ? app.smart_outline_boost : app.outline_boost;
    float bg_b    = app.bg_touch_boost;
    float gw_sc   = app.grad_weight_scale;
    float p_dens  = app.smart_mode ? app.smart_poisson       : app.poisson_density;
    bool  do_fill = app.smart_mode ? app.smart_infill        : app.auto_infill;
    int   fill_p  = app.smart_mode ? app.smart_fill_pct      : app.fill_pct;
    int   N       = app.smart_mode ? app.smart_N             : app.dist_perimeter_n;

    const int      w   = img.w, h = img.h;
    const uint8_t* raw = img.pixels.data();

    auto is_bg_px = [&](int x, int y) -> bool {
        if (x<0||y<0||x>=w||y>=h) return true;
        int i=(y*w+x)*4;
        return raw[i+3]<10||(raw[i]>bg_wt&&raw[i+1]>bg_wt&&raw[i+2]>bg_wt);
    };

    // Spacing mode: derive N from perimeter length / desired spacing
    if (app.spacing_mode) {
        static const int DX[]={1,-1,0,0}, DY[]={0,0,1,-1};
        long long sil=0;
        for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
            if (is_bg_px(x,y)) continue;
            for (int d=0;d<4;++d)
                if (is_bg_px(x+DX[d],y+DY[d])) { ++sil; break; }
        }
        float sp = std::max(1.0f,(float)app.drone_spacing_px);
        N = std::clamp((int)(sil/sp), 10, 9999);
    }
    N = std::max(1,N);

    static const int DX4[]={1,-1,0,0}, DY4[]={0,0,1,-1};

    std::vector<float> edge_w(w*h,0.0f), fill_w(w*h,0.0f);
    long long edge_px=0, fill_px=0;

    for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
        int i=(y*w+x)*4;
        if (is_bg_px(x,y)) continue;
        uint8_t r=raw[i],g=raw[i+1],b=raw[i+2];
        float max_grad=0.0f; bool touches_bg=false;
        for (int d=0;d<4;++d) {
            int nx=x+DX4[d],ny=y+DY4[d];
            if (is_bg_px(nx,ny)){max_grad=255.f;touches_bg=true;continue;}
            int ni=(ny*w+nx)*4;
            float dr=(float)r-raw[ni],dg=(float)g-raw[ni+1],db=(float)b-raw[ni+2];
            float dist=sqrtf(dr*dr+dg*dg+db*db);
            if(dist>max_grad)max_grad=dist;
        }
        bool is_dark    = (r<dk_t && g<dk_t && b<dk_t);
        bool is_edge    = touches_bg || (max_grad>eg_t);
        bool is_outline = is_dark && (max_grad>oh_t);

        if (is_edge || is_outline) {
            float wv = 1.0f + max_grad/gw_sc;
            if (is_outline) wv *= o_boost;
            if (touches_bg) wv *= bg_b;
            edge_w[y*w+x] = wv;
            ++edge_px;
        } else {
            int maxc=std::max({r,g,b}), minc=std::min({r,g,b});
            float sat=(float)(maxc-minc)/255.0f;
            fill_w[y*w+x] = app.fill_sat_base + sat*(1.0f-app.fill_sat_base);
            ++fill_px;
        }
    }

    if (edge_px==0&&fill_px==0) { SDL_Log("Auto place: no content"); return; }

    int N_edge=N, N_fill=0;
    if (do_fill && fill_px>0) {
        int fp = std::clamp(fill_p,5,80);
        N_fill = std::max(1, N*fp/100);
        N_edge = N - N_fill;
    }
    N_edge = std::max(1,N_edge);

    auto build_cdf=[&](const std::vector<float>& wmap)
        ->std::pair<std::vector<std::pair<float,int>>,float>
    {
        std::vector<std::pair<float,int>> cdf;
        float cum=0.0f;
        for (int i=0;i<w*h;++i) {
            if(wmap[i]<=0.0f) continue;
            cum+=wmap[i]; cdf.push_back({cum,i});
        }
        return {std::move(cdf),cum};
    };

    auto [ecdf,ecum] = build_cdf(edge_w);
    auto [fcdf,fcum] = build_cdf(fill_w);

    long long total_content = edge_px+fill_px;
    float min_dist = sqrtf((float)total_content/(float)N)*p_dens;
    min_dist = std::max(min_dist,1.0f);
    float cell_sz = min_dist/1.4142f;
    int gw=(int)ceilf((float)w/cell_sz)+2;
    int gh=(int)ceilf((float)h/cell_sz)+2;
    std::vector<int> grid(gw*gh,-1);

    auto to_cell=[&](float cx,float cy)->int {
        return std::clamp((int)(cy/cell_sz),0,gh-1)*gw
              +std::clamp((int)(cx/cell_sz),0,gw-1);
    };
    auto too_close=[&](int ix,int iy)->bool {
        int gx=(int)((float)ix/cell_sz), gy=(int)((float)iy/cell_sz);
        float md2=min_dist*min_dist;
        for (int dy2=-2;dy2<=2;++dy2) for (int dx2=-2;dx2<=2;++dx2) {
            int cx2=gx+dx2,cy2=gy+dy2;
            if(cx2<0||cy2<0||cx2>=gw||cy2>=gh) continue;
            int idx=grid[cy2*gw+cx2]; if(idx<0) continue;
            float ddx=(float)(ix-idx%w), ddy=(float)(iy-idx/w);
            if(ddx*ddx+ddy*ddy<md2) return true;
        }
        return false;
    };

    uint32_t rng=0xDEADBEEFu;
    auto randf=[&]()->float {
        rng=rng*1664525u+1013904223u;
        return (float)(rng>>8)*(1.0f/(float)(1<<24));
    };

    auto try_place=[&](const std::vector<std::pair<float,int>>& cdf,
                       float cum, int target, int max_tries)->int
    {
        if(cdf.empty()||cum<=0.0f||target<=0) return 0;
        int placed=0;
        for (int att=0;att<max_tries&&placed<target;++att) {
            float rv=randf()*cum;
            auto it=std::lower_bound(cdf.begin(),cdf.end(),
                std::make_pair(rv,0),[](auto&a,auto&b){return a.first<b.first;});
            if(it==cdf.end()) it=std::prev(cdf.end());
            int pidx=it->second;
            int px_i=pidx%w, py_i=pidx/w;
            if(too_close(px_i,py_i)) continue;
            grid[to_cell((float)px_i,(float)py_i)]=pidx;
            ImU32 col=drone_color(img,px_i,py_i);
            img.pts.push_back({(float)px_i,(float)py_i,app.active_cls,col});
            ++placed;
        }
        return placed;
    };

    int ep = try_place(ecdf,ecum,N_edge,N_edge*50);

    // Fallback: relax Poisson spacing if edge pool too sparse
    if (ep < N_edge && !ecdf.empty()) {
        float md2=min_dist*0.55f;
        cell_sz=md2/1.4142f;
        gw=(int)ceilf((float)w/cell_sz)+2;
        gh=(int)ceilf((float)h/cell_sz)+2;
        grid.assign(gw*gh,-1);
        for (auto& pt:img.pts) {
            int gc=to_cell(pt.x,pt.y);
            if(gc>=0&&gc<(int)grid.size())
                grid[gc]=(int)pt.y*w+(int)pt.x;
        }
        ep+=try_place(ecdf,ecum,N_edge-ep,(N_edge-ep)*30);
    }
    int fp=try_place(fcdf,fcum,N_fill,N_fill*50);

    app.selected_pt=-1;
    SDL_Log("Auto place [%s]: edge=%d fill=%d  N=%d  dist=%.1fpx",
            img.path.filename().string().c_str(), ep, fp, N, min_dist);
}

static void auto_place_drones(App& app) { auto_place_drones_for(app,app.cur); }

static void auto_place_drones_batch(App& app) {
    int count=0;
    for (int i=0;i<(int)app.images.size();++i)
        if (i<(int)app.img_selected.size()&&app.img_selected[i])
            { auto_place_drones_for(app,i); ++count; }
    if (count==0&&app.cur>=0) auto_place_drones_for(app,app.cur);
    SDL_Log("Batch auto-place: %d image(s)", count);
}

// ── Stroke commit (arc-length distribute N points along freehand strokes) ────
static void commit_draw_strokes(App& app) {
    if (app.cur<0||app.images.empty()) return;
    auto& img=app.images[app.cur];
    if (img.draw_strokes.empty()) return;

    struct Seg { ImVec2 a,b; float arc_start; };
    std::vector<Seg> segs; float total_len=0.0f;
    for (const auto& stroke:img.draw_strokes)
        for (int i=0;i+1<(int)stroke.size();++i) {
            float len=std::hypotf(stroke[i+1].x-stroke[i].x,stroke[i+1].y-stroke[i].y);
            if(len<0.1f) continue;
            segs.push_back({stroke[i],stroke[i+1],total_len});
            total_len+=len;
        }
    if (segs.empty()||total_len<1.0f) return;

    int n=std::max(1,app.dist_perimeter_n);
    float step=total_len/(float)n;
    for (int k=0;k<n;++k) {
        float t=k*step;
        int lo=0,hi=(int)segs.size()-1;
        while(lo<hi){int mid=(lo+hi+1)/2;if(segs[mid].arc_start<=t)lo=mid;else hi=mid-1;}
        float seg_len=std::hypotf(segs[lo].b.x-segs[lo].a.x,segs[lo].b.y-segs[lo].a.y);
        float alpha=(seg_len>1e-7f)?(t-segs[lo].arc_start)/seg_len:0.0f;
        alpha=std::clamp(alpha,0.0f,1.0f);
        float px_f=segs[lo].a.x+alpha*(segs[lo].b.x-segs[lo].a.x);
        float py_f=segs[lo].a.y+alpha*(segs[lo].b.y-segs[lo].a.y);
        int px_i=std::clamp((int)roundf(px_f),0,img.w-1);
        int py_i=std::clamp((int)roundf(py_f),0,img.h-1);
        ImU32 col=drone_color(img,px_i,py_i);
        uint8_t r=(col>>0)&0xFF,g=(col>>8)&0xFF,b=(col>>16)&0xFF;
        if(r>=200&&g>=200&&b>=200) continue;
        img.pts.push_back({px_f,py_f,app.active_cls,col});
    }
    app.selected_pt=-1;
}

// ── Eraser ────────────────────────────────────────────────────────────────────
static void erase_strokes_at(App& app, float mx, float my) {
    if (app.cur<0||app.images.empty()) return;
    auto& img=app.images[app.cur];
    if (img.draw_strokes.empty()) return;
    float r=(float)app.eraser_radius_px;
    std::vector<std::vector<ImVec2>> new_strokes;
    for (const auto& stroke:img.draw_strokes) {
        std::vector<ImVec2> current;
        for (const auto& pt:stroke) {
            ImVec2 sp=img_to_screen(app,pt.x,pt.y);
            if (std::hypotf(sp.x-mx,sp.y-my)<r) {
                if (current.size()>=2) new_strokes.push_back(std::move(current));
                current.clear();
            } else current.push_back(pt);
        }
        if (current.size()>=2) new_strokes.push_back(std::move(current));
    }
    img.draw_strokes=std::move(new_strokes);
}






// ── Animation loading ─────────────────────────────────────────────────────────

// Create a temp directory for pipeline intermediates
static std::string make_tmp_dir(const std::string& base) {
    std::string dir = (fs::path(base) / "coordlabeler_tmp").string();
    std::error_code ec;
    fs::create_directories(dir, ec);
    return dir;
}

// Add a single frame (RGBA pixel buffer, wf×hf) as an ImageEntry
static int add_anim_frame(App& app, const std::vector<uint8_t>& pixels,
                           int wf, int hf, int frame_idx,
                           const std::string& virtual_path)
{
    ImageEntry entry;
    entry.path            = fs::path(virtual_path);
    entry.w               = wf;
    entry.h               = hf;
    entry.pixels          = pixels;
    entry.anim_frame_idx  = frame_idx;

    SDL_Surface* surf = SDL_CreateSurfaceFrom(
        wf, hf, SDL_PIXELFORMAT_RGBA32,
        const_cast<uint8_t*>(pixels.data()), wf * 4);
    entry.tex = surf ? SDL_CreateTextureFromSurface(app.renderer, surf) : nullptr;
    SDL_DestroySurface(surf);

    int idx = (int)app.images.size();
    app.images.push_back(std::move(entry));
    app.img_selected.push_back(false);
    return idx;
}

// Load a GIF as animation frames using stb_image (supports animated GIF)
static bool load_gif_animation(App& app, const std::string& path) {
    // stbi_load_gif_from_memory requires reading the whole file first
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)),
                               std::istreambuf_iterator<char>());

    int* delays = nullptr;
    int  z = 0, w = 0, h = 0, comp = 0;
    // stb_image animated GIF: loads all frames as a vertical strip
    uint8_t* raw = stbi_load_gif_from_memory(
        data.data(), (int)data.size(), &delays, &w, &h, &z, &comp, 4);
    if (!raw) {
        // Fallback: load as single static frame
        comp = 0;
        raw = stbi_load(path.c_str(), &w, &h, &comp, 4);
        if (!raw) return false;
        z = 1;
    }

    app.anim.source_path = path;
    app.anim.fps         = 12.0f;  // default; refined from delays below
    app.anim.frame_img_idx.clear();
    app.anim.frame_status.clear();

    float total_delay_ms = 0.0f;
    int frame_h = (z > 0) ? h / z : h;

    for (int fi = 0; fi < z; ++fi) {
        std::vector<uint8_t> frame_pixels(w * frame_h * 4);
        memcpy(frame_pixels.data(), raw + fi * w * frame_h * 4,
               w * frame_h * 4);

        std::string vpath = path + "::frame" + std::to_string(fi);
        int idx = add_anim_frame(app, frame_pixels, w, frame_h, fi, vpath);
        app.anim.frame_img_idx.push_back(idx);
        app.anim.frame_status.push_back(0);

        if (delays) total_delay_ms += delays[fi];
    }

    if (delays && z > 0 && total_delay_ms > 0.0f)
        app.anim.fps = 1000.0f / (total_delay_ms / z);

    stbi_image_free(raw);
    if (delays) stbi_image_free(delays);

    SDL_Log("GIF loaded: %d frames at %.1f fps", z, app.anim.fps);
    return z > 0;
}

// Load a folder of image files as animation frames (sorted by filename)
static bool load_sequence_animation(App& app, const std::string& folder) {
    std::vector<fs::path> files;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(folder, ec))
        if (e.is_regular_file(ec) && is_image_ext(e.path()))
            files.push_back(e.path());
    if (files.empty()) return false;

    std::sort(files.begin(), files.end());
    app.anim.source_path = folder;
    app.anim.fps         = 12.0f;
    app.anim.frame_img_idx.clear();
    app.anim.frame_status.clear();

    for (int fi = 0; fi < (int)files.size(); ++fi) {
        int w = 0, h = 0, comp = 0;
        uint8_t* raw = stbi_load(files[fi].string().c_str(), &w, &h, &comp, 4);
        if (!raw) continue;
        std::vector<uint8_t> pixels(raw, raw + w * h * 4);
        stbi_image_free(raw);

        int idx = add_anim_frame(app, pixels, w, h, fi, files[fi].string());
        app.anim.frame_img_idx.push_back(idx);
        app.anim.frame_status.push_back(0);
    }
    SDL_Log("Sequence loaded: %d frames from %s",
            (int)app.anim.frame_img_idx.size(), folder.c_str());
    return !app.anim.frame_img_idx.empty();
}

// Load video via ffmpeg: extract frames to tmp dir, then load as sequence
static bool load_video_animation(App& app, const std::string& video_path) {
    std::string tmp = make_tmp_dir(app.base_path);
    app.anim.tmp_dir = tmp;

    // Use ffmpeg to extract frames
    std::string frame_pattern = (fs::path(tmp) / "frame_%05d.png").string();
    std::string cmd = "ffmpeg -y -i \"" + video_path + "\" "
                      "-vf fps=12 \"" + frame_pattern + "\" 2>/dev/null";
    int ret = system(cmd.c_str());
    if (ret != 0) {
        // Try without fps filter (some versions differ)
        cmd = "ffmpeg -y -i \"" + video_path + "\" \"" + frame_pattern + "\" 2>/dev/null";
        ret = system(cmd.c_str());
    }
    if (ret != 0) {
        SDL_Log("ffmpeg failed — is ffmpeg installed?");
        return false;
    }
    bool ok = load_sequence_animation(app, tmp);
    if (ok) app.anim.source_path = video_path;  // override source to real video
    return ok;
}

// Dispatch animation loading based on file extension
static bool load_animation(App& app, const std::string& path) {
    // Remove existing animation frames from images list
    if (app.anim_active) {
        std::vector<int> to_remove;
        for (int i = 0; i < (int)app.images.size(); ++i)
            if (app.images[i].anim_frame_idx >= 0)
                to_remove.push_back(i);
        for (int i = (int)to_remove.size()-1; i >= 0; --i) {
            int idx = to_remove[i];
            SDL_DestroyTexture(app.images[idx].tex);
            app.images.erase(app.images.begin() + idx);
            app.img_selected.erase(app.img_selected.begin() + idx);
        }
        app.anim = AnimState{};
        app.anim_active = false;
        if (app.cur >= (int)app.images.size())
            app.cur = (int)app.images.size() - 1;
    }

    // Set default pipeline path relative to base_path
    app.anim.pipeline_py = (fs::path(app.base_path) / "pipeline.py").string();

    fs::path p(path);
    std::string ext = p.extension().string();
    for (char& c : ext) c = (char)tolower((unsigned char)c);

    bool ok = false;
    if (ext == ".gif")
        ok = load_gif_animation(app, path);
    else if (ext == ".mp4" || ext == ".avi" || ext == ".mov" ||
             ext == ".mkv" || ext == ".webm")
        ok = load_video_animation(app, path);
    else if (fs::is_directory(p))
        ok = load_sequence_animation(app, path);
    else
        ok = load_gif_animation(app, path);  // try GIF parser on unknown

    if (ok) {
        app.anim_active  = true;
        app.anim.cur_frame = 0;
        // Jump canvas to first frame
        if (!app.anim.frame_img_idx.empty()) {
            app.cur         = app.anim.frame_img_idx[0];
            app.pending_fit = true;
        }
    }
    return ok;
}

// ── Pipeline execution ────────────────────────────────────────────────────────

// Build the JSON config string for the pipeline
static std::string build_pipeline_config(const App& app, bool use_diffusion) {
    // Simple manual JSON serialization (no dependency)
    std::ostringstream j;
    j << "{";
    j << "\"N\":"            << app.dist_perimeter_n   << ",";
    j << "\"outer_pct\":"    << (app.smart_mode ? 0 : (int)(app.edge_grad_thresh)) << ",";
    j << "\"inner_thr\":"    << (app.smart_mode ? 0 : (int)(app.edge_grad_thresh)) << ",";
    j << "\"spacing_px\":"   << (app.spacing_mode ? app.drone_spacing_px : 0) << ",";
    j << "\"smart\":"        << (app.smart_mode ? "true" : "false") << ",";
    j << "\"use_diffusion\":" << (use_diffusion ? "true" : "false") << ",";
    j << "\"strength\":"     << app.anim.strength << ",";

    // Escape model_id strings
    auto esc = [](const std::string& s) -> std::string {
        std::string r = "\"";
        for (char c : s) { if (c=='"') r+='\\'; r+=c; }
        r += '"'; return r;
    };
    j << "\"model_id\":"      << esc(app.anim.model_id)      << ",";
    j << "\"controlnet_id\":" << esc(app.anim.controlnet_id) << "";
    j << "}";
    return j.str();
}

// Run pipeline.py for a single frame in a background thread
static void run_pipeline_async(App& app, int frame_idx) {
    if (frame_idx < 0 || frame_idx >= (int)app.anim.frame_img_idx.size()) return;
    int img_idx = app.anim.frame_img_idx[frame_idx];
    if (img_idx < 0 || img_idx >= (int)app.images.size()) return;

    app.anim.frame_status[frame_idx] = 1;  // processing
    app.anim.processing_frame = frame_idx;

    // Save current frame as PNG to tmp dir
    std::string tmp = app.anim.tmp_dir.empty()
        ? make_tmp_dir(app.base_path)
        : app.anim.tmp_dir;
    app.anim.tmp_dir = tmp;

    const ImageEntry& img = app.images[img_idx];
    std::string result_json = (fs::path(tmp) /
        ("pipeline_out_" + std::to_string(frame_idx) + ".json")).string();
    std::string simp_png = (fs::path(tmp) /
        ("pipeline_simplified_" + std::to_string(frame_idx) + ".png")).string();

    // Save frame as BMP using stb_image_write
    std::string frame_png = (fs::path(tmp) /
        ("pipeline_in_" + std::to_string(frame_idx) + ".bmp")).string();
    bool saved = stbi_write_bmp(frame_png.c_str(), img.w, img.h, 4,
                                img.pixels.data());
    if (!saved) {
        app.anim.frame_status[frame_idx] = 3;
        return;
    }

    std::string cfg_json = build_pipeline_config(app, app.anim.use_diffusion);
    // Escape backslashes in path for JSON, then inject simplified_out
    std::string simp_esc;
    for (char c : simp_png) { if (c == '\\') simp_esc += '\\'; simp_esc += c; }
    cfg_json.pop_back();  // remove closing }
    cfg_json += ",\"simplified_out\":\"" + simp_esc + "\"}";

    // Normalize path separators to forward slashes for cross-platform subprocess
    auto normalize_path = [](std::string p) -> std::string {
        for (char& c : p) if (c == '\\') c = '/';
        return p;
    };
    std::string frame_png_n  = normalize_path(frame_png);
    std::string result_json_n = normalize_path(result_json);
    std::string pipeline_py_n = normalize_path(app.anim.pipeline_py);

    std::string cmd = "\"" + app.anim.python_exe + "\" "
        + "\"" + pipeline_py_n + "\" "
        + "--frame \"" + frame_png_n + "\" "
        + "--config '" + cfg_json + "' "
        + "--out \"" + result_json_n + "\"";

    // Spawn in background thread
    App* app_ptr = &app;
    int  fi      = frame_idx;

    std::thread([app_ptr, cmd, result_json_n, fi]() {
        int ret = system(cmd.c_str());
        std::lock_guard<std::mutex> lk(app_ptr->pipeline_mtx);
        if (ret == 0) {
            app_ptr->pipeline_results.push_back({fi, result_json_n});
        } else {
            app_ptr->anim.frame_status[fi] = 3;
            app_ptr->pipeline_log = "Pipeline failed for frame " + std::to_string(fi);
        }
    }).detach();
}

// Parse a pipeline JSON result and apply points to the corresponding frame
static void apply_pipeline_result(App& app, int frame_idx,
                                   const std::string& json_path) {
    if (frame_idx < 0 || frame_idx >= (int)app.anim.frame_img_idx.size()) return;
    int img_idx = app.anim.frame_img_idx[frame_idx];
    if (img_idx < 0 || img_idx >= (int)app.images.size()) return;

    std::ifstream f(json_path);
    if (!f) {
        app.anim.frame_status[frame_idx] = 3;
        return;
    }

    // Minimal JSON parser — extract the "points" array
    // Format: {"points":[{"x":N,"y":N,"r":N,"g":N,"b":N},...], ...}
    std::string content((std::istreambuf_iterator<char>(f)),
                         std::istreambuf_iterator<char>());

    auto& img = app.images[img_idx];
    img.pts.clear();

    // Find each {..."x":...} object in the points array
    size_t pos = content.find("\"points\"");
    if (pos == std::string::npos) { app.anim.frame_status[frame_idx] = 3; return; }

    auto extract_int = [&](const std::string& key, size_t from, size_t to) -> int {
        std::string kq = "\"" + key + "\":";
        size_t p = content.find(kq, from);
        if (p == std::string::npos || p >= to) return 0;
        p += kq.size();
        while (p < to && (content[p] == ' ')) ++p;
        size_t end = p;
        while (end < to && (isdigit(content[end]) || content[end]=='-')) ++end;
        try { return std::stoi(content.substr(p, end-p)); } catch (...) { return 0; }
    };

    size_t arr_start = content.find('[', pos);
    size_t arr_end   = content.find(']', arr_start);
    if (arr_start == std::string::npos) { app.anim.frame_status[frame_idx] = 3; return; }

    size_t cur = arr_start;
    while (cur < arr_end) {
        size_t ob = content.find('{', cur);
        if (ob == std::string::npos || ob >= arr_end) break;
        size_t cb = content.find('}', ob);
        if (cb == std::string::npos || cb >= arr_end) break;

        int px = extract_int("x", ob, cb);
        int py = extract_int("y", ob, cb);
        int pr = extract_int("r", ob, cb);
        int pg = extract_int("g", ob, cb);
        int pb = extract_int("b", ob, cb);

        // Clamp to image bounds
        px = std::clamp(px, 0, img.w - 1);
        py = std::clamp(py, 0, img.h - 1);

        AnnotPoint pt;
        pt.x        = (float)px;
        pt.y        = (float)py;
        pt.class_id = app.active_cls;
        pt.color    = IM_COL32(pr, pg, pb, 255);
        img.pts.push_back(pt);

        cur = cb + 1;
    }

    app.anim.frame_status[frame_idx] = 2; // done
    app.anim.processing_frame = -1;
    SDL_Log("Frame %d: %d points applied", frame_idx, (int)img.pts.size());
}

// ── Animation panel ───────────────────────────────────────────────────────────

static void SDLCALL on_anim_dialog(void* userdata, const char* const* list, int) {
    App* app = static_cast<App*>(userdata);
    std::lock_guard<std::mutex> lk(app->dialog_mtx);
    app->anim_dialog_open = false;
    if (list && list[0])
        app->pending_anim_path = list[0];
}

static void draw_panel_animation(App& app) {
    ImGui::Begin("Animation");

    bool any_dialog = app.dialog_open || app.csv_dialog_open ||
                      app.folder_dialog_open || app.img_folder_dialog_open ||
                      app.anim_dialog_open;

    // ── Load animation ────────────────────────────────────────────────────────
    ImGui::SeparatorText("Load Animation");

    if (any_dialog) ImGui::BeginDisabled();
    float hw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
    if (ImGui::Button("Open GIF/Video", ImVec2(hw, 0))) {
        SDL_DialogFileFilter filters[] = {
            { "Animation",  "gif;mp4;avi;mov;mkv;webm" },
            { "All Files",  "*" }
        };
        app.anim_dialog_open = true;
        SDL_ShowOpenFileDialog(on_anim_dialog, &app, app.window, filters, 2, nullptr, false);
    }
    ImGui::SameLine();
    if (ImGui::Button("Open Frame Folder", ImVec2(-1, 0))) {
        app.anim_dialog_open = true;
        SDL_ShowOpenFolderDialog(on_anim_dialog, &app, app.window, nullptr, false);
    }
    if (any_dialog) ImGui::EndDisabled();

    if (app.anim_active) {
        ImGui::Spacing();
        std::string src_name = fs::path(app.anim.source_path).filename().string();
        ImGui::TextDisabled("%s  ·  %d frames  ·  %.1f fps",
            src_name.c_str(), app.anim.total_frames(), app.anim.fps);
    }

    if (!app.anim_active) {
        ImGui::TextDisabled("Load a GIF, video, or image folder.");
        ImGui::End();
        return;
    }

    ImGui::Spacing();
    ImGui::SeparatorText("Timeline");

    // ── Playback ──────────────────────────────────────────────────────────────
    int total = app.anim.total_frames();
    int& cur  = app.anim.cur_frame;

    // Frame scrubber
    ImGui::SetNextItemWidth(-1);
    if (ImGui::SliderInt("##frame", &cur, 0, total - 1)) {
        cur = std::clamp(cur, 0, total - 1);
        int ii = app.anim.frame_img_idx[cur];
        if (ii >= 0 && ii < (int)app.images.size()) {
            app.cur = ii;
            app.selected_pt = -1;
        }
    }

    // Progress bar showing processed frames
    {
        int done = 0, err = 0;
        for (int s : app.anim.frame_status) {
            if (s == 2) ++done;
            if (s == 3) ++err;
        }
        float frac = total > 0 ? (float)done / total : 0.0f;
        char prog_label[64];
        snprintf(prog_label, sizeof(prog_label), "%d / %d frames processed", done, total);
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram, IM_COL32(60, 160, 80, 255));
        ImGui::ProgressBar(frac, ImVec2(-1, 10), prog_label);
        ImGui::PopStyleColor();
    }

    // Playback controls
    {
        float bw = (ImGui::GetContentRegionAvail().x
                    - ImGui::GetStyle().ItemSpacing.x * 3) / 4.0f;
        if (ImGui::Button("|<", ImVec2(bw, 0))) { cur = 0; app.anim.playing = false; }
        ImGui::SameLine();
        if (ImGui::Button(app.anim.playing ? "||" : ">", ImVec2(bw, 0)))
            app.anim.playing = !app.anim.playing;
        ImGui::SameLine();
        if (ImGui::Button(">|", ImVec2(bw, 0))) { cur = total-1; app.anim.playing = false; }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##fps", &app.anim.fps, 1.0f, 60.0f);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Playback FPS");
    }

    // Frame index display + per-frame info
    {
        int ii = (cur < total) ? app.anim.frame_img_idx[cur] : -1;
        int pt_count = (ii >= 0 && ii < (int)app.images.size())
            ? (int)app.images[ii].pts.size() : 0;
        const char* status_str = "unprocessed";
        if (cur < (int)app.anim.frame_status.size()) {
            switch(app.anim.frame_status[cur]) {
                case 1: status_str = "processing…"; break;
                case 2: status_str = "done";        break;
                case 3: status_str = "error";       break;
            }
        }
        ImGui::TextDisabled("Frame %d / %d  ·  %d pts  ·  %s",
                            cur+1, total, pt_count, status_str);
    }

    ImGui::Spacing();
    ImGui::SeparatorText("Diffusion Pipeline");

    // ── Pipeline config ───────────────────────────────────────────────────────
    // Helper: editable text field bound to a std::string
    auto str_input = [](const char* label, const char* id, std::string& s, int max_len = 512) {
        ImGui::Text("%s", label);
        ImGui::SetNextItemWidth(-1);
        std::vector<char> buf(max_len);
        snprintf(buf.data(), max_len, "%s", s.c_str());
        if (ImGui::InputText(id, buf.data(), max_len))
            s = buf.data();
    };

    str_input("Python",     "##pyexe",  app.anim.python_exe);
    str_input("pipeline.py","##pppath", app.anim.pipeline_py);
    str_input("SD Model",   "##mid",    app.anim.model_id);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("HuggingFace model ID or local path.\n"
                          "e.g. runwayml/stable-diffusion-v1-5\n"
                          "     /home/user/models/sd-v1.5");

    // Diffusion toggle + strength
    ImGui::Checkbox("Use Diffusion Model", &app.anim.use_diffusion);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("ON: ControlNet Canny + SD img2img simplification\n"
                          "OFF: CV posterization fallback (fast, no GPU needed)");
    if (app.anim.use_diffusion) {
        ImGui::Text("Denoising strength");
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##str", &app.anim.strength, 0.2f, 0.85f);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(
                "How much the diffusion model changes the image.\n"
                "0.3 = subtle cleanup, preserves detail\n"
                "0.6 = strong simplification, bolder colors\n"
                "0.85 = almost fully regenerated");
    }

    ImGui::Spacing();
    ImGui::SeparatorText("Process");

    // Current frame button
    {
        bool busy = (app.anim.processing_frame >= 0);
        if (busy) ImGui::BeginDisabled();
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(70, 55, 140, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(95, 75, 185, 255));
        if (ImGui::Button("Process This Frame", ImVec2(-1, 0)))
            run_pipeline_async(app, cur);
        ImGui::PopStyleColor(2);

        // Process all unprocessed
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(55, 90, 55, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(75, 120, 75, 255));
        if (ImGui::Button("Process All Frames", ImVec2(-1, 0))) {
            // Queue sequentially by processing first unprocessed
            // (each finishes before next starts via pipeline_results flush)
            for (int fi = 0; fi < total; ++fi)
                if (app.anim.frame_status[fi] == 0)
                    app.anim.frame_status[fi] = 0;  // mark queued
            // Start the first one
            for (int fi = 0; fi < total; ++fi) {
                if (app.anim.frame_status[fi] == 0) {
                    run_pipeline_async(app, fi);
                    break;
                }
            }
        }
        ImGui::PopStyleColor(2);

        // Clear all points
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(110, 40, 40, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(160, 60, 60, 255));
        if (ImGui::Button("Clear All Frame Points", ImVec2(-1, 0))) {
            for (int ii : app.anim.frame_img_idx)
                if (ii >= 0 && ii < (int)app.images.size())
                    app.images[ii].pts.clear();
            for (auto& s : app.anim.frame_status) s = 0;
        }
        ImGui::PopStyleColor(2);

        if (busy) ImGui::EndDisabled();
    }

    if (app.anim.processing_frame >= 0) {
        ImGui::TextColored(ImVec4(1,0.8f,0.2f,1), "Processing frame %d…",
                           app.anim.processing_frame);
    }

    if (!app.pipeline_log.empty()) {
        ImGui::TextDisabled("%s", app.pipeline_log.c_str());
    }

    ImGui::Spacing();
    ImGui::SeparatorText("Export");

    ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(60, 80, 140, 255));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(80, 110, 180, 255));
    if (ImGui::Button("Export Animation CSV", ImVec2(-1, 0)))
        export_anim_csv(app);
    ImGui::PopStyleColor(2);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Exports all frame points to <stem>_anim.csv\n"
                          "Format: file,width,height,frame,x,y,class,r,g,b");

    ImGui::End();
}

static void draw_panel_images(App& app) {
    ImGui::Begin("Images");

    bool any_dialog = app.dialog_open || app.csv_dialog_open ||
                      app.folder_dialog_open || app.img_folder_dialog_open;

    // ── Open Files / Open Folder row ─────────────────────────────────────────
    {
        float hw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;

        if (ImGui::Button("Open Files...", ImVec2(hw, 0))) {
            // Always open — if a dialog is already flagged open, reset and reopen.
            // This recovers from cases where the dialog closed without a callback.
            app.dialog_open = true;
            SDL_DialogFileFilter filters[] = {
                { "Images", "jpg;jpeg;png;bmp;tga;gif" },
                { "All Files", "*" }
            };
            SDL_ShowOpenFileDialog(on_file_dialog, &app, app.window,
                                   filters, 2, nullptr, true);
        }
        ImGui::SameLine();
        if (ImGui::Button("Open Folder...", ImVec2(-1, 0))) {
            app.img_folder_dialog_open = true;
            SDL_ShowOpenFolderDialog(on_img_folder_dialog, &app, app.window, nullptr, false);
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

    // ── Draw Mode ─────────────────────────────────────────────────────────────
    ImGui::Spacing();
    ImGui::SeparatorText("Draw Mode");

    bool no_image_dm = (app.cur < 0 || app.images.empty());
    int stroke_count = (!no_image_dm) ? (int)app.images[app.cur].draw_strokes.size() : 0;

    // N for stroke distribution
    ImGui::Text("Points (N)");
    {
        float sw2 = ImGui::GetContentRegionAvail().x - 60.f;
        ImGui::SetNextItemWidth(sw2 > 40 ? sw2 : 40);
        ImGui::SliderInt("##sdN", &app.dist_perimeter_n, 2, 512);
        ImGui::SameLine(); ImGui::SetNextItemWidth(-1);
        ImGui::InputInt("##sdNv", &app.dist_perimeter_n, 0, 0);
        app.dist_perimeter_n = std::clamp(app.dist_perimeter_n, 2, 4096);
    }
    ImGui::Spacing();

    if (app.draw_mode_active) {
        if (app.eraser_mode)
            ImGui::TextColored(ImVec4(0.6f,0.85f,1.0f,1.0f), "Eraser active");
        else
            ImGui::TextColored(ImVec4(1.0f,0.85f,0.25f,1.0f), "Draw mode active");
        if (stroke_count > 0)
            ImGui::TextDisabled("%d stroke(s)", stroke_count);
        else
            ImGui::TextDisabled(app.eraser_mode
                ? "Drag LMB to erase" : "Hold LMB to draw");
        ImGui::TextDisabled("Z / RMB = undo  |  Enter = apply");
        ImGui::Spacing();

        // Auto Place in draw mode
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(70,55,140,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(95,75,185,255));
        if (ImGui::Button("Auto Place Drones", ImVec2(-1,0)))
            auto_place_drones(app);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(
                "Importance-weighted Poisson disk placement.\n"
                "Edge, outline, and silhouette pixels weighted\n"
                "by gradient strength and outline darkness.\n"
                "Uses Smart Mode parameters if Smart is on.");
        ImGui::PopStyleColor(2);
        ImGui::Spacing();

        // Draw / Eraser toggle
        {
            float hw = (ImGui::GetContentRegionAvail().x
                        - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
            ImGui::PushStyleColor(ImGuiCol_Button,
                app.eraser_mode ? IM_COL32(45,45,55,255) : IM_COL32(55,100,55,255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(75,130,75,255));
            if (ImGui::Button("Draw", ImVec2(hw,0))) app.eraser_mode = false;
            ImGui::PopStyleColor(2);
            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Button,
                app.eraser_mode ? IM_COL32(50,110,155,255) : IM_COL32(45,45,55,255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(65,140,185,255));
            if (ImGui::Button("Eraser", ImVec2(-1,0))) app.eraser_mode = true;
            ImGui::PopStyleColor(2);
        }
        if (app.eraser_mode) {
            ImGui::Text("Eraser radius (px)");
            ImGui::SetNextItemWidth(-1);
            ImGui::SliderInt("##erad", &app.eraser_radius_px, 4, 120);
        }
        ImGui::Spacing();

        // Apply / Clear
        bool no_strokes = (stroke_count == 0);
        if (no_strokes) ImGui::BeginDisabled();
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(40,120,60,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(55,160,80,255));
        if (ImGui::Button("Apply N Points", ImVec2(-1,0)))
            commit_draw_strokes(app);
        ImGui::PopStyleColor(2);
        if (no_strokes) ImGui::EndDisabled();

        if (!no_strokes) {
            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(110,40,40,255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(160,60,60,255));
            if (ImGui::Button("Clear Marks", ImVec2(-1,0)))
                app.images[app.cur].draw_strokes.clear();
            ImGui::PopStyleColor(2);
        }

        ImGui::Spacing();
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(70,70,80,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(95,95,108,255));
        if (ImGui::Button("Exit Draw Mode", ImVec2(-1,0))) {
            app.draw_mode_active = false;
            app.draw_is_drawing  = false;
        }
        ImGui::PopStyleColor(2);

    } else {
        if (no_image_dm) ImGui::BeginDisabled();
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(55,85,145,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(75,115,185,255));
        if (ImGui::Button("Enter Draw Mode", ImVec2(-1,0)))
            app.draw_mode_active = true;
        ImGui::PopStyleColor(2);
        if (no_image_dm) ImGui::EndDisabled();

        if (stroke_count > 0) {
            ImGui::Spacing();
            ImGui::TextDisabled("%d stroke(s) stored", stroke_count);
            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(40,120,60,255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(55,160,80,255));
            if (ImGui::Button("Apply N Points##out", ImVec2(-1,0)))
                commit_draw_strokes(app);
            ImGui::PopStyleColor(2);
            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(110,40,40,255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(160,60,60,255));
            if (ImGui::Button("Clear Marks##out", ImVec2(-1,0)))
                app.images[app.cur].draw_strokes.clear();
            ImGui::PopStyleColor(2);
        } else {
            ImGui::TextDisabled("Draw marks then Apply, or use Auto Place");
        }
    }

    ImGui::Spacing();
    ImGui::SeparatorText("Auto Place");

    bool no_image = (app.cur < 0 || app.images.empty());

    // ── Smart Mode toggle + readout ───────────────────────────────────────────
    {
        bool was = app.smart_mode;
        ImGui::PushStyleColor(ImGuiCol_FrameBg,
            app.smart_mode ? IM_COL32(40,90,140,200) : IM_COL32(55,55,65,200));
        ImGui::Checkbox("Smart Mode", &app.smart_mode);
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(
                "Analyses the image and auto-derives all Poisson parameters.\n\n"
                "DRONE-SHOW METRICS:\n"
                "  outline_pct  — dark outline fraction → outline_boost\n"
                "  hue_count    — color regions → dark_thresh, infill\n"
                "  perim_density— jaggedness → Poisson density\n"
                "  avg_grad     — art crispness → edge gradient thresh\n\n"
                "Disable to tune every parameter manually.");
        // Seed manual sliders when switching off
        if (was && !app.smart_mode && app.last_complexity >= 0.0f) {
            app.dark_thresh      = app.smart_dark_thresh;
            app.edge_grad_thresh = app.smart_grad_thresh;
            app.outline_boost    = app.smart_outline_boost;
            app.poisson_density  = app.smart_poisson;
            app.auto_infill      = app.smart_infill;
            app.fill_pct         = app.smart_fill_pct;
            app.dist_perimeter_n = app.smart_N;
        }
    }

    // Smart readout
    if (app.smart_mode && app.last_complexity >= 0.0f) {
        float c = app.last_complexity;
        ImVec4 bar_col = (c<0.35f) ? ImVec4(0.2f,0.75f,0.2f,1)
                       : (c<0.65f) ? ImVec4(0.85f,0.70f,0.1f,1)
                                   : ImVec4(0.85f,0.2f,0.2f,1);
        const char* lbl = (c<0.35f)?"Simple":(c<0.65f)?"Moderate":"Complex";
        char prog[48]; snprintf(prog,sizeof(prog),"%s  %.0f%%",lbl,c*100.f);
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram, bar_col);
        ImGui::ProgressBar(c, ImVec2(-1,14), prog);
        ImGui::PopStyleColor();
        ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(170,170,190,255));
        ImGui::Text("  Hues:%-2d  Outlines:%.0f%%  Jagged:%.2f",
                    app.smart_hue_count, app.smart_outline_pct*100.f,
                    app.smart_perim_density);
        ImGui::PopStyleColor();
        ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(140,210,140,255));
        ImGui::Text("  N:%-4d  boost:%.1f  dthr:%.0f  gthr:%.0f  pois:%.2f%s",
                    app.smart_N, app.smart_outline_boost, app.smart_dark_thresh,
                    app.smart_grad_thresh, app.smart_poisson,
                    app.smart_infill ? " +fill" : "");
        ImGui::PopStyleColor();
    } else if (app.smart_mode && !no_image) {
        ImGui::TextDisabled("  Run Auto Place to analyse.");
    }
    ImGui::Spacing();

    // ── Count / Spacing mode toggle ───────────────────────────────────────────
    {
        float hw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x)*0.5f;
        ImGui::PushStyleColor(ImGuiCol_Button,
            app.spacing_mode ? IM_COL32(45,45,55,255) : IM_COL32(55,90,55,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(70,120,70,255));
        if (ImGui::Button("Count (N)", ImVec2(hw,0))) app.spacing_mode=false;
        ImGui::PopStyleColor(2);
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button,
            app.spacing_mode ? IM_COL32(55,90,145,255) : IM_COL32(45,45,55,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(70,115,185,255));
        if (ImGui::Button("Spacing (px)", ImVec2(-1,0))) app.spacing_mode=true;
        ImGui::PopStyleColor(2);
    }
    ImGui::Spacing();

    if (!app.spacing_mode) {
        bool sm_dis = app.smart_mode; if(sm_dis) ImGui::BeginDisabled();
        ImGui::Text("Total drones (N)");
        float sw = ImGui::GetContentRegionAvail().x - 62.f;
        ImGui::SetNextItemWidth(sw>40?sw:40);
        ImGui::SliderInt("##N", &app.dist_perimeter_n, 10, 1000);
        ImGui::SameLine(); ImGui::SetNextItemWidth(-1);
        ImGui::InputInt("##Nv", &app.dist_perimeter_n, 0, 0);
        app.dist_perimeter_n = std::clamp(app.dist_perimeter_n, 2, 9999);
        if(sm_dis) ImGui::EndDisabled();
        if (app.smart_mode && app.last_complexity>=0)
            ImGui::TextDisabled("  Smart N = %d", app.smart_N);
    } else {
        ImGui::Text("Drone spacing (image pixels)");
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderInt("##dsp", &app.drone_spacing_px, 2, 100);
        app.drone_spacing_px = std::clamp(app.drone_spacing_px, 1, 9999);
        ImGui::TextDisabled("  N = perimeter length / spacing");
    }
    ImGui::Spacing();

    // ── Manual parameters (all greyed in smart mode) ──────────────────────────
    if (app.smart_mode) ImGui::BeginDisabled();

    if (ImGui::TreeNode("Edge Detection")) {
        ImGui::Text("Dark pixel threshold");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Pixels with all channels below this are\n"
                              "treated as dark outlines. (Smart: %.0f)", app.smart_dark_thresh);
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##dt", &app.dark_thresh, 40.f, 150.f, "%.0f");

        ImGui::Text("Edge gradient threshold");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Min color distance to a neighbor to be considered\n"
                              "a color boundary. Lower = more edges. (Smart: %.0f)",
                              app.smart_grad_thresh);
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##egt", &app.edge_grad_thresh, 10.f, 80.f, "%.0f");

        ImGui::Text("Outline hard threshold");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Dark pixel also needs gradient > this\n"
                              "to be classified as a hard outline edge.");
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##oht", &app.outline_hard_thresh, 5.f, 50.f, "%.0f");

        ImGui::Text("Background white threshold");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Pixels with all channels > this are background.");
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##bgwt", &app.bg_white_thresh, 180.f, 254.f, "%.0f");

        ImGui::TreePop();
    }

    if (ImGui::TreeNode("Weighting")) {
        ImGui::Text("Outline boost");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Weight multiplier for dark outline pixels.\n"
                              "Higher → outlines win the sampling budget. (Smart: %.1f)",
                              app.smart_outline_boost);
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##ob", &app.outline_boost, 1.f, 8.f, "%.1f");

        ImGui::Text("Background-touch boost");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Extra weight for pixels on the outer silhouette.");
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##bgtb", &app.bg_touch_boost, 1.f, 4.f, "%.1f");

        ImGui::Text("Gradient weight scale");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Edge weight = 1 + gradient / this.\n"
                              "Lower = stronger gradient emphasis.");
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##gws", &app.grad_weight_scale, 10.f, 100.f, "%.0f");

        ImGui::Text("Fill saturation base");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Minimum weight for fill pixels (0=only vivid, 1=uniform).");
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##fsb", &app.fill_sat_base, 0.f, 1.f, "%.2f");

        ImGui::TreePop();
    }

    if (ImGui::TreeNode("Poisson Disk")) {
        ImGui::Text("Density multiplier");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("min_dist = sqrt(content/N) * this.\n"
                              "Lower = tighter packing. (Smart: %.2f)", app.smart_poisson);
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##pd", &app.poisson_density, 0.3f, 1.2f, "%.2f");
        ImGui::TreePop();
    }

    if (ImGui::TreeNode("Fill (interior)")) {
        ImGui::Checkbox("Enable fill drones", &app.auto_infill);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Place additional drones inside color regions.\n"
                              "Useful for characters with large solid areas.");
        if (app.auto_infill) {
            ImGui::Text("Fill %%");
            ImGui::SetNextItemWidth(-1);
            ImGui::SliderInt("##fp", &app.fill_pct, 5, 60);
            app.fill_pct = std::clamp(app.fill_pct,5,60);
        }
        ImGui::TreePop();
    }

    if (app.smart_mode) ImGui::EndDisabled();
    ImGui::Spacing();

    // ── Live preview ──────────────────────────────────────────────────────────
    ImGui::Checkbox("Live preview", &app.live_preview);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Re-runs auto-place whenever any setting changes.");
    ImGui::Spacing();

    // Detect changes → live recompute
    if (app.live_preview && !no_image) {
        // Hash all relevant params
        int h = app.dist_perimeter_n ^ (app.smart_mode?1:0)
              ^ ((int)(app.dark_thresh*10))
              ^ ((int)(app.edge_grad_thresh*10))
              ^ ((int)(app.outline_boost*100))
              ^ ((int)(app.poisson_density*1000))
              ^ (app.auto_infill?0x10000:0)
              ^ (app.fill_pct<<17)
              ^ (app.drone_spacing_px<<24)
              ^ (app.spacing_mode?0x1000000:0);
        if (h != app.last_preview_hash) {
            app.images[app.cur].pts.clear();
            app.selected_pt = -1;
            app.last_complexity = -1.f;
            auto_place_drones(app);
            app.last_preview_hash = h;
        }
    } else {
        app.last_preview_hash = 0;
    }

    // ── Place buttons ─────────────────────────────────────────────────────────
    {
        int sel_count = 0;
        for (bool s : app.img_selected) if (s) ++sel_count;

        if (no_image) ImGui::BeginDisabled();
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(70,55,140,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(95,75,185,255));
        if (ImGui::Button("Auto Place (this image)", ImVec2(-1,0))) {
            app.last_complexity=-1.f;
            auto_place_drones(app);
            app.last_preview_hash=0;
        }
        ImGui::PopStyleColor(2);
        if (no_image) ImGui::EndDisabled();

        if (sel_count >= 2) {
            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(55,90,145,255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(75,120,185,255));
            char lbl[64];
            snprintf(lbl,sizeof(lbl),"Auto Place (%d selected)##batch",sel_count);
            if (ImGui::Button(lbl, ImVec2(-1,0)))
                auto_place_drones_batch(app);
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
                char idx[12];
                snprintf(idx, sizeof(idx), "%d", i + 1);
                dl->AddText({ sp.x + rad + 3.0f, sp.y - 8.0f },
                             IM_COL32(255, 255, 255, 220), idx);
            }
        }

        // ── Freehand stroke overlay (draw mode only) ──────────────────────────
        if (app.draw_mode_active && !app.images[app.cur].draw_strokes.empty()) {
            for (const auto& stroke : app.images[app.cur].draw_strokes) {
                if (stroke.size() < 2) {
                    if (!stroke.empty()) {
                        ImVec2 sp = img_to_screen(app, stroke[0].x, stroke[0].y);
                        dl->AddCircleFilled(sp, 2.5f, IM_COL32(255, 200, 50, 200));
                    }
                    continue;
                }
                for (int i = 0; i+1 < (int)stroke.size(); ++i) {
                    ImVec2 a = img_to_screen(app, stroke[i].x,   stroke[i].y);
                    ImVec2 b = img_to_screen(app, stroke[i+1].x, stroke[i+1].y);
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


    // ── Cursor: crosshair + eraser circle / color preview ────────────────────
    if (app.cursor_in_canvas) {
        ImVec2 mp = ImGui::GetMousePos();
        if (app.draw_mode_active && app.eraser_mode) {
            float r = (float)app.eraser_radius_px;
            dl->AddCircle(mp, r, IM_COL32(255,255,255,200), 0, 1.5f);
            dl->AddCircle(mp, r, IM_COL32(0,0,0,100), 0, 3.0f);
        } else {
            dl->AddLine({app.canvas_pos.x,mp.y},{cBR.x,mp.y},IM_COL32(255,255,255,30),1.0f);
            dl->AddLine({mp.x,app.canvas_pos.y},{mp.x,cBR.y},IM_COL32(255,255,255,30),1.0f);
            if (has_image) {
                const auto& cimg = app.images[app.cur];
                ImU32 col = sample_nearby_color(cimg, app.img_cursor_x, app.img_cursor_y, 2);
                dl->AddCircleFilled(mp, 5.5f, IM_COL32(0,0,0,180));
                dl->AddCircleFilled(mp, 4.5f, col);
            }
        }
    }

    // Draw-mode border + label
    if (app.draw_mode_active) {
        ImU32 bc = app.eraser_mode ? IM_COL32(100,180,255,180) : IM_COL32(255,200,50,180);
        dl->AddRect(app.canvas_pos, cBR, bc, 0, 0, 2.5f);
        int sc = has_image ? (int)app.images[app.cur].draw_strokes.size() : 0;
        char lbl2[80];
        if (app.eraser_mode)
            snprintf(lbl2,sizeof(lbl2),"  ERASER  r=%dpx  ", app.eraser_radius_px);
        else if (app.draw_is_drawing)
            snprintf(lbl2,sizeof(lbl2),"  DRAWING…  ");
        else if (sc>0)
            snprintf(lbl2,sizeof(lbl2),"  DRAW MODE  %d stroke(s)  ", sc);
        else
            snprintf(lbl2,sizeof(lbl2),"  DRAW MODE  hold LMB to draw  ");
        ImU32 lc = app.eraser_mode ? IM_COL32(100,200,255,255) : IM_COL32(255,200,50,255);
        ImVec2 ls = ImGui::CalcTextSize(lbl2);
        ImVec2 lp = {app.canvas_pos.x+6.f, app.canvas_pos.y+6.f};
        dl->AddRectFilled({lp.x-2,lp.y-1},{lp.x+ls.x+2,lp.y+ls.y+1},IM_COL32(0,0,0,160),3.f);
        dl->AddText(lp, lc, lbl2);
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

    // Scroll-wheel zoom toward cursor
    if (hovered) {
        float wheel = ImGui::GetIO().MouseWheel;
        if (wheel != 0.0f) {
            float old_zoom = app.zoom;
            app.zoom = std::clamp(app.zoom*(wheel>0?1.12f:0.89f), MIN_ZOOM, MAX_ZOOM);
            float scale = app.zoom/old_zoom;
            float rel_x = mouse.x-app.canvas_pos.x, rel_y = mouse.y-app.canvas_pos.y;
            app.pan_x = rel_x - scale*(rel_x-app.pan_x);
            app.pan_y = rel_y - scale*(rel_y-app.pan_y);
        }
    }

    // Pan: Space+drag or MMB
    const bool io_wants_text = ImGui::GetIO().WantTextInput;
    bool space_held = !io_wants_text && ImGui::IsKeyDown(ImGuiKey_Space);
    bool mid_held   = ImGui::IsMouseDown(ImGuiMouseButton_Middle);
    if ((hovered||app.is_panning)&&(space_held||mid_held)&&!app.is_panning) {
        app.is_panning=true;
        app.pan_start_mouse=mouse; app.pan_start_x=app.pan_x; app.pan_start_y=app.pan_y;
    }
    if (!space_held&&!mid_held) app.is_panning=false;
    if (app.is_panning) {
        app.pan_x=app.pan_start_x+(mouse.x-app.pan_start_mouse.x);
        app.pan_y=app.pan_start_y+(mouse.y-app.pan_start_mouse.y);
    }

    // Hover nearest point
    app.hovered_pt=-1;
    if (hovered&&has_image) {
        const auto& img2=app.images[app.cur];
        float best=HOVER_RADIUS_PX;
        for (int i=0;i<(int)img2.pts.size();++i) {
            if (img2.pts[i].class_id<(int)app.classes.size()&&
                !app.classes[img2.pts[i].class_id].visible) continue;
            ImVec2 sp=img_to_screen(app,img2.pts[i].x,img2.pts[i].y);
            float d=std::hypotf(mouse.x-sp.x,mouse.y-sp.y);
            if(d<best){best=d;app.hovered_pt=i;}
        }
    }

    // ── Freehand stroke input ─────────────────────────────────────────────────
    if (app.draw_mode_active && has_image && !app.is_panning) {
        auto& dimg=app.images[app.cur];
        bool lmb_down   =ImGui::IsMouseDown(ImGuiMouseButton_Left);
        bool lmb_clicked=ImGui::IsMouseClicked(ImGuiMouseButton_Left);
        if (app.eraser_mode) {
            if (lmb_down&&hovered) erase_strokes_at(app,mouse.x,mouse.y);
        } else {
            if (lmb_clicked&&hovered) {
                dimg.draw_strokes.push_back({});
                app.draw_is_drawing=true;
            }
            if (app.draw_is_drawing&&lmb_down&&!dimg.draw_strokes.empty()) {
                auto& stroke=dimg.draw_strokes.back();
                float cx=std::clamp(img_mp.x,0.0f,(float)dimg.w);
                float cy=std::clamp(img_mp.y,0.0f,(float)dimg.h);
                if(stroke.empty()||std::hypotf(cx-stroke.back().x,cy-stroke.back().y)>=1.0f)
                    stroke.push_back({cx,cy});
            }
            if (!lmb_down&&app.draw_is_drawing) {
                app.draw_is_drawing=false;
                if(!dimg.draw_strokes.empty()&&dimg.draw_strokes.back().size()<2)
                    dimg.draw_strokes.pop_back();
            }
        }
    }

    // ── Left-click: normal mode ───────────────────────────────────────────────
    if (!app.draw_mode_active &&
        ImGui::IsItemClicked(ImGuiMouseButton_Left) && !app.is_panning && has_image) {
        if (app.hovered_pt>=0) {
            app.selected_pt=(app.selected_pt==app.hovered_pt)?-1:app.hovered_pt;
        } else {
            auto& cur_img=app.images[app.cur];
            float ix=std::clamp(img_mp.x,0.0f,(float)cur_img.w);
            float iy=std::clamp(img_mp.y,0.0f,(float)cur_img.h);
            ImU32 col=sample_nearby_color(cur_img,ix,iy);
            cur_img.pts.push_back({ix,iy,app.active_cls,col});
            app.selected_pt=(int)cur_img.pts.size()-1;
        }
    }

    // ── Right-click ───────────────────────────────────────────────────────────
    if (ImGui::IsItemClicked(ImGuiMouseButton_Right)&&!app.is_panning) {
        if (app.draw_mode_active&&has_image) {
            auto& dimg=app.images[app.cur];
            if(!dimg.draw_strokes.empty()) dimg.draw_strokes.pop_back();
        } else if (!app.draw_mode_active&&app.hovered_pt>=0&&has_image) {
            app.images[app.cur].pts.erase(
                app.images[app.cur].pts.begin()+app.hovered_pt);
            app.hovered_pt=-1; app.selected_pt=-1;
        }
    }

    // ── Keyboard shortcuts ────────────────────────────────────────────────────
    if (!io_wants_text) {
        if (app.draw_mode_active) {
            if (ImGui::IsKeyPressed(ImGuiKey_Enter)&&has_image)
                commit_draw_strokes(app);
            if (ImGui::IsKeyPressed(ImGuiKey_Z)&&has_image&&
                !app.images[app.cur].draw_strokes.empty())
                app.images[app.cur].draw_strokes.pop_back();
            if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                app.draw_mode_active=false; app.draw_is_drawing=false; app.eraser_mode=false;
            }
        } else {
            if (ImGui::IsKeyPressed(ImGuiKey_F)) fit_image(app);
            if ((ImGui::IsKeyPressed(ImGuiKey_Delete)||
                 ImGui::IsKeyPressed(ImGuiKey_Backspace))&&
                 app.selected_pt>=0&&has_image) {
                auto& pts=app.images[app.cur].pts;
                if(app.selected_pt<(int)pts.size()){
                    pts.erase(pts.begin()+app.selected_pt);
                    app.selected_pt=-1;
                }
            }
            if (ImGui::IsKeyPressed(ImGuiKey_Escape)) app.running=false;
            if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow)&&app.cur>0) {
                app.cur--;app.selected_pt=-1;app.pending_fit=true;app.last_complexity=-1.f;
            }
            if (ImGui::IsKeyPressed(ImGuiKey_RightArrow)&&
                app.cur<(int)app.images.size()-1) {
                app.cur++;app.selected_pt=-1;app.pending_fit=true;app.last_complexity=-1.f;
            }
            for (int k=0;k<std::min((int)app.classes.size(),8);++k)
                if(ImGui::IsKeyPressed((ImGuiKey)(ImGuiKey_1+k))) app.active_cls=k;
        }
    }

    ImGui::End(); // Canvas window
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
    // Prevent ImGui's SDL3 backend from ever calling SDL_HideCursor().
    // The backend hides the cursor when ImGuiMouseCursor_None is active
    // (e.g. over resize grips, during certain hover states) and doesn't
    // reliably restore it. We manage the cursor ourselves instead.
    io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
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

    // Create the default arrow cursor once and keep it alive for the whole
    // application lifetime. We re-set it every frame so nothing can hide it.
    SDL_Cursor* default_cursor = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_DEFAULT);
    if (default_cursor) SDL_SetCursor(default_cursor);
    SDL_ShowCursor();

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
        bool continuous = app.cursor_in_canvas
                       || app.is_panning
                       || app.draw_mode_active
                       || app.draw_is_drawing
                       || (app.anim_active && app.anim.playing)
                       || (app.anim.processing_frame >= 0);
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
                std::string folder = app.pending_img_folder;
                app.pending_img_folder.clear();
                app.dialog_mtx.unlock();
                add_images_from_folder(app, folder);
                app.dialog_mtx.lock();
                for (const auto& p : app.pending_files) add_image(app, p);
                app.pending_files.clear();
                needs_redraw = true;
            }
            if (!app.pending_anim_path.empty()) {
                std::string apath = app.pending_anim_path;
                app.pending_anim_path.clear();
                app.dialog_mtx.unlock();
                bool ok = load_animation(app, apath);
                app.dialog_mtx.lock();
                if (!ok) app.pipeline_log = "Failed to load animation: " + apath;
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

        // ── Flush pipeline results ────────────────────────────────────────────
        {
            std::vector<std::pair<int,std::string>> results;
            {
                std::lock_guard<std::mutex> lk(app.pipeline_mtx);
                results.swap(app.pipeline_results);
            }
            for (auto& res : results) {
                int fi = res.first;
                const std::string& json_path = res.second;
                apply_pipeline_result(app, fi, json_path);
                needs_redraw = true;

                // Auto-queue next unprocessed frame ("Process All Frames" logic)
                bool queuing = false;
                for (int qi = fi + 1; qi < app.anim.total_frames(); ++qi) {
                    if (app.anim.frame_status[qi] == 0) {
                        run_pipeline_async(app, qi);
                        queuing = true;
                        break;
                    }
                }
                if (!queuing) app.anim.processing_frame = -1;
            }
        }

        // ── Animation playback tick ───────────────────────────────────────────
        if (app.anim_active && app.anim.playing && app.anim.total_frames() > 0) {
            auto now_ms = (double)SDL_GetTicks();
            double frame_ms = 1000.0 / (double)app.anim.fps;
            if (now_ms - app.anim.last_tick_ms >= frame_ms) {
                app.anim.last_tick_ms = now_ms;
                app.anim.cur_frame = (app.anim.cur_frame + 1) % app.anim.total_frames();
                int ii = app.anim.frame_img_idx[app.anim.cur_frame];
                if (ii >= 0 && ii < (int)app.images.size()) {
                    app.cur = ii;
                    app.selected_pt = -1;
                }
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
        draw_panel_animation(app);
        draw_canvas(app);
        draw_statusbar(app);

        ImGui::Render();
        SDL_SetRenderDrawColor(app.renderer, 18, 18, 20, 255);
        SDL_RenderClear(app.renderer);
        ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), app.renderer);
        // Re-apply cursor every frame. With NoMouseCursorChange set, ImGui won't
        // touch the cursor at all — but SDL itself or dialogs may reset it.
        if (default_cursor) SDL_SetCursor(default_cursor);
        SDL_ShowCursor();
        SDL_RenderPresent(app.renderer);
    }

    // Cleanup
    if (default_cursor) SDL_DestroyCursor(default_cursor);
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