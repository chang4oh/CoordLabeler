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
#include <atomic>
#include <chrono>
#include <iomanip>
#include <map>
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

#ifdef __linux__
#include <dlfcn.h>   // dlopen/dlsym for X11 error handler (no link dependency)
#endif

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
    ImU32 color = IM_COL32(200, 200, 200, 255);
    int   drone_id = -1;   // persistent identity across frames (-1 = unassigned)
    bool  led_on   = true;  // false = drone exists but LED is off (standby)
};

struct ImageEntry {
    fs::path                path;
    int                     w = 0, h = 0;
    SDL_Texture*            tex    = nullptr;
    std::vector<uint8_t>    pixels; // raw RGBA, row-major, always kept for sampling
    std::vector<AnnotPoint> pts;
    std::string             display_name; // folder/filename for UI
    std::string             folder_group; // parent folder key for grouping
    int                     anim_frame_idx = -1; // -1 = static image, ≥0 = animation frame
    // Freehand draw marks — visible only in draw mode, never exported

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
    char path_input[1024] = {};   // manual path entry for files/folders

    // Multi-image selection for batch operations
    std::vector<bool> img_selected;

    // Folder group ordering (display names of groups, ordered by user)
    std::vector<std::string> folder_order;   // ordered list of group keys
    std::map<std::string,bool> folder_open;  // collapsed state per group key

    // Video export settings (match index.html renderer)
    float export_fps      = 24.0f;
    int   export_mode     = 2;   // 0=dots only, 1=images only, 2=combined
    float export_pt_size  = 1.0f;
    float export_opacity  = 1.00f;
    float export_border   = 0.0f;
    bool  export_circle   = true;
    float export_bg_r     = 0.0f;
    float export_bg_g     = 0.0f;
    float export_bg_b     = 0.0f;
    float export_progress = 0.0f;
    std::string export_status;
    // Playback (export timeline)
    bool  export_playing  = false;
    bool  export_loop     = true;
    bool  export_preview_on = true;  // show live preview panel
    double export_last_tick = 0.0;
    int   export_cur_frame  = 0;     // independent frame cursor for export panel
    // ffmpeg path (user-configurable)
    char ffmpeg_path[512] = {};      // empty = auto-detect
    std::string ffmpeg_resolved;     // cached result of find_ffmpeg()

    // Auto Place Mode (replaces Live Preview)
    bool  auto_place_mode  = false;
    int   last_preview_hash = 0;

    // Auto Zoom: when ON, shows image at actual 100% size; when OFF (default), fits to canvas
    bool  auto_zoom        = true;

    // Preview texture (persists across frames — destroyed after RenderPresent)
    SDL_Texture* preview_tex   = nullptr;
    int          preview_tex_w = 0;
    int          preview_tex_h = 0;

    // Shift-click range selection
    int last_clicked_img = -1;

    // Clipboard (cut/copy images)
    struct ClipEntry { fs::path path; std::string display_name; std::string folder_group;
                       std::vector<AnnotPoint> pts; int w=0, h=0; };
    std::vector<ClipEntry> clipboard;
    bool                   clipboard_cut = false;  // true=cut, false=copy

    // Onion skin / ghost frames — layer compositing effect
    bool  onion_skin      = false;
    int   onion_before    = 2;    // how many previous frames to ghost
    int   onion_after     = 1;    // how many future frames to ghost
    float onion_opacity   = 0.25f;

    // Loading progress (atomic for thread safety)
    std::atomic<float> load_progress{0.0f};
    std::string        load_status;

    // Root folder for structure-preserving imports
    std::string import_root;

    // ── Fleet Management (Drone Light Show Constraints) ──────────────────────
    float max_speed_px    = 50.0f;  // max movement per frame in image-pixels
    float min_separation  = 6.0f;   // minimum distance between drones in pixels
    bool  show_drone_ids  = false;
    bool  show_trajectories = false;
    bool  fleet_solved    = false;
    float solve_max_dist  = 0.0f;
    float solve_avg_dist  = 0.0f;

    // ── 3D Mapping (2D pixels → real-world coordinates) ──────────────────────
    float show_width_m    = 100.0f;  // physical width of the show in meters
    float show_altitude_m = 50.0f;   // altitude above ground in meters
    // Derived: meters_per_pixel = show_width_m / image_width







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
    float outline_boost      = 4.0f;   // weight × for dark outline pixels
    float bg_touch_boost     = 1.4f;   // weight × for pixels touching background
    float grad_weight_scale  = 40.0f;  // edge weight = 1 + grad/this
    float poisson_density    = 0.72f;  // min_dist = sqrt(content/N) × this
    float fill_sat_base      = 0.3f;   // fill weight = base + sat × (1-base)
    // Smart Mode
    bool smart_mode          = true;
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
    // (anim_dialog_open removed — animation loaded via Images panel)
    std::string              pipeline_log;   // last log lines
};

// ── Auto-detect ffmpeg ────────────────────────────────────────────────────────
static std::string find_ffmpeg(App& app) {
    if (!app.ffmpeg_resolved.empty()) return app.ffmpeg_resolved;
    if (app.ffmpeg_path[0]) {
        app.ffmpeg_resolved = app.ffmpeg_path;
        return app.ffmpeg_resolved;
    }
#ifdef __linux__
    FILE* fp = popen("which ffmpeg 2>/dev/null", "r");
    if (fp) {
        char buf[512] = {};
        if (fgets(buf, sizeof(buf), fp)) {
            std::string s(buf);
            while (!s.empty() && (s.back()=='\n'||s.back()=='\r')) s.pop_back();
            if (!s.empty()) { pclose(fp); app.ffmpeg_resolved = s; return s; }
        }
        pclose(fp);
    }
#endif
    const char* candidates[] = {
        "ffmpeg", "/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg",
        "ffmpeg.exe", "/mnt/c/ffmpeg/bin/ffmpeg.exe", nullptr
    };
    for (int i = 0; candidates[i]; ++i) {
        std::string test = std::string(candidates[i]) + " -version > /dev/null 2>&1";
#ifdef _WIN32
        test = std::string(candidates[i]) + " -version > NUL 2>&1";
#endif
        if (system(test.c_str()) == 0) {
            app.ffmpeg_resolved = candidates[i];
            return app.ffmpeg_resolved;
        }
    }
    return "";
}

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

// ── File Dialog Callbacks (used on non-Linux platforms) ──────────────────────
#ifndef __linux__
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
#endif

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

static bool is_video_ext(const fs::path& p) {
    std::string e = p.extension().string();
    for (char& c : e) c = (char)tolower((unsigned char)c);
    return e==".mp4"||e==".avi"||e==".mov"||e==".mkv"||e==".webm";
}

static bool is_anim_ext(const fs::path& p) {
    std::string e = p.extension().string();
    for (char& c : e) c = (char)tolower((unsigned char)c);
    return e==".gif"||is_video_ext(p);
}

// Recursively collect all image and video/gif files under a directory,
// preserving the folder structure as nested folder groups.
static void add_images_from_folder(App& app, const std::string& folder) {
    std::error_code ec;
    fs::path root(folder);
    std::string root_name = root.filename().string();
    if (root_name.empty()) root_name = root.string();
    {
        std::lock_guard<std::mutex> lk(app.dialog_mtx);
        app.import_root = folder;
    }
    // Count files first for progress
    int total_files = 0;
    for (auto& entry : fs::recursive_directory_iterator(folder,
                            fs::directory_options::skip_permission_denied, ec))
        if (entry.is_regular_file(ec) &&
            (is_image_ext(entry.path()) || is_anim_ext(entry.path())))
            ++total_files;

    int processed = 0;
    ec.clear();
    for (auto& entry : fs::recursive_directory_iterator(folder,
                            fs::directory_options::skip_permission_denied, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (!is_image_ext(entry.path()) && !is_anim_ext(entry.path())) continue;

        // Skip files inside render output folders (coordlabeler_anim, *_dots_*, *_images_*, *_combined_*)
        std::string parent_name = entry.path().parent_path().filename().string();
        if (parent_name == "coordlabeler_anim"
            || parent_name.find("_dots_") != std::string::npos
            || parent_name.find("_images_") != std::string::npos
            || parent_name.find("_combined_") != std::string::npos)
            continue;

        // Build folder group from relative path: root_name/sub1/sub2
        fs::path rel = fs::relative(entry.path().parent_path(), root.parent_path(), ec);
        std::string group = rel.string();
        // Normalize separators
        for (char& ch : group) if (ch == '\\') ch = '/';
        if (group.empty() || group == ".") group = root_name;

        {
            std::lock_guard<std::mutex> lk(app.dialog_mtx);
            app.pending_files.push_back(entry.path().string());
        }
        ++processed;
        if (total_files > 0)
            app.load_progress.store((float)processed / total_files);
    }
    app.load_progress.store(0.0f);
}

// Forward declaration — kept in case CSV auto-load is re-enabled
// static void load_points_from_csv(App& app, ImageEntry& entry);

static void add_image(App& app, const std::string& path_str) {
    fs::path p(path_str);
    if (!is_image_ext(p)) return;
    // Deduplicate
    for (const auto& img : app.images)
        if (img.path == p) return;

    ImageEntry entry;
    entry.path = p;
    // For display: if image came from a subfolder scan, prefix parent folder name
    // We detect this by checking if path has a parent beyond base_path
    // The display_name is stored separately; path stays full for CSV matching

    entry.tex  = load_texture(app.renderer, path_str.c_str(), &entry.w, &entry.h, entry.pixels);
    if (!entry.tex) { SDL_Log("Failed to load: %s", path_str.c_str()); return; }

    // Build display_name: if path is inside a known folder prefix, show folder/file
    {
        std::string fname = p.filename().string();
        fs::path parent   = p.parent_path();
        std::string pname = parent.filename().string();
        // Use "folder/file" if parent is not the base_path itself
        std::string base_norm = fs::path(app.base_path).string();
        if (!pname.empty() && parent.string() != base_norm)
            entry.display_name = pname + "/" + fname;
        else
            entry.display_name = fname;
    }





    // Register folder group — use immediate parent folder name
    {
        std::string gkey = p.parent_path().filename().string();
        if (gkey.empty()) gkey = "(root)";
        entry.folder_group = gkey;
        // Add to folder_order if not already present
        bool found = false;
        for (auto& g : app.folder_order) if (g == gkey) { found=true; break; }
        if (!found) app.folder_order.push_back(gkey);
        if (app.folder_open.find(gkey) == app.folder_open.end())
            app.folder_open[gkey] = false; // collapsed by default
    }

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
    app.cur = (app.images.empty()) ? -1 : std::clamp(app.cur, 0, (int)app.images.size()-1);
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
    if (app.auto_zoom) {
        // Fit to canvas
        float sx = app.canvas_size.x / (float)img.w;
        float sy = app.canvas_size.y / (float)img.h;
        app.zoom = std::min(sx, sy) * 0.94f;
    } else {
        // Actual 100% size
        app.zoom = 1.0f;
    }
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
static void export_csv(App& app) {
    fs::path stem(app.export_stem);
    std::string path;
    if (stem.is_absolute()) {
        path = stem.string() + ".csv";
    } else {
        std::string dir = (app.export_dir[0] != '\0') ? app.export_dir : app.base_path;
        path = (fs::path(dir) / stem).string() + ".csv";
    }

    // Determine which images to export: selected, or all if none selected
    int sel_count = 0;
    for (bool s : app.img_selected) if (s) ++sel_count;
    bool export_all = (sel_count == 0);

    std::ofstream f(path, std::ios::trunc);
    if (!f) {
        app.pipeline_log = "Cannot write: " + path;
        SDL_Log("Cannot write %s", path.c_str());
        return;
    }

    int total_pts = 0;
    f << "file,width,height,drone_id,x,y,led,class,r,g,b\n";

    for (int idx = 0; idx < (int)app.images.size(); ++idx) {
        if (!export_all && (idx >= (int)app.img_selected.size() || !app.img_selected[idx]))
            continue;
        const auto& img = app.images[idx];
        std::string fname = img.display_name.empty()
            ? img.path.filename().string() : img.display_name;
        for (const auto& pt : img.pts) {
            std::string cls = pt.class_id < (int)app.classes.size()
                ? app.classes[pt.class_id].name : "unknown";
            uint8_t r=(pt.color>>0)&0xFF, g=(pt.color>>8)&0xFF, b=(pt.color>>16)&0xFF;
            f << fname << ','
              << img.w << ',' << img.h << ','
              << pt.drone_id << ','
              << pt.x  << ',' << pt.y << ','
              << (pt.led_on ? 1 : 0) << ','
              << cls   << ','
              << (int)r << ',' << (int)g << ',' << (int)b << '\n';
            ++total_pts;
        }
    }
    app.pipeline_log = "Saved: " + path + " (" + std::to_string(total_pts) + " pts)";
    SDL_Log("Exported CSV → %s (%d pts)", path.c_str(), total_pts);
}

// Forward declaration — defined after video export helpers
static std::vector<int> get_export_frames(const App& app);

// ── Waypoint Export (for drone controllers) ──────────────────────────────────
// Exports per-drone flight paths with physical coordinates and timestamps.
// Format: drone_id,frame,time_s,x_m,y_m,z_m,led_on,r,g,b
static void export_waypoints(App& app) {
    std::string dir = (app.export_dir[0] != '\0') ? app.export_dir : app.base_path;
    std::string path = (fs::path(dir) / (std::string(app.export_stem) + "_waypoints.csv")).string();

    auto frames = get_export_frames(app);
    if (frames.empty()) { app.pipeline_log = "No frames to export"; return; }

    // Compute scale
    float img_w = frames[0] < (int)app.images.size() ? (float)app.images[frames[0]].w : 1.f;
    float mpp = app.show_width_m / std::max(img_w, 1.f); // meters per pixel
    float fps = app.export_fps;

    std::ofstream f(path, std::ios::trunc);
    if (!f) { app.pipeline_log = "Cannot write: " + path; return; }

    f << "drone_id,frame,time_s,x_m,y_m,z_m,led_on,r,g,b\n";
    int total = 0;
    for (int fi = 0; fi < (int)frames.size(); ++fi) {
        int ii = frames[fi];
        if (ii < 0 || ii >= (int)app.images.size()) continue;
        const auto& img = app.images[ii];
        float t = (float)fi / fps;
        for (const auto& pt : img.pts) {
            uint8_t r=(pt.color>>0)&0xFF, g=(pt.color>>8)&0xFF, b=(pt.color>>16)&0xFF;
            // Map pixel coords to meters: x → right, y → up (inverted from screen)
            float x_m = pt.x * mpp;
            float y_m = (img.h - pt.y) * mpp; // flip Y for real-world (up = positive)
            f << pt.drone_id << ',' << fi << ','
              << std::fixed << std::setprecision(3) << t << ','
              << std::setprecision(4) << x_m << ',' << y_m << ','
              << app.show_altitude_m << ','
              << (pt.led_on ? 1 : 0) << ','
              << (int)r << ',' << (int)g << ',' << (int)b << '\n';
            ++total;
        }
    }
    app.pipeline_log = "Saved: " + path + " (" + std::to_string(total) + " waypoints)";
    SDL_Log("Exported waypoints → %s", path.c_str());
}


// ── CSV import: load points for one image from the CSV (if it exists) ─────────

// Available for manual CSV load-on-open if needed; not called automatically.
[[maybe_unused]]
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
// Supports both old format (file,w,h,x,y,class,r,g,b) and
// new fleet format (file,w,h,drone_id,x,y,led,class,r,g,b)
static void apply_csv_to_images(App& app, const std::string& csv_path) {
    std::ifstream in(csv_path);
    if (!in) { SDL_Log("Cannot open CSV: %s", csv_path.c_str()); return; }

    std::string header_line;
    std::getline(in, header_line);
    // Detect format by checking if header contains "drone_id"
    bool new_format = (header_line.find("drone_id") != std::string::npos);

    std::string line;
    int total = 0;

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto fields = csv_split(line);

        float x = 0, y = 0;
        int drone_id = -1;
        bool led_on = true;
        std::string row_file, cls_name;

        if (new_format && fields.size() >= 11) {
            // file,w,h,drone_id,x,y,led,class,r,g,b
            row_file = fields[0];
            try { drone_id = std::stoi(fields[3]); } catch (...) {}
            try { x = std::stof(fields[4]); y = std::stof(fields[5]); } catch (...) { continue; }
            led_on = (fields[6] != "0");
            cls_name = fields[7];
        } else if (fields.size() >= 6) {
            // file,w,h,x,y,class,r,g,b (old format)
            row_file = fields[0];
            try { x = std::stof(fields[3]); y = std::stof(fields[4]); } catch (...) { continue; }
            cls_name = fields[5];
        } else {
            continue;
        }

        // Find matching image
        ImageEntry* target_img = nullptr;
        for (auto& img : app.images) {
            std::string dn = img.display_name.empty()
                ? img.path.filename().string() : img.display_name;
            if (dn == row_file) { target_img = &img; break; }
        }
        if (!target_img) continue;

        // Find or register class
        int cls_id = 0; bool found = false;
        for (int i = 0; i < (int)app.classes.size(); ++i)
            if (app.classes[i].name == cls_name) { cls_id = i; found = true; break; }
        if (!found) { cls_id = (int)app.classes.size(); app.classes.push_back({cls_name, true}); }

        AnnotPoint pt;
        pt.x = x; pt.y = y;
        pt.class_id = cls_id;
        pt.drone_id = drone_id;
        pt.led_on = led_on;
        target_img->pts.push_back(pt);
        ++total;
    }

    // Resample colors for all affected images
    for (auto& img : app.images) resample_point_colors(img);
    app.pipeline_log = "Loaded: " + csv_path + " (" + std::to_string(total) + " pts)";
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
    float s_outline_boost = 3.5f + outline_pct * 4.5f;   // 3.5 – 8.0
    float s_dark_thresh   = 90.0f - color_score * 25.0f; // 65 – 90
    float s_grad_thresh   = 20.0f + grad_norm * 30.0f;   // 20 – 50
    float s_poisson       = 0.65f + perim_density*0.25f; // 0.65 – 0.90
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

// Forward declaration — auto_place_drones_for is defined after the fleet engine
static void auto_place_drones_for(App& app, int img_idx);

// ── Fleet Assignment Engine ──────────────────────────────────────────────────
// Architecture: REFERENCE-FRAME TRACKING
//
// Instead of independently placing drones on every frame, we:
//   1. Place drones on frame 0 (the reference formation)
//   2. For each subsequent frame, TRACK each drone's position by matching
//      local image content — drones follow the shape, not re-randomize
//   3. If shape hasn't changed, drones don't move (temporal consistency)
//   4. Corners always get a drone (critical point locking)
//   5. Speed violations → drone stays put and goes dark (pre-staging)
//   6. Minimum separation enforced between all drones
//   7. New regions get drones from nearby standby (dark) positions
//
// This produces the stable, professional drone show behavior where the
// formation feels "solid" — no flickering, no random reshuffling.

// ── Harris corner detection ─────────────────────────────────────────────────
static std::vector<std::pair<float,float>> detect_corners(const ImageEntry& img, int max_corners = 40) {
    int w = img.w, h = img.h;
    const uint8_t* raw = img.pixels.data();
    if (img.pixels.empty() || w < 8 || h < 8) return {};

    // Luminance
    auto lum = [&](int x, int y) -> float {
        if (x<0||y<0||x>=w||y>=h) return 0.f;
        int j = (y*w+x)*4;
        return 0.299f*raw[j] + 0.587f*raw[j+1] + 0.114f*raw[j+2];
    };

    // Harris corner response with 3x3 Sobel + 5x5 window
    std::vector<float> resp(w*h, 0.f);
    for (int y = 3; y < h-3; ++y) {
        for (int x = 3; x < w-3; ++x) {
            float gx = lum(x+1,y) - lum(x-1,y);
            float gy = lum(x,y+1) - lum(x,y-1);
            float sxx=0, syy=0, sxy=0;
            for (int dy=-2; dy<=2; ++dy)
                for (int dx=-2; dx<=2; ++dx) {
                    float gx2 = lum(x+dx+1,y+dy) - lum(x+dx-1,y+dy);
                    float gy2 = lum(x+dx,y+dy+1) - lum(x+dx,y+dy-1);
                    sxx += gx2*gx2; syy += gy2*gy2; sxy += gx2*gy2;
                }
            (void)gx; (void)gy;
            resp[y*w+x] = sxx*syy - sxy*sxy - 0.04f*(sxx+syy)*(sxx+syy);
        }
    }

    float max_r = *std::max_element(resp.begin(), resp.end());
    float thresh = std::max(max_r * 0.01f, 1.0f);

    struct Corner { float x, y, r; };
    std::vector<Corner> corners;
    for (int y = 4; y < h-4; ++y)
        for (int x = 4; x < w-4; ++x) {
            float rv = resp[y*w+x];
            if (rv < thresh) continue;
            bool is_max = true;
            for (int dy=-1; dy<=1 && is_max; ++dy)
                for (int dx=-1; dx<=1 && is_max; ++dx)
                    if ((dx||dy) && resp[(y+dy)*w+(x+dx)] >= rv)
                        is_max = false;
            if (is_max) corners.push_back({(float)x, (float)y, rv});
        }

    std::sort(corners.begin(), corners.end(),
        [](const Corner& a, const Corner& b) { return a.r > b.r; });
    int keep = std::min(max_corners, (int)corners.size());
    std::vector<std::pair<float,float>> result;
    for (int i = 0; i < keep; ++i)
        result.push_back({corners[i].x, corners[i].y});
    return result;
}

// Check if a pixel is "content" (not background — not white, not transparent)
static bool is_content_pixel(const ImageEntry& img, int x, int y,
                              float bg_thresh = 230.f)
{
    if (x<0||y<0||x>=img.w||y>=img.h) return false;
    int i = (y*img.w+x)*4;
    const uint8_t* p = img.pixels.data() + i;
    if (p[3] < 20) return false;  // transparent
    if (p[0] > bg_thresh && p[1] > bg_thresh && p[2] > bg_thresh) return false; // white bg
    return true;
}

// ── Enforce minimum separation between drones ───────────────────────────────
static void enforce_min_separation(std::vector<AnnotPoint>& pts, float min_dist) {
    if (min_dist <= 0.f) return;
    float min_d2 = min_dist * min_dist;
    // Simple iterative push-apart (3 passes)
    for (int pass = 0; pass < 3; ++pass) {
        for (int i = 0; i < (int)pts.size(); ++i) {
            if (!pts[i].led_on) continue;
            for (int j = i+1; j < (int)pts.size(); ++j) {
                if (!pts[j].led_on) continue;
                float dx = pts[j].x - pts[i].x;
                float dy = pts[j].y - pts[i].y;
                float d2 = dx*dx + dy*dy;
                if (d2 < min_d2 && d2 > 0.01f) {
                    float d = sqrtf(d2);
                    float push = (min_dist - d) * 0.5f;
                    float nx = dx/d, ny = dy/d;
                    pts[i].x -= nx*push;
                    pts[i].y -= ny*push;
                    pts[j].x += nx*push;
                    pts[j].y += ny*push;
                }
            }
        }
    }
}

// ── Compute center of mass of content pixels ────────────────────────────────
static std::pair<float,float> content_center_of_mass(const ImageEntry& img, float bg_thresh=230.f) {
    if (img.pixels.empty()) return {img.w*0.5f, img.h*0.5f};
    double sx=0, sy=0; int count=0;
    const uint8_t* raw = img.pixels.data();
    for (int y = 0; y < img.h; y += 2)
        for (int x = 0; x < img.w; x += 2) {
            int i = (y*img.w+x)*4;
            if (raw[i+3] < 20) continue;
            if (raw[i]>bg_thresh && raw[i+1]>bg_thresh && raw[i+2]>bg_thresh) continue;
            sx += x; sy += y; ++count;
        }
    return count > 0 ? std::make_pair((float)(sx/count), (float)(sy/count))
                     : std::make_pair(img.w*0.5f, img.h*0.5f);
}

// ── Place standby drones around image perimeter (evenly spaced) ─────────────
static void place_standby_perimeter(std::vector<AnnotPoint>& pts, int need,
                                      int w, int h, int active_cls)
{
    if (need <= 0) return;
    float perim = 2.f*(w + h);
    float step = perim / (float)need;
    for (int k = 0; k < need; ++k) {
        float along = step * k;
        float px, py;
        if (along < w)               { px = along;        py = 0; }
        else if (along < w + h)      { px = (float)(w-1); py = along - w; }
        else if (along < 2*w + h)    { px = (float)(w-1) - (along - w - h); py = (float)(h-1); }
        else                          { px = 0;            py = (float)(h-1) - (along - 2*w - h); }
        px = std::clamp(px, 3.f, (float)(w-4));
        py = std::clamp(py, 3.f, (float)(h-4));
        AnnotPoint sp;
        sp.x = px; sp.y = py;
        sp.class_id = active_cls;
        sp.led_on = false;
        sp.color = IM_COL32(0,0,0,0);
        sp.drone_id = -1;
        pts.push_back(sp);
    }
}

// ── Solve Fleet: Stability-First Approach ───────────────────────────────────
// Philosophy: DON'T MOVE UNLESS YOU HAVE TO.
//
// Real drone shows work this way: drones hold position. They only move when
// the formation changes. On a character like Ghastly whose body barely moves
// frame-to-frame, the drones should be LOCKED in place.
//
// Algorithm:
//   1. Auto-place frame 0 → reference formation
//   2. For each subsequent frame:
//      a. Copy ALL drone positions from previous frame (start identical)
//      b. Compute global translation (center-of-mass shift of content)
//      c. Apply global shift to all drones as a rigid body
//      d. For each active drone: is there content at my position? YES → STAY. NO:
//         - Search in expanding circle for nearest content pixel → slide there
//         - If no content within max_speed → go standby (dark)
//      e. For uncovered corners: activate nearest standby drone
//      f. Enforce minimum separation
//
// NO local patch matching. NO SAD. NO random wandering.
// Drones are spatially locked unless the content boundary moves past them.

// Slide a drone to the nearest content pixel within a search radius.
// Returns true if content was found, false if drone should go standby.
static bool slide_to_nearest_content(const ImageEntry& img, float& px, float& py,
                                       float max_radius, float bg_thresh)
{
    // Already on content?
    if (is_content_pixel(img, (int)roundf(px), (int)roundf(py), bg_thresh))
        return true;

    // Search in expanding rings
    for (int r = 1; r <= (int)ceilf(max_radius); ++r) {
        float best_d = 1e9f;
        float best_x = px, best_y = py;
        bool found = false;
        for (int dy = -r; dy <= r; ++dy) {
            for (int dx = -r; dx <= r; ++dx) {
                if (std::abs(dx) != r && std::abs(dy) != r) continue; // only ring edge
                int nx = (int)roundf(px) + dx;
                int ny = (int)roundf(py) + dy;
                if (!is_content_pixel(img, nx, ny, bg_thresh)) continue;
                float d = sqrtf((float)(dx*dx + dy*dy));
                if (d < best_d) { best_d = d; best_x = (float)nx; best_y = (float)ny; found = true; }
            }
        }
        if (found) { px = best_x; py = best_y; return true; }
    }
    return false; // no content within radius → standby
}

static void solve_fleet(App& app) {
    auto frames = get_export_frames(app);
    if (frames.empty()) { app.pipeline_log = "No frames to solve"; return; }

    int N = app.dist_perimeter_n;
    float max_spd = app.max_speed_px;
    float min_sep = app.min_separation;

    // ── Step 0: Auto-place frame 0 if empty ─────────────────────────────────
    {
        auto& f0 = app.images[frames[0]];
        if (f0.pts.empty()) {
            app.last_complexity = -1.f;
            auto_place_drones_for(app, frames[0]);
        }
        if (f0.pts.empty()) {
            app.pipeline_log = "Frame 0 has no content"; return;
        }
    }

    // ── Step 1: Detect corners on all frames ────────────────────────────────
    std::vector<std::vector<std::pair<float,float>>> all_corners(frames.size());
    for (int fi = 0; fi < (int)frames.size(); ++fi)
        all_corners[fi] = detect_corners(app.images[frames[fi]], std::min(N/4, 40));

    // ── Step 2: Center of mass for all frames ───────────────────────────────
    std::vector<std::pair<float,float>> all_com(frames.size());
    for (int fi = 0; fi < (int)frames.size(); ++fi)
        all_com[fi] = content_center_of_mass(app.images[frames[fi]], app.bg_white_thresh);

    // ── Step 3: Inject corner drones on frame 0 ─────────────────────────────
    {
        auto& f0 = app.images[frames[0]];
        for (auto& [cx,cy] : all_corners[0]) {
            bool near = false;
            for (auto& pt : f0.pts) {
                if (!pt.led_on) continue;
                float dx = pt.x-cx, dy = pt.y-cy;
                if (sqrtf(dx*dx+dy*dy) < 12.f) { near=true; break; }
            }
            if (!near && (int)f0.pts.size() < N) {
                AnnotPoint cp; cp.x=cx; cp.y=cy;
                cp.class_id=app.active_cls; cp.led_on=true;
                f0.pts.push_back(cp);
            }
        }
        resample_point_colors(f0);
    }

    // ── Step 4: Pad frame 0 with perimeter standby ──────────────────────────
    {
        auto& f0 = app.images[frames[0]];
        while ((int)f0.pts.size() > N) f0.pts.pop_back();
        int need = N - (int)f0.pts.size();
        place_standby_perimeter(f0.pts, need, f0.w, f0.h, app.active_cls);
        for (int i = 0; i < (int)f0.pts.size(); ++i)
            f0.pts[i].drone_id = i;
    }

    // ── Step 5: Propagate through all frames ────────────────────────────────
    float total_dist = 0.f, max_dist = 0.f;
    int total_moves = 0, total_standby = 0, total_activated = 0;

    for (int fi = 1; fi < (int)frames.size(); ++fi) {
        const auto& prev_img = app.images[frames[fi-1]];
        auto& curr_img = app.images[frames[fi]];

        // Start with EXACT copy of previous frame
        curr_img.pts = prev_img.pts;

        // Global translation
        float gdx = all_com[fi].first  - all_com[fi-1].first;
        float gdy = all_com[fi].second - all_com[fi-1].second;
        float gd = sqrtf(gdx*gdx + gdy*gdy);
        bool has_shift = (gd > 1.5f); // only apply if meaningful
        if (gd > max_spd) { float r = max_spd/gd; gdx*=r; gdy*=r; }

        // Apply global shift to ALL drones (rigid body motion)
        if (has_shift) {
            for (auto& d : curr_img.pts) {
                d.x += gdx; d.y += gdy;
                d.x = std::clamp(d.x, 1.f, (float)(curr_img.w-2));
                d.y = std::clamp(d.y, 1.f, (float)(curr_img.h-2));
            }
        }

        // For each active drone: check if still on content
        for (auto& drone : curr_img.pts) {
            if (!drone.led_on) continue;

            float orig_x = drone.x, orig_y = drone.y;
            bool ok = slide_to_nearest_content(curr_img, drone.x, drone.y,
                                                 max_spd * 0.5f, app.bg_white_thresh);
            if (!ok) {
                // Content gone, no nearby content → standby
                drone.led_on = false;
                drone.color = IM_COL32(0,0,0,0);
                ++total_standby;
            } else {
                float dx = drone.x - orig_x, dy = drone.y - orig_y;
                float d = sqrtf(dx*dx + dy*dy);
                if (d > 0.5f) { total_dist += d; ++total_moves; }
                if (d > max_dist) max_dist = d;
            }
        }

        // Activate standby drones for uncovered corners on THIS frame
        for (auto& [cx,cy] : all_corners[fi]) {
            if (!is_content_pixel(curr_img, (int)cx, (int)cy, app.bg_white_thresh))
                continue;
            bool covered = false;
            for (auto& d : curr_img.pts) {
                if (!d.led_on) continue;
                float dx = d.x-cx, dy = d.y-cy;
                if (sqrtf(dx*dx+dy*dy) < 14.f) { covered=true; break; }
            }
            if (covered) continue;

            // Find closest standby drone
            float best = 1e9f; int best_i = -1;
            for (int i = 0; i < (int)curr_img.pts.size(); ++i) {
                if (curr_img.pts[i].led_on) continue;
                float dx = curr_img.pts[i].x - cx, dy = curr_img.pts[i].y - cy;
                float d = sqrtf(dx*dx+dy*dy);
                if (d < best) { best=d; best_i=i; }
            }
            if (best_i >= 0) {
                auto& sd = curr_img.pts[best_i];
                float dx = cx-sd.x, dy = cy-sd.y, dd = sqrtf(dx*dx+dy*dy);
                if (dd <= max_spd) { sd.x=cx; sd.y=cy; sd.led_on=true; ++total_activated; }
                else { float r=max_spd/dd; sd.x+=dx*r; sd.y+=dy*r; } // move toward, stay dark
            }
        }

        // Pre-position standby toward NEXT frame's needs
        if (fi + 1 < (int)frames.size()) {
            for (auto& [cx,cy] : all_corners[fi+1]) {
                bool covered = false;
                for (auto& d : curr_img.pts) {
                    if (!d.led_on) continue;
                    float dx=d.x-cx,dy=d.y-cy;
                    if (sqrtf(dx*dx+dy*dy)<15.f) {covered=true;break;}
                }
                if (covered) continue;
                float best=1e9f; int best_i=-1;
                for (int i=0;i<(int)curr_img.pts.size();++i) {
                    if (curr_img.pts[i].led_on) continue;
                    float dx=curr_img.pts[i].x-cx,dy=curr_img.pts[i].y-cy;
                    float d=sqrtf(dx*dx+dy*dy);
                    if (d<best){best=d;best_i=i;}
                }
                if (best_i>=0) {
                    auto& sd=curr_img.pts[best_i];
                    float dx=cx-sd.x,dy=cy-sd.y,dd=sqrtf(dx*dx+dy*dy);
                    if (dd>1.f) { float r=std::min(max_spd/dd,1.f); sd.x+=dx*r; sd.y+=dy*r; }
                }
            }
        }

        enforce_min_separation(curr_img.pts, min_sep);
        resample_point_colors(curr_img);
        for (auto& d : curr_img.pts) if (!d.led_on) d.color = IM_COL32(0,0,0,0);
        app.export_progress = (float)fi / (float)frames.size();
    }

    app.export_progress = 0.f;
    app.solve_max_dist = max_dist;
    app.solve_avg_dist = total_moves > 0 ? total_dist / total_moves : 0.f;
    app.fleet_solved = true;
    char log[400];
    snprintf(log, sizeof(log),
        "Fleet solved: %d frames, %d drones\n"
        "Avg: %.1fpx  Max: %.1fpx\n"
        "Standby: %d  Activated: %d",
        (int)frames.size(), N, app.solve_avg_dist, app.solve_max_dist,
        total_standby, total_activated);
    app.pipeline_log = log; SDL_Log("%s", log);
}

// ── Unified "Process All Frames" ────────────────────────────────────────────
static void process_all_frames(App& app) {
    auto frames = get_export_frames(app);
    if (frames.empty()) { app.pipeline_log = "No frames loaded"; return; }
    app.last_complexity = -1.f;
    auto_place_drones_for(app, frames[0]);
    for (int fi = 1; fi < (int)frames.size(); ++fi)
        app.images[frames[fi]].pts.clear();
    solve_fleet(app);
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

    // Clear existing points before placing new ones
    img.pts.clear();
    app.selected_pt = -1;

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
    // Fill drones only when explicitly enabled via checkbox
    bool  do_fill = app.auto_infill;
    int   fill_p  = app.fill_pct;
    int   N       = app.dist_perimeter_n;

    const int      w   = img.w;
    const int      h   = img.h;
    const uint8_t* raw = img.pixels.data();

    // Border margin: exclude pixels within this many pixels of the image edge
    int border_margin = std::max(2, (int)(std::min(w, h) * 0.02f));

    auto is_bg_px = [&](int x, int y) -> bool {
        if (x<0||y<0||x>=w||y>=h) return true;
        int i=(y*w+x)*4;
        return raw[i+3]<10||(raw[i]>bg_wt&&raw[i+1]>bg_wt&&raw[i+2]>bg_wt);
    };

    auto is_border_px = [&](int x, int y) -> bool {
        return x < border_margin || y < border_margin
            || x >= w - border_margin || y >= h - border_margin;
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
        if (is_border_px(x,y)) continue;  // skip pixels near image edges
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


// ── Animation ────────────────────────────────────────────────────────────────
// Direct C++ approach: load GIF/video frames, run auto_place_drones_for on
// each frame in a background thread, export annotated video via ffmpeg.
// No Python, no subprocess — same smart-mode Poisson placement used for stills.

static std::string make_tmp_dir(const std::string& /*base*/) {
    // Use system temp directory — never pollute the project folder
    std::string dir = (fs::temp_directory_path() / "coordlabeler_tmp").string();
    std::error_code ec;
    fs::create_directories(dir, ec);
    return dir;
}

// Add a single decoded frame as an ImageEntry
static int add_anim_frame(App& app, const std::vector<uint8_t>& pixels,
                           int wf, int hf, int frame_idx, const std::string& label,
                           const std::string& folder_group = "")
{
    ImageEntry entry;
    entry.path         = fs::path(label);
    entry.display_name = label;
    entry.w            = wf; entry.h = hf;
    entry.pixels       = pixels;
    entry.anim_frame_idx = frame_idx;
    // Use provided folder group, or derive from label
    if (!folder_group.empty())
        entry.folder_group = folder_group;
    else {
        entry.folder_group = fs::path(label).parent_path().filename().string();
        if (entry.folder_group.empty()) entry.folder_group = label;
    }
    SDL_Surface* surf = SDL_CreateSurfaceFrom(wf, hf, SDL_PIXELFORMAT_RGBA32,
        const_cast<uint8_t*>(pixels.data()), wf*4);
    entry.tex = surf ? SDL_CreateTextureFromSurface(app.renderer, surf) : nullptr;
    SDL_DestroySurface(surf);
    int idx = (int)app.images.size();
    app.images.push_back(std::move(entry));
    app.img_selected.push_back(false);
    return idx;
}

// Forward declarations — load_gif_animation calls load_sequence_animation
static bool load_sequence_animation(App& app, const std::string& folder,
                                     const std::string& folder_group = "");

static bool load_gif_animation(App& app, const std::string& path) {
    // Derive folder group from source filename (without extension)
    std::string src_name = fs::path(path).stem().string();
    if (src_name.empty()) src_name = "animation";

    // Strategy: try ffmpeg first (handles all animated GIFs correctly including
    // palette, disposal methods, delta frames). Fall back to stb for single frames.
    std::string tmp_root = make_tmp_dir(app.base_path);
    std::string tmp = (fs::path(tmp_root)/"gif_frames").string();
    { std::error_code ec2; fs::create_directories(tmp, ec2); }
    app.anim.tmp_dir = tmp_root;
    std::string np = path;
    for (char& c:np) if(c=='\\') c='/';
    std::string pat = (fs::path(tmp)/"frame_%05d.png").string();
    for (char& c:pat) if(c=='\\') c='/';

    // Try ffmpeg
    std::string ffbin = find_ffmpeg(app);
    if (!ffbin.empty()) {
        std::string cmd = "\""+ffbin+"\" -y -i \""+np+"\" \""+pat+"\" 2>&1";
        int ret = system(cmd.c_str());
        if (ret == 0) {
            // Load frames from extracted PNGs with proper folder group
            std::vector<fs::path> files;
            std::error_code ec;
            for (auto& e : fs::directory_iterator(tmp, ec))
                if (e.is_regular_file(ec) && is_image_ext(e.path()))
                    files.push_back(e.path());
            if (!files.empty()) {
                std::sort(files.begin(), files.end());
                app.anim.source_path = path;
                app.anim.fps = 12.f;
                for (int fi=0; fi<(int)files.size(); ++fi) {
                    int fw=0,fh2=0,fc=0;
                    uint8_t* raw2=stbi_load(files[fi].string().c_str(),&fw,&fh2,&fc,4);
                    if (!raw2) continue;
                    std::vector<uint8_t> px(raw2,raw2+fw*fh2*4);
                    stbi_image_free(raw2);
                    char lbl[128];
                    snprintf(lbl,sizeof(lbl),"%s_frame_%04d",src_name.c_str(),fi);
                    int idx=add_anim_frame(app,px,fw,fh2,fi,lbl,src_name);
                    app.anim.frame_img_idx.push_back(idx);
                    app.anim.frame_status.push_back(0);
                }
                return !app.anim.frame_img_idx.empty();
            }
        }
    }

    // Fallback: stbi animated GIF decode
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)),
                               std::istreambuf_iterator<char>());
    int* delays=nullptr, z=0, w=0, h=0, comp=0;
    uint8_t* raw = stbi_load_gif_from_memory(data.data(),(int)data.size(),
                                              &delays,&w,&h,&z,&comp,4);
    if (!raw) {
        // Single static frame
        comp=0; raw=stbi_load(path.c_str(),&w,&h,&comp,4);
        if (!raw) return false;
        z=1;
    }
    int fh = h;
    app.anim.source_path=path;
    float total_ms=0.0f;
    for (int fi=0;fi<z;++fi) {
        std::vector<uint8_t> fp(raw+fi*w*fh*4, raw+(fi+1)*w*fh*4);
        char lbl[128];
        snprintf(lbl,sizeof(lbl),"%s_frame_%04d",src_name.c_str(),fi);
        int idx=add_anim_frame(app,fp,w,fh,fi,lbl,src_name);
        app.anim.frame_img_idx.push_back(idx);
        app.anim.frame_status.push_back(0);
        if (delays) total_ms+=delays[fi];
    }
    if (delays&&z>0&&total_ms>0) app.anim.fps=1000.f/(total_ms/z);
    stbi_image_free(raw);
    if (delays) stbi_image_free(delays);
    SDL_Log("GIF stb: %d frames %.1f fps", z, app.anim.fps);
    return z>0;
}

static bool load_sequence_animation(App& app, const std::string& folder,
                                     const std::string& folder_group) {
    std::vector<fs::path> files;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(folder, ec))
        if (e.is_regular_file(ec) && is_image_ext(e.path()))
            files.push_back(e.path());
    if (files.empty()) return false;
    std::sort(files.begin(), files.end());
    std::string grp = folder_group.empty()
        ? fs::path(folder).filename().string() : folder_group;
    app.anim.source_path=folder; app.anim.fps=12.f;
    for (int fi=0;fi<(int)files.size();++fi) {
        int fw=0,fh=0,fc=0;
        uint8_t* raw=stbi_load(files[fi].string().c_str(),&fw,&fh,&fc,4);
        if (!raw) continue;
        std::vector<uint8_t> px(raw,raw+fw*fh*4);
        stbi_image_free(raw);
        char lbl[128];
        snprintf(lbl,sizeof(lbl),"%s_frame_%04d",grp.c_str(),fi);
        int idx=add_anim_frame(app,px,fw,fh,fi,lbl,grp);
        app.anim.frame_img_idx.push_back(idx);
        app.anim.frame_status.push_back(0);
    }
    return !app.anim.frame_img_idx.empty();
}

static bool load_video_animation(App& app, const std::string& path) {
    std::string src_name = fs::path(path).stem().string();
    if (src_name.empty()) src_name = "video";
    std::string tmp=make_tmp_dir(app.base_path);
    app.anim.tmp_dir=tmp;
    std::string np=path;
    for (char& c:np) if(c=='\\') c='/';
    std::string pat=(fs::path(tmp)/"frame_%05d.png").string();
    for (char& c:pat) if(c=='\\') c='/';
    std::string ffbin = find_ffmpeg(app);
    if (ffbin.empty()) {
        SDL_Log("ffmpeg not found — cannot load video");
        return false;
    }
    std::string cmd="\""+ffbin+"\" -y -i \""+np+"\" -vf fps="+
                    std::to_string((int)app.anim.fps)+" \""+pat+"\" 2>&1";
    SDL_Log("Running: %s", cmd.c_str());
    int ret=system(cmd.c_str());
    if (ret!=0) {
        SDL_Log("ffmpeg failed (code %d)", ret);
        return false;
    }
    bool ok=load_sequence_animation(app,tmp,src_name);
    if (ok) app.anim.source_path=path;
    return ok;
}

static bool load_animation(App& app, const std::string& path) {
    // Clear existing animation frames
    if (app.anim_active) {
        for (int i=(int)app.images.size()-1;i>=0;--i)
            if (app.images[i].anim_frame_idx>=0) remove_image(app,i);
        app.anim={};
        app.anim_active=false;
    }
    app.anim.fps=12.f;

    fs::path p(path);
    std::string ext=p.extension().string();
    for (char& c:ext) c=(char)tolower((unsigned char)c);

    bool ok=false;
    if      (ext==".gif")                               ok=load_gif_animation(app,path);
    else if (ext==".mp4"||ext==".avi"||ext==".mov"||
             ext==".mkv"||ext==".webm")                 ok=load_video_animation(app,path);
    else if (fs::is_directory(p))                       ok=load_sequence_animation(app,path);
    else                                                ok=load_gif_animation(app,path);

    if (ok) {
        app.anim_active=true;
        app.anim.cur_frame=0;
        // Register folder groups for newly added frames
        for (auto& img : app.images) {
            if (!img.folder_group.empty()) {
                bool found=false;
                for (auto& g:app.folder_order) if(g==img.folder_group){found=true;break;}
                if (!found) app.folder_order.push_back(img.folder_group);
                if (app.folder_open.find(img.folder_group)==app.folder_open.end())
                    app.folder_open[img.folder_group]=false;
            }
        }
        if (!app.anim.frame_img_idx.empty()) {
            app.cur=app.anim.frame_img_idx[0];
            app.pending_fit=true;
        }
        SDL_Log("Animation loaded: %d frames", app.anim.total_frames());
    }
    return ok;
}

// Forward declarations (defined after video export helpers below)
static std::vector<int> get_export_frames(const App& app);
static void draw_export_pt(std::vector<uint8_t>& canvas, int W, int H,
                            float px, float py, uint8_t r, uint8_t g, uint8_t b,
                            float pt_size, float opacity, float border, bool circle);
static void render_pts_to_canvas(std::vector<uint8_t>& canvas, const ImageEntry& img,
                                  float pt_size, float opacity, float border, bool circle);

// ── Export preview panel ────────────────────────────────────────────────────
// Renders the current export frame with the current export settings and shows
// it in a separate ImGui window that can be toggled from the export panel.
static void draw_panel_export_preview(App& app) {
    if (!app.export_preview_on) return;
    auto frames = get_export_frames(app);
    if (frames.empty()) return;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0,0));
    bool open = true;
    if (!ImGui::Begin("Export Preview", &open,
        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
        ImGui::PopStyleVar();
        ImGui::End(); return;
    }
    ImGui::PopStyleVar();
    if (!open) { app.export_preview_on = false; ImGui::End(); return; }

    // Clamp frame index
    int fi = std::clamp(app.export_cur_frame, 0, (int)frames.size()-1);
    int ii = frames[fi];
    if (ii < 0 || ii >= (int)app.images.size() || app.images[ii].pixels.empty()) {
        ImGui::TextDisabled("No frame data.");
        ImGui::End(); return;
    }
    const ImageEntry& img = app.images[ii];

    // Build the preview pixels according to export mode
    std::vector<uint8_t> canvas;
    if (app.export_mode == 1) {
        canvas = img.pixels;
    } else if (app.export_mode == 0) {
        canvas.resize(img.w * img.h * 4);
        uint8_t br=(uint8_t)app.export_bg_r,bg=(uint8_t)app.export_bg_g,bb=(uint8_t)app.export_bg_b;
        for (int p=0;p<img.w*img.h;++p){
            canvas[p*4+0]=br;canvas[p*4+1]=bg;canvas[p*4+2]=bb;canvas[p*4+3]=255;
        }
        render_pts_to_canvas(canvas,img,app.export_pt_size,app.export_opacity,app.export_border,app.export_circle);
    } else {
        canvas = img.pixels;
        render_pts_to_canvas(canvas,img,app.export_pt_size,app.export_opacity,app.export_border,app.export_circle);
    }

    // ── Onion-skin: ghost adjacent frames' annotations with fading opacity ───
    // Creates a temporal trail/echo that makes transitions visible and produces
    // a motion-blur effect for drone shows.
    if (app.onion_skin && (app.export_mode == 0 || app.export_mode == 2)) {
        for (int delta = -app.onion_before; delta <= app.onion_after; ++delta) {
            if (delta == 0) continue;  // skip current frame
            int ghost_fi = fi + delta;
            if (ghost_fi < 0 || ghost_fi >= (int)frames.size()) continue;
            int ghost_ii = frames[ghost_fi];
            if (ghost_ii < 0 || ghost_ii >= (int)app.images.size()) continue;
            const auto& ghost_img = app.images[ghost_ii];
            if (ghost_img.pixels.empty() || ghost_img.w != img.w || ghost_img.h != img.h)
                continue;
            // Opacity fades with distance: closest ghost = onion_opacity, farthest = much less
            float dist = (float)std::abs(delta);
            float max_dist = (float)std::max(app.onion_before, app.onion_after);
            float ghost_alpha = app.onion_opacity * (1.0f - (dist - 1.0f) / (max_dist + 0.01f));
            ghost_alpha = std::clamp(ghost_alpha, 0.03f, app.onion_opacity);
            // Tint: past frames blue, future frames orange (Blender convention)
            uint8_t tint_r = delta < 0 ? 80 : 255;
            uint8_t tint_g = delta < 0 ? 140 : 140;
            uint8_t tint_b = delta < 0 ? 255 : 40;
            // Render ghost points with tinted color
            for (const auto& pt : ghost_img.pts) {
                draw_export_pt(canvas, img.w, img.h, pt.x, pt.y,
                    tint_r, tint_g, tint_b,
                    app.export_pt_size * 0.7f, ghost_alpha,
                    0.0f, app.export_circle);
            }
        }
    }

    // Update persistent preview texture (must survive until after RenderPresent)
    if (app.preview_tex && (app.preview_tex_w != img.w || app.preview_tex_h != img.h)) {
        SDL_DestroyTexture(app.preview_tex);
        app.preview_tex = nullptr;
    }
    if (!app.preview_tex) {
        app.preview_tex = SDL_CreateTexture(app.renderer, SDL_PIXELFORMAT_RGBA32,
                                             SDL_TEXTUREACCESS_STREAMING, img.w, img.h);
        app.preview_tex_w = img.w;
        app.preview_tex_h = img.h;
    }
    if (app.preview_tex) {
        SDL_UpdateTexture(app.preview_tex, nullptr, canvas.data(), img.w * 4);
    }

    ImVec2 avail = ImGui::GetContentRegionAvail();
    if (app.preview_tex && avail.x > 0 && avail.y > 0) {
        float scale = std::min(avail.x/(float)img.w, avail.y/(float)img.h);
        float dw = img.w * scale, dh = img.h * scale;
        float ox = (avail.x - dw)*0.5f, oy = (avail.y - dh)*0.5f;
        ImVec2 cp = ImGui::GetCursorScreenPos();
        ImGui::GetWindowDrawList()->AddImage(
            (ImTextureID)(uintptr_t)app.preview_tex,
            ImVec2(cp.x+ox, cp.y+oy),
            ImVec2(cp.x+ox+dw, cp.y+oy+dh));
    }

    // Frame counter HUD overlay
    {
        auto* dl = ImGui::GetWindowDrawList();
        ImVec2 wp = ImGui::GetWindowPos();
        ImVec2 ws = ImGui::GetWindowSize();
        char hud[64];
        float t = (float)fi / app.export_fps;
        int mm=(int)(t/60), ss2=(int)t%60, ff2=(int)((t-(int)t)*app.export_fps);
        snprintf(hud,sizeof(hud),"  %03d / %03d  |  %02d:%02d.%02d  |  %.0f fps",
                 fi+1,(int)frames.size(),mm,ss2,ff2,app.export_fps);
        ImVec2 ts = ImGui::CalcTextSize(hud);
        dl->AddRectFilled(ImVec2(wp.x,wp.y+ws.y-ts.y-8),
                          ImVec2(wp.x+ws.x,wp.y+ws.y),
                          IM_COL32(0,0,0,180));
        dl->AddText(ImVec2(wp.x+4,wp.y+ws.y-ts.y-4),
                    IM_COL32(57,255,20,220), hud);
    }

    ImGui::End();
}

// ── Video export helpers ─────────────────────────────────────────────────────
// Build the list of image indices to export — all images with anim_frame_idx>=0,
// or fall back to all images if none are animation frames.
static std::vector<int> get_export_frames(const App& app) {
    std::vector<int> frames;
    for (int i=0;i<(int)app.images.size();++i)
        if (app.images[i].anim_frame_idx >= 0)
            frames.push_back(i);
    if (frames.empty())
        for (int i=0;i<(int)app.images.size();++i)
            frames.push_back(i);
    return frames;
}

// Same as get_export_frames but filtered to selected images only (or all if none selected)
static std::vector<int> get_selected_export_frames(const App& app) {
    auto all = get_export_frames(app);
    int sel_count = 0;
    for (bool s : app.img_selected) if (s) ++sel_count;
    if (sel_count == 0) return all;  // nothing selected = export all
    std::vector<int> out;
    for (int i : all)
        if (i < (int)app.img_selected.size() && app.img_selected[i])
            out.push_back(i);
    return out;
}

// Write PNG frames to tmp dir then call ffmpeg
static void run_ffmpeg_from_pngs(App& app, const std::string& tmp,
                                  const std::string& pat_prefix, int total,
                                  const std::string& out_path)
{
    auto norm = [](std::string s){ for(char&c:s) if(c=='\\')c='/'; return s; };
    std::string pat  = norm((fs::path(tmp)/pat_prefix).string()) + "_%05d.png";
    std::string outn = norm(out_path);
    std::string ffbin = find_ffmpeg(app);
    if (ffbin.empty()) {
        app.pipeline_log = "ffmpeg not found! Install with: sudo apt install ffmpeg";
        app.export_status = "PNG frames saved to: " + tmp;
        SDL_Log("%s", app.pipeline_log.c_str());
        return;
    }
    std::string cmd = "\"" + ffbin + "\" -y -framerate " +
                      std::to_string((int)app.export_fps) +
                      " -i \"" + pat + "\" -vf \"pad=ceil(iw/2)*2:ceil(ih/2)*2\""
                      " -c:v libx264 -pix_fmt yuv420p \"" +
                      outn + "\" 2>&1";
    SDL_Log("Running: %s", cmd.c_str());
    int ret = system(cmd.c_str());
    if (ret==0) {
        app.pipeline_log = "Saved: " + out_path;
        app.export_status.clear();
    } else {
        app.pipeline_log = "ffmpeg encode failed (code " + std::to_string(ret) + ")";
        app.export_status = "PNG frames saved to: " + tmp;
    }
    SDL_Log("%s", app.pipeline_log.c_str());
}

// ── Per-pixel alpha blend helper ─────────────────────────────────────────────
static void blend_pixel(uint8_t* dst, uint8_t r, uint8_t g, uint8_t b, float alpha) {
    float ia = 1.f - alpha;
    dst[0] = (uint8_t)(r*alpha + dst[0]*ia);
    dst[1] = (uint8_t)(g*alpha + dst[1]*ia);
    dst[2] = (uint8_t)(b*alpha + dst[2]*ia);
    dst[3] = 255;
}

// Draw one annotation point onto a pixel buffer using current export settings
static void draw_export_pt(std::vector<uint8_t>& canvas, int W, int H,
                            float px, float py, uint8_t r, uint8_t g, uint8_t b,
                            float pt_size, float opacity, float border, bool circle)
{
    // Use sub-pixel center for accurate small circles
    float total_r = pt_size + border;
    int brad = (int)ceilf(total_r) + 1;
    int cx0 = (int)floorf(px), cy0 = (int)floorf(py);

    for (int dy = -brad; dy <= brad; ++dy) {
        for (int dx = -brad; dx <= brad; ++dx) {
            int nx = cx0 + dx, ny = cy0 + dy;
            if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;

            // Sub-pixel distance from fractional center to pixel center
            float fdx = (float)nx + 0.5f - px;
            float fdy = (float)ny + 0.5f - py;
            float dist;
            if (circle) {
                dist = sqrtf(fdx * fdx + fdy * fdy);
            } else {
                dist = std::max(fabsf(fdx), fabsf(fdy));
            }

            if (dist > total_r + 0.5f) continue;  // fully outside
            int idx = (ny * W + nx) * 4;

            if (border > 0.f && dist > pt_size) {
                // Border ring — anti-aliased edge
                float edge = std::clamp(total_r + 0.5f - dist, 0.0f, 1.0f);
                blend_pixel(canvas.data() + idx, 255, 255, 255, opacity * 0.7f * edge);
            } else if (dist <= pt_size) {
                // Inner fill — anti-aliased edge at pt_size boundary
                float edge = std::clamp(pt_size + 0.5f - dist, 0.0f, 1.0f);
                blend_pixel(canvas.data() + idx, r, g, b, opacity * edge);
            } else if (border <= 0.f) {
                // No border: just anti-alias the main dot edge
                float edge = std::clamp(pt_size + 0.5f - dist, 0.0f, 1.0f);
                if (edge > 0.f)
                    blend_pixel(canvas.data() + idx, r, g, b, opacity * edge);
            }
        }
    }
}

// Render all pts from an ImageEntry onto a canvas buffer
static void render_pts_to_canvas(std::vector<uint8_t>& canvas, const ImageEntry& img,
                                  float pt_size, float opacity, float border, bool circle)
{
    for (const auto& pt : img.pts) {
        if (!pt.led_on) continue;  // standby drones are completely dark — not rendered
        uint8_t r=(pt.color>>0)&0xFF, g=(pt.color>>8)&0xFF, b=(pt.color>>16)&0xFF;
        draw_export_pt(canvas, img.w, img.h, pt.x, pt.y, r,g,b, pt_size,opacity,border,circle);
    }
}

// Apply onion-skin ghost frames to a canvas
static void apply_onion_skin(App& app, std::vector<uint8_t>& canvas,
                              const std::vector<int>& frames, int fi,
                              int W, int H)
{
    if (!app.onion_skin) return;
    for (int delta = -app.onion_before; delta <= app.onion_after; ++delta) {
        if (delta == 0) continue;
        int ghost_fi = fi + delta;
        if (ghost_fi < 0 || ghost_fi >= (int)frames.size()) continue;
        int ghost_ii = frames[ghost_fi];
        if (ghost_ii < 0 || ghost_ii >= (int)app.images.size()) continue;
        const auto& ghost_img = app.images[ghost_ii];
        if (ghost_img.pts.empty() || ghost_img.w != W || ghost_img.h != H)
            continue;
        float dist = (float)std::abs(delta);
        float max_dist = (float)std::max(app.onion_before, app.onion_after);
        float ghost_alpha = app.onion_opacity * (1.0f - (dist - 1.0f) / (max_dist + 0.01f));
        ghost_alpha = std::clamp(ghost_alpha, 0.03f, app.onion_opacity);
        uint8_t tint_r = delta < 0 ? 80 : 255;
        uint8_t tint_g = delta < 0 ? 140 : 140;
        uint8_t tint_b = delta < 0 ? 255 : 40;
        for (const auto& pt : ghost_img.pts) {
            draw_export_pt(canvas, W, H, pt.x, pt.y,
                tint_r, tint_g, tint_b,
                app.export_pt_size * 0.7f, ghost_alpha,
                0.0f, app.export_circle);
        }
    }
}

// Mode 0: annotation dots only
static void export_video_annotation_only(App& app, const std::string& out_path) {
    auto frames = get_selected_export_frames(app);
    if (frames.empty()) { app.export_status="No frames to export"; return; }
    std::string tmp = make_tmp_dir(app.base_path);
    int total = (int)frames.size();
    uint8_t br=(uint8_t)app.export_bg_r, bg=(uint8_t)app.export_bg_g, bb=(uint8_t)app.export_bg_b;
    for (int fi=0;fi<total;++fi) {
        const ImageEntry& img=app.images[frames[fi]];
        std::vector<uint8_t> canvas(img.w*img.h*4);
        for (int p=0;p<img.w*img.h;++p) {
            canvas[p*4+0]=br; canvas[p*4+1]=bg; canvas[p*4+2]=bb; canvas[p*4+3]=255;
        }
        render_pts_to_canvas(canvas,img,app.export_pt_size,app.export_opacity,app.export_border,app.export_circle);
        apply_onion_skin(app, canvas, frames, fi, img.w, img.h);
        char fn[260]; snprintf(fn,sizeof(fn),"%s/annot_%05d.png",tmp.c_str(),fi);
        stbi_write_png(fn,img.w,img.h,4,canvas.data(),img.w*4);
        app.export_progress = (float)(fi+1)/total;
    }
    run_ffmpeg_from_pngs(app,tmp,"annot",total,out_path);
}

// Mode 1: images only — raw frames
static void export_video_images_only(App& app, const std::string& out_path) {
    auto frames = get_selected_export_frames(app);
    if (frames.empty()) { app.export_status="No frames to export"; return; }
    std::string tmp = make_tmp_dir(app.base_path);
    int total=(int)frames.size();
    for (int fi=0;fi<total;++fi) {
        const ImageEntry& img=app.images[frames[fi]];
        if (img.pixels.empty()) continue;
        char fn[260]; snprintf(fn,sizeof(fn),"%s/frame_%05d.png",tmp.c_str(),fi);
        stbi_write_png(fn,img.w,img.h,4,img.pixels.data(),img.w*4);
        app.export_progress=(float)(fi+1)/total;
    }
    run_ffmpeg_from_pngs(app,tmp,"frame",total,out_path);
}

// Mode 2: combined — image with dots overlay
static void export_video_combined(App& app, const std::string& out_path) {
    auto frames = get_selected_export_frames(app);
    if (frames.empty()) { app.export_status="No frames to export"; return; }
    std::string tmp = make_tmp_dir(app.base_path);
    int total=(int)frames.size();
    for (int fi=0;fi<total;++fi) {
        const ImageEntry& img=app.images[frames[fi]];
        if (img.pixels.empty()) continue;
        std::vector<uint8_t> canvas=img.pixels;
        render_pts_to_canvas(canvas,img,app.export_pt_size,app.export_opacity,app.export_border,app.export_circle);
        apply_onion_skin(app, canvas, frames, fi, img.w, img.h);
        char fn[260]; snprintf(fn,sizeof(fn),"%s/combined_%05d.png",tmp.c_str(),fi);
        stbi_write_png(fn,img.w,img.h,4,canvas.data(),img.w*4);
        app.export_progress=(float)(fi+1)/total;
    }
    run_ffmpeg_from_pngs(app,tmp,"combined",total,out_path);
}

// Forward declarations for file dialog helpers (defined before draw_panel_images)
#ifdef __linux__
static std::vector<std::string> open_zenity_files();
static std::string open_zenity_folder();
#endif
static void open_path_entry(App& app, const std::string& path_str);

static void draw_panel_animation(App& app) {
    ImGui::Begin("Export");

    auto frames = get_selected_export_frames(app);
    int total_f  = (int)frames.size();
    int annot_f  = 0;
    for (int i : frames)
        if (i<(int)app.images.size() && !app.images[i].pts.empty()) ++annot_f;

    // Clamp cursor
    app.export_cur_frame = std::clamp(app.export_cur_frame, 0, std::max(0,total_f-1));
    int& cur = app.export_cur_frame;

    // Stats
    float dur = total_f > 0 ? total_f / app.export_fps : 0.f;
    {
        int mm=(int)(dur/60), ss=(int)(int(dur)%60);
        ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(140,200,255,255));
        ImGui::Text("FRAMES %d  ANNOT %d  DUR %02d:%02d", total_f, annot_f, mm, ss);
        ImGui::PopStyleColor();
    }
    if (total_f == 0) {
        ImGui::Spacing();
        ImGui::TextDisabled("Load images or GIF/video via Images panel.");
        ImGui::End(); return;
    }
    ImGui::Separator();
    ImGui::Spacing();

    // ── Timeline ──────────────────────────────────────────────────────────────
    ImGui::SeparatorText("Timeline");

    // Frame scrubber
    ImGui::SetNextItemWidth(-1);
    if (ImGui::SliderInt("##tl", &cur, 0, total_f-1)) {
        cur = std::clamp(cur, 0, total_f-1);
        // Sync canvas to this frame
        if (cur < (int)frames.size()) {
            int ii = frames[cur];
            if (ii>=0 && ii<(int)app.images.size())
                app.cur = ii;
        }
    }

    // Timecode
    {
        float t_sec = (app.export_fps > 0.f) ? cur / app.export_fps : 0.f;
        int mm2=(int)(t_sec/60), ss2=(int)(int(t_sec)%60);
        int ff=(int)((t_sec - (int)t_sec) * app.export_fps);
        ImGui::TextDisabled("  %03d / %03d  |  %02d:%02d.%02d  |  %.0f fps",
                            cur+1, total_f, mm2, ss2, ff, app.export_fps);
    }

    // Playback row
    {
        float bw = (ImGui::GetContentRegionAvail().x
                    - ImGui::GetStyle().ItemSpacing.x * 4) / 5.f;

        if (ImGui::Button("|<", ImVec2(bw,0))) {
            cur = 0; app.export_playing = false;
        }
        ImGui::SameLine();

        ImGui::PushStyleColor(ImGuiCol_Button,
            app.export_playing ? IM_COL32(45,80,130,255):IM_COL32(32,32,42,255));
        if (ImGui::Button(app.export_playing ? "  ||" : "  >", ImVec2(bw,0)))
            app.export_playing = !app.export_playing;
        ImGui::PopStyleColor();
        ImGui::SameLine();

        if (ImGui::Button(">|", ImVec2(bw,0))) {
            cur = total_f-1; app.export_playing = false;
        }
        ImGui::SameLine();

        // Loop toggle
        ImGui::PushStyleColor(ImGuiCol_Button,
            app.export_loop ? IM_COL32(45,80,130,255):IM_COL32(32,32,42,255));
        if (ImGui::Button("↻", ImVec2(bw,0)))
            app.export_loop = !app.export_loop;
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Auto replay (loop)");
        ImGui::SameLine();

        // FPS slider
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##efps", &app.export_fps, 1.f, 60.f, "%.0f fps");
        app.export_fps = std::clamp(app.export_fps, 1.f, 120.f);
    }
    ImGui::Spacing();

    // ── Preview toggle ────────────────────────────────────────────────────────
    {
        ImGui::PushStyleColor(ImGuiCol_Button,
            app.export_preview_on ? IM_COL32(45,80,130,255):IM_COL32(32,32,42,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(60,100,160,255));
        if (ImGui::Button("▣ PREVIEW WINDOW", ImVec2(-1,0)))
            app.export_preview_on = !app.export_preview_on;
        ImGui::PopStyleColor(2);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Toggle the live export preview window.\n"
                              "Shows the current frame rendered with current\n"
                              "mode, point size, opacity, shape, and border.");
    }
    ImGui::Spacing();

    // ── Output mode ───────────────────────────────────────────────────────────
    ImGui::SeparatorText("Mode");
    {
        float w3=(ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x*2)/3.f;
        const char* labels[]={"● DOTS","▣ IMAGES","◉ BOTH"};
        const char* tips[]={
            "Annotation dots on solid background",
            "Raw image frames only",
            "Images with annotation dots overlaid"};
        for (int m=0;m<3;++m) {
            if (m>0) ImGui::SameLine();
            bool active=(app.export_mode==m);
            ImGui::PushStyleColor(ImGuiCol_Button,
                active?IM_COL32(45,80,130,255):IM_COL32(28,28,36,255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(60,100,160,255));
            if (ImGui::Button(labels[m], ImVec2(m<2?w3:-1,22))) app.export_mode=m;
            ImGui::PopStyleColor(2);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s",tips[m]);
        }
    }
    ImGui::Spacing();

    // ── Point settings ────────────────────────────────────────────────────────
    ImGui::SeparatorText("Point Settings");
    {
        float hw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x)*0.5f;
        ImGui::PushStyleColor(ImGuiCol_Button,
            app.export_circle?IM_COL32(45,80,130,255):IM_COL32(28,28,36,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered,IM_COL32(60,100,160,255));
        if (ImGui::Button("● CIRCLE",ImVec2(hw,0))) app.export_circle=true;
        ImGui::PopStyleColor(2); ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button,
            !app.export_circle?IM_COL32(45,80,130,255):IM_COL32(28,28,36,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered,IM_COL32(60,100,160,255));
        if (ImGui::Button("■ SQUARE",ImVec2(-1,0))) app.export_circle=false;
        ImGui::PopStyleColor(2);

        ImGui::Text("PT SIZE");  ImGui::SameLine(72);
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##eps",&app.export_pt_size,1.f,40.f,"%.0f px");

        ImGui::Text("OPACITY"); ImGui::SameLine(72);
        ImGui::SetNextItemWidth(-1);
        float op=app.export_opacity*100.f;
        ImGui::SliderFloat("##eop",&op,10.f,100.f,"%.0f%%");
        app.export_opacity=op/100.f;

        ImGui::Text("BORDER");  ImGui::SameLine(72);
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##ebd",&app.export_border,0.f,6.f,"%.1f px");

        if (app.export_mode==0) {
            ImGui::Text("BG");      ImGui::SameLine(72);
            float rgb[3]={app.export_bg_r/255.f,app.export_bg_g/255.f,app.export_bg_b/255.f};
            ImGui::SetNextItemWidth(-1);
            if (ImGui::ColorEdit3("##ebg",rgb,
                ImGuiColorEditFlags_NoLabel|ImGuiColorEditFlags_NoInputs)) {
                app.export_bg_r=rgb[0]*255.f;
                app.export_bg_g=rgb[1]*255.f;
                app.export_bg_b=rgb[2]*255.f;
            }
        }
    }
    ImGui::Spacing();

    // ── Onion Skin / Ghost Frames ─────────────────────────────────────────────
    ImGui::SeparatorText("Onion Skin");
    {
        ImGui::Checkbox("Enable ghost frames", &app.onion_skin);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Overlay adjacent frames' annotations with fading\n"
                              "opacity. Blue=past, orange=future.\n"
                              "Creates motion trails for drone show transitions.\n"
                              "Toggle: O key");
        if (app.onion_skin) {
            ImGui::Text("Before"); ImGui::SameLine(72);
            ImGui::SetNextItemWidth(-1);
            ImGui::SliderInt("##onb", &app.onion_before, 0, 10);
            ImGui::Text("After");  ImGui::SameLine(72);
            ImGui::SetNextItemWidth(-1);
            ImGui::SliderInt("##ona", &app.onion_after, 0, 10);
            ImGui::Text("Fade");   ImGui::SameLine(72);
            ImGui::SetNextItemWidth(-1);
            float op_pct = app.onion_opacity * 100.f;
            ImGui::SliderFloat("##ono", &op_pct, 5.f, 80.f, "%.0f%%");
            app.onion_opacity = op_pct / 100.f;
        }
    }
    ImGui::Spacing();

    // ── ffmpeg status ──────────────────────────────────────────────────────────
    {
        std::string ffbin = find_ffmpeg(app);
        if (ffbin.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(255,100,60,255));
            ImGui::TextWrapped("ffmpeg not found. Install: sudo apt install ffmpeg");
            ImGui::PopStyleColor();
        } else {
            ImGui::TextDisabled("ffmpeg: %s", ffbin.c_str());
        }
    }
    ImGui::Spacing();

    // ── Output name + dir ─────────────────────────────────────────────────────
    ImGui::SeparatorText("Output");
    ImGui::Text("Name"); ImGui::SameLine(52);
    ImGui::SetNextItemWidth(-1);
    ImGui::InputText("##vname", app.export_stem, sizeof(app.export_stem));
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Base name for exported files.\n"
                          "Video: <name>_dots.mp4 / <name>_images.mp4 / <name>_combined.mp4\n"
                          "CSV:   <name>.csv");

    {
        char dir_display[64] = {};
        if (app.export_dir[0] != '\0') {
            fs::path dp(app.export_dir);
            std::string tail = dp.filename().string();
            if (tail.empty()) tail = dp.string();
            if (tail.size() > 24) tail = "…" + tail.substr(tail.size() - 23);
            snprintf(dir_display, sizeof(dir_display), "%s", tail.c_str());
        } else {
            snprintf(dir_display, sizeof(dir_display), "(exe dir)");
        }
        ImGui::Text("Dir"); ImGui::SameLine(52);
        ImGui::TextDisabled("%s", dir_display);
        if (app.export_dir[0] != '\0' && ImGui::IsItemHovered())
            ImGui::SetTooltip("%s", app.export_dir);
        ImGui::SameLine();
        if (ImGui::SmallButton("Browse##vdir")) {
#ifdef __linux__
            std::string folder = open_zenity_folder();
            if (!folder.empty())
                snprintf(app.export_dir, sizeof(app.export_dir), "%s", folder.c_str());
#else
            app.folder_dialog_open = true;
            SDL_ShowOpenFolderDialog(on_folder_dialog, &app, app.window, nullptr, false);
#endif
        }
        if (app.export_dir[0] != '\0') {
            ImGui::SameLine();
            if (ImGui::SmallButton("Reset##vdir")) app.export_dir[0] = '\0';
        }
    }
    ImGui::Spacing();

    // ── Progress bar ──────────────────────────────────────────────────────────
    if (app.export_progress > 0.f && app.export_progress < 1.f) {
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram, IM_COL32(57,255,20,255));
        char plbl[48]; snprintf(plbl,sizeof(plbl),"%.0f%%  RENDERING",app.export_progress*100.f);
        ImGui::ProgressBar(app.export_progress, ImVec2(-1,10), plbl);
        ImGui::PopStyleColor();
        ImGui::Spacing();
    }

    // ── Render button ─────────────────────────────────────────────────────────
    std::string dir_out = app.export_dir[0] ? app.export_dir : app.base_path;
    std::string stem_s(app.export_stem);
    const char* mode_names[]={"dots","images","combined"};
    char out_name_buf[256];
    snprintf(out_name_buf, sizeof(out_name_buf), "%s_%s_%dfps.mp4",
             stem_s.c_str(), mode_names[app.export_mode], (int)app.export_fps);
    std::string out_name(out_name_buf);
    std::string out_path = (fs::path(dir_out) / out_name).string();

    ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(28,70,28,255));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(42,105,42,255));
    char exp_lbl[128]; snprintf(exp_lbl,sizeof(exp_lbl),"▶ RENDER  %s",out_name.c_str());
    if (ImGui::Button(exp_lbl, ImVec2(-1,32))) {
        app.export_progress=0.f; app.export_status.clear(); app.export_playing=false;
        if      (app.export_mode==0) export_video_annotation_only(app, out_path);
        else if (app.export_mode==1) export_video_images_only(app, out_path);
        else                          export_video_combined(app, out_path);
        app.export_progress=1.f;
    }
    ImGui::PopStyleColor(2);

    // ── Export Frames button ───────────────────────────────────────────────────
    ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(60,80,140,255));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(80,110,180,255));
    {
        // Build frames folder name: stem_mode_Nfps/
        char frames_dir_name[256];
        snprintf(frames_dir_name, sizeof(frames_dir_name), "%s_%s_%dfps",
                 stem_s.c_str(), mode_names[app.export_mode], (int)app.export_fps);
        std::string frames_dir = (fs::path(dir_out) / frames_dir_name).string();
        char flbl[128]; snprintf(flbl, sizeof(flbl), "Export Frames → %s/", frames_dir_name);
        if (ImGui::Button(flbl, ImVec2(-1, 0))) {
            auto frames = get_selected_export_frames(app);
            if (!frames.empty()) {
                std::error_code ec;
                fs::create_directories(frames_dir, ec);
                int total = (int)frames.size();
                app.export_progress = 0.f;
                for (int fi = 0; fi < total; ++fi) {
                    const ImageEntry& img2 = app.images[frames[fi]];
                    if (img2.pixels.empty()) continue;
                    std::vector<uint8_t> canvas;
                    if (app.export_mode == 0) {
                        canvas.resize(img2.w*img2.h*4);
                        uint8_t br2=(uint8_t)app.export_bg_r, bg2=(uint8_t)app.export_bg_g, bb2=(uint8_t)app.export_bg_b;
                        for (int p=0;p<img2.w*img2.h;++p){canvas[p*4]=br2;canvas[p*4+1]=bg2;canvas[p*4+2]=bb2;canvas[p*4+3]=255;}
                        render_pts_to_canvas(canvas,img2,app.export_pt_size,app.export_opacity,app.export_border,app.export_circle);
                    } else if (app.export_mode == 1) {
                        canvas = img2.pixels;
                    } else {
                        canvas = img2.pixels;
                        render_pts_to_canvas(canvas,img2,app.export_pt_size,app.export_opacity,app.export_border,app.export_circle);
                    }
                    apply_onion_skin(app, canvas, frames, fi, img2.w, img2.h);
                    char fn[300]; snprintf(fn,sizeof(fn),"%s/frame_%05d.png",frames_dir.c_str(),fi);
                    stbi_write_png(fn,img2.w,img2.h,4,canvas.data(),img2.w*4);
                    app.export_progress = (float)(fi+1)/total;
                }
                app.export_progress = 1.f;
                app.pipeline_log = "Saved " + std::to_string(total) + " frames → " + frames_dir;
            }
        }
    }
    ImGui::PopStyleColor(2);

    // ── 3D Mapping ────────────────────────────────────────────────────────────
    ImGui::Spacing();
    ImGui::SeparatorText("3D Mapping");
    ImGui::Text("Show width"); ImGui::SameLine(90);
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("##showw", &app.show_width_m, 10.f, 500.f, "%.0f m");
    ImGui::Text("Altitude"); ImGui::SameLine(90);
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("##alt", &app.show_altitude_m, 10.f, 200.f, "%.0f m");
    {
        float img_w = (app.cur>=0 && !app.images.empty()) ? (float)app.images[app.cur].w : 800.f;
        float mpp = app.show_width_m / std::max(img_w, 1.f);
        float real_spd = app.max_speed_px * mpp * app.export_fps; // m/s
        ImGui::TextDisabled("%.2f m/px  |  Max speed: %.1f m/s", mpp, real_spd);
    }

    // Export Waypoints button
    ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(140,80,20,255));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(180,100,30,255));
    if (ImGui::Button("Export Waypoints (.csv)", ImVec2(-1, 0)))
        export_waypoints(app);
    ImGui::PopStyleColor(2);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Per-drone flight path with 3D coordinates:\n"
                          "drone_id, frame, time_s, x_m, y_m, z_m, led_on, r,g,b");

    // Status
    if (!app.pipeline_log.empty()) {
        ImGui::Separator();
        ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(150,220,90,255));
        ImGui::TextWrapped("%s", app.pipeline_log.c_str());
        ImGui::PopStyleColor();
    }
    if (!app.export_status.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(255,180,60,255));
        ImGui::TextWrapped("%s", app.export_status.c_str());
        ImGui::PopStyleColor();
    }

    ImGui::End();
}

// ── File/folder open helpers (WSL2 compatible) ──────────────────────────────
// SDL file dialogs require xdg-desktop-portal which isn't available on WSL2.
// Use zenity as subprocess, or manual path entry as fallback.
#ifdef __linux__
static std::vector<std::string> open_zenity_files() {
    std::vector<std::string> result;
    FILE* fp = popen("zenity --file-selection --multiple --separator='\\n' "
                     "--file-filter='Images & Video|*.jpg *.jpeg *.png *.bmp *.tga *.gif *.mp4 *.avi *.mov *.mkv *.webm' "
                     "--file-filter='All Files|*' 2>/dev/null", "r");
    if (!fp) return result;
    char buf[2048];
    while (fgets(buf, sizeof(buf), fp)) {
        std::string s(buf);
        while (!s.empty() && (s.back()=='\n'||s.back()=='\r')) s.pop_back();
        if (!s.empty()) result.push_back(s);
    }
    pclose(fp);
    return result;
}
static std::string open_zenity_folder() {
    FILE* fp = popen("zenity --file-selection --directory 2>/dev/null", "r");
    if (!fp) return "";
    char buf[2048] = {};
    if (fgets(buf, sizeof(buf), fp)) {
        std::string s(buf);
        while (!s.empty() && (s.back()=='\n'||s.back()=='\r')) s.pop_back();
        pclose(fp);
        return s;
    }
    pclose(fp);
    return "";
}
#endif

static void open_path_entry(App& app, const std::string& path_str) {
    fs::path p(path_str);
    std::error_code ec;
    if (fs::is_directory(p, ec)) {
        // Treat as folder
        app.pending_img_folder = path_str;
    } else if (fs::is_regular_file(p, ec)) {
        if (is_anim_ext(p))
            load_animation(app, path_str);
        else
            add_image(app, path_str);
    }
}

static void draw_panel_images(App& app) {
    ImGui::Begin("Images");


    // ── Open Files / Open Folder ─────────────────────────────────────────────
    {
        // Path input field — works everywhere including WSL2
        ImGui::SetNextItemWidth(-1);
        bool enter = ImGui::InputText("##pathinput", app.path_input, sizeof(app.path_input),
            ImGuiInputTextFlags_EnterReturnsTrue);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Type or paste a file/folder path, then press Enter.\n"
                              "Accepts images, GIFs, videos, or folders.");
        if (enter && app.path_input[0]) {
            open_path_entry(app, app.path_input);
            app.path_input[0] = '\0';
        }

        float hw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;

#ifdef __linux__
        // Use zenity dialogs on Linux (works on WSL2 if zenity is installed)
        if (ImGui::Button("Open Files...", ImVec2(hw, 0))) {
            auto files = open_zenity_files();
            for (auto& f : files)
                open_path_entry(app, f);
        }
        ImGui::SameLine();
        if (ImGui::Button("Open Folder...", ImVec2(-1, 0))) {
            std::string folder = open_zenity_folder();
            if (!folder.empty())
                app.pending_img_folder = folder;
        }
#else
        // Use SDL native dialogs on Windows/macOS
        if (ImGui::Button("Open Files...", ImVec2(hw, 0))) {
            app.dialog_open = true;
            SDL_DialogFileFilter filters[] = {
                { "Images & Video", "jpg;jpeg;png;bmp;tga;gif;mp4;avi;mov;mkv;webm" },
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
#endif
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Recursively scans a folder for all images & video.");
    }

    // ── Loading progress bar ─────────────────────────────────────────────────
    {
        float prog = app.load_progress.load();
        if (prog > 0.01f && prog < 0.99f) {
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, IM_COL32(75,125,198,255));
            char plbl[48];
            snprintf(plbl, sizeof(plbl), "Loading... %.0f%%", prog * 100.f);
            ImGui::ProgressBar(prog, ImVec2(-1, 8), plbl);
            ImGui::PopStyleColor();
        }
        if (app.export_progress > 0.01f && app.export_progress < 0.99f) {
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, IM_COL32(237,91,33,255));
            char plbl[48];
            snprintf(plbl, sizeof(plbl), "Rendering... %.0f%%", app.export_progress * 100.f);
            ImGui::ProgressBar(app.export_progress, ImVec2(-1, 8), plbl);
            ImGui::PopStyleColor();
        }
    }

    // ── Auto Zoom toggle ─────────────────────────────────────────────────────
    if (!app.images.empty()) {
        if (ImGui::Checkbox("Auto Zoom", &app.auto_zoom))
            app.pending_fit = true;
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("ON: fit image to canvas (default).\nOFF: show at original pixel size.\nShortcut: Z");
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
        // Two buttons: clear points + delete images
        float del_w = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(130, 35, 35, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(180, 50, 50, 255));
        if (ImGui::Button("Clear Pts", ImVec2(del_w, 0))) {
            for (int i = 0; i < (int)app.images.size(); ++i)
                if (i < (int)app.img_selected.size() && app.img_selected[i])
                    app.images[i].pts.clear();
            app.selected_pt = -1;
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Clear annotation points on all checked images.");
        ImGui::PopStyleColor(2);
        ImGui::SameLine();
        // Delete selected images entirely
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(110, 25, 25, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(160, 40, 40, 255));
        if (ImGui::Button("Del Images", ImVec2(-1, 0))) {
            // Remove from highest index down so indices stay valid
            for (int di = (int)app.images.size()-1; di >= 0; --di)
                if (di < (int)app.img_selected.size() && app.img_selected[di])
                    remove_image(app, di);
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Delete checked images from the list.");
        ImGui::PopStyleColor(2);
        if (!has_sel) ImGui::EndDisabled();

        if (sel_count > 0)
            ImGui::TextDisabled("%d / %d selected", sel_count, (int)app.images.size());
    }

    ImGui::Separator();

    // ── Export / Import ───────────────────────────────────────────────────────
    if (!app.images.empty()) {
        ImGui::Spacing();
        // Show resolved CSV path
        {
            std::string dir = (app.export_dir[0] != '\0') ? app.export_dir : app.base_path;
            std::string csv_p = (fs::path(dir) / app.export_stem).string() + ".csv";
            ImGui::TextDisabled("%s", csv_p.c_str());
        }
        {
            float hw2 = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
            ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(60, 80, 140, 255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(80, 110, 180, 255));
            if (ImGui::Button("Export CSV", ImVec2(hw2, 0))) export_csv(app);
            ImGui::PopStyleColor(2);
            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(50, 100, 80, 255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(65, 135, 105, 255));
            if (ImGui::Button("Load CSV", ImVec2(-1, 0))) {
                // Build the same path as export_csv uses
                fs::path stem(app.export_stem);
                std::string csv_path;
                if (stem.is_absolute()) {
                    csv_path = stem.string() + ".csv";
                } else {
                    std::string dir = (app.export_dir[0] != '\0') ? app.export_dir : app.base_path;
                    csv_path = (fs::path(dir) / stem).string() + ".csv";
                }
                if (fs::exists(csv_path)) {
                    apply_csv_to_images(app, csv_path);
                } else {
                    app.pipeline_log = "Not found: " + csv_path;
                }
            }
            ImGui::PopStyleColor(2);
        }
        // Status line
        if (!app.pipeline_log.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(150,220,90,255));
            ImGui::TextWrapped("%s", app.pipeline_log.c_str());
            ImGui::PopStyleColor();
        }
        ImGui::Separator();
    }

    if (app.images.empty()) {
        ImGui::Spacing();
        ImGui::TextDisabled("  Drop files here, paste a path above, or use Open Files.");
        ImGui::End(); return;
    }

    // Sync folder state
    while ((int)app.img_selected.size() < (int)app.images.size())
        app.img_selected.push_back(false);
    for (const auto& img : app.images) {
        if (img.folder_group.empty()) continue;
        bool found=false;
        for (auto& g:app.folder_order) if(g==img.folder_group){found=true;break;}
        if (!found) app.folder_order.push_back(img.folder_group);
        if (app.folder_open.find(img.folder_group)==app.folder_open.end())
            app.folder_open[img.folder_group]=false;
    }
    // Note: do NOT erase empty folders — they persist until user explicitly deletes them
    // This allows creating a folder before adding images to it.

    // ── Create / Delete folder row ────────────────────────────────────────────
    {
        static char new_folder_buf[64] = {};
        float input_w = ImGui::GetContentRegionAvail().x - 58.f;
        ImGui::SetNextItemWidth(input_w>40?input_w:40);
        ImGui::InputText("##nfld", new_folder_buf, sizeof(new_folder_buf),
                         ImGuiInputTextFlags_AutoSelectAll);
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(30,60,30,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(45,90,45,255));
        bool do_create = ImGui::Button("+ Folder", ImVec2(-1,0));
        ImGui::PopStyleColor(2);
        if (do_create && new_folder_buf[0] != '\0') {
            std::string gname(new_folder_buf);
            bool dup=false;
            for (auto& g:app.folder_order) if(g==gname){dup=true;break;}
            if (!dup) {
                app.folder_order.push_back(gname);
                app.folder_open[gname]=true;
            }
            new_folder_buf[0]='\0';
        }
    }
    ImGui::Spacing();

    // Scrollable grouped list
    float list_h = ImGui::GetContentRegionAvail().y - 28.f;
    ImGui::BeginChild("##imglist", ImVec2(0, list_h>40?list_h:40), false);

    // Context state for "Move to folder" popup
    static int  move_src_img = -1;
    static bool open_move_popup = false;
    if (open_move_popup) {
        ImGui::OpenPopup("##movefolder");
        open_move_popup = false;
    }
    if (ImGui::BeginPopup("##movefolder")) {
        ImGui::TextDisabled("Move to folder:");
        ImGui::Separator();
        for (auto& gname : app.folder_order) {
            if (move_src_img>=0 && move_src_img<(int)app.images.size()
                && app.images[move_src_img].folder_group == gname) continue;
            if (ImGui::MenuItem(gname.c_str())) {
                // Move selected images OR just this one
                int sel_cnt=0;
                for (bool s:app.img_selected) if(s)++sel_cnt;
                if (sel_cnt>1) {
                    for (int k=0;k<(int)app.images.size();++k)
                        if(k<(int)app.img_selected.size()&&app.img_selected[k])
                            app.images[k].folder_group=gname;
                } else {
                    if (move_src_img>=0) app.images[move_src_img].folder_group=gname;
                }
                move_src_img=-1;
            }
        }
        ImGui::EndPopup();
    }

    bool any_break = false;
    for (int gi=0;gi<(int)app.folder_order.size()&&!any_break;++gi) {
        const std::string& gkey = app.folder_order[gi];
        ImGui::PushID(gi);

        std::vector<int> group_imgs;
        for (int i=0;i<(int)app.images.size();++i)
            if (app.images[i].folder_group==gkey) group_imgs.push_back(i);

        // ── Folder header ─────────────────────────────────────────────────────
        bool& is_open = app.folder_open[gkey];
        int sel_in=0;
        for (int i:group_imgs)
            if(i<(int)app.img_selected.size()&&app.img_selected[i])++sel_in;
        bool all_sel=(sel_in==(int)group_imgs.size()&&!group_imgs.empty());

        // Select-all checkbox
        ImGui::PushStyleVar(ImGuiStyleVar_Alpha,0.8f);
        if (ImGui::Checkbox("##gsel",&all_sel))
            for (int i:group_imgs)
                if(i<(int)app.img_selected.size()) app.img_selected[i]=all_sel;
        ImGui::PopStyleVar();
        ImGui::SameLine();

        // Collapsing header
        std::string hdr = gkey + " (" + std::to_string(group_imgs.size()) + ")";
        ImGui::PushStyleColor(ImGuiCol_Header,       IM_COL32(22,34,50,255));
        ImGui::PushStyleColor(ImGuiCol_HeaderHovered,IM_COL32(32,52,80,255));
        ImGui::PushStyleColor(ImGuiCol_HeaderActive, IM_COL32(42,72,110,255));
        bool header_open = ImGui::CollapsingHeader(hdr.c_str(),
            is_open ? ImGuiTreeNodeFlags_DefaultOpen : 0);
        ImGui::PopStyleColor(3);
        is_open = header_open;

        // Right-click context menu for subfolder creation
        if (ImGui::BeginPopupContextItem("##folderctx")) {
            ImGui::TextDisabled("Folder: %s", gkey.c_str());
            ImGui::Separator();
            if (ImGui::BeginMenu("New subfolder")) {
                static char sub_buf[64] = {};
                ImGui::SetNextItemWidth(140);
                ImGui::InputText("##subfld", sub_buf, sizeof(sub_buf));
                ImGui::SameLine();
                if (ImGui::Button("Create") && sub_buf[0]) {
                    std::string subname = gkey + "/" + std::string(sub_buf);
                    bool dup2=false;
                    for (auto& g2:app.folder_order) if(g2==subname){dup2=true;break;}
                    if (!dup2) {
                        app.folder_order.insert(app.folder_order.begin()+gi+1, subname);
                        app.folder_open[subname]=true;
                    }
                    sub_buf[0]='\0';
                    ImGui::CloseCurrentPopup();
                }
                ImGui::EndMenu();
            }
            if (!group_imgs.empty()) {
                if (ImGui::MenuItem("Dissolve (keep images)")) {
                    // Move images to parent or (root)
                    std::string parent;
                    auto slash = gkey.rfind('/');
                    if (slash != std::string::npos)
                        parent = gkey.substr(0, slash);
                    else
                        parent = "(root)";
                    bool pexists=false;
                    for (auto& g:app.folder_order) if(g==parent){pexists=true;break;}
                    if (!pexists) { app.folder_order.push_back(parent); app.folder_open[parent]=true; }
                    for (auto& imgg:app.images)
                        if(imgg.folder_group==gkey) imgg.folder_group=parent;
                    app.folder_order.erase(app.folder_order.begin()+gi);
                    ImGui::EndPopup(); ImGui::PopID();
                    any_break=true; break;
                }
            }
            if (ImGui::MenuItem("Delete folder + all images")) {
                for (int di=(int)app.images.size()-1;di>=0;--di)
                    if(app.images[di].folder_group==gkey) remove_image(app,di);
                app.folder_order.erase(app.folder_order.begin()+gi);
                ImGui::EndPopup(); ImGui::PopID();
                any_break=true; break;
            }
            ImGui::EndPopup();
        }

        // Drag source — drag header to reorder folder
        if (ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceAllowNullID)) {
            ImGui::SetDragDropPayload("FOLDER_REORDER", &gi, sizeof(int));
            ImGui::TextDisabled("Moving folder: %s", gkey.c_str());
            ImGui::EndDragDropSource();
        }
        // Drop target — accept both folder reorder and image drops
        if (ImGui::BeginDragDropTarget()) {
            if (auto* payload = ImGui::AcceptDragDropPayload("FOLDER_REORDER")) {
                int src = *(const int*)payload->Data;
                if (src != gi) {
                    auto moved = app.folder_order[src];
                    app.folder_order.erase(app.folder_order.begin()+src);
                    int ins = (src<gi) ? gi-1 : gi;
                    ins = std::clamp(ins, 0, (int)app.folder_order.size());
                    app.folder_order.insert(app.folder_order.begin()+ins, moved);
                }
            }
            if (auto* payload = ImGui::AcceptDragDropPayload("IMAGE_REORDER")) {
                int src_idx = *(const int*)payload->Data;
                if (src_idx >= 0 && src_idx < (int)app.images.size())
                    app.images[src_idx].folder_group = gkey;
            }
            ImGui::EndDragDropTarget();
        }

        if (!is_open) { ImGui::PopID(); continue; }

        // ── Image rows with drag-drop reorder ─────────────────────────────────
        ImGui::Indent(12.f);
        for (int li = 0; li < (int)group_imgs.size(); ++li) {
            int i = group_imgs[li];
            ImGui::PushID(i);
            auto& img = app.images[i];
            bool is_cur = (i == app.cur);

            // Use cached display name to avoid per-frame filesystem calls
            std::string dname_str = img.display_name.empty()
                ? img.path.filename().string()
                : img.display_name;
            const char* dname = dname_str.c_str();
            // Truncate for display
            char name_buf[24];
            size_t dlen = strlen(dname);
            if (dlen > 20) { memcpy(name_buf, dname, 17); memcpy(name_buf+17, "...", 4); }
            else { memcpy(name_buf, dname, dlen+1); }

            bool sel=(i<(int)app.img_selected.size())&&app.img_selected[i];
            if (ImGui::Checkbox("##s",&sel)) {
                if(i<(int)app.img_selected.size()) {
                    // Shift-click: select range from last_clicked_img to i
                    if (ImGui::GetIO().KeyShift && app.last_clicked_img >= 0
                        && app.last_clicked_img < (int)app.img_selected.size()) {
                        int lo = std::min(app.last_clicked_img, i);
                        int hi = std::max(app.last_clicked_img, i);
                        for (int k = lo; k <= hi; ++k)
                            if (k < (int)app.img_selected.size())
                                app.img_selected[k] = sel;
                    } else {
                        app.img_selected[i] = sel;
                    }
                    app.last_clicked_img = i;
                }
            }
            ImGui::SameLine();

            // Blender-style: subtle highlight for current, flat buttons
            ImGui::PushStyleColor(ImGuiCol_Button,
                is_cur ? IM_COL32(75,125,198,180) : IM_COL32(56,56,56,255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                is_cur ? IM_COL32(90,140,210,200) : IM_COL32(72,72,72,255));
            char btn[48];
            snprintf(btn,sizeof(btn),"%s%s##i%d",name_buf,img.pts.empty()?"":" ●",i);
            if (ImGui::Button(btn,ImVec2(-28,20))) {
                if (app.cur!=i){
                    app.cur=i;app.selected_pt=-1;app.pending_fit=true;
                    app.last_complexity=-1.f;
                    // Sync export preview to this image when paused
                    if (!app.export_playing) {
                        auto ef = get_export_frames(app);
                        for (int efi=0; efi<(int)ef.size(); ++efi)
                            if (ef[efi]==i) { app.export_cur_frame=efi; break; }
                    }
                }
            }
            ImGui::PopStyleColor(2);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("%s\n%dx%d  %d pts", dname, img.w, img.h, (int)img.pts.size());

            // Drag source — drag image to reorder or move between folders
            if (ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceAllowNullID)) {
                ImGui::SetDragDropPayload("IMAGE_REORDER", &i, sizeof(int));
                ImGui::TextDisabled("Move: %s", name_buf);
                ImGui::EndDragDropSource();
            }
            // Drop target — reorder within folder or accept from other folder
            if (ImGui::BeginDragDropTarget()) {
                if (auto* payload = ImGui::AcceptDragDropPayload("IMAGE_REORDER")) {
                    int src_idx = *(const int*)payload->Data;
                    if (src_idx != i && src_idx >= 0 && src_idx < (int)app.images.size()) {
                        // Move source image to this folder if different
                        app.images[src_idx].folder_group = gkey;
                        // Reorder: swap positions in the images vector
                        if (src_idx < i) {
                            // Move src forward to just before i
                            ImageEntry tmp_e = std::move(app.images[src_idx]);
                            bool tmp_s = src_idx < (int)app.img_selected.size() ? app.img_selected[src_idx] : false;
                            app.images.erase(app.images.begin() + src_idx);
                            app.img_selected.erase(app.img_selected.begin() + src_idx);
                            int new_pos = std::min(i - 1, (int)app.images.size());
                            app.images.insert(app.images.begin() + new_pos, std::move(tmp_e));
                            app.img_selected.insert(app.img_selected.begin() + new_pos, tmp_s);
                            // Fix cur
                            if (app.cur == src_idx) app.cur = new_pos;
                            else if (app.cur > src_idx && app.cur <= new_pos) app.cur--;
                        } else {
                            // Move src backward to just after i
                            ImageEntry tmp_e = std::move(app.images[src_idx]);
                            bool tmp_s = src_idx < (int)app.img_selected.size() ? app.img_selected[src_idx] : false;
                            app.images.erase(app.images.begin() + src_idx);
                            app.img_selected.erase(app.img_selected.begin() + src_idx);
                            int new_pos = std::min(i + 1, (int)app.images.size());
                            app.images.insert(app.images.begin() + new_pos, std::move(tmp_e));
                            app.img_selected.insert(app.img_selected.begin() + new_pos, tmp_s);
                            if (app.cur == src_idx) app.cur = new_pos;
                            else if (app.cur >= new_pos && app.cur < src_idx) app.cur++;
                        }
                        app.selected_pt = -1;
                    }
                }
                ImGui::EndDragDropTarget();
            }

            // Right-click: move to folder
            if (ImGui::BeginPopupContextItem("##imgctx")) {
                ImGui::TextDisabled("Image: %s", name_buf);
                ImGui::Separator();
                if (ImGui::BeginMenu("Move to folder")) {
                    for (auto& gname2:app.folder_order) {
                        if (gname2==gkey) continue;
                        if (ImGui::MenuItem(gname2.c_str())) {
                            int sel_cnt2=0;
                            for (bool s:app.img_selected) if(s)++sel_cnt2;
                            if (sel_cnt2>1) {
                                for (int k=0;k<(int)app.images.size();++k)
                                    if(k<(int)app.img_selected.size()&&app.img_selected[k])
                                        app.images[k].folder_group=gname2;
                            } else {
                                app.images[i].folder_group=gname2;
                            }
                        }
                    }
                    ImGui::EndMenu();
                }
                ImGui::EndPopup();
            }

            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(90,22,22,200));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(140,35,35,255));
            if (ImGui::SmallButton("×")) {
                remove_image(app,i);
                ImGui::PopStyleColor(2);
                ImGui::PopID();
                any_break=true; break;
            }
            ImGui::PopStyleColor(2);
            ImGui::PopID();
        }

        // Drop target on folder header — accept image drops to move into this folder
        if (ImGui::BeginDragDropTarget()) {
            if (auto* payload = ImGui::AcceptDragDropPayload("IMAGE_REORDER")) {
                int src_idx = *(const int*)payload->Data;
                if (src_idx >= 0 && src_idx < (int)app.images.size())
                    app.images[src_idx].folder_group = gkey;
            }
            ImGui::EndDragDropTarget();
        }
        ImGui::Unindent(12.f);
        ImGui::Separator();
        ImGui::PopID();
    }

    ImGui::EndChild();
    ImGui::TextDisabled("← → nav  |  RMB = manage  |  drag = reorder");
    ImGui::End();
}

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
    ImGui::SeparatorText("Drone Placement");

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

    // ── Placement mode ────────────────────────────────────────────────────────
    {
        float hw2 = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x)*0.5f;
        // Count mode
        ImGui::PushStyleColor(ImGuiCol_Button,
            !app.spacing_mode?IM_COL32(45,80,130,255):IM_COL32(38,38,45,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(60,100,160,255));
        if (ImGui::Button("Count (N)##m", ImVec2(hw2,0))){ app.spacing_mode=false; }
        ImGui::PopStyleColor(2); ImGui::SameLine();
        // Spacing mode
        ImGui::PushStyleColor(ImGuiCol_Button,
            app.spacing_mode?IM_COL32(45,80,130,255):IM_COL32(38,38,45,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(60,100,160,255));
        if (ImGui::Button("Spacing (px)##m", ImVec2(-1,0))){ app.spacing_mode=true; }
        ImGui::PopStyleColor(2);
    }
    ImGui::Spacing();

    if (!app.spacing_mode) {
        // Count mode — show N slider (smart mode overrides the actual value used)
        ImGui::Text("Total drones (N)");
        float sw = ImGui::GetContentRegionAvail().x - 62.f;
        ImGui::SetNextItemWidth(sw>40?sw:40);
        ImGui::SliderInt("##N", &app.dist_perimeter_n, 10, 1000);
        ImGui::SameLine(); ImGui::SetNextItemWidth(-1);
        ImGui::InputInt("##Nv", &app.dist_perimeter_n, 0, 0);
        app.dist_perimeter_n = std::clamp(app.dist_perimeter_n, 2, 9999);
        if (app.smart_mode && app.last_complexity >= 0)
            ImGui::TextDisabled("  Smart suggests N = %d (using slider value)", app.smart_N);
    } else {
        ImGui::Text("Drone spacing (px)");
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderInt("##dsp", &app.drone_spacing_px, 1, 80);
        app.drone_spacing_px = std::clamp(app.drone_spacing_px, 1, 9999);
        ImGui::TextDisabled("  N = perimeter / spacing");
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
    if (app.smart_mode) ImGui::EndDisabled();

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
    ImGui::Spacing();

    // ── Drone Fleet Controls ───────────────────────────────────────────────────
    ImGui::SeparatorText("Fleet Constraints");

    ImGui::Text("Max speed"); ImGui::SameLine(100);
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("##maxspd", &app.max_speed_px, 1.f, 200.f, "%.0f px/frame");

    ImGui::Text("Min separation"); ImGui::SameLine(100);
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("##minsep", &app.min_separation, 1.f, 30.f, "%.0f px");

    ImGui::Checkbox("Show IDs", &app.show_drone_ids);
    ImGui::SameLine();
    ImGui::Checkbox("Trajectories", &app.show_trajectories);
    ImGui::Spacing();

    // ── Action Buttons ───────────────────────────────────────────────────────
    if (no_image) ImGui::BeginDisabled();

    // Auto Place (single frame) — useful for previewing placement on frame 0
    ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(70,55,140,255));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(95,75,185,255));
    if (ImGui::Button("Auto Place (this frame)", ImVec2(-1,0))) {
        app.last_complexity=-1.f;
        auto_place_drones(app);
    }
    ImGui::PopStyleColor(2);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Place drones on current frame only.\n"
                          "Use this to preview/tune placement on frame 0\n"
                          "before processing all frames.");

    ImGui::Spacing();

    // Process All Frames — the main action
    ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(180,100,20,255));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(220,130,30,255));
    if (ImGui::Button("Process All Frames", ImVec2(-1, 32))) {
        process_all_frames(app);
    }
    ImGui::PopStyleColor(2);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Unified pipeline (Smart + Fleet):\n"
                          "1. Auto Place on frame 0 (Smart Mode)\n"
                          "2. Detect corners on all frames\n"
                          "3. Propagate drones with tracking\n"
                          "4. Global translation following\n"
                          "5. Speed-clamped interpolation\n"
                          "6. Standby drones on perimeter\n"
                          "7. Look-ahead pre-positioning\n"
                          "8. Minimum separation enforcement");

    if (no_image) ImGui::EndDisabled();

    // Live preview mode checkbox
    ImGui::Checkbox("Live Preview", &app.auto_place_mode);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Auto-reruns placement on current frame when settings change.");

    // Detect changes → live recompute (single frame only)
    if (app.auto_place_mode && !no_image) {
        int h2 = app.dist_perimeter_n ^ (app.smart_mode?1:0)
               ^ ((int)(app.dark_thresh*10))
               ^ ((int)(app.edge_grad_thresh*10))
               ^ ((int)(app.outline_boost*100))
               ^ ((int)(app.poisson_density*1000))
               ^ (app.auto_infill?0x10000:0)
               ^ (app.fill_pct<<17)
               ^ (app.drone_spacing_px<<24)
               ^ (app.spacing_mode?0x1000000:0)
               ^ (app.cur*0x7FFFF);
        if (h2 != app.last_preview_hash) {
            app.last_complexity=-1.f;
            auto_place_drones(app);
            app.last_preview_hash = h2;
        }
    } else {
        app.last_preview_hash = 0;
    }

    // Solve stats
    if (app.fleet_solved) {
        ImGui::Separator();
        ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(237,180,50,255));
        ImGui::TextWrapped("%s", app.pipeline_log.c_str());
        ImGui::PopStyleColor();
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
                     ? app.classes[pt.class_id].name.c_str() : "--");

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

    ImGui::End();
}

// ── Panel: Canvas ─────────────────────────────────────────────────────────────

static void draw_canvas(App& app) {
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    // Suppress keyboard navigation highlight in canvas — only want it in image list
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

    // Blender-style viewport background — dark gray with subtle grid
    dl->AddRectFilled(app.canvas_pos, cBR, IM_COL32(42, 42, 42, 255));
    {
        float grid = 20.0f;
        ImU32 grid_col = IM_COL32(48, 48, 48, 255);
        for (float x = fmodf(app.pan_x, grid); x < app.canvas_size.x; x += grid)
            dl->AddLine({ app.canvas_pos.x + x, app.canvas_pos.y },
                        { app.canvas_pos.x + x, cBR.y }, grid_col);
        for (float y = fmodf(app.pan_y, grid); y < app.canvas_size.y; y += grid)
            dl->AddLine({ app.canvas_pos.x,     app.canvas_pos.y + y },
                        { cBR.x,                app.canvas_pos.y + y }, grid_col);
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

        // ── Draw trajectory lines (same drone across adjacent frames) ─────
        if (app.show_trajectories && app.fleet_solved) {
            auto ef = get_export_frames(app);
            // Find current frame index in export frames
            int cur_fi = -1;
            for (int efi=0; efi<(int)ef.size(); ++efi)
                if (ef[efi]==app.cur) { cur_fi = efi; break; }
            if (cur_fi >= 0) {
                // Draw lines to previous and next frame for each drone
                for (int delta : {-1, 1}) {
                    int adj_fi = cur_fi + delta;
                    if (adj_fi < 0 || adj_fi >= (int)ef.size()) continue;
                    int adj_ii = ef[adj_fi];
                    if (adj_ii < 0 || adj_ii >= (int)app.images.size()) continue;
                    const auto& adj_img = app.images[adj_ii];
                    for (const auto& pt : img.pts) {
                        if (pt.drone_id < 0) continue;
                        for (const auto& apt : adj_img.pts) {
                            if (apt.drone_id == pt.drone_id) {
                                ImVec2 sp1 = img_to_screen(app, pt.x, pt.y);
                                ImVec2 sp2 = img_to_screen(app, apt.x, apt.y);
                                ImU32 line_col = delta < 0
                                    ? IM_COL32(80,140,255,80)   // blue = from previous
                                    : IM_COL32(255,140,40,80);  // orange = to next
                                dl->AddLine(sp1, sp2, line_col, 1.0f);
                                break;
                            }
                        }
                    }
                }
            }
        }

        // ── Draw annotated points ──────────────────────────────────────────
        for (int i = 0; i < (int)img.pts.size(); ++i) {
            const auto& pt   = img.pts[i];

            // Skip points whose class is hidden
            bool cls_hidden = (pt.class_id < (int)app.classes.size())
                              && !app.classes[pt.class_id].visible;
            if (cls_hidden) continue;

            ImVec2      sp   = img_to_screen(app, pt.x, pt.y);
            bool        sel  = (i == app.selected_pt);
            bool        hov  = (i == app.hovered_pt);
            float       rad  = sel ? 7.0f : 5.0f;

            // LED-off drones: render as dim hollow circles
            if (!pt.led_on) {
                dl->AddCircle(sp, rad, IM_COL32(60, 60, 60, 120), 0, 1.0f);
                if (app.show_drone_ids && pt.drone_id >= 0 && app.zoom > 0.3f) {
                    char did[12]; snprintf(did, sizeof(did), "%d", pt.drone_id);
                    dl->AddText({sp.x+rad+2, sp.y-6}, IM_COL32(80,80,80,150), did);
                }
                continue;
            }

            ImU32 col = pt.color;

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

            // Label: show drone_id if available, otherwise index
            if (app.zoom > 0.4f) {
                char idx[16];
                if (app.show_drone_ids && pt.drone_id >= 0)
                    snprintf(idx, sizeof(idx), "D%d", pt.drone_id);
                else
                    snprintf(idx, sizeof(idx), "%d", i + 1);
                dl->AddText({ sp.x + rad + 3.0f, sp.y - 8.0f },
                             IM_COL32(255, 255, 255, 220), idx);
            }
        }


        dl->PopClipRect();

    } else {
        // Empty state
        const char* msg = "Drop images here or paste path in Images panel";
        ImVec2 ts = ImGui::CalcTextSize(msg);
        dl->AddText({ app.canvas_pos.x + (app.canvas_size.x - ts.x) * 0.5f,
                      app.canvas_pos.y + (app.canvas_size.y - ts.y) * 0.5f },
                    IM_COL32(100, 100, 110, 255), msg);
    }


    // ── Cursor: crosshair + eraser circle / color preview ────────────────────
    if (app.cursor_in_canvas) {
        ImVec2 mp = ImGui::GetMousePos();
        dl->AddLine({app.canvas_pos.x,mp.y},{cBR.x,mp.y},IM_COL32(255,255,255,30),1.0f);
        dl->AddLine({mp.x,app.canvas_pos.y},{mp.x,cBR.y},IM_COL32(255,255,255,30),1.0f);
        if (has_image) {
            const auto& cimg = app.images[app.cur];
            ImU32 col = sample_nearby_color(cimg, app.img_cursor_x, app.img_cursor_y, 2);
            dl->AddCircleFilled(mp, 5.5f, IM_COL32(0,0,0,180));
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

    // ── Left-click: add point ───────────────────────────────────────────────
    if (ImGui::IsItemClicked(ImGuiMouseButton_Left) && !app.is_panning && has_image) {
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
    if (ImGui::IsItemClicked(ImGuiMouseButton_Right)&&!app.is_panning
        &&app.hovered_pt>=0&&has_image) {
        app.images[app.cur].pts.erase(
            app.images[app.cur].pts.begin()+app.hovered_pt);
        app.hovered_pt=-1; app.selected_pt=-1;
    }

    // ── Keyboard shortcuts ────────────────────────────────────────────────────
    if (!io_wants_text) {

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
                // Sync export preview
                if (!app.export_playing) {
                    auto ef=get_export_frames(app);
                    for (int efi=0;efi<(int)ef.size();++efi)
                        if(ef[efi]==app.cur){app.export_cur_frame=efi;break;}
                }
            }
            if (ImGui::IsKeyPressed(ImGuiKey_RightArrow)&&
                app.cur<(int)app.images.size()-1) {
                app.cur++;app.selected_pt=-1;app.pending_fit=true;app.last_complexity=-1.f;
                if (!app.export_playing) {
                    auto ef=get_export_frames(app);
                    for (int efi=0;efi<(int)ef.size();++efi)
                        if(ef[efi]==app.cur){app.export_cur_frame=efi;break;}
                }
            }
            for (int k=0;k<std::min((int)app.classes.size(),8);++k)
                if(ImGui::IsKeyPressed((ImGuiKey)(ImGuiKey_1+k))) app.active_cls=k;

            // Ctrl+C = copy selected images, Ctrl+X = cut
            bool ctrl = ImGui::GetIO().KeyCtrl;
            if (ctrl && (ImGui::IsKeyPressed(ImGuiKey_C) || ImGui::IsKeyPressed(ImGuiKey_X))) {
                bool is_cut = ImGui::IsKeyPressed(ImGuiKey_X);
                app.clipboard.clear();
                app.clipboard_cut = is_cut;
                for (int ci=0; ci<(int)app.images.size(); ++ci) {
                    if (ci<(int)app.img_selected.size() && app.img_selected[ci]) {
                        auto& im = app.images[ci];
                        App::ClipEntry ce;
                        ce.path = im.path; ce.display_name = im.display_name;
                        ce.folder_group = im.folder_group; ce.pts = im.pts;
                        ce.w = im.w; ce.h = im.h;
                        app.clipboard.push_back(std::move(ce));
                    }
                }
                if (is_cut) {
                    // Remove cut images (reverse order)
                    for (int ci=(int)app.images.size()-1; ci>=0; --ci)
                        if (ci<(int)app.img_selected.size() && app.img_selected[ci])
                            remove_image(app, ci);
                }
                if (!app.clipboard.empty())
                    app.pipeline_log = (is_cut?"Cut ":"Copied ") +
                        std::to_string(app.clipboard.size()) + " image(s)";
            }
            // Ctrl+V = paste into current folder group
            if (ctrl && ImGui::IsKeyPressed(ImGuiKey_V) && !app.clipboard.empty()) {
                std::string target_group = "(root)";
                if (app.cur >= 0 && app.cur < (int)app.images.size())
                    target_group = app.images[app.cur].folder_group;
                int pasted = 0;
                for (auto& ce : app.clipboard) {
                    // Reload the image from disk
                    if (!fs::exists(ce.path)) continue;
                    add_image(app, ce.path.string());
                    // Set the folder group to target and restore points
                    auto& added = app.images.back();
                    added.folder_group = target_group;
                    added.pts = ce.pts;
                    resample_point_colors(added);
                    ++pasted;
                }
                if (!app.clipboard_cut) {
                    // copy keeps clipboard; cut clears after paste
                } else {
                    app.clipboard.clear();
                }
                app.pipeline_log = "Pasted " + std::to_string(pasted) + " image(s)";
            }
            // O = toggle onion skin
            if (ImGui::IsKeyPressed(ImGuiKey_O) && !ctrl)
                app.onion_skin = !app.onion_skin;
            // Z = toggle auto zoom (actual size)
            if (ImGui::IsKeyPressed(ImGuiKey_Z) && !ctrl) {
                app.auto_zoom = !app.auto_zoom;
                app.pending_fit = true;
            }
            }

    ImGui::End(); // Canvas window
}

// ── Status Bar ────────────────────────────────────────────────────────────────

static void draw_statusbar(const App& app) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const float h = 24.0f;
    ImGui::SetNextWindowPos({ vp->WorkPos.x, vp->WorkPos.y + vp->WorkSize.y - h });
    ImGui::SetNextWindowSize({ vp->WorkSize.x, h });
    ImGui::SetNextWindowBgAlpha(0.95f);

    ImGuiWindowFlags flags =
        ImGuiWindowFlags_NoDecoration   | ImGuiWindowFlags_NoInputs     |
        ImGuiWindowFlags_NoMove         | ImGuiWindowFlags_NoScrollbar  |
        ImGuiWindowFlags_NoSavedSettings| ImGuiWindowFlags_NoBringToFrontOnFocus;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, { 8.0f, 4.0f });
    ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, { 0.0f, 0.0f });
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.114f,0.114f,0.114f,1.0f)); // #1D1D1D
    ImGui::Begin("##statusbar", nullptr, flags);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);

    if (app.cur >= 0 && !app.images.empty()) {
        const auto& img = app.images[app.cur];
        std::string dname = img.display_name.empty()
            ? img.path.filename().string() : img.display_name;
        const char* cls = app.active_cls < (int)app.classes.size()
            ? app.classes[app.active_cls].name.c_str() : "--";
        // Blender-style: compact info segments
        ImGui::TextDisabled("Image");
        ImGui::SameLine(); ImGui::Text("%d/%d", app.cur+1, (int)app.images.size());
        ImGui::SameLine(); ImGui::TextDisabled("|");
        ImGui::SameLine(); ImGui::Text("%s", dname.c_str());
        ImGui::SameLine(); ImGui::TextDisabled("|");
        ImGui::SameLine(); ImGui::Text("%dx%d", img.w, img.h);
        ImGui::SameLine(); ImGui::TextDisabled("|");
        ImGui::SameLine(); ImGui::Text("Pts: %d", (int)img.pts.size());
        ImGui::SameLine(); ImGui::TextDisabled("|");
        ImGui::SameLine(); ImGui::Text("%.0f%%", app.zoom*100.f);
        ImGui::SameLine(); ImGui::TextDisabled("|");
        ImGui::SameLine(); ImGui::Text("(%.0f,%.0f)", app.img_cursor_x, app.img_cursor_y);
        ImGui::SameLine(); ImGui::TextDisabled("|");
        ImGui::SameLine(); ImGui::Text("%s", cls);
        if (app.onion_skin) {
            ImGui::SameLine(); ImGui::TextDisabled("|");
            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(237,91,33,255));
            ImGui::Text("ONION");
            ImGui::PopStyleColor();
        }
    } else {
        ImGui::TextDisabled(
            "Drop images to begin | LMB add | RMB remove | Scroll zoom | "
            "Space pan | F fit | Z 100%% | O onion | Ctrl+C/X/V clipboard");
    }

    ImGui::End();
}

// ── X11 error handler (WSL2 defense) ─────────────────────────────────────────
// WSL2's XWayland sends stale RANDR output IDs and other non-fatal X errors
// that the default handler treats as fatal (calls exit()).  We install a
// custom handler via dlopen/dlsym so we don't need an X11 link dependency.
// All errors routed here are non-fatal by X11 protocol definition — truly
// fatal errors go through the separate IO error handler instead.
#ifdef __linux__
struct MinimalXErrorEvent {
    int           type;
    void*         display;
    unsigned long serial;
    unsigned char error_code;
    unsigned char request_code;
    unsigned char minor_code;
    unsigned long resourceid;
};
using XErrorHandlerFn = int(*)(void*, MinimalXErrorEvent*);
using XSetErrorHandlerFn = XErrorHandlerFn(*)(XErrorHandlerFn);

static int permissive_x11_error_handler(void* /*display*/, MinimalXErrorEvent* ev) {
    // Log but don't crash.  error_code 0 = Success, everything else is a
    // non-fatal protocol error.  On WSL2 the most common is BadRROutput (req 139).
    SDL_Log("X11 error suppressed: error_code=%d request=%d minor=%d serial=%lu",
            (int)ev->error_code, (int)ev->request_code,
            (int)ev->minor_code, ev->serial);
    return 0; // ignored by Xlib, but convention is 0
}

static void install_permissive_x11_handler() {
    void* libx11 = dlopen("libX11.so.6", RTLD_LAZY | RTLD_NOLOAD);
    if (!libx11) libx11 = dlopen("libX11.so.6", RTLD_LAZY);
    if (!libx11) libx11 = dlopen("libX11.so", RTLD_LAZY);
    if (!libx11) return; // not an X11 session — nothing to do
    auto setter = (XSetErrorHandlerFn)dlsym(libx11, "XSetErrorHandler");
    if (setter) setter(permissive_x11_error_handler);
    // intentionally leak the dlopen handle — it must stay loaded
}

// Detect WSL2 — needed to choose the right renderer.
// On WSL2, the OpenGL renderer hangs in glXSwapBuffers because XWayland
// forwards GL buffer swaps to the WSLg Wayland compositor, and Mesa
// blocks waiting for a frame callback that never arrives.
static bool detect_wsl2() {
    if (getenv("WSL_DISTRO_NAME") || getenv("WSL_INTEROP")) return true;
    std::ifstream f("/proc/version");
    if (f) {
        std::string line;
        std::getline(f, line);
        for (char& c : line) c = (char)tolower((unsigned char)c);
        if (line.find("microsoft") != std::string::npos) return true;
    }
    return false;
}
#endif

// ── Main ──────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    SDL_SetAppMetadata("CoordLabeler", "1.0.0", "com.tools.coordlabeler");

    // ── Platform detection ───────────────────────────────────────────────────
#ifdef __linux__
    install_permissive_x11_handler(); // safety net if X11 ends up being used
    bool wsl2 = detect_wsl2();
#else
    bool wsl2 = false;
#endif

    // ── Driver selection ─────────────────────────────────────────────────────
    // WSL2+WSLg: let SDL use the Wayland driver (auto-detected via
    // WAYLAND_DISPLAY).  DO NOT force X11 — XWayland on WSLg creates
    // windows that never become visible because the X11→XWayland→weston
    // window-mapping proxy is broken on many WSLg versions.
    //
    // With the Wayland driver + software renderer the path is:
    //   SDL software renderer → wl_shm buffer → weston → display
    // No XWayland, no OpenGL, no DRI3, no frame callbacks.
    //
    // Native Linux: no hints set — SDL3 auto-detects the best driver.
    // The RANDR and NODIRECTCOLOR hints are harmless if Wayland is chosen.
    if (!wsl2) {
        // Not WSL2: these hints only matter if X11 is picked, and they
        // prevent BadRROutput on systems with stale RANDR outputs.
        SDL_SetHint("SDL_VIDEO_X11_XRANDR", "0");
        SDL_SetHint("SDL_VIDEO_X11_NODIRECTCOLOR", "1");
    }
    // On WSL2 we set no driver hint — SDL3 will pick Wayland via WSLg's
    // WAYLAND_DISPLAY env var, which is exactly what we want.

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        SDL_Log("SDL_Init failed: %s", SDL_GetError());
        // If Wayland failed on WSL2, try falling back to X11
        if (wsl2) {
            SDL_Log("Retrying with X11 driver...");
            SDL_SetHint("SDL_VIDEO_DRIVER", "x11");
            SDL_SetHint("SDL_VIDEO_X11_XRANDR", "0");
            SDL_SetHint("SDL_VIDEO_X11_NODIRECTCOLOR", "1");
            if (!SDL_Init(SDL_INIT_VIDEO)) {
                SDL_Log("SDL_Init (X11 fallback): %s", SDL_GetError());
                return 1;
            }
        } else {
            return 1;
        }
    }
    SDL_Log("Video driver: %s", SDL_GetCurrentVideoDriver());
    if (wsl2) SDL_Log("WSL2 detected");

    App app;

    // Anchor the CSV directory to the executable's folder so the output never
    // lands in a random working directory regardless of how the app is launched.
    {
        const char* sdl_base = SDL_GetBasePath();
        app.base_path = sdl_base ? sdl_base : "";
    }

    app.window = SDL_CreateWindow(
        "CoordLabeler — Drone Light Show Annotation Tool",
        1280, 800,
        SDL_WINDOW_RESIZABLE);
    if (!app.window) {
        SDL_Log("SDL_CreateWindow: %s", SDL_GetError());
        return 1;
    }
    SDL_SetWindowPosition(app.window, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);
    SDL_ShowWindow(app.window);

    // ── Renderer ──────────────────────────────────────────────────────────────
    // On WSL2, ALWAYS use the software renderer.  Every GPU-accelerated path
    // through WSLg hangs or produces blank frames:
    //   Wayland+GL  → EGL swap blocks waiting for compositor
    //   X11+GL      → glXSwapBuffers blocks on DRI3/XWayland
    //   X11+Vulkan  → similar compositor sync issues
    // The software renderer works because it uses simple SHM buffer sharing
    // (wl_shm on Wayland, XShmPutImage on X11) which doesn't need GPU sync.
    if (wsl2) {
        SDL_Log("WSL2: forcing software renderer");
        app.renderer = SDL_CreateRenderer(app.window, "software");
    } else {
        app.renderer = SDL_CreateRenderer(app.window, nullptr);
    }
    if (!app.renderer) {
        SDL_Log("Primary renderer failed (%s), trying software fallback", SDL_GetError());
        app.renderer = SDL_CreateRenderer(app.window, "software");
    }
    if (!app.renderer) {
        SDL_Log("SDL_CreateRenderer: %s", SDL_GetError());
        return 1;
    }
    SDL_Log("Renderer: %s", SDL_GetRendererName(app.renderer));

    // VSync: try adaptive (-1) first — it drops to immediate rendering when
    // a frame misses the deadline, which prevents the indefinite hang that
    // VSync=1 causes on systems without a hardware vblank signal (WSL2, VMs,
    // software renderers).  Fall back to disabled (0) if adaptive isn't
    // supported; never unconditionally enable VSync=1.
    if (!SDL_SetRenderVSync(app.renderer, -1)) {
        SDL_Log("Adaptive VSync unavailable, disabling VSync");
        SDL_SetRenderVSync(app.renderer, 0);
    }

    // ── ImGui ────────────────────────────────────────────────────────────────
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.IniFilename = "coordlabeler.ini";

    // ── Blender-inspired professional dark theme ──────────────────────────────
    ImGui::StyleColorsDark();
    ImGuiStyle& s = ImGui::GetStyle();

    // Geometry — flat industrial look, minimal rounding
    s.WindowRounding        = 0.0f;   // Blender: hard edges on windows
    s.ChildRounding         = 0.0f;
    s.FrameRounding         = 3.0f;   // slight rounding on inputs/buttons
    s.GrabRounding          = 2.0f;
    s.PopupRounding         = 2.0f;
    s.ScrollbarRounding     = 2.0f;
    s.TabRounding           = 3.0f;
    s.WindowBorderSize      = 1.0f;
    s.FrameBorderSize       = 0.0f;
    s.PopupBorderSize       = 1.0f;
    s.WindowPadding         = {  6.0f,  6.0f };  // dense
    s.FramePadding          = {  5.0f,  3.0f };
    s.ItemSpacing           = {  5.0f,  4.0f };
    s.ItemInnerSpacing      = {  4.0f,  3.0f };
    s.IndentSpacing         = 14.0f;
    s.ScrollbarSize         = 12.0f;
    s.GrabMinSize           = 8.0f;
    s.SeparatorTextBorderSize = 2.0f;

    // Blender palette
    // bg:     #303030  #333  #383838  #282828  #1D1D1D
    // accent: #4B7DC6 (blue)  #ED5B21 (orange)  #CC3333 (red)
    // text:   #E5E5E5 (primary)  #999 (secondary)
    auto& c = s.Colors;
    c[ImGuiCol_WindowBg]            = ImVec4(0.188f,0.188f,0.188f,1.0f); // #303030
    c[ImGuiCol_ChildBg]             = ImVec4(0.173f,0.173f,0.173f,1.0f); // #2C2C2C
    c[ImGuiCol_PopupBg]             = ImVec4(0.200f,0.200f,0.200f,0.98f);// #333
    c[ImGuiCol_Border]              = ImVec4(0.102f,0.102f,0.102f,1.0f); // #1A1A1A
    c[ImGuiCol_BorderShadow]        = ImVec4(0,0,0,0);
    c[ImGuiCol_FrameBg]             = ImVec4(0.157f,0.157f,0.157f,1.0f); // #282828
    c[ImGuiCol_FrameBgHovered]      = ImVec4(0.220f,0.220f,0.220f,1.0f); // #383838
    c[ImGuiCol_FrameBgActive]       = ImVec4(0.267f,0.267f,0.267f,1.0f); // #444
    c[ImGuiCol_TitleBg]             = ImVec4(0.114f,0.114f,0.114f,1.0f); // #1D1D1D
    c[ImGuiCol_TitleBgActive]       = ImVec4(0.157f,0.157f,0.157f,1.0f); // #282828
    c[ImGuiCol_TitleBgCollapsed]    = ImVec4(0.114f,0.114f,0.114f,0.75f);
    c[ImGuiCol_MenuBarBg]           = ImVec4(0.157f,0.157f,0.157f,1.0f);
    c[ImGuiCol_ScrollbarBg]         = ImVec4(0.157f,0.157f,0.157f,0.6f);
    c[ImGuiCol_ScrollbarGrab]       = ImVec4(0.310f,0.310f,0.310f,1.0f); // #4F4F4F
    c[ImGuiCol_ScrollbarGrabHovered]= ImVec4(0.400f,0.400f,0.400f,1.0f);
    c[ImGuiCol_ScrollbarGrabActive] = ImVec4(0.470f,0.470f,0.470f,1.0f);
    c[ImGuiCol_CheckMark]           = ImVec4(0.294f,0.490f,0.776f,1.0f); // #4B7DC6
    c[ImGuiCol_SliderGrab]          = ImVec4(0.294f,0.490f,0.776f,0.9f);
    c[ImGuiCol_SliderGrabActive]    = ImVec4(0.380f,0.570f,0.860f,1.0f);
    c[ImGuiCol_Button]              = ImVec4(0.251f,0.251f,0.251f,1.0f); // #404040
    c[ImGuiCol_ButtonHovered]       = ImVec4(0.314f,0.314f,0.314f,1.0f); // #505050
    c[ImGuiCol_ButtonActive]        = ImVec4(0.294f,0.490f,0.776f,0.6f);
    c[ImGuiCol_Header]              = ImVec4(0.220f,0.220f,0.220f,1.0f); // #383838
    c[ImGuiCol_HeaderHovered]       = ImVec4(0.294f,0.490f,0.776f,0.3f);
    c[ImGuiCol_HeaderActive]        = ImVec4(0.294f,0.490f,0.776f,0.5f);
    c[ImGuiCol_Separator]           = ImVec4(0.137f,0.137f,0.137f,1.0f); // #232323
    c[ImGuiCol_SeparatorHovered]    = ImVec4(0.294f,0.490f,0.776f,0.6f);
    c[ImGuiCol_SeparatorActive]     = ImVec4(0.294f,0.490f,0.776f,0.9f);
    c[ImGuiCol_ResizeGrip]          = ImVec4(0.294f,0.490f,0.776f,0.15f);
    c[ImGuiCol_ResizeGripHovered]   = ImVec4(0.294f,0.490f,0.776f,0.50f);
    c[ImGuiCol_ResizeGripActive]    = ImVec4(0.294f,0.490f,0.776f,0.90f);
    c[ImGuiCol_Tab]                 = ImVec4(0.173f,0.173f,0.173f,1.0f); // #2C2C2C
    c[ImGuiCol_TabHovered]          = ImVec4(0.294f,0.490f,0.776f,0.3f);
    c[ImGuiCol_TabActive]           = ImVec4(0.220f,0.310f,0.490f,1.0f);
    c[ImGuiCol_TabUnfocused]        = ImVec4(0.157f,0.157f,0.157f,1.0f);
    c[ImGuiCol_TabUnfocusedActive]  = ImVec4(0.200f,0.260f,0.400f,0.8f);
    c[ImGuiCol_DockingPreview]      = ImVec4(0.294f,0.490f,0.776f,0.5f);
    c[ImGuiCol_DockingEmptyBg]      = ImVec4(0.114f,0.114f,0.114f,1.0f);
    c[ImGuiCol_PlotLines]           = ImVec4(0.294f,0.490f,0.776f,1.0f);
    c[ImGuiCol_PlotHistogram]       = ImVec4(0.929f,0.357f,0.129f,0.9f); // #ED5B21 orange
    c[ImGuiCol_TableHeaderBg]       = ImVec4(0.173f,0.173f,0.173f,1.0f);
    c[ImGuiCol_TableBorderStrong]   = ImVec4(0.137f,0.137f,0.137f,1.0f);
    c[ImGuiCol_TableBorderLight]    = ImVec4(0.173f,0.173f,0.173f,1.0f);
    c[ImGuiCol_TextSelectedBg]      = ImVec4(0.294f,0.490f,0.776f,0.3f);
    c[ImGuiCol_DragDropTarget]      = ImVec4(0.929f,0.357f,0.129f,0.9f); // orange
    c[ImGuiCol_NavHighlight]        = ImVec4(0,0,0,0);
    c[ImGuiCol_Text]                = ImVec4(0.898f,0.898f,0.898f,1.0f); // #E5E5E5
    c[ImGuiCol_TextDisabled]        = ImVec4(0.600f,0.600f,0.600f,1.0f); // #999
    c[ImGuiCol_ModalWindowDimBg]    = ImVec4(0.0f, 0.0f, 0.0f, 0.55f);

    ImGui_ImplSDL3_InitForSDLRenderer(app.window, app.renderer);
    ImGui_ImplSDLRenderer3_Init(app.renderer);

    // CLI: pre-load any images passed as arguments
    for (int i = 1; i < argc; ++i)
        add_image(app, argv[i]);

    // ── Main Loop ─────────────────────────────────────────────────────────────
    // Use SDL_PollEvent + SDL_Delay instead of SDL_WaitEventTimeout.
    // SDL_WaitEventTimeout blocks on select()/poll() of the display-server
    // fd, which can hang indefinitely on some backends (X11 through XWayland,
    // certain WSL2 configs).  SDL_PollEvent is guaranteed non-blocking.
    //   • Continuous  (≤16 ms)  — cursor hovering canvas, live preview, pan.
    //   • Idle        (16 ms)   — sleep then re-check for events.
    bool needs_redraw = true;   // always draw the very first frame

    while (app.running) {
        // ── Determine whether we need continuous updates this iteration ──────
        bool continuous = app.cursor_in_canvas
                       || app.is_panning
                       || app.export_playing
                       || (app.anim.processing_frame >= 0)
                       || app.auto_place_mode;

        // ── Poll events (non-blocking) ───────────────────────────────────────
        SDL_Event ev;
        bool got_event = SDL_PollEvent(&ev);

        if (got_event) {
            // Drain all pending events in one batch before rendering
            do {
                ImGui_ImplSDL3_ProcessEvent(&ev);
                switch (ev.type) {
                case SDL_EVENT_QUIT:
                    app.running = false;
                    break;
                case SDL_EVENT_KEY_DOWN:
                    // Escape handled by ImGui handler below (respects text focus)
                    break;
                case SDL_EVENT_DROP_FILE:
                    if (ev.drop.data) {
                        if (is_anim_ext(fs::path(ev.drop.data)))
                            load_animation(app, ev.drop.data);
                        else
                            add_image(app, ev.drop.data);
                    }
                    break;
                }
            } while (SDL_PollEvent(&ev));
            needs_redraw = true;
        } else {
            // No events pending — sleep to avoid busy-spinning.
            // Continuous mode: ~60 fps.  Idle mode: lower cadence saves CPU.
            SDL_Delay(continuous ? 16 : 100);
            if (continuous) needs_redraw = true;
        }

        // ── Flush dialog results ─────────────────────────────────────────────
        {
            std::unique_lock<std::mutex> lk(app.dialog_mtx);
            if (!app.pending_files.empty()) {
                std::vector<std::string> vids, imgs;
                for (auto& p : app.pending_files) {
                    if (is_anim_ext(fs::path(p))) vids.push_back(p);
                    else imgs.push_back(p);
                }
                app.pending_files.clear();
                lk.unlock();
                for (auto& v : vids) load_animation(app, v); // breaks into frames
                for (auto& p : imgs) add_image(app, p);
                lk.lock();
                needs_redraw = true;
            }
            if (!app.pending_img_folder.empty()) {
                std::string folder = app.pending_img_folder;
                app.pending_img_folder.clear();
                lk.unlock();
                add_images_from_folder(app, folder);
                lk.lock();
                // Process collected files with vid/img separation
                std::vector<std::string> vids2, imgs2;
                for (auto& p : app.pending_files) {
                    if (is_anim_ext(fs::path(p))) vids2.push_back(p);
                    else imgs2.push_back(p);
                }
                app.pending_files.clear();
                lk.unlock();
                for (auto& v : vids2) load_animation(app, v);
                for (auto& p : imgs2) add_image(app, p);
                lk.lock();
                app.import_root.clear();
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


        // ── Export preview playback tick ──────────────────────────────────────
        if (app.export_playing) {
            auto frames_tick = get_selected_export_frames(app);
            int total_tick = (int)frames_tick.size();
            if (total_tick > 0) {
                double now_ms = (double)SDL_GetTicks();
                double frame_ms = (app.export_fps > 0.f) ? 1000.0/app.export_fps : 41.0;
                if (now_ms - app.export_last_tick >= frame_ms) {
                    app.export_last_tick = now_ms;
                    app.export_cur_frame++;
                    if (app.export_cur_frame >= total_tick) {
                        if (app.export_loop)
                            app.export_cur_frame = 0;
                        else {
                            app.export_cur_frame = total_tick - 1;
                            app.export_playing = false;
                        }
                    }
                    // Sync canvas to current frame
                    int ii = frames_tick[app.export_cur_frame];
                    if (ii>=0 && ii<(int)app.images.size())
                        app.cur = ii;
                    needs_redraw = true;
                }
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
        draw_panel_export_preview(app);
        draw_canvas(app);
        draw_statusbar(app);

        ImGui::Render();
        SDL_SetRenderDrawColor(app.renderer, 40, 40, 40, 255);
        SDL_RenderClear(app.renderer);
        ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), app.renderer);
        SDL_RenderPresent(app.renderer);
        // WSL2/XWayland safety: ensure cursor is never left hidden
        SDL_ShowCursor();
    }

    // Cleanup
    if (app.preview_tex) SDL_DestroyTexture(app.preview_tex);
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