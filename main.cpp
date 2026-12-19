// ============================================================================
//  DroneShow — Drone Light Show Design Software
//  SDL3 + Dear ImGui
// ============================================================================
//  Architecture (from design doc):
//
//  INITIALIZATION:
//    1. Input       — load frames
//    2. Perception  — Sobel edge detection (approximates HED for real video)
//    3. Segmentation— connected components → region map
//    4. Budget Plan — Hungarian + greedy (global allocation, pre-planned)
//    5. Point Init  — place drones, assign IDs, set ACTIVE/RESERVED status
//    6. Persistent  — single source of truth, change requires a reason
//
//  TEMPORAL LOOP (per frame):
//    1. Change Detection        — compare region maps
//    2. Region Lifecycle        — appear/disappear/merge/split via budget
//    3. Motion Estimation       — centroid-based + patch optical flow
//    4. Region Classification   — STATIC / MOVING / DEFORMING
//    5. Point Propagation       — apply rigid transform to MOVING regions
//    6. Local Update            — Hungarian re-match for DEFORMING regions
//    7. Constraints             — spacing, smoothing, epsilon threshold
//    8. Attribute Mapping       — sample color from frame
//    9. Output                  — (id, x, y, t, r, g, b, status)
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
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <dlfcn.h>
#endif

namespace fs = std::filesystem;

#include "pipeline.hpp"
// ══════════════════════════════════════════════════════════════════════════════
//  MEDIA LOADING (adapted from original code, updated for FrameData)
// ══════════════════════════════════════════════════════════════════════════════

struct AnimState {
    std::string      source_path;
    std::vector<int> frame_indices; // indices into App::frames
    int              cur_frame = 0;
    float            fps = 12.f;
    std::string      tmp_dir;
    int total() const { return (int)frame_indices.size(); }
};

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
    return is_video_ext(p) ||
           [](std::string e){for(char&c:e)c=(char)tolower((unsigned char)c);return e==".gif";}(p.extension().string());
}

static std::string make_tmp_dir(const std::string& base) {
    std::string dir = (fs::path(base)/"droneshow_tmp").string();
    std::error_code ec; fs::create_directories(dir, ec);
    return dir;
}

// ══════════════════════════════════════════════════════════════════════════════
//  APP STATE
// ══════════════════════════════════════════════════════════════════════════════
struct App {
    // SDL
    SDL_Window*   window   = nullptr;
    SDL_Renderer* renderer = nullptr;
    bool          running  = true;

    // Frames (the unified data store — replaces ImageEntry)
    std::vector<FrameData> frames;
    int  cur         = -1;
    bool pending_fit = false;
    bool auto_zoom   = true;

    // Animation
    bool      anim_active = false;
    AnimState anim;

    // Pipeline
    PipelineConfig   cfg;
    PersistentSystem psys;
    std::vector<BudgetEntry> budget;
    bool  budget_planned    = false;
    bool  pipeline_ran      = false;
    std::string pipeline_log;
    float pipeline_progress = 0.f;
    std::atomic<bool> thread_busy{false};
    std::thread       worker;

    // Canvas viewport
    ImVec2 canvas_pos, canvas_size;
    float zoom = 1.f, pan_x = 0, pan_y = 0;
    bool  is_panning = false;
    ImVec2 pan_start_mouse;
    float  pan_start_x = 0, pan_start_y = 0;
    float  img_cursor_x = 0, img_cursor_y = 0;
    bool   cursor_in_canvas = false;

    // Hovered / selected drone
    int hovered_drone = -1;
    int selected_drone = -1;

    // Export
    float  export_fps      = 24.f;
    float  export_pt_size  = 3.f;
    float  export_opacity  = 1.f;
    float  export_border   = 0.f;
    bool   export_circle   = true;
    float  export_bg_r = 0, export_bg_g = 0, export_bg_b = 0;
    float  export_progress = 0.f;
    int    export_mode     = 0; // 0=drones only, 1=images, 2=combined
    char   export_stem[256] = "droneshow";
    char   export_dir[512]  = "";
    std::string export_status;
    bool   export_playing  = false;
    bool   export_loop     = true;
    int    export_cur_frame = 0;
    double export_last_tick = 0.0;
    bool   export_preview_on = true;

    // Preview texture
    SDL_Texture* preview_tex   = nullptr;
    int          preview_tex_w = 0, preview_tex_h = 0;

    // Onion skin
    bool  onion_skin   = false;
    int   onion_before = 2, onion_after = 1;
    float onion_opacity = 0.25f;

    // File dialogs
    std::mutex               dialog_mtx;
    std::vector<std::string> pending_files;
    bool   dialog_open       = false;
    bool   folder_dialog_open = false;
    std::string pending_img_folder;
    std::string pending_export_dir;
    char   path_input[1024] = {};

    // ffmpeg
    char ffmpeg_path[512] = {};
    std::string ffmpeg_resolved;

    // Misc
    std::string base_path;
    std::atomic<float> load_progress{0.f};
};

// ── Coordinate Transforms ─────────────────────────────────────────────────────
static ImVec2 img_to_screen(const App& app, float ix, float iy) {
    return {app.canvas_pos.x + app.pan_x + ix*app.zoom,
            app.canvas_pos.y + app.pan_y + iy*app.zoom};
}
static ImVec2 screen_to_img(const App& app, float sx, float sy) {
    return {(sx - app.canvas_pos.x - app.pan_x) / app.zoom,
            (sy - app.canvas_pos.y - app.pan_y) / app.zoom};
}
static void fit_image(App& app) {
    if (app.cur < 0 || app.frames.empty() || app.canvas_size.x <= 0) return;
    auto& fd = app.frames[app.cur];
    if (app.auto_zoom) {
        float sx = app.canvas_size.x / (float)fd.w;
        float sy = app.canvas_size.y / (float)fd.h;
        app.zoom = std::min(sx, sy) * 0.94f;
    } else {
        app.zoom = 1.f;
    }
    app.pan_x = (app.canvas_size.x - fd.w*app.zoom) * 0.5f;
    app.pan_y = (app.canvas_size.y - fd.h*app.zoom) * 0.5f;
}

// ── ffmpeg detection ──────────────────────────────────────────────────────────
static std::string find_ffmpeg(App& app) {
    if (!app.ffmpeg_resolved.empty()) return app.ffmpeg_resolved;
    if (app.ffmpeg_path[0]) { app.ffmpeg_resolved = app.ffmpeg_path; return app.ffmpeg_resolved; }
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
    const char* cands[] = {"ffmpeg","/usr/bin/ffmpeg","/usr/local/bin/ffmpeg",nullptr};
    for (int i = 0; cands[i]; i++) {
        std::string test = std::string(cands[i])+" -version > /dev/null 2>&1";
        if (system(test.c_str()) == 0) { app.ffmpeg_resolved = cands[i]; return app.ffmpeg_resolved; }
    }
    return "";
}

// ── Frame loading ─────────────────────────────────────────────────────────────
static void add_frame(App& app, const std::string& path) {
    int w = 0, h = 0, comp = 0;
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &comp, 4);
    if (!data) { SDL_Log("Cannot load: %s", path.c_str()); return; }

    FrameData fd;
    fd.w = w; fd.h = h;
    fd.pixels.assign(data, data + (size_t)w*h*4);
    fd.label = fs::path(path).filename().string();
    fd.anim_frame_idx = -1;

    SDL_Surface* surf = SDL_CreateSurfaceFrom(w, h, SDL_PIXELFORMAT_RGBA32, data, w*4);
    fd.tex = surf ? SDL_CreateTextureFromSurface(app.renderer, surf) : nullptr;
    SDL_DestroySurface(surf);
    stbi_image_free(data);

    bool first = app.frames.empty();
    app.frames.push_back(std::move(fd));
    if (first || app.cur < 0) { app.cur = 0; app.pending_fit = true; }
    if (app.base_path.empty()) app.base_path = fs::path(path).parent_path().string();
}

static int add_anim_frame(App& app, const std::vector<uint8_t>& pixels,
                           int w, int h, int fi, const std::string& label) {
    FrameData fd;
    fd.w = w; fd.h = h;
    fd.pixels = pixels;
    fd.label  = label;
    fd.anim_frame_idx = fi;

    SDL_Surface* surf = SDL_CreateSurfaceFrom(w, h, SDL_PIXELFORMAT_RGBA32,
        const_cast<uint8_t*>(pixels.data()), w*4);
    fd.tex = surf ? SDL_CreateTextureFromSurface(app.renderer, surf) : nullptr;
    SDL_DestroySurface(surf);

    int idx = (int)app.frames.size();
    app.frames.push_back(std::move(fd));
    return idx;
}

static bool load_sequence_animation(App& app, const std::string& folder,
                                     const std::string& grp = "") {
    std::vector<fs::path> files;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(folder, ec))
        if (e.is_regular_file(ec) && is_image_ext(e.path()))
            files.push_back(e.path());
    if (files.empty()) return false;
    std::sort(files.begin(), files.end());
    std::string src = grp.empty() ? fs::path(folder).filename().string() : grp;
    app.anim.source_path = folder; app.anim.fps = 12.f;
    for (int fi = 0; fi < (int)files.size(); fi++) {
        int fw=0,fh=0,fc=0;
        uint8_t* raw = stbi_load(files[fi].string().c_str(), &fw, &fh, &fc, 4);
        if (!raw) continue;
        std::vector<uint8_t> px(raw, raw+fw*fh*4); stbi_image_free(raw);
        char lbl[128]; snprintf(lbl,sizeof(lbl),"%s_%04d",src.c_str(),fi);
        int idx = add_anim_frame(app, px, fw, fh, fi, lbl);
        app.anim.frame_indices.push_back(idx);
    }
    return !app.anim.frame_indices.empty();
}

static bool load_gif_animation(App& app, const std::string& path) {
    std::string src = fs::path(path).stem().string();
    if (src.empty()) src = "anim";
    std::string tmp = (fs::path(make_tmp_dir(app.base_path))/"gif_frames").string();
    { std::error_code ec2; fs::create_directories(tmp, ec2); }
    app.anim.tmp_dir = tmp;

    // Try ffmpeg first
    std::string ffbin = find_ffmpeg(app);
    if (!ffbin.empty()) {
        std::string np = path; for (char& c : np) if(c=='\\') c='/';
        std::string pat = (fs::path(tmp)/"frame_%05d.png").string();
        for (char& c : pat) if(c=='\\') c='/';
        std::string cmd = "\""+ffbin+"\" -y -i \""+np+"\" \""+pat+"\" 2>&1";
        if (system(cmd.c_str()) == 0) {
            std::vector<fs::path> files;
            std::error_code ec;
            for (auto& e : fs::directory_iterator(tmp, ec))
                if (e.is_regular_file(ec) && is_image_ext(e.path()))
                    files.push_back(e.path());
            if (!files.empty()) {
                std::sort(files.begin(), files.end());
                app.anim.source_path = path; app.anim.fps = 12.f;
                for (int fi=0;fi<(int)files.size();fi++) {
                    int fw=0,fh2=0,fc=0;
                    uint8_t* raw=stbi_load(files[fi].string().c_str(),&fw,&fh2,&fc,4);
                    if (!raw) continue;
                    std::vector<uint8_t> px(raw,raw+fw*fh2*4); stbi_image_free(raw);
                    char lbl[128]; snprintf(lbl,sizeof(lbl),"%s_%04d",src.c_str(),fi);
                    int idx = add_anim_frame(app, px, fw, fh2, fi, lbl);
                    app.anim.frame_indices.push_back(idx);
                }
                return !app.anim.frame_indices.empty();
            }
        }
    }

    // Fallback: stbi
    std::ifstream f2(path, std::ios::binary);
    if (!f2) return false;
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(f2)),{});
    int* delays=nullptr; int z=0, w=0, h=0, comp=0;
    uint8_t* raw = stbi_load_gif_from_memory(data.data(),(int)data.size(),&delays,&w,&h,&z,&comp,4);
    if (!raw) {
        comp=0; raw=stbi_load(path.c_str(),&w,&h,&comp,4);
        if (!raw) return false; z=1;
    }
    app.anim.source_path = path;
    float total_ms = 0.f;
    for (int fi=0;fi<z;fi++) {
        std::vector<uint8_t> fp(raw+fi*w*h*4, raw+(fi+1)*w*h*4);
        char lbl[128]; snprintf(lbl,sizeof(lbl),"%s_%04d",src.c_str(),fi);
        int idx = add_anim_frame(app, fp, w, h, fi, lbl);
        app.anim.frame_indices.push_back(idx);
        if (delays) total_ms += delays[fi];
    }
    if (delays && z > 0 && total_ms > 0) app.anim.fps = 1000.f/(total_ms/z);
    stbi_image_free(raw);
    if (delays) stbi_image_free(delays);
    return z > 0;
}

static bool load_video_animation(App& app, const std::string& path) {
    std::string src = fs::path(path).stem().string();
    if (src.empty()) src = "video";
    std::string tmp = make_tmp_dir(app.base_path);
    app.anim.tmp_dir = tmp;
    std::string np = path; for (char& c : np) if(c=='\\') c='/';
    std::string pat = (fs::path(tmp)/"frame_%05d.png").string();
    for (char& c : pat) if(c=='\\') c='/';
    std::string ffbin = find_ffmpeg(app);
    if (ffbin.empty()) { SDL_Log("ffmpeg not found"); return false; }
    std::string cmd = "\""+ffbin+"\" -y -i \""+np+"\" -vf fps="+
                      std::to_string((int)app.anim.fps)+" \""+pat+"\" 2>&1";
    if (system(cmd.c_str()) != 0) { SDL_Log("ffmpeg failed"); return false; }
    bool ok = load_sequence_animation(app, tmp, src);
    if (ok) app.anim.source_path = path;
    return ok;
}

static void load_animation(App& app, const std::string& path) {
    // Clear any existing anim frames
    if (app.anim_active) {
        for (int i = (int)app.frames.size()-1; i >= 0; i--)
            if (app.frames[i].anim_frame_idx >= 0) {
                if (app.frames[i].tex) SDL_DestroyTexture(app.frames[i].tex);
                app.frames.erase(app.frames.begin()+i);
            }
        app.anim = {}; app.anim_active = false;
    }
    app.anim.fps = 12.f;

    fs::path p(path);
    std::string ext = p.extension().string();
    for (char& c : ext) c = (char)tolower((unsigned char)c);

    bool ok = false;
    if (ext == ".gif")           ok = load_gif_animation(app, path);
    else if (is_video_ext(p))    ok = load_video_animation(app, path);
    else if (fs::is_directory(p)) ok = load_sequence_animation(app, path);
    else                         ok = load_gif_animation(app, path);

    if (ok) {
        app.anim_active = true; app.anim.cur_frame = 0;
        if (!app.anim.frame_indices.empty()) {
            app.cur = app.anim.frame_indices[0];
            app.pending_fit = true;
        }
        app.pipeline_ran = false; app.budget_planned = false;
        SDL_Log("Loaded animation: %d frames", app.anim.total());
    }
}

static void add_images_from_folder(App& app, const std::string& folder) {
    std::vector<fs::path> files;
    std::error_code ec;
    for (auto& e : fs::recursive_directory_iterator(folder, ec)) {
        if (e.is_regular_file(ec)) {
            if (is_anim_ext(e.path())) { /* handled separately */ }
            else if (is_image_ext(e.path())) files.push_back(e.path());
        }
    }
    std::sort(files.begin(), files.end());
    for (auto& f2 : files) add_frame(app, f2.string());
}

// ── Pipeline runner (background thread) ──────────────────────────────────────
static void run_full_pipeline(App& app) {
    if (app.thread_busy.load()) return;
    if (app.frames.empty()) return;
    app.thread_busy = true;
    app.pipeline_log = "Starting pipeline...";

    if (app.worker.joinable()) app.worker.join();
    app.worker = std::thread([&app]() {
        int T = (int)app.frames.size();
        app.pipeline_progress = 0.f;

        // Stage 2+3: edges + regions on all frames
        for (int f = 0; f < T; f++) {
            compute_edges(app.frames[f], app.cfg);
            compute_regions(app.frames[f], app.cfg);
            app.pipeline_progress = 0.3f * (f+1) / T;
        }

        // Stage 4: budget planning
        app.budget = plan_budget(app.frames, app.cfg.total_drones);
        app.budget_planned = true;
        app.pipeline_progress = 0.35f;

        // Stage 5: initialize drones on frame 0
        app.psys.epsilon = app.cfg.epsilon;
        initialize_drones(app.frames[0], app.psys, app.budget, app.cfg.total_drones);
        sample_colors(app.frames[0], app.psys);
        app.frames[0].drone_snapshot = app.psys.drones;
        app.frames[0].pipeline_done  = true;
        app.pipeline_progress = 0.40f;

        // Stage 6 onwards: temporal loop
        for (int f = 1; f < T; f++) {
            process_frame(app.frames[f-1], app.frames[f],
                          app.psys, app.budget, app.cfg, f);
            app.pipeline_progress = 0.40f + 0.60f*(float)f/(T-1 > 0 ? T-1 : 1);
        }

        app.pipeline_ran      = true;
        app.pipeline_progress = 1.f;
        app.pipeline_log      = "Pipeline complete — " +
            std::to_string(T) + " frames, " +
            std::to_string(app.cfg.total_drones) + " drones.";
        app.thread_busy = false;
    });
}

// ══════════════════════════════════════════════════════════════════════════════
//  FILE DIALOG HELPERS
// ══════════════════════════════════════════════════════════════════════════════
static void SDLCALL on_file_dialog(void* ud, const char* const* list, int) {
    App* a = static_cast<App*>(ud);
    std::lock_guard<std::mutex> lk(a->dialog_mtx);
    a->dialog_open = false;
    if (!list) return;
    for (int i = 0; list[i]; i++) a->pending_files.emplace_back(list[i]);
}
static void SDLCALL on_folder_dialog(void* ud, const char* const* list, int) {
    App* a = static_cast<App*>(ud);
    std::lock_guard<std::mutex> lk(a->dialog_mtx);
    a->folder_dialog_open = false;
    if (list && list[0]) a->pending_export_dir = list[0];
}

#ifdef __linux__
static std::vector<std::string> open_zenity_files() {
    std::vector<std::string> r;
    FILE* fp = popen("zenity --file-selection --multiple --separator='\\n' "
                     "--file-filter='Images & Video|*.jpg *.jpeg *.png *.bmp *.tga *.gif *.mp4 *.avi *.mov *.mkv *.webm' "
                     "--file-filter='All Files|*' 2>/dev/null", "r");
    if (!fp) return r;
    char buf[2048];
    while (fgets(buf, sizeof(buf), fp)) {
        std::string s(buf);
        while (!s.empty()&&(s.back()=='\n'||s.back()=='\r')) s.pop_back();
        if (!s.empty()) r.push_back(s);
    }
    pclose(fp); return r;
}
static std::string open_zenity_folder() {
    FILE* fp = popen("zenity --file-selection --directory 2>/dev/null", "r");
    if (!fp) return "";
    char buf[2048] = {};
    if (fgets(buf, sizeof(buf), fp)) {
        std::string s(buf);
        while (!s.empty()&&(s.back()=='\n'||s.back()=='\r')) s.pop_back();
        pclose(fp); return s;
    }
    pclose(fp); return "";
}
#endif

static void open_path_entry(App& app, const std::string& ps) {
    fs::path p(ps); std::error_code ec;
    if (fs::is_directory(p, ec))       app.pending_img_folder = ps;
    else if (fs::is_regular_file(p, ec)) {
        if (is_anim_ext(p)) load_animation(app, ps);
        else                add_frame(app, ps);
    }
}

// ══════════════════════════════════════════════════════════════════════════════
//  EXPORT HELPERS
// ══════════════════════════════════════════════════════════════════════════════
static void blend_pixel(uint8_t* dst, uint8_t r, uint8_t g, uint8_t b, float a) {
    float ia = 1.f-a;
    dst[0]=(uint8_t)(r*a+dst[0]*ia); dst[1]=(uint8_t)(g*a+dst[1]*ia);
    dst[2]=(uint8_t)(b*a+dst[2]*ia); dst[3]=255;
}
static void draw_drone_dot(std::vector<uint8_t>& canvas, int W, int H,
                            float px, float py, uint8_t r, uint8_t g, uint8_t b,
                            float sz, float opacity, float border, bool circle)
{
    float total_r = sz + border;
    int brad = (int)ceilf(total_r)+1;
    int cx0=(int)floorf(px), cy0=(int)floorf(py);
    for (int dy=-brad;dy<=brad;dy++) for (int dx=-brad;dx<=brad;dx++) {
        int nx=cx0+dx, ny=cy0+dy;
        if (nx<0||ny<0||nx>=W||ny>=H) continue;
        float fdx=(float)nx+0.5f-px, fdy=(float)ny+0.5f-py;
        float dist = circle ? sqrtf(fdx*fdx+fdy*fdy) : std::max(fabsf(fdx),fabsf(fdy));
        if (dist > total_r+0.5f) continue;
        int idx=(ny*W+nx)*4;
        if (border>0.f && dist>sz) {
            float edge=std::clamp(total_r+0.5f-dist,0.f,1.f);
            blend_pixel(canvas.data()+idx,255,255,255,opacity*0.7f*edge);
        } else if (dist<=sz) {
            float edge=std::clamp(sz+0.5f-dist,0.f,1.f);
            blend_pixel(canvas.data()+idx,r,g,b,opacity*edge);
        }
    }
}

static void run_ffmpeg_from_pngs(App& app, const std::string& tmp,
                                  const std::string& prefix, int total,
                                  const std::string& out)
{
    auto norm=[](std::string s){for(char&c:s)if(c=='\\')c='/';return s;};
    std::string pat  = norm((fs::path(tmp)/prefix).string())+"_%05d.png";
    std::string outn = norm(out);
    std::string ff   = find_ffmpeg(app);
    if (ff.empty()) { app.pipeline_log="ffmpeg not found!"; return; }
    std::string cmd = "\""+ff+"\" -y -framerate "+std::to_string((int)app.export_fps)+
                      " -i \""+pat+"\" -vf \"pad=ceil(iw/2)*2:ceil(ih/2)*2\""
                      " -c:v libx264 -pix_fmt yuv420p \""+outn+"\" 2>&1";
    SDL_Log("Running: %s", cmd.c_str());
    int ret = system(cmd.c_str());
    app.pipeline_log = (ret==0) ? "Saved: "+out : "ffmpeg failed (code "+std::to_string(ret)+")";
}

static std::vector<int> get_anim_frames(const App& app) {
    if (app.anim_active && !app.anim.frame_indices.empty())
        return app.anim.frame_indices;
    std::vector<int> all;
    for (int i=0;i<(int)app.frames.size();i++) all.push_back(i);
    return all;
}

static void export_drones_video(App& app, const std::string& out_path) {
    auto flist = get_anim_frames(app);
    if (flist.empty()) return;
    std::string tmp = make_tmp_dir(app.base_path);
    int total = (int)flist.size();
    uint8_t br=(uint8_t)app.export_bg_r,bg2=(uint8_t)app.export_bg_g,bb=(uint8_t)app.export_bg_b;
    for (int fi=0;fi<total;fi++) {
        auto& fd = app.frames[flist[fi]];
        std::vector<uint8_t> canvas(fd.w*fd.h*4);
        if (app.export_mode == 1) {
            canvas = fd.pixels;
        } else {
            for (int p=0;p<fd.w*fd.h;p++) {
                canvas[p*4+0]=br;canvas[p*4+1]=bg2;canvas[p*4+2]=bb;canvas[p*4+3]=255;
            }
        }
        if (app.export_mode != 1) {
            static const std::vector<DronePoint> empty_snap;
            auto& snp = app.pipeline_ran ? fd.drone_snapshot : empty_snap;
            for (auto& d : snp) {
                if (!app.cfg.show_reserved && d.status==DroneStatus::RESERVED) continue;
                draw_drone_dot(canvas, fd.w, fd.h, d.x, d.y, d.r, d.g, d.b,
                               app.export_pt_size, app.export_opacity,
                               app.export_border, app.export_circle);
            }
        }
        // Onion skin
        if (app.onion_skin && app.export_mode != 1) {
            for (int delta=-app.onion_before; delta<=app.onion_after; delta++) {
                if (delta==0) continue;
                int gfi = fi+delta;
                if (gfi<0||gfi>=(int)flist.size()) continue;
                auto& gfd = app.frames[flist[gfi]];
                if (gfd.drone_snapshot.empty()) continue;
                float dist = (float)abs(delta);
                float mx   = (float)std::max(app.onion_before,app.onion_after);
                float ga   = app.onion_opacity*(1.f-(dist-1.f)/(mx+0.01f));
                ga = std::clamp(ga, 0.03f, app.onion_opacity);
                uint8_t tr=delta<0?80:255, tg=140, tb=delta<0?255:40;
                for (auto& d : gfd.drone_snapshot)
                    draw_drone_dot(canvas,fd.w,fd.h,d.x,d.y,tr,tg,tb,
                                   app.export_pt_size*0.7f,ga,0.f,app.export_circle);
            }
        }
        char fn[260]; snprintf(fn,sizeof(fn),"%s/ds_%05d.png",tmp.c_str(),fi);
        stbi_write_png(fn,fd.w,fd.h,4,canvas.data(),fd.w*4);
        app.export_progress = (float)(fi+1)/total;
    }
    run_ffmpeg_from_pngs(app, tmp, "ds", total, out_path);
    app.export_progress = 1.f;
}

// ══════════════════════════════════════════════════════════════════════════════
//  UI PANELS
// ══════════════════════════════════════════════════════════════════════════════

// ── Panel: Media ──────────────────────────────────────────────────────────────
static void draw_panel_media(App& app) {
    ImGui::Begin("Media");

    // Path entry
    ImGui::SetNextItemWidth(-1);
    bool enter = ImGui::InputText("##path", app.path_input, sizeof(app.path_input),
                                  ImGuiInputTextFlags_EnterReturnsTrue);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Paste a file or folder path, press Enter.\nAccepts images, GIF, video.");
    if (enter && app.path_input[0]) {
        open_path_entry(app, app.path_input);
        app.path_input[0] = '\0';
    }

    float hw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x)*0.5f;
#ifdef __linux__
    if (ImGui::Button("Open Files...", ImVec2(hw,0))) {
        auto files = open_zenity_files();
        for (auto& f2 : files) open_path_entry(app, f2);
    }
    ImGui::SameLine();
    if (ImGui::Button("Open Folder...", ImVec2(-1,0))) {
        std::string folder = open_zenity_folder();
        if (!folder.empty()) app.pending_img_folder = folder;
    }
#else
    if (ImGui::Button("Open Files...", ImVec2(hw,0))) {
        SDL_DialogFileFilter filters[] = {
            {"Images & Video","jpg;jpeg;png;bmp;tga;gif;mp4;avi;mov;mkv;webm"},
            {"All Files","*"}
        };
        SDL_ShowOpenFileDialog(on_file_dialog, &app, app.window, filters, 2, nullptr, true);
        app.dialog_open = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Open Folder...", ImVec2(-1,0)))
        app.pending_img_folder = ".";
#endif

    // Loading progress
    {
        float prog = app.load_progress.load();
        if (prog > 0.01f && prog < 0.99f) {
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, IM_COL32(75,125,198,255));
            char lbl[48]; snprintf(lbl,sizeof(lbl),"Loading %.0f%%",prog*100.f);
            ImGui::ProgressBar(prog, ImVec2(-1,8), lbl);
            ImGui::PopStyleColor();
        }
    }

    ImGui::Separator();

    if (app.frames.empty()) {
        ImGui::TextDisabled("  Drop files here, or use Open above.");
        ImGui::End(); return;
    }

    // Auto zoom
    if (ImGui::Checkbox("Fit to canvas", &app.auto_zoom))
        app.pending_fit = true;

    // Frame list
    ImGui::Spacing();
    bool is_anim = app.anim_active;
    ImGui::Text("Frames: %d%s", (int)app.frames.size(),
                is_anim ? "  (animation)" : "");

    float list_h = ImGui::GetContentRegionAvail().y - 36.f;
    ImGui::BeginChild("##flist", ImVec2(0,list_h>40?list_h:40), true);
    for (int i = 0; i < (int)app.frames.size(); i++) {
        auto& fd = app.frames[i];
        bool sel = (i == app.cur);
        ImGui::PushID(i);

        // Colour indicator: green=processed, gray=not
        ImU32 dot_col = fd.pipeline_done
            ? IM_COL32(57,200,57,255) : IM_COL32(130,130,130,180);
        ImVec2 cp = ImGui::GetCursorScreenPos();
        ImGui::GetWindowDrawList()->AddCircleFilled(
            {cp.x+6, cp.y+8}, 4.f, dot_col);
        ImGui::Dummy({14,0}); ImGui::SameLine();

        char lbl[128];
        snprintf(lbl,sizeof(lbl),"[%d] %s", i, fd.label.c_str());
        if (ImGui::Selectable(lbl, sel, 0, ImVec2(0,0)))
            { app.cur = i; app.pending_fit = true; }
        ImGui::PopID();
    }
    ImGui::EndChild();

    // Clear button
    ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(120,30,30,255));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(170,40,40,255));
    if (ImGui::Button("Clear All Frames", ImVec2(-1,0))) {
        for (auto& f2 : app.frames) if(f2.tex) SDL_DestroyTexture(f2.tex);
        app.frames.clear();
        app.cur = -1; app.anim_active = false; app.anim = {};
        app.psys.reset(); app.budget.clear();
        app.pipeline_ran = false; app.budget_planned = false;
    }
    ImGui::PopStyleColor(2);

    ImGui::End();
}

// ── Panel: Pipeline ───────────────────────────────────────────────────────────
static void draw_panel_pipeline(App& app) {
    ImGui::Begin("Pipeline");

    bool no_frames = app.frames.empty();
    bool busy      = app.thread_busy.load();

    // ── Status ─────────────────────────────────────────────────────────────────
    if (app.pipeline_ran) {
        ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(57,220,57,255));
        ImGui::TextWrapped("%s", app.pipeline_log.c_str());
        ImGui::PopStyleColor();
    } else if (!app.pipeline_log.empty()) {
        ImGui::TextDisabled("%s", app.pipeline_log.c_str());
    } else {
        ImGui::TextDisabled("Load media, configure parameters, then run.");
    }

    // ── Progress ──────────────────────────────────────────────────────────────
    if (busy || (app.pipeline_progress > 0.01f && app.pipeline_progress < 0.99f)) {
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram, IM_COL32(57,200,20,255));
        char plbl[48]; snprintf(plbl,sizeof(plbl),"%.0f%%",app.pipeline_progress*100.f);
        ImGui::ProgressBar(app.pipeline_progress, ImVec2(-1,10), plbl);
        ImGui::PopStyleColor();
    }

    ImGui::Separator();
    ImGui::SeparatorText("Drone Fleet");

    ImGui::Text("Total drones (N)");
    float sw = ImGui::GetContentRegionAvail().x - 62.f;
    ImGui::SetNextItemWidth(sw>40?sw:40);
    ImGui::SliderInt("##N", &app.cfg.total_drones, 10, 2000);
    ImGui::SameLine(); ImGui::SetNextItemWidth(-1);
    ImGui::InputInt("##Nv", &app.cfg.total_drones, 0, 0);
    app.cfg.total_drones = std::clamp(app.cfg.total_drones, 2, 9999);

    ImGui::Spacing();
    ImGui::SeparatorText("Perception");

    ImGui::Text("Edge threshold");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Sobel gradient magnitude above this → edge pixel.\n"
                          "Lower = more edges (better for real video).\n"
                          "Higher = fewer edges (better for clean art).");
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("##et", &app.cfg.edge_thresh, 10.f, 120.f, "%.0f");

    ImGui::Text("Background threshold");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Pixels brighter than this (all channels) = background.");
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("##bg", &app.cfg.bg_thresh, 180.f, 254.f, "%.0f");

    ImGui::Text("Min region size (px)");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Connected regions smaller than this are discarded.\n"
                          "Increase to filter noise regions.");
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderInt("##mr", &app.cfg.min_region_px, 10, 5000);

    ImGui::Spacing();
    ImGui::SeparatorText("Persistent System");

    ImGui::Text("Epsilon (min move, px)");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Proposed drone displacements below this are rejected.\n"
                          "Prevents micro-jitter. The persistent system enforces this.");
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("##ep", &app.cfg.epsilon, 0.1f, 5.f, "%.2f px");

    ImGui::Text("Min spacing (px)");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Minimum distance between any two drones.\n"
                          "Enforced by the constraints stage.");
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("##sp", &app.cfg.spacing_min, 1.f, 30.f, "%.1f px");

    ImGui::Text("Smoothing");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Blend factor with previous position (0=none, 1=freeze).\n"
                          "Reduces jitter from noisy optical flow.");
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("##sm", &app.cfg.smoothing, 0.f, 0.8f, "%.2f");

    ImGui::Spacing();
    ImGui::SeparatorText("Visualisation");
    ImGui::Checkbox("Show reserved drones", &app.cfg.show_reserved);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("RESERVED drones are shown dimmed in the canvas.");
    ImGui::Checkbox("Overlay edge map",  &app.cfg.show_edges);
    ImGui::Checkbox("Overlay regions",   &app.cfg.show_regions);

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    // ── Run button ────────────────────────────────────────────────────────────
    if (busy) ImGui::BeginDisabled();
    ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(28,90,28,255));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(42,130,42,255));
    if (ImGui::Button("▶  RUN FULL PIPELINE", ImVec2(-1,36))) {
        if (!no_frames) {
            app.pipeline_ran = false;
            app.budget_planned = false;
            app.pipeline_progress = 0.f;
            for (auto& f2 : app.frames) f2.pipeline_done = false;
            run_full_pipeline(app);
        }
    }
    ImGui::PopStyleColor(2);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled) && no_frames)
        ImGui::SetTooltip("Load media first.");

    // Run edges+regions only (step 2+3, for preview without full pipeline)
    if (ImGui::Button("Run Perception + Segmentation Only", ImVec2(-1,0))) {
        if (!no_frames && !busy) {
            for (auto& f2 : app.frames) {
                compute_edges(f2, app.cfg);
                compute_regions(f2, app.cfg);
            }
            app.pipeline_log = "Edges + regions computed on " +
                std::to_string((int)app.frames.size()) + " frames.";
        }
    }

    if (busy) ImGui::EndDisabled();

    ImGui::Spacing();
    // Export drone instructions CSV
    if (app.pipeline_ran) {
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(60,80,140,255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(80,110,180,255));
        if (ImGui::Button("Export Drone Instructions (CSV)", ImVec2(-1,0))) {
            std::string dir = app.export_dir[0] ? app.export_dir : app.base_path;
            std::string path = (fs::path(dir)/app.export_stem).string() + "_drones.csv";
            export_drone_csv(app.frames, path);
            app.pipeline_log = "Saved: " + path;
        }
        ImGui::PopStyleColor(2);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Exports (id, x, y, frame, r, g, b, status) for every drone at every frame.");
    }

    ImGui::End();
}

// ── Panel: Drone State ────────────────────────────────────────────────────────
static void draw_panel_drones(App& app) {
    ImGui::Begin("Drones");

    if (!app.pipeline_ran) {
        ImGui::TextDisabled("Run the pipeline first.");
        ImGui::End(); return;
    }

    // Show drones from current frame snapshot
    const std::vector<DronePoint>* snap = nullptr;
    if (app.cur >= 0 && app.cur < (int)app.frames.size() &&
        app.frames[app.cur].pipeline_done)
        snap = &app.frames[app.cur].drone_snapshot;
    else if (!app.psys.drones.empty())
        snap = &app.psys.drones;

    // Metrics
    if (app.cur >= 0 && app.cur < (int)app.frames.size()) {
        int total_drones = snap ? (int)snap->size() : 0;
        int active = 0, reserved = 0;
        if (snap) for (auto& d : *snap) {
            if (d.status==DroneStatus::ACTIVE) active++; else reserved++;
        }
        int regions = (int)app.frames[app.cur].regions.size();
        ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(140,200,255,255));
        ImGui::Text("Frame %d  |  %d drones  |  %d active  |  %d reserved  |  %d regions",
                    app.cur, total_drones, active, reserved, regions);
        ImGui::PopStyleColor();
        // Persistent system metrics
        ImGui::TextDisabled("Moved: %d  AvgΔ: %.2f px  MaxΔ: %.2f px",
                            app.psys.moved_count,
                            app.psys.avg_displacement,
                            app.psys.max_displacement);
    }

    ImGui::Separator();

    if (!snap || snap->empty()) {
        ImGui::TextDisabled("No drone data for this frame.");
        ImGui::End(); return;
    }

    float list_h = ImGui::GetContentRegionAvail().y - 4.f;
    ImGui::BeginChild("##dlist", ImVec2(0, list_h>40?list_h:40), true);
    for (auto& d : *snap) {
        bool sel = (d.id == app.selected_drone);
        ImGui::PushID(d.id);

        // Colour swatch
        ImVec4 col = ImVec4(d.r/255.f, d.g/255.f, d.b/255.f, 1.f);
        ImGui::ColorButton("##c", col, ImGuiColorEditFlags_NoTooltip, ImVec2(10,10));
        ImGui::SameLine();

        // Dim reserved
        if (d.status == DroneStatus::RESERVED) {
            ImGui::PushStyleVar(ImGuiStyleVar_Alpha, 0.45f);
        }
        char lbl[128];
        snprintf(lbl, sizeof(lbl), "#%-4d  (%.0f, %.0f)  R%d  %s",
                 d.id, d.x, d.y, d.region_id,
                 d.status==DroneStatus::ACTIVE?"ACTIVE":"RESERVED");

        if (ImGui::Selectable(lbl, sel))
            app.selected_drone = sel ? -1 : d.id;

        if (d.status == DroneStatus::RESERVED) ImGui::PopStyleVar();
        ImGui::PopID();
    }
    ImGui::EndChild();
    ImGui::End();
}

// ── Panel: Export & Timeline ──────────────────────────────────────────────────
static void draw_panel_export(App& app) {
    ImGui::Begin("Export");

    auto flist  = get_anim_frames(app);
    int total_f = (int)flist.size();
    app.export_cur_frame = std::clamp(app.export_cur_frame, 0, std::max(0,total_f-1));
    int& cur = app.export_cur_frame;

    // Stats
    float dur = total_f>0 ? total_f/app.export_fps : 0.f;
    { int mm=(int)(dur/60),ss=(int)(int(dur)%60);
      ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(140,200,255,255));
      ImGui::Text("FRAMES %d  DUR %02d:%02d  FPS %.0f",
                  total_f, mm, ss, app.export_fps);
      ImGui::PopStyleColor(); }

    if (total_f == 0) {
        ImGui::TextDisabled("No frames loaded."); ImGui::End(); return;
    }
    ImGui::Separator();

    // ── Timeline ──────────────────────────────────────────────────────────────
    ImGui::SeparatorText("Timeline");
    ImGui::SetNextItemWidth(-1);
    if (ImGui::SliderInt("##tl",&cur,0,total_f-1)) {
        cur = std::clamp(cur,0,total_f-1);
        if (cur < (int)flist.size()) {
            int ii = flist[cur];
            if (ii>=0&&ii<(int)app.frames.size()) app.cur=ii;
        }
    }
    {
        float t_sec = app.export_fps>0 ? cur/app.export_fps : 0.f;
        int mm2=(int)(t_sec/60),ss2=(int)t_sec%60;
        int ff=(int)((t_sec-(int)t_sec)*app.export_fps);
        ImGui::TextDisabled("  %03d/%03d  |  %02d:%02d.%02d", cur+1,total_f,mm2,ss2,ff);
    }
    {
        float bw=(ImGui::GetContentRegionAvail().x-ImGui::GetStyle().ItemSpacing.x*4)/5.f;
        if (ImGui::Button("|<",ImVec2(bw,0))) {cur=0;app.export_playing=false;}
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button,app.export_playing?IM_COL32(45,80,130,255):IM_COL32(32,32,42,255));
        if (ImGui::Button(app.export_playing?"  ||":"  >",ImVec2(bw,0)))
            app.export_playing=!app.export_playing;
        ImGui::PopStyleColor();
        ImGui::SameLine();
        if (ImGui::Button(">|",ImVec2(bw,0))) {cur=total_f-1;app.export_playing=false;}
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button,app.export_loop?IM_COL32(45,80,130,255):IM_COL32(32,32,42,255));
        if (ImGui::Button("↻",ImVec2(bw,0))) app.export_loop=!app.export_loop;
        ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##fps",&app.export_fps,1.f,60.f,"%.0f fps");
    }
    ImGui::Spacing();

    // ── Preview toggle ────────────────────────────────────────────────────────
    ImGui::PushStyleColor(ImGuiCol_Button,app.export_preview_on?IM_COL32(45,80,130,255):IM_COL32(32,32,42,255));
    if (ImGui::Button("▣ PREVIEW",ImVec2(-1,0))) app.export_preview_on=!app.export_preview_on;
    ImGui::PopStyleColor();
    ImGui::Spacing();

    // ── Mode ──────────────────────────────────────────────────────────────────
    ImGui::SeparatorText("Mode");
    {
        float w3=(ImGui::GetContentRegionAvail().x-ImGui::GetStyle().ItemSpacing.x*2)/3.f;
        const char* labels[]={"● DRONES","▣ IMAGES","◉ BOTH"};
        const char* tips[]={"Drones on solid BG","Raw image frames","Image + drones"};
        for (int m=0;m<3;m++) {
            if (m>0) ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Button,
                app.export_mode==m?IM_COL32(45,80,130,255):IM_COL32(28,28,36,255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered,IM_COL32(60,100,160,255));
            if (ImGui::Button(labels[m],ImVec2(m<2?w3:-1,22))) app.export_mode=m;
            ImGui::PopStyleColor(2);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s",tips[m]);
        }
    }
    ImGui::Spacing();

    // ── Drone dot settings ────────────────────────────────────────────────────
    ImGui::SeparatorText("Dot Settings");
    {
        float hw2=(ImGui::GetContentRegionAvail().x-ImGui::GetStyle().ItemSpacing.x)*0.5f;
        ImGui::PushStyleColor(ImGuiCol_Button,app.export_circle?IM_COL32(45,80,130,255):IM_COL32(28,28,36,255));
        if (ImGui::Button("● CIRCLE",ImVec2(hw2,0))) app.export_circle=true;
        ImGui::PopStyleColor(); ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button,!app.export_circle?IM_COL32(45,80,130,255):IM_COL32(28,28,36,255));
        if (ImGui::Button("■ SQUARE",ImVec2(-1,0))) app.export_circle=false;
        ImGui::PopStyleColor();

        ImGui::Text("SIZE");    ImGui::SameLine(60); ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##ds",&app.export_pt_size,1.f,30.f,"%.0f px");
        ImGui::Text("OPACITY"); ImGui::SameLine(60); ImGui::SetNextItemWidth(-1);
        float op=app.export_opacity*100.f;
        ImGui::SliderFloat("##dop",&op,10.f,100.f,"%.0f%%");
        app.export_opacity=op/100.f;
        ImGui::Text("BORDER");  ImGui::SameLine(60); ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##dbd",&app.export_border,0.f,6.f,"%.1f px");
        if (app.export_mode==0) {
            ImGui::Text("BG");  ImGui::SameLine(60);
            float rgb[3]={app.export_bg_r/255.f,app.export_bg_g/255.f,app.export_bg_b/255.f};
            ImGui::SetNextItemWidth(-1);
            if (ImGui::ColorEdit3("##bg2",rgb,ImGuiColorEditFlags_NoLabel|ImGuiColorEditFlags_NoInputs)) {
                app.export_bg_r=rgb[0]*255;app.export_bg_g=rgb[1]*255;app.export_bg_b=rgb[2]*255;
            }
        }
    }
    ImGui::Spacing();

    // ── Onion skin ────────────────────────────────────────────────────────────
    ImGui::SeparatorText("Onion Skin");
    ImGui::Checkbox("Ghost frames", &app.onion_skin);
    if (app.onion_skin) {
        ImGui::Text("Before"); ImGui::SameLine(60); ImGui::SetNextItemWidth(-1);
        ImGui::SliderInt("##onb",&app.onion_before,0,10);
        ImGui::Text("After");  ImGui::SameLine(60); ImGui::SetNextItemWidth(-1);
        ImGui::SliderInt("##ona",&app.onion_after,0,10);
        ImGui::Text("Fade");   ImGui::SameLine(60); ImGui::SetNextItemWidth(-1);
        float op2=app.onion_opacity*100.f;
        ImGui::SliderFloat("##ono",&op2,5.f,80.f,"%.0f%%");
        app.onion_opacity=op2/100.f;
    }
    ImGui::Spacing();

    // ── Output ────────────────────────────────────────────────────────────────
    ImGui::SeparatorText("Output");
    ImGui::Text("Name"); ImGui::SameLine(52); ImGui::SetNextItemWidth(-1);
    ImGui::InputText("##vstem",app.export_stem,sizeof(app.export_stem));
    {
        char dd[48]="(exe dir)";
        if (app.export_dir[0]) {
            std::string tail=fs::path(app.export_dir).filename().string();
            if(tail.size()>22) tail="…"+tail.substr(tail.size()-21);
            snprintf(dd,sizeof(dd),"%s",tail.c_str());
        }
        ImGui::Text("Dir"); ImGui::SameLine(52);
        ImGui::TextDisabled("%s",dd);
    }
    {
        std::string ffbin=find_ffmpeg(app);
        if (ffbin.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text,IM_COL32(255,100,60,255));
            ImGui::TextWrapped("ffmpeg not found. Install: sudo apt install ffmpeg");
            ImGui::PopStyleColor();
        } else { ImGui::TextDisabled("ffmpeg: %s",ffbin.c_str()); }
    }

    if (app.export_progress>0.01f&&app.export_progress<0.99f) {
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram,IM_COL32(237,91,33,255));
        char pl[48]; snprintf(pl,sizeof(pl),"%.0f%%  RENDERING",app.export_progress*100.f);
        ImGui::ProgressBar(app.export_progress,ImVec2(-1,10),pl);
        ImGui::PopStyleColor();
        ImGui::Spacing();
    }

    std::string dir_out = app.export_dir[0] ? app.export_dir : app.base_path;
    const char* mode_names[]={"drones","images","combined"};
    char out_name[256];
    snprintf(out_name,sizeof(out_name),"%s_%s_%.0ffps.mp4",
             app.export_stem,mode_names[app.export_mode],app.export_fps);
    std::string out_path = (fs::path(dir_out)/out_name).string();

    ImGui::PushStyleColor(ImGuiCol_Button,       IM_COL32(28,70,28,255));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered,IM_COL32(42,105,42,255));
    char exp_lbl[196]; snprintf(exp_lbl,sizeof(exp_lbl),"▶ RENDER  %s",out_name);
    if (ImGui::Button(exp_lbl,ImVec2(-1,32))) {
        app.export_progress=0.f; app.export_status.clear();
        export_drones_video(app, out_path);
    }
    ImGui::PopStyleColor(2);

    if (!app.pipeline_log.empty()) {
        ImGui::Separator();
        ImGui::PushStyleColor(ImGuiCol_Text,IM_COL32(150,220,90,255));
        ImGui::TextWrapped("%s",app.pipeline_log.c_str());
        ImGui::PopStyleColor();
    }
    ImGui::End();
}

// ── Panel: Export Preview ─────────────────────────────────────────────────────
static void draw_panel_preview(App& app) {
    if (!app.export_preview_on) return;
    auto flist = get_anim_frames(app);
    if (flist.empty()) return;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,ImVec2(0,0));
    bool open=true;
    if (!ImGui::Begin("Preview",&open,ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse)) {
        ImGui::PopStyleVar(); ImGui::End(); return;
    }
    ImGui::PopStyleVar();
    if (!open) { app.export_preview_on=false; ImGui::End(); return; }

    int fi = std::clamp(app.export_cur_frame,0,(int)flist.size()-1);
    int ii = flist[fi];
    if (ii<0||ii>=(int)app.frames.size()||app.frames[ii].pixels.empty()) {
        ImGui::TextDisabled("No frame."); ImGui::End(); return;
    }
    auto& fd = app.frames[ii];

    // Build preview canvas
    std::vector<uint8_t> canvas;
    if (app.export_mode==1) {
        canvas = fd.pixels;
    } else {
        canvas.resize(fd.w*fd.h*4);
        uint8_t br=(uint8_t)app.export_bg_r,bg2=(uint8_t)app.export_bg_g,bb=(uint8_t)app.export_bg_b;
        for (int p=0;p<fd.w*fd.h;p++) {
            canvas[p*4+0]=br;canvas[p*4+1]=bg2;canvas[p*4+2]=bb;canvas[p*4+3]=255;
        }
        if (app.export_mode==2) canvas=fd.pixels;
    }

    // Drone dots
    if (app.export_mode != 1) {
        auto& snp = fd.pipeline_done ? fd.drone_snapshot : app.psys.drones;
        for (auto& d : snp) {
            if (!app.cfg.show_reserved&&d.status==DroneStatus::RESERVED) continue;
            float a = (d.status==DroneStatus::RESERVED)?0.4f:app.export_opacity;
            draw_drone_dot(canvas,fd.w,fd.h,d.x,d.y,d.r,d.g,d.b,
                           app.export_pt_size,a,app.export_border,app.export_circle);
        }
    }

    // Onion skin
    if (app.onion_skin && app.export_mode!=1) {
        for (int delta=-app.onion_before;delta<=app.onion_after;delta++) {
            if (delta==0) continue;
            int gfi=fi+delta;
            if (gfi<0||gfi>=(int)flist.size()) continue;
            auto& gfd=app.frames[flist[gfi]];
            if (!gfd.pipeline_done) continue;
            float dist=(float)abs(delta);
            float mx=(float)std::max(app.onion_before,app.onion_after);
            float ga=app.onion_opacity*(1.f-(dist-1.f)/(mx+0.01f));
            ga=std::clamp(ga,0.03f,app.onion_opacity);
            uint8_t tr=delta<0?80:255,tg=140,tb=delta<0?255:40;
            for (auto& d:gfd.drone_snapshot)
                draw_drone_dot(canvas,fd.w,fd.h,d.x,d.y,tr,tg,tb,
                               app.export_pt_size*0.7f,ga,0.f,app.export_circle);
        }
    }

    // Upload to texture
    if (app.preview_tex && (app.preview_tex_w!=fd.w||app.preview_tex_h!=fd.h)) {
        SDL_DestroyTexture(app.preview_tex); app.preview_tex=nullptr;
    }
    if (!app.preview_tex) {
        app.preview_tex=SDL_CreateTexture(app.renderer,SDL_PIXELFORMAT_RGBA32,
                                           SDL_TEXTUREACCESS_STREAMING,fd.w,fd.h);
        app.preview_tex_w=fd.w; app.preview_tex_h=fd.h;
    }
    if (app.preview_tex)
        SDL_UpdateTexture(app.preview_tex,nullptr,canvas.data(),fd.w*4);

    ImVec2 avail=ImGui::GetContentRegionAvail();
    if (app.preview_tex && avail.x>0&&avail.y>0) {
        float scale=std::min(avail.x/fd.w,avail.y/fd.h);
        float dw=fd.w*scale,dh=fd.h*scale;
        float ox=(avail.x-dw)*0.5f,oy=(avail.y-dh)*0.5f;
        ImVec2 cp=ImGui::GetCursorScreenPos();
        ImGui::GetWindowDrawList()->AddImage(
            (ImTextureID)(uintptr_t)app.preview_tex,
            ImVec2(cp.x+ox,cp.y+oy),ImVec2(cp.x+ox+dw,cp.y+oy+dh));
    }

    // HUD
    {
        auto* dl=ImGui::GetWindowDrawList();
        ImVec2 wp=ImGui::GetWindowPos(),ws=ImGui::GetWindowSize();
        char hud[80];
        float t2=fi/app.export_fps;
        int mm=(int)(t2/60),ss=(int)t2%60,ff2=(int)((t2-(int)t2)*app.export_fps);
        snprintf(hud,sizeof(hud),"  %03d/%03d  |  %02d:%02d.%02d  |  %.0f fps",
                 fi+1,(int)flist.size(),mm,ss,ff2,app.export_fps);
        ImVec2 ts=ImGui::CalcTextSize(hud);
        dl->AddRectFilled(ImVec2(wp.x,wp.y+ws.y-ts.y-8),
                          ImVec2(wp.x+ws.x,wp.y+ws.y),IM_COL32(0,0,0,180));
        dl->AddText(ImVec2(wp.x+4,wp.y+ws.y-ts.y-4),IM_COL32(57,255,20,220),hud);
    }
    ImGui::End();
}

// ── Panel: Canvas ─────────────────────────────────────────────────────────────
static void draw_canvas(App& app) {
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,ImVec2(0,0));
    ImGui::Begin("Canvas##view",nullptr,
                 ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleVar();

    app.canvas_pos  = ImGui::GetCursorScreenPos();
    app.canvas_size = ImGui::GetContentRegionAvail();

    if (app.pending_fit && app.canvas_size.x > 0) { fit_image(app); app.pending_fit=false; }

    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 cBR = {app.canvas_pos.x+app.canvas_size.x, app.canvas_pos.y+app.canvas_size.y};

    // Background + grid
    dl->AddRectFilled(app.canvas_pos, cBR, IM_COL32(42,42,42,255));
    { float grid=20.f; ImU32 gc=IM_COL32(48,48,48,255);
      for (float x=fmodf(app.pan_x,grid);x<app.canvas_size.x;x+=grid)
          dl->AddLine({app.canvas_pos.x+x,app.canvas_pos.y},{app.canvas_pos.x+x,cBR.y},gc);
      for (float y=fmodf(app.pan_y,grid);y<app.canvas_size.y;y+=grid)
          dl->AddLine({app.canvas_pos.x,app.canvas_pos.y+y},{cBR.x,app.canvas_pos.y+y},gc);
    }

    bool has_frame = (app.cur>=0&&!app.frames.empty()&&app.cur<(int)app.frames.size());
    if (!has_frame) { ImGui::InvisibleButton("##cv",app.canvas_size); ImGui::End(); return; }

    auto& fd = app.frames[app.cur];
    ImVec2 tl = img_to_screen(app,0,0);
    ImVec2 br = img_to_screen(app,(float)fd.w,(float)fd.h);

    dl->PushClipRect(app.canvas_pos, cBR, true);
    dl->AddImage((ImTextureID)(uintptr_t)fd.tex, tl, br);
    dl->AddRect(tl, br, IM_COL32(90,90,100,200), 0, 0, 1.f);

    // ── Edge map overlay ───────────────────────────────────────────────────────
    if (app.cfg.show_edges && !fd.edge_map.empty()) {
        for (int y=0;y<fd.h;y+=2) for (int x=0;x<fd.w;x+=2) {
            if (!fd.edge_map[y*fd.w+x]) continue;
            ImVec2 sp = img_to_screen(app,(float)x,(float)y);
            dl->AddRectFilled(sp,{sp.x+app.zoom*2,sp.y+app.zoom*2},IM_COL32(255,200,0,180));
        }
    }

    // ── Region overlay ────────────────────────────────────────────────────────
    if (app.cfg.show_regions && !fd.regions.empty()) {
        static const ImU32 REGION_COLS[] = {
            IM_COL32(255,80,80,60), IM_COL32(80,255,80,60),
            IM_COL32(80,80,255,60), IM_COL32(255,255,80,60),
            IM_COL32(255,80,255,60), IM_COL32(80,255,255,60)
        };
        for (auto& r : fd.regions) {
            ImU32 c = REGION_COLS[r.id % 6];
            ImVec2 rtl = img_to_screen(app,(float)r.xmin,(float)r.ymin);
            ImVec2 rbr = img_to_screen(app,(float)r.xmax,(float)r.ymax);
            dl->AddRectFilled(rtl,rbr,c);
            dl->AddRect(rtl,rbr,IM_COL32(200,200,200,120),0,0,1.f);
            // Region label
            char lbl[32]; snprintf(lbl,sizeof(lbl),"R%d (%.0f)",r.id,r.area);
            dl->AddText({rtl.x+2,rtl.y+2},IM_COL32(255,255,255,200),lbl);
        }
    }

    // ── Drone dots ────────────────────────────────────────────────────────────
    auto& snp = fd.pipeline_done ? fd.drone_snapshot : app.psys.drones;
    app.hovered_drone = -1;
    ImVec2 mp = ImGui::GetMousePos();

    for (auto& d : snp) {
        if (!app.cfg.show_reserved && d.status==DroneStatus::RESERVED) continue;
        ImVec2 sp = img_to_screen(app,d.x,d.y);
        float radius = std::max(4.f, app.zoom*2.5f);

        bool is_reserved = d.status==DroneStatus::RESERVED;
        ImU32 col = is_reserved
            ? IM_COL32(d.r/2,d.g/2,d.b/2,120)
            : IM_COL32(d.r,d.g,d.b,255);
        ImU32 outline = IM_COL32(0,0,0,180);

        bool hovered = false;
        float dx2=mp.x-sp.x, dy2=mp.y-sp.y;
        if (sqrtf(dx2*dx2+dy2*dy2) < HOVER_RADIUS_PX) {
            app.hovered_drone = d.id; hovered = true;
        }

        bool selected = (d.id == app.selected_drone);

        dl->AddCircleFilled(sp, radius, col);
        if (!is_reserved) dl->AddCircle(sp, radius, outline, 0, 1.f);
        if (hovered||selected) {
            dl->AddCircle(sp, radius+2.f,
                          selected?IM_COL32(255,220,30,255):IM_COL32(255,255,255,200),
                          0, 1.5f);
        }

        // Show ID on hover
        if (hovered) {
            char tip[64]; snprintf(tip,sizeof(tip),"#%d (%.0f,%.0f) R%d %s",
                                   d.id,d.x,d.y,d.region_id,
                                   d.status==DroneStatus::ACTIVE?"ACT":"RSV");
            ImGui::SetTooltip("%s",tip);
        }
    }
    dl->PopClipRect();

    // ── Interaction ───────────────────────────────────────────────────────────
    ImGui::SetCursorScreenPos(app.canvas_pos);
    ImGui::InvisibleButton("##cv", app.canvas_size,
                           ImGuiButtonFlags_MouseButtonLeft|
                           ImGuiButtonFlags_MouseButtonRight|
                           ImGuiButtonFlags_MouseButtonMiddle);

    bool io_wants_text = ImGui::GetIO().WantCaptureKeyboard;

    // Pan
    if (ImGui::IsItemActive() && ImGui::IsMouseDown(ImGuiMouseButton_Middle)) {
        if (!app.is_panning) {
            app.is_panning=true;
            app.pan_start_mouse=mp;
            app.pan_start_x=app.pan_x; app.pan_start_y=app.pan_y;
        }
        app.pan_x=app.pan_start_x+(mp.x-app.pan_start_mouse.x);
        app.pan_y=app.pan_start_y+(mp.y-app.pan_start_mouse.y);
    } else {
        // Also support Space+drag
        if (ImGui::IsKeyDown(ImGuiKey_Space) &&
            ImGui::IsItemActive() && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            if (!app.is_panning) {
                app.is_panning=true;
                app.pan_start_mouse=mp;
                app.pan_start_x=app.pan_x; app.pan_start_y=app.pan_y;
            }
            app.pan_x=app.pan_start_x+(mp.x-app.pan_start_mouse.x);
            app.pan_y=app.pan_start_y+(mp.y-app.pan_start_mouse.y);
        } else {
            app.is_panning=false;
        }
    }

    // Cursor tracking
    app.cursor_in_canvas = ImGui::IsItemHovered();
    if (app.cursor_in_canvas) {
        auto img_mp = screen_to_img(app, mp.x, mp.y);
        app.img_cursor_x = img_mp.x; app.img_cursor_y = img_mp.y;
    }

    // Scroll to zoom
    if (ImGui::IsItemHovered()) {
        float wheel = ImGui::GetIO().MouseWheel;
        if (wheel != 0) {
            float old_z = app.zoom;
            app.zoom = std::clamp(app.zoom * powf(1.12f, wheel), MIN_ZOOM, MAX_ZOOM);
            float ratio = app.zoom / old_z;
            app.pan_x = mp.x - (mp.x - app.canvas_pos.x - app.pan_x) * ratio;
            app.pan_y = mp.y - (mp.y - app.canvas_pos.y - app.pan_y) * ratio;
        }
    }

    // Click to select drone
    if (ImGui::IsItemClicked(ImGuiMouseButton_Left) && !app.is_panning && !ImGui::IsKeyDown(ImGuiKey_Space)) {
        if (app.hovered_drone >= 0)
            app.selected_drone = (app.selected_drone==app.hovered_drone) ? -1 : app.hovered_drone;
        else
            app.selected_drone = -1;
    }

    // Keyboard
    if (!io_wants_text) {
        if (ImGui::IsKeyPressed(ImGuiKey_F)) fit_image(app);
        if (ImGui::IsKeyPressed(ImGuiKey_Escape)) app.running=false;
        if (ImGui::IsKeyPressed(ImGuiKey_Z) && !ImGui::GetIO().KeyCtrl) {
            app.auto_zoom=!app.auto_zoom; app.pending_fit=true;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_O)) app.onion_skin=!app.onion_skin;
        if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow) && app.cur>0)
            { app.cur--; app.selected_drone=-1; app.pending_fit=true; }
        if (ImGui::IsKeyPressed(ImGuiKey_RightArrow) && app.cur<(int)app.frames.size()-1)
            { app.cur++; app.selected_drone=-1; app.pending_fit=true; }
    }
    ImGui::End();
}

// ── Status Bar ────────────────────────────────────────────────────────────────
static void draw_statusbar(const App& app) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const float h = 24.f;
    ImGui::SetNextWindowPos({vp->WorkPos.x, vp->WorkPos.y+vp->WorkSize.y-h});
    ImGui::SetNextWindowSize({vp->WorkSize.x, h});
    ImGui::SetNextWindowBgAlpha(0.95f);
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration|ImGuiWindowFlags_NoInputs|
                             ImGuiWindowFlags_NoMove|ImGuiWindowFlags_NoScrollbar|
                             ImGuiWindowFlags_NoSavedSettings|ImGuiWindowFlags_NoBringToFrontOnFocus;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,{8.f,4.f});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize,{0.f,0.f});
    ImGui::PushStyleColor(ImGuiCol_WindowBg,ImVec4(0.114f,0.114f,0.114f,1.f));
    ImGui::Begin("##sb",nullptr,flags);
    ImGui::PopStyleColor(); ImGui::PopStyleVar(2);

    if (app.cur>=0 && !app.frames.empty()) {
        const auto& fd = app.frames[app.cur];
        ImGui::TextDisabled("Frame");
        ImGui::SameLine(); ImGui::Text("%d/%d",app.cur+1,(int)app.frames.size());
        ImGui::SameLine(); ImGui::TextDisabled("|");
        ImGui::SameLine(); ImGui::Text("%s",fd.label.c_str());
        ImGui::SameLine(); ImGui::TextDisabled("|");
        ImGui::SameLine(); ImGui::Text("%dx%d",fd.w,fd.h);
        ImGui::SameLine(); ImGui::TextDisabled("|");
        ImGui::SameLine(); ImGui::Text("%.0f%%",app.zoom*100.f);
        ImGui::SameLine(); ImGui::TextDisabled("|");
        ImGui::SameLine(); ImGui::Text("(%.0f,%.0f)",app.img_cursor_x,app.img_cursor_y);
        ImGui::SameLine(); ImGui::TextDisabled("|");
        int n_active=0, n_res=0;
        auto& snp = fd.pipeline_done ? fd.drone_snapshot : app.psys.drones;
        for (auto& d:snp){if(d.status==DroneStatus::ACTIVE)n_active++;else n_res++;}
        ImGui::SameLine(); ImGui::Text("Active:%d  Res:%d",n_active,n_res);
        ImGui::SameLine(); ImGui::TextDisabled("|");
        ImGui::SameLine(); ImGui::Text("Regions:%d",(int)fd.regions.size());
        if (app.onion_skin) {
            ImGui::SameLine(); ImGui::TextDisabled("|");
            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Text,IM_COL32(237,91,33,255));
            ImGui::Text("ONION"); ImGui::PopStyleColor();
        }
        if (app.thread_busy.load()) {
            ImGui::SameLine(); ImGui::TextDisabled("|");
            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Text,IM_COL32(57,200,57,255));
            ImGui::Text("PROCESSING %.0f%%",app.pipeline_progress*100.f);
            ImGui::PopStyleColor();
        }
    } else {
        ImGui::TextDisabled(
            "Drop media to begin | Scroll zoom | Space+drag pan | "
            "F fit | Z toggle 100%% | O onion | ←→ frame navigate | Esc quit");
    }
    ImGui::End();
}

// ══════════════════════════════════════════════════════════════════════════════
//  X11 ERROR HANDLER (WSL2 / XWayland safety)
// ══════════════════════════════════════════════════════════════════════════════
#ifdef __linux__
struct MinXErr { int type; unsigned long serial; bool error_code;
                 unsigned char ec,rc; unsigned long rid; int minor; };
static void* x11_err_handler(void*, void*) { return nullptr; }
static void install_x11_error_handler() {
    void* libX11 = dlopen("libX11.so.6", RTLD_LAZY|RTLD_NOLOAD);
    if (!libX11) libX11 = dlopen("libX11.so", RTLD_LAZY|RTLD_NOLOAD);
    if (!libX11) return;
    using SetHandler = void*(*)(void*,void*(*)(void*,void*));
    auto fn = (SetHandler)dlsym(libX11,"XSetErrorHandler");
    if (fn) fn(nullptr, x11_err_handler);
}
#endif

// ══════════════════════════════════════════════════════════════════════════════
//  MAIN
// ══════════════════════════════════════════════════════════════════════════════
int main(int argc, char* argv[]) {
#ifdef __linux__
    install_x11_error_handler();
#endif

    if (!SDL_Init(SDL_INIT_VIDEO|SDL_INIT_EVENTS)) {
        SDL_Log("SDL_Init failed: %s", SDL_GetError()); return 1;
    }

    App app;
    app.base_path = (argc > 1) ? fs::path(argv[1]).parent_path().string()
                               : fs::current_path().string();

    app.window = SDL_CreateWindow("DroneShow — Drone Light Show Designer",
                                   1600, 900, SDL_WINDOW_RESIZABLE);
    if (!app.window) { SDL_Log("Window: %s", SDL_GetError()); return 1; }

    app.renderer = SDL_CreateRenderer(app.window, nullptr);
    if (!app.renderer) { SDL_Log("Renderer: %s", SDL_GetError()); return 1; }
    SDL_SetRenderVSync(app.renderer, 1);

    SDL_SetWindowMinimumSize(app.window, 900, 600);

    // ImGui
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
    io.IniFilename = "droneshow.ini";
    io.FontGlobalScale = 1.0f;

    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding  = 4.f; style.FrameRounding  = 3.f;
    style.ScrollbarRounding=3.f; style.GrabRounding   = 3.f;
    style.WindowBorderSize= 0.f; style.FrameBorderSize= 0.f;
    style.ItemSpacing     = {6.f,4.f};
    style.FramePadding    = {6.f,3.f};
    style.WindowPadding   = {8.f,6.f};

    auto* c = style.Colors;
    c[ImGuiCol_WindowBg]           = ImVec4(0.118f,0.118f,0.118f,1.f);
    c[ImGuiCol_ChildBg]            = ImVec4(0.098f,0.098f,0.098f,1.f);
    c[ImGuiCol_PopupBg]            = ImVec4(0.137f,0.137f,0.137f,0.98f);
    c[ImGuiCol_Header]             = ImVec4(0.200f,0.220f,0.290f,1.f);
    c[ImGuiCol_HeaderHovered]      = ImVec4(0.260f,0.290f,0.400f,1.f);
    c[ImGuiCol_HeaderActive]       = ImVec4(0.220f,0.250f,0.350f,1.f);
    c[ImGuiCol_FrameBg]            = ImVec4(0.157f,0.157f,0.157f,1.f);
    c[ImGuiCol_FrameBgHovered]     = ImVec4(0.220f,0.220f,0.220f,1.f);
    c[ImGuiCol_FrameBgActive]      = ImVec4(0.275f,0.275f,0.275f,1.f);
    c[ImGuiCol_TitleBg]            = ImVec4(0.078f,0.078f,0.078f,1.f);
    c[ImGuiCol_TitleBgActive]      = ImVec4(0.118f,0.118f,0.118f,1.f);
    c[ImGuiCol_Button]             = ImVec4(0.200f,0.200f,0.245f,1.f);
    c[ImGuiCol_ButtonHovered]      = ImVec4(0.280f,0.280f,0.350f,1.f);
    c[ImGuiCol_ButtonActive]       = ImVec4(0.235f,0.250f,0.310f,1.f);
    c[ImGuiCol_SliderGrab]         = ImVec4(0.420f,0.450f,0.580f,1.f);
    c[ImGuiCol_SliderGrabActive]   = ImVec4(0.560f,0.600f,0.780f,1.f);
    c[ImGuiCol_CheckMark]          = ImVec4(0.560f,0.800f,0.400f,1.f);
    c[ImGuiCol_Tab]                = ImVec4(0.118f,0.118f,0.118f,1.f);
    c[ImGuiCol_TabHovered]         = ImVec4(0.200f,0.220f,0.290f,1.f);
    c[ImGuiCol_TabSelected]        = ImVec4(0.180f,0.200f,0.270f,1.f);
    c[ImGuiCol_Separator]          = ImVec4(0.220f,0.220f,0.220f,1.f);
    c[ImGuiCol_ScrollbarBg]        = ImVec4(0.078f,0.078f,0.078f,1.f);
    c[ImGuiCol_ScrollbarGrab]      = ImVec4(0.280f,0.280f,0.280f,1.f);
    c[ImGuiCol_Text]               = ImVec4(0.898f,0.898f,0.898f,1.f);
    c[ImGuiCol_TextDisabled]       = ImVec4(0.600f,0.600f,0.600f,1.f);
    c[ImGuiCol_DragDropTarget]     = ImVec4(0.929f,0.357f,0.129f,0.9f);
    c[ImGuiCol_ModalWindowDimBg]   = ImVec4(0.f,0.f,0.f,0.55f);

    ImGui_ImplSDL3_InitForSDLRenderer(app.window, app.renderer);
    ImGui_ImplSDLRenderer3_Init(app.renderer);

    SDL_Cursor* default_cursor = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_DEFAULT);
    if (default_cursor) SDL_SetCursor(default_cursor);
    SDL_ShowCursor();

    // CLI: pre-load
    for (int i = 1; i < argc; i++) {
        if (is_anim_ext(fs::path(argv[i]))) load_animation(app, argv[i]);
        else                                add_frame(app, argv[i]);
    }

    bool needs_redraw = true;

    while (app.running) {
        bool continuous = app.cursor_in_canvas || app.is_panning ||
                          app.export_playing   || app.thread_busy.load();

        SDL_Event ev;
        bool got_event = SDL_PollEvent(&ev);
        if (got_event) {
            do {
                ImGui_ImplSDL3_ProcessEvent(&ev);
                if (ev.type == SDL_EVENT_QUIT) app.running = false;
                if (ev.type == SDL_EVENT_DROP_FILE && ev.drop.data) {
                    std::string dp(ev.drop.data);
                    if (is_anim_ext(fs::path(dp))) load_animation(app, dp);
                    else                            add_frame(app, dp);
                }
            } while (SDL_PollEvent(&ev));
            needs_redraw = true;
        } else {
            SDL_Delay(continuous ? 16 : 50);
            if (continuous) needs_redraw = true;
        }

        // Flush pending dialog results
        {
            std::unique_lock<std::mutex> lk(app.dialog_mtx);
            if (!app.pending_files.empty()) {
                std::vector<std::string> vids, imgs;
                for (auto& p : app.pending_files) {
                    if (is_anim_ext(fs::path(p))) vids.push_back(p);
                    else                           imgs.push_back(p);
                }
                app.pending_files.clear(); lk.unlock();
                for (auto& v : vids) load_animation(app, v);
                for (auto& p : imgs) add_frame(app, p);
                needs_redraw = true;
            } else lk.unlock();
        }
        {
            std::unique_lock<std::mutex> lk(app.dialog_mtx);
            if (!app.pending_img_folder.empty()) {
                std::string folder = app.pending_img_folder;
                app.pending_img_folder.clear(); lk.unlock();
                add_images_from_folder(app, folder);
                needs_redraw = true;
            } else lk.unlock();
        }
        {
            std::unique_lock<std::mutex> lk(app.dialog_mtx);
            if (!app.pending_export_dir.empty()) {
                snprintf(app.export_dir,sizeof(app.export_dir),"%s",
                         app.pending_export_dir.c_str());
                app.pending_export_dir.clear();
                needs_redraw = true;
            }
        }

        // Export playback tick
        if (app.export_playing) {
            auto flist = get_anim_frames(app);
            int tot = (int)flist.size();
            if (tot > 0) {
                double now = (double)SDL_GetTicks();
                double frame_ms = app.export_fps>0 ? 1000.0/app.export_fps : 41.0;
                if (now - app.export_last_tick >= frame_ms) {
                    app.export_last_tick = now;
                    app.export_cur_frame++;
                    if (app.export_cur_frame >= tot) {
                        if (app.export_loop) app.export_cur_frame=0;
                        else { app.export_cur_frame=tot-1; app.export_playing=false; }
                    }
                    int ii = flist[app.export_cur_frame];
                    if (ii>=0&&ii<(int)app.frames.size()) app.cur=ii;
                    needs_redraw = true;
                }
            }
        }

        // Cursor enforcement
        static int ctick = 0;
        if (++ctick >= 60) { ctick=0; if(default_cursor) SDL_SetCursor(default_cursor); SDL_ShowCursor(); }

        if (!needs_redraw) continue;
        needs_redraw = false;

        ImGui_ImplSDLRenderer3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        ImGui::DockSpaceOverViewport(0, ImGui::GetMainViewport(),
                                     ImGuiDockNodeFlags_PassthruCentralNode);

        draw_panel_media(app);
        draw_panel_pipeline(app);
        draw_panel_drones(app);
        draw_panel_export(app);
        draw_panel_preview(app);
        draw_canvas(app);
        draw_statusbar(app);

        ImGui::Render();
        SDL_SetRenderDrawColor(app.renderer, 40,40,40,255);
        SDL_RenderClear(app.renderer);
        ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), app.renderer);
        SDL_RenderPresent(app.renderer);
    }

    // Cleanup
    if (app.worker.joinable()) app.worker.join();
    if (app.preview_tex) SDL_DestroyTexture(app.preview_tex);
    if (default_cursor) SDL_DestroyCursor(default_cursor);
    for (auto& f2 : app.frames) if(f2.tex) SDL_DestroyTexture(f2.tex);

    ImGui_ImplSDLRenderer3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    SDL_DestroyRenderer(app.renderer);
    SDL_DestroyWindow(app.window);
    SDL_Quit();
    return 0;
}
