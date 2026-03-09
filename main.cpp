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
    bool                     dialog_open = false;  // guard against multiple dialogs

    // Export
    char export_stem[256] = "annotations";

    // ── Shape annotation (polygon draw mode) ──────────────────────────────────
    bool               draw_mode_active  = false;
    std::vector<ImVec2> draw_verts;        // placed vertices in image-space
    bool               draw_closed       = false; // true once user closes the shape

    // Distribution popup state (persists across open/close of the modal)
    bool draw_dist_pending  = false; // triggers OpenPopup on the next frame
    int  dist_perimeter_n   = 16;    // points distributed along the perimeter
    int  dist_grid_spacing  = 30;    // pixel spacing for interior grid (closed only)
};

// ── Pixel sampling ────────────────────────────────────────────────────────────

// Average RGBA pixels in a circular neighbourhood to get the dominant nearby color.
// Radius is in image-space pixels (independent of zoom).
static ImU32 sample_nearby_color(const ImageEntry& img, float px, float py, int radius = 7) {
    if (img.pixels.empty()) return IM_COL32(200, 200, 200, 255);
    int cx = (int)roundf(px);
    int cy = (int)roundf(py);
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
            if (img.pixels[idx + 3] == 0) continue; // skip fully transparent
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
    app->dialog_open = false;  // dialog is now closed regardless of outcome
    if (!list) return;
    for (int i = 0; list[i] != nullptr; ++i)
        app->pending_files.emplace_back(list[i]);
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
    if (first || app.cur < 0) {
        app.cur = 0;
        app.pending_fit = true;
    }
}

static void remove_image(App& app, int idx) {
    if (idx < 0 || idx >= (int)app.images.size()) return;
    SDL_DestroyTexture(app.images[idx].tex);
    app.images.erase(app.images.begin() + idx);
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
    std::string path = std::string(app.export_stem) + ".csv";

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
    std::string csv_path = std::string(app.export_stem) + ".csv";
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

// ── Geometry helpers ──────────────────────────────────────────────────────────

// Ray-casting point-in-polygon (image-space)
static bool point_in_polygon(const std::vector<ImVec2>& poly, float px, float py) {
    int n = (int)poly.size();
    bool inside = false;
    for (int i = 0, j = n - 1; i < n; j = i++) {
        float xi = poly[i].x, yi = poly[i].y;
        float xj = poly[j].x, yj = poly[j].y;
        if (((yi > py) != (yj > py)) &&
            (px < (xj - xi) * (py - yi) / (yj - yi) + xi))
            inside = !inside;
    }
    return inside;
}

// Distribute n evenly-spaced points along a polyline / closed polygon perimeter
static std::vector<ImVec2> distribute_perimeter(
        const std::vector<ImVec2>& verts, int n, bool closed) {
    std::vector<ImVec2> out;
    int m = (int)verts.size();
    if (m < 2 || n <= 0) return out;

    int edge_count = closed ? m : m - 1;

    // Build cumulative arc-length table
    std::vector<float> arc(edge_count + 1, 0.0f);
    for (int i = 0; i < edge_count; ++i) {
        const ImVec2& a = verts[i];
        const ImVec2& b = verts[(i + 1) % m];
        arc[i + 1] = arc[i] + std::hypotf(b.x - a.x, b.y - a.y);
    }
    float total = arc.back();
    if (total < 1e-5f) return out;

    float step = total / (float)n;
    for (int k = 0; k < n; ++k) {
        float t = k * step;
        // Binary search for the segment containing t
        int lo = 0, hi = edge_count - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (arc[mid + 1] < t) lo = mid + 1; else hi = mid;
        }
        float seg = arc[lo + 1] - arc[lo];
        float alpha = (seg > 1e-7f) ? (t - arc[lo]) / seg : 0.0f;
        const ImVec2& a = verts[lo];
        const ImVec2& b = verts[(lo + 1) % m];
        out.push_back({ a.x + alpha * (b.x - a.x),
                        a.y + alpha * (b.y - a.y) });
    }
    return out;
}

// Fill the interior of a closed polygon with a regular grid
static std::vector<ImVec2> grid_infill_polygon(
        const std::vector<ImVec2>& poly, float spacing) {
    std::vector<ImVec2> out;
    if ((int)poly.size() < 3 || spacing < 1.0f) return out;

    float minx = poly[0].x, maxx = poly[0].x;
    float miny = poly[0].y, maxy = poly[0].y;
    for (const auto& v : poly) {
        minx = std::min(minx, v.x); maxx = std::max(maxx, v.x);
        miny = std::min(miny, v.y); maxy = std::max(maxy, v.y);
    }
    // Center the grid inside the bounding box
    float offx = fmodf(maxx - minx, spacing) * 0.5f;
    float offy = fmodf(maxy - miny, spacing) * 0.5f;
    for (float y = miny + offy; y <= maxy; y += spacing)
        for (float x = minx + offx; x <= maxx; x += spacing)
            if (point_in_polygon(poly, x, y))
                out.push_back({ x, y });
    return out;
}

// Generate and commit all distribution points into the current image
static void commit_drawn_shape(App& app) {
    if (app.cur < 0 || app.images.empty() || app.draw_verts.size() < 2) return;

    auto& img = app.images[app.cur];
    const auto& verts = app.draw_verts;

    // Perimeter points — always generated
    for (const auto& p : distribute_perimeter(verts, app.dist_perimeter_n, app.draw_closed)) {
        ImU32 col = sample_nearby_color(img, p.x, p.y);
        img.pts.push_back({ p.x, p.y, app.active_cls, col });
    }

    // Grid infill — closed shapes only
    if (app.draw_closed && app.dist_grid_spacing > 0) {
        for (const auto& p : grid_infill_polygon(verts, (float)app.dist_grid_spacing)) {
            ImU32 col = sample_nearby_color(img, p.x, p.y);
            img.pts.push_back({ p.x, p.y, app.active_cls, col });
        }
    }

    app.draw_verts.clear();
    app.draw_mode_active = false;
    app.draw_closed      = false;
    app.selected_pt      = -1;
}

// ── Distribution modal ────────────────────────────────────────────────────────
// Called every frame from the main loop.  Uses ImGui's popup system so it
// floats above all panels regardless of which window opened it.

static void draw_distribution_popup(App& app) {
    // Trigger open exactly once per draw sequence
    if (app.draw_dist_pending) {
        ImGui::OpenPopup("Distribute Points##modal");
        app.draw_dist_pending = false;
    }

    ImGui::SetNextWindowSize(ImVec2(310.0f, 0.0f), ImGuiCond_Always);
    if (!ImGui::BeginPopupModal("Distribute Points##modal", nullptr,
                                ImGuiWindowFlags_AlwaysAutoResize))
        return;

    // Shape summary
    ImGui::TextDisabled("%d vertices  ·  %s",
        (int)app.draw_verts.size(),
        app.draw_closed ? "closed polygon" : "open polyline");
    ImGui::Separator();
    ImGui::Spacing();

    // ── Perimeter ──────────────────────────────────────────────────────────
    ImGui::Text("Perimeter points");
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderInt("##perim", &app.dist_perimeter_n, 2, 256);
    ImGui::SameLine(); // SameLine only used to show the InputInt inline
    // also allow direct typing
    ImGui::SetNextItemWidth(56.0f);
    // (slider already committed, just show the value as read-only text)

    // ── Grid infill (closed only) ───────────────────────────────────────────
    int infill_count = 0;
    if (app.draw_closed) {
        ImGui::Spacing();
        ImGui::Text("Grid spacing  (px)");
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderInt("##grid", &app.dist_grid_spacing, 4, 300);

        // Live preview: recompute infill count as the slider moves
        if (!app.draw_verts.empty() && app.dist_grid_spacing > 0)
            infill_count = (int)grid_infill_polygon(
                app.draw_verts, (float)app.dist_grid_spacing).size();
    }

    // Summary line
    ImGui::Spacing();
    if (app.draw_closed)
        ImGui::TextDisabled("→  %d perimeter  +  %d infill  =  %d points total",
            app.dist_perimeter_n, infill_count,
            app.dist_perimeter_n + infill_count);
    else
        ImGui::TextDisabled("→  %d points along path", app.dist_perimeter_n);

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    float hw = (ImGui::GetContentRegionAvail().x
                - ImGui::GetStyle().ItemSpacing.x) * 0.5f;

    ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32( 40, 110,  60, 255));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32( 60, 150,  85, 255));
    if (ImGui::Button("Apply", ImVec2(hw, 0))) {
        commit_drawn_shape(app);
        ImGui::CloseCurrentPopup();
    }
    ImGui::PopStyleColor(2);

    ImGui::SameLine();

    ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(110,  40,  40, 255));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(160,  60,  60, 255));
    if (ImGui::Button("Cancel", ImVec2(-1, 0))) {
        app.draw_verts.clear();
        app.draw_mode_active = false;
        app.draw_closed      = false;
        ImGui::CloseCurrentPopup();
    }
    ImGui::PopStyleColor(2);

    ImGui::EndPopup();
}

// ── Panel: Image List ─────────────────────────────────────────────────────────

static void draw_panel_images(App& app) {
    ImGui::Begin("Images");

    // Disable button while a dialog is already open (prevents multiple Zenity instances)
    if (app.dialog_open) ImGui::BeginDisabled();
    if (ImGui::Button("Open Files...", ImVec2(-1, 0))) {
        SDL_DialogFileFilter filters[] = {
            { "Images", "jpg;jpeg;png;bmp;tga;gif" },
            { "All Files", "*" }
        };
        app.dialog_open = true;
        SDL_ShowOpenFileDialog(on_file_dialog, &app, app.window,
                               filters, 2, nullptr, true);
    }
    if (app.dialog_open) {
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("File dialog is already open");
    }

    ImGui::Separator();
    ImGui::Spacing();

    if (app.images.empty()) {
        ImGui::TextDisabled("  No images loaded.\n\n"
                            "  Drop files here or\n"
                            "  use Open Files.");
    }

    for (int i = 0; i < (int)app.images.size(); ++i) {
        ImGui::PushID(i);
        const auto& img = app.images[i];
        bool selected   = (i == app.cur);

        // Truncate filename for display
        std::string name = img.path.filename().string();
        if (name.size() > 22) name = name.substr(0, 19) + "...";

        // Highlight active
        if (selected) {
            ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(60, 130, 230, 255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(80, 150, 255, 255));
        } else {
            ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(45, 45, 48, 255));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(65, 65, 70, 255));
        }

        std::string btn = name + (img.pts.empty() ? "" : (" ●"))
                                + "##img";
        if (ImGui::Button(btn.c_str(), ImVec2(-28, 22))) {
            if (app.cur != i) {
                app.cur         = i;
                app.selected_pt = -1;
                app.pending_fit = true;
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

    // Navigation hint at bottom
    if (!app.images.empty()) {
        ImGui::Spacing();
        ImGui::Separator();
        ImGui::TextDisabled("← → to navigate");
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

    // ── Shape Annotation ──────────────────────────────────────────────────────
    ImGui::Spacing();
    ImGui::SeparatorText("Shape Annotation");

    if (app.draw_mode_active) {
        // Active: show live status and cancel
        ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.25f, 1.0f),
            "Drawing  (%d vert%s)",
            (int)app.draw_verts.size(),
            app.draw_verts.size() == 1 ? "ex" : "ices");
        ImGui::TextDisabled("Click canvas to place vertices");
        if (app.draw_verts.size() >= 3)
            ImGui::TextDisabled("Click 1st vertex to close shape");
        ImGui::TextDisabled("Enter = open path  |  Esc = cancel");
        ImGui::Spacing();
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(110, 40, 40, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(160, 60, 60, 255));
        if (ImGui::Button("Cancel Draw", ImVec2(-1, 0))) {
            app.draw_verts.clear();
            app.draw_mode_active = false;
            app.draw_closed      = false;
        }
        ImGui::PopStyleColor(2);
    } else {
        bool no_image = (app.cur < 0 || app.images.empty());
        if (no_image) ImGui::BeginDisabled();
        ImGui::PushStyleColor(ImGuiCol_Button,        IM_COL32(55, 85, 145, 255));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(75, 115, 185, 255));
        if (ImGui::Button("Draw Polygon", ImVec2(-1, 0))) {
            app.draw_mode_active = true;
            app.draw_verts.clear();
            app.draw_closed = false;
        }
        ImGui::PopStyleColor(2);
        if (no_image) ImGui::EndDisabled();
        ImGui::TextDisabled("Place shape, then distribute\npoints along its perimeter / fill");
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

    // ── Export ────────────────────────────────────────────────────────────────
    ImGui::Spacing();
    ImGui::SetNextItemWidth(-1);
    ImGui::InputText("##stem", app.export_stem, sizeof(app.export_stem));
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Output filename stem (without .csv).\n"
                          "Points are also loaded from this file on image open.");

    ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(60, 80, 140, 255));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(80, 110, 180, 255));
    if (ImGui::Button("Export CSV", ImVec2(-1, 0))) export_csv(app);
    ImGui::PopStyleColor(2);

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

        // ── In-progress polygon overlay ────────────────────────────────────
        if (app.draw_mode_active && !app.draw_verts.empty()) {
            const ImU32 LINE_COL  = IM_COL32(255, 220, 60, 210);
            const ImU32 VERT_COL  = IM_COL32(255, 220, 60, 255);
            const ImU32 CLOSE_COL = IM_COL32(100, 255, 120, 255); // green = snap target
            const ImU32 FILL_COL  = IM_COL32(255, 220, 60,  28);  // very faint fill preview

            int nv = (int)app.draw_verts.size();

            // Faint filled interior preview (closed polygon with 3+ verts)
            if (nv >= 3) {
                std::vector<ImVec2> screen_verts(nv);
                for (int i = 0; i < nv; ++i)
                    screen_verts[i] = img_to_screen(app, app.draw_verts[i].x, app.draw_verts[i].y);
                dl->AddConvexPolyFilled(screen_verts.data(), nv, FILL_COL);
            }

            // Edges between placed vertices
            for (int i = 0; i + 1 < nv; ++i) {
                ImVec2 a = img_to_screen(app, app.draw_verts[i].x,     app.draw_verts[i].y);
                ImVec2 b = img_to_screen(app, app.draw_verts[i + 1].x, app.draw_verts[i + 1].y);
                dl->AddLine(a, b, LINE_COL, 1.5f);
            }

            // Rubber-band: last vertex → current mouse position
            if (app.cursor_in_canvas) {
                ImVec2 last = img_to_screen(app, app.draw_verts.back().x, app.draw_verts.back().y);
                ImVec2 cur  = ImGui::GetMousePos();
                dl->AddLine(last, cur, IM_COL32(255, 220, 60, 90), 1.2f);
                // Close preview: also draw from cursor back to first vertex if 2+ verts
                if (nv >= 2) {
                    ImVec2 first = img_to_screen(app, app.draw_verts[0].x, app.draw_verts[0].y);
                    dl->AddLine(cur, first, IM_COL32(100, 255, 120, 55), 1.0f);
                }
            }

            // Vertex dots
            for (int i = 0; i < nv; ++i) {
                ImVec2 sp = img_to_screen(app, app.draw_verts[i].x, app.draw_verts[i].y);
                // First vertex: green when >=3 verts (snap target to close)
                bool is_close_target = (i == 0 && nv >= 3);
                ImU32 vc = is_close_target ? CLOSE_COL : VERT_COL;
                float radius = is_close_target ? 6.0f : 4.5f;
                dl->AddCircleFilled(sp, radius + 2.0f, IM_COL32(0, 0, 0, 150));
                dl->AddCircleFilled(sp, radius, vc);
                if (is_close_target)
                    dl->AddCircle(sp, radius + 4.0f, IM_COL32(100, 255, 120, 160), 0, 1.5f);
            }
        }

        dl->PopClipRect();

        // ── Crosshair cursor + preview dot ────────────────────────────────
        if (app.cursor_in_canvas && app.hovered_pt < 0) {
            ImVec2 mp  = ImGui::GetMousePos();
            // Sample the pixel color the next point would receive
            ImU32 col = sample_nearby_color(img, app.img_cursor_x, app.img_cursor_y);
            // Full-width / full-height lines (thin, subtle)
            dl->AddLine({ app.canvas_pos.x, mp.y }, { cBR.x, mp.y },
                        IM_COL32(255,255,255,30), 1.0f);
            dl->AddLine({ mp.x, app.canvas_pos.y }, { mp.x, cBR.y },
                        IM_COL32(255,255,255,30), 1.0f);
            // Preview dot showing actual sampled color
            dl->AddCircleFilled(mp, 5.5f, IM_COL32(0,0,0,180));
            dl->AddCircleFilled(mp, 4.5f, col);
        }

    } else {
        // Empty state
        const char* msg = "Drop images here  or  open with 'Open Files'";
        ImVec2 ts = ImGui::CalcTextSize(msg);
        dl->AddText({ app.canvas_pos.x + (app.canvas_size.x - ts.x) * 0.5f,
                      app.canvas_pos.y + (app.canvas_size.y - ts.y) * 0.5f },
                    IM_COL32(100, 100, 110, 255), msg);
    }

    // Draw-mode canvas border + corner label (drawn outside clip so always visible)
    if (app.draw_mode_active) {
        dl->AddRect(app.canvas_pos, cBR, IM_COL32(255, 220, 60, 180), 0, 0, 2.5f);
        const char* lbl = "  DRAW MODE  ";
        ImVec2 ls = ImGui::CalcTextSize(lbl);
        ImVec2 lp = { app.canvas_pos.x + 6.0f, app.canvas_pos.y + 6.0f };
        dl->AddRectFilled({ lp.x - 2, lp.y - 1 },
                          { lp.x + ls.x + 2, lp.y + ls.y + 1 },
                          IM_COL32(0, 0, 0, 160), 3.0f);
        dl->AddText(lp, IM_COL32(255, 220, 60, 255), lbl);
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

    // ── Left-click ────────────────────────────────────────────────────────────
    if (ImGui::IsItemClicked(ImGuiMouseButton_Left) && !app.is_panning) {
        if (app.draw_mode_active && has_image) {
            // In draw mode: check if clicking near the first vertex to close
            bool did_close = false;
            if ((int)app.draw_verts.size() >= 3) {
                ImVec2 first_sp = img_to_screen(app, app.draw_verts[0].x, app.draw_verts[0].y);
                if (std::hypotf(mouse.x - first_sp.x, mouse.y - first_sp.y) < HOVER_RADIUS_PX * 1.5f) {
                    app.draw_closed       = true;
                    app.draw_dist_pending = true;
                    did_close = true;
                }
            }
            if (!did_close) {
                // Add a new vertex (clamped to image)
                const auto& img = app.images[app.cur];
                app.draw_verts.push_back({
                    std::clamp(img_mp.x, 0.0f, (float)img.w),
                    std::clamp(img_mp.y, 0.0f, (float)img.h)
                });
            }
        } else if (has_image) {
            // Normal annotation mode
            if (app.hovered_pt >= 0) {
                app.selected_pt = (app.selected_pt == app.hovered_pt) ? -1 : app.hovered_pt;
            } else {
                auto& cur_img = app.images[app.cur];
                float ix = std::clamp(img_mp.x, 0.0f, (float)cur_img.w);
                float iy = std::clamp(img_mp.y, 0.0f, (float)cur_img.h);
                // Sample the dominant nearby color from raw pixels at placement time
                ImU32 col = sample_nearby_color(cur_img, ix, iy);
                cur_img.pts.push_back({ ix, iy, app.active_cls, col });
                app.selected_pt = (int)cur_img.pts.size() - 1;
            }
        }
    }

    // ── Right-click ───────────────────────────────────────────────────────────
    if (ImGui::IsItemClicked(ImGuiMouseButton_Right) && !app.is_panning) {
        if (app.draw_mode_active) {
            // Undo last placed vertex
            if (!app.draw_verts.empty())
                app.draw_verts.pop_back();
        } else if (app.hovered_pt >= 0 && has_image) {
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
            // Enter → finalize as open polyline
            if (ImGui::IsKeyPressed(ImGuiKey_Enter) && (int)app.draw_verts.size() >= 2) {
                app.draw_closed       = false;
                app.draw_dist_pending = true;
            }
            // Z → undo last vertex
            if (ImGui::IsKeyPressed(ImGuiKey_Z) && !app.draw_verts.empty())
                app.draw_verts.pop_back();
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
                       || app.draw_mode_active   // rubber-band polygon line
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
                            app.draw_verts.clear();
                            app.draw_mode_active = false;
                            app.draw_closed      = false;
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
        draw_distribution_popup(app);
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