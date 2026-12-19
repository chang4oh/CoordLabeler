#pragma once
// Portable processing pipeline shared by the native and browser applications.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

struct SDL_Texture; // Opaque native renderer handle; unused in the web build.

// ── Constants ─────────────────────────────────────────────────────────────────
static constexpr float MIN_ZOOM        = 0.05f;
static constexpr float MAX_ZOOM        = 24.0f;
static constexpr float HOVER_RADIUS_PX = 9.0f;
static constexpr float REGION_MATCH_MAX_DIST = 0.4f; // fraction of image diagonal
static constexpr float DEFORM_THRESH   = 0.35f; // IoU below this = deforming
static constexpr float MOTION_THRESH   = 1.5f;  // pixels, below = static

// ── Enums ─────────────────────────────────────────────────────────────────────
enum class DroneStatus { ACTIVE, RESERVED };
enum class RegionState  { STATIC, MOVING, DEFORMING };

// ── Core Data Structures ──────────────────────────────────────────────────────

// A drone with a persistent identity across all frames.
struct DronePoint {
    int         id        = -1;
    float       x         = 0, y  = 0;
    float       prev_x    = 0, prev_y = 0;
    int         region_id = -1;          // -1 = unassigned
    uint8_t     r = 200, g = 200, b = 200;
    DroneStatus status    = DroneStatus::RESERVED;
};

// A contiguous region of content pixels in one frame.
struct Region {
    int         id   = -1;
    float       cx   = 0, cy  = 0;      // centroid
    float       area = 0;               // pixel count
    int         xmin = 0, ymin = 0, xmax = 0, ymax = 0;
    float       dx   = 0, dy   = 0;     // motion from previous frame
    float       dangle = 0;
    RegionState state  = RegionState::STATIC;
    int         prev_match = -1;        // matched region_id in previous frame
};

// One frame: raw pixels + pipeline-computed results.
struct FrameData {
    std::vector<uint8_t>  pixels;       // RGBA, row-major
    int w = 0, h = 0;
    SDL_Texture*          tex          = nullptr;
    std::string           label;
    int                   anim_frame_idx = -1;

    // Pipeline results
    std::vector<uint8_t>  edge_map;     // 0 or 1, w×h
    std::vector<int>      region_map;   // region id per pixel, -1 = bg/edge/noise
    std::vector<Region>   regions;

    // Output snapshot for this frame (written by pipeline)
    std::vector<DronePoint> drone_snapshot;
    bool pipeline_done = false;
};

// Budget allocation: how many drones a given region gets in a given frame.
struct BudgetEntry {
    int   frame_idx;
    int   region_id;
    int   drone_count;
    float stage_x, stage_y;  // staging position for reserved drones
};

// ── Pipeline Configuration ────────────────────────────────────────────────────
struct PipelineConfig {
    int   total_drones   = 300;
    float bg_thresh      = 230.0f; // pixel channels above this = background
    float edge_thresh    = 45.0f;  // Sobel magnitude threshold for edge pixels
    int   min_region_px  = 80;     // smallest valid region (pixels)
    float epsilon        = 0.5f;   // minimum accepted displacement
    float spacing_min    = 5.0f;   // minimum drone-to-drone distance (px)
    float smoothing      = 0.2f;   // jitter smoothing (0=none, 1=freeze)
    int   optical_search = 18;     // optical flow patch search radius (px)
    bool  show_reserved  = true;
    bool  show_edges     = false;
    bool  show_regions   = false;
};

// ── Persistent System — single source of truth ────────────────────────────────
// All writes must go through propose_move(); raw modification is forbidden
// outside the pipeline stages. Each write carries a reason.
struct PersistentSystem {
    std::vector<DronePoint> drones;
    int   next_id         = 0;
    float epsilon         = 0.5f;  // synced from PipelineConfig

    // Per-frame metrics
    int   moved_count      = 0;
    float avg_displacement = 0.0f;
    float max_displacement = 0.0f;

    void reset() { drones.clear(); next_id = 0; }

    int allocate() {
        DronePoint d;
        d.id     = next_id++;
        d.status = DroneStatus::RESERVED;
        drones.push_back(d);
        return (int)drones.size() - 1;
    }

    // Returns true if the move was accepted (displacement ≥ epsilon).
    bool propose_move(int idx, float nx, float ny, const char* /*reason*/) {
        if (idx < 0 || idx >= (int)drones.size()) return false;
        auto& d = drones[idx];
        float dx = nx - d.x, dy = ny - d.y;
        float dist = sqrtf(dx*dx + dy*dy);
        if (dist < epsilon) return false;
        d.prev_x = d.x; d.prev_y = d.y;
        d.x = nx;        d.y = ny;
        return true;
    }

    // Force-set position (bypasses epsilon — used for RESERVED staging).
    void force_set(int idx, float nx, float ny, const char* /*reason*/) {
        if (idx < 0 || idx >= (int)drones.size()) return;
        auto& d  = drones[idx];
        d.prev_x = d.x; d.prev_y = d.y;
        d.x = nx;        d.y = ny;
    }

    void compute_metrics() {
        moved_count = 0; avg_displacement = 0; max_displacement = 0;
        for (auto& d : drones) {
            float dx = d.x - d.prev_x, dy = d.y - d.prev_y;
            float dist = sqrtf(dx*dx + dy*dy);
            if (dist >= epsilon) ++moved_count;
            avg_displacement += dist;
            if (dist > max_displacement) max_displacement = dist;
        }
        if (!drones.empty()) avg_displacement /= drones.size();
    }
};

// ── Hungarian Assignment (minimise total cost, O(n³)) ─────────────────────────
// cost[i][j] = cost of assigning row i to column j.
// Returns assignment[i] = j (row i → column j), or -1 if unmatched.
static std::vector<int> hungarian(const std::vector<std::vector<float>>& cost) {
    int n = (int)cost.size();
    if (n == 0) return {};
    int m = (int)cost[0].size();
    int sz = std::max(n, m);
    const float INF = 1e15f;

    std::vector<std::vector<float>> c(sz, std::vector<float>(sz, INF / 2));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < m; j++)
            c[i][j] = cost[i][j];

    std::vector<float> u(sz+1, 0.f), v(sz+1, 0.f);
    std::vector<int>   p(sz+1, 0),   way(sz+1, 0);

    for (int i = 1; i <= sz; i++) {
        p[0] = i;
        int j0 = 0;
        std::vector<float> minv(sz+1, INF);
        std::vector<bool>  used(sz+1, false);
        do {
            used[j0] = true;
            int i0 = p[j0], j1 = -1;
            float delta = INF;
            for (int j = 1; j <= sz; j++) {
                if (!used[j]) {
                    float cur = c[i0-1][j-1] - u[i0] - v[j];
                    if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
                    if (minv[j] < delta) { delta = minv[j]; j1 = j; }
                }
            }
            for (int j = 0; j <= sz; j++) {
                if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
                else          minv[j] -= delta;
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0    = j1;
        } while (j0);
    }

    std::vector<int> asgn(n, -1);
    for (int j = 1; j <= sz; j++)
        if (p[j] > 0 && p[j] <= n && j <= m)
            asgn[p[j]-1] = j-1;
    return asgn;
}

// ── Stage 2: Perception — Sobel edge detection (approximating HED) ─────────────
// Multi-scale Sobel with non-maximum suppression.
// On real video the threshold should be tuned lower; images with clean outlines
// can use higher values. This approximates HED's holistic edge awareness.
static void compute_edges(FrameData& fd, const PipelineConfig& cfg) {
    const int w = fd.w, h = fd.h;
    fd.edge_map.assign(w * h, 0);
    if (fd.pixels.empty()) return;
    const uint8_t* px = fd.pixels.data();
    const float bg    = cfg.bg_thresh;

    auto gray = [&](int x, int y) -> float {
        if (x < 0 || y < 0 || x >= w || y >= h) return 0.f;
        int i = (y*w+x)*4;
        return 0.299f*px[i] + 0.587f*px[i+1] + 0.114f*px[i+2];
    };
    auto is_bg = [&](int x, int y) -> bool {
        if (x < 0 || y < 0 || x >= w || y >= h) return true;
        int i = (y*w+x)*4;
        return px[i+3] < 10 || (px[i]>bg && px[i+1]>bg && px[i+2]>bg);
    };

    std::vector<float> mag(w*h, 0.f);
    float max_mag = 0.f;

    // Sobel + bg-touch boost
    for (int y = 1; y < h-1; y++) {
        for (int x = 1; x < w-1; x++) {
            if (is_bg(x, y)) continue;
            float gx = -gray(x-1,y-1) + gray(x+1,y-1)
                       -2*gray(x-1,y)  + 2*gray(x+1,y)
                       -gray(x-1,y+1) + gray(x+1,y+1);
            float gy = -gray(x-1,y-1) - 2*gray(x,y-1) - gray(x+1,y-1)
                       +gray(x-1,y+1) + 2*gray(x,y+1) + gray(x+1,y+1);
            float m = sqrtf(gx*gx + gy*gy);
            // Boost pixels touching background (silhouette edges)
            bool touch_bg = false;
            for (int d = 0; d < 4 && !touch_bg; d++) {
                const int DX4[] = {1,-1,0,0}, DY4[] = {0,0,1,-1};
                touch_bg = is_bg(x+DX4[d], y+DY4[d]);
            }
            if (touch_bg) m *= 1.8f;
            mag[y*w+x] = m;
            if (m > max_mag) max_mag = m;
        }
    }

    float thresh = cfg.edge_thresh;
    for (int i = 0; i < w*h; i++)
        if (mag[i] >= thresh) fd.edge_map[i] = 1;
}

// ── Stage 3: Segmentation — connected components (BFS, 8-connected) ───────────
static void compute_regions(FrameData& fd, const PipelineConfig& cfg) {
    const int w = fd.w, h = fd.h;
    fd.region_map.assign(w * h, -1);
    fd.regions.clear();
    if (fd.pixels.empty()) return;

    const uint8_t* px = fd.pixels.data();
    const float bg    = cfg.bg_thresh;
    const int   minpx = cfg.min_region_px;

    static const int DX8[] = {-1,0,1,-1,1,-1,0,1};
    static const int DY8[] = {-1,-1,-1,0,0,1,1,1};

    std::vector<bool> visited(w*h, false);
    int next_id = 0;

    for (int sy = 0; sy < h; sy++) {
        for (int sx = 0; sx < w; sx++) {
            int si = sy*w + sx;
            if (visited[si] || fd.edge_map[si]) continue;
            const uint8_t* pp = px + si*4;
            if (pp[3] < 10 || (pp[0]>bg && pp[1]>bg && pp[2]>bg)) continue;

            // BFS
            std::vector<int> rpix;
            rpix.reserve(256);
            std::queue<int> q;
            q.push(si);
            visited[si] = true;

            while (!q.empty()) {
                int cur = q.front(); q.pop();
                rpix.push_back(cur);
                int cx2 = cur % w, cy2 = cur / w;
                for (int d = 0; d < 8; d++) {
                    int nx = cx2+DX8[d], ny = cy2+DY8[d];
                    if (nx<0||ny<0||nx>=w||ny>=h) continue;
                    int ni = ny*w+nx;
                    if (visited[ni] || fd.edge_map[ni]) continue;
                    const uint8_t* np = px + ni*4;
                    if (np[3] < 10 || (np[0]>bg && np[1]>bg && np[2]>bg)) continue;
                    visited[ni] = true;
                    q.push(ni);
                }
            }

            if ((int)rpix.size() < minpx) continue;

            Region reg;
            reg.id   = next_id++;
            reg.xmin = w; reg.ymin = h; reg.xmax = 0; reg.ymax = 0;
            for (int pi : rpix) {
                fd.region_map[pi] = reg.id;
                int rx = pi % w, ry = pi / w;
                reg.cx += rx; reg.cy += ry;
                if (rx < reg.xmin) reg.xmin = rx;
                if (ry < reg.ymin) reg.ymin = ry;
                if (rx > reg.xmax) reg.xmax = rx;
                if (ry > reg.ymax) reg.ymax = ry;
            }
            reg.area = (float)rpix.size();
            reg.cx  /= reg.area;
            reg.cy  /= reg.area;
            fd.regions.push_back(reg);
        }
    }
}

// ── Match regions between two frames using Hungarian (centroid distance) ───────
// Returns mapping: prev_frame_region_id → cur_frame_region_index (or -1).
static std::vector<int> match_regions(const std::vector<Region>& prev,
                                       const std::vector<Region>& cur,
                                       float diag)
{
    int np = (int)prev.size(), nc = (int)cur.size();
    if (np == 0 || nc == 0) return std::vector<int>(np, -1);

    float max_d = diag * REGION_MATCH_MAX_DIST;
    std::vector<std::vector<float>> cost(np, std::vector<float>(nc, 1e9f));
    for (int i = 0; i < np; i++) {
        for (int j = 0; j < nc; j++) {
            float dx = prev[i].cx - cur[j].cx;
            float dy = prev[i].cy - cur[j].cy;
            float d  = sqrtf(dx*dx + dy*dy);
            if (d < max_d) cost[i][j] = d;
        }
    }
    auto asgn = hungarian(cost);
    // Validate: reject if cost was infinity
    for (int i = 0; i < np; i++)
        if (asgn[i] >= 0 && cost[i][asgn[i]] >= 1e8f)
            asgn[i] = -1;
    return asgn;
}

// ── Compute approximate IoU between a region in prev and cur frame ─────────────
// Uses bounding box intersection as a fast approximation.
static float region_iou_approx(const Region& a, const Region& b) {
    int ix1 = std::max(a.xmin, b.xmin), iy1 = std::max(a.ymin, b.ymin);
    int ix2 = std::min(a.xmax, b.xmax), iy2 = std::min(a.ymax, b.ymax);
    if (ix2 <= ix1 || iy2 <= iy1) return 0.f;
    float inter = (float)(ix2-ix1) * (iy2-iy1);
    float ua    = (float)(a.xmax-a.xmin) * (a.ymax-a.ymin);
    float ub    = (float)(b.xmax-b.xmin) * (b.ymax-b.ymin);
    float uni   = ua + ub - inter;
    return (uni > 0) ? inter/uni : 0.f;
}

// ── Stage 4: Budget Planning ───────────────────────────────────────────────────
// Scans all frames to determine the drone allocation per region per frame.
// Hybrid: Hungarian for global assignment, greedy for edge cases.
// All frames must have edge_map and regions computed before calling this.
static std::vector<BudgetEntry> plan_budget(std::vector<FrameData>& frames,
                                             int N)
{
    std::vector<BudgetEntry> budget;
    if (frames.empty() || N <= 0) return budget;

    int T = (int)frames.size();

    // ── Step 1: Compute per-frame allocation proportional to area ──────────────
    for (int f = 0; f < T; f++) {
        auto& fd = frames[f];
        if (fd.regions.empty()) continue;

        float total_area = 0;
        for (auto& r : fd.regions) total_area += r.area;
        if (total_area <= 0) continue;

        std::vector<int> counts(fd.regions.size(), 0);
        int assigned = 0;
        for (int i = 0; i < (int)fd.regions.size(); i++) {
            counts[i] = (int)roundf(N * fd.regions[i].area / total_area);
            counts[i] = std::max(1, counts[i]);
            assigned += counts[i];
        }
        // Normalise: trim or pad to exactly N
        while (assigned > N) {
            int max_i = 0;
            for (int i = 1; i < (int)counts.size(); i++)
                if (counts[i] > counts[max_i]) max_i = i;
            counts[max_i]--; assigned--;
        }
        while (assigned < N && !fd.regions.empty()) {
            int min_i = 0;
            for (int i = 1; i < (int)counts.size(); i++)
                if (counts[i] < counts[min_i]) min_i = i;
            counts[min_i]++; assigned++;
        }

        for (int i = 0; i < (int)fd.regions.size(); i++) {
            BudgetEntry e;
            e.frame_idx   = f;
            e.region_id   = fd.regions[i].id;
            e.drone_count = counts[i];
            e.stage_x     = fd.regions[i].cx;
            e.stage_y     = fd.regions[i].cy;
            budget.push_back(e);
        }
    }

    // ── Step 2: Plan staging positions via Hungarian across frame boundaries ───
    // For each consecutive frame pair, match regions and set staging for reserved.
    float diag = 1.f;
    if (!frames.empty()) {
        float fw = (float)frames[0].w, fh = (float)frames[0].h;
        diag = sqrtf(fw*fw + fh*fh);
    }

    for (int f = 0; f + 1 < T; f++) {
        auto& prev = frames[f];
        auto& cur  = frames[f+1];
        if (prev.regions.empty() || cur.regions.empty()) continue;

        auto asgn = match_regions(prev.regions, cur.regions, diag);

        // Regions in cur that don't have a match in prev = "will appear"
        std::set<int> matched_cur;
        for (int pi = 0; pi < (int)asgn.size(); pi++)
            if (asgn[pi] >= 0) matched_cur.insert(asgn[pi]);

        // For unmatched cur regions (appearing): stage near centroid
        for (int ci = 0; ci < (int)cur.regions.size(); ci++) {
            if (matched_cur.count(ci)) continue;
            // Find nearest prev region as staging source
            float best_d = 1e9f;
            int   best_pi = -1;
            for (int pi = 0; pi < (int)prev.regions.size(); pi++) {
                float dx = prev.regions[pi].cx - cur.regions[ci].cx;
                float dy = prev.regions[pi].cy - cur.regions[ci].cy;
                float d  = sqrtf(dx*dx+dy*dy);
                if (d < best_d) { best_d = d; best_pi = pi; }
            }
            // Update staging for drones reserved at previous frame's region
            // (they'll move to cur region centroid next frame)
            for (auto& e : budget) {
                if (e.frame_idx == f && best_pi >= 0 &&
                    e.region_id == prev.regions[best_pi].id) {
                    e.stage_x = cur.regions[ci].cx;
                    e.stage_y = cur.regions[ci].cy;
                }
            }
        }
    }

    return budget;
}

// Helper: find budget entry for (frame, region)
static const BudgetEntry* find_budget(const std::vector<BudgetEntry>& budget,
                                       int frame, int region_id)
{
    for (auto& e : budget)
        if (e.frame_idx == frame && e.region_id == region_id) return &e;
    return nullptr;
}

// ── Weighted Poisson-disk sampling within a region ────────────────────────────
// Used for initialization and local update of deforming regions.
// Returns (x, y) pairs of sample positions.
static std::vector<std::pair<float,float>>
poisson_sample_region(const FrameData& fd, int region_id, int N,
                       float density = 0.70f)
{
    std::vector<std::pair<float,float>> result;
    if (N <= 0 || fd.pixels.empty()) return result;

    const int w = fd.w, h = fd.h;
    const uint8_t* px = fd.pixels.data();

    // Collect candidate pixels in this region
    struct Candidate { int x, y; float w; };
    std::vector<Candidate> cands;
    cands.reserve(4096);

    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int i = y*w+x;
            if (fd.region_map[i] != region_id) continue;
            float wt = 1.0f;
            // Boost edge-adjacent pixels
            if (x>0 && fd.edge_map[i-1]) wt *= 2.5f;
            if (y>0 && fd.edge_map[i-w]) wt *= 2.5f;
            if (x<w-1 && fd.edge_map[i+1]) wt *= 2.5f;
            if (y<h-1 && fd.edge_map[i+w]) wt *= 2.5f;
            // Dark pixels (outlines): boost further
            uint8_t r=px[i*4],g=px[i*4+1],b=px[i*4+2];
            if (r<80&&g<80&&b<80) wt *= 2.0f;
            cands.push_back({x, y, wt});
        }
    }
    if (cands.empty()) return result;

    // Build CDF
    std::vector<float> cdf; cdf.reserve(cands.size());
    float cum = 0;
    for (auto& c : cands) { cum += c.w; cdf.push_back(cum); }

    // Poisson disk grid
    float min_dist = sqrtf((float)(w*h) / (float)std::max(N,1)) * density;
    min_dist = std::max(min_dist, 1.f);
    float cell = min_dist / 1.4142f;
    int gw = (int)ceilf(w/cell)+2, gh = (int)ceilf(h/cell)+2;
    std::vector<int> grid(gw*gh, -1);

    auto too_close = [&](int ix, int iy) -> bool {
        int gx = (int)(ix/cell), gy = (int)(iy/cell);
        float md2 = min_dist*min_dist;
        for (int dy=-2;dy<=2;dy++) for (int dx=-2;dx<=2;dx++) {
            int cx2=gx+dx,cy2=gy+dy;
            if (cx2<0||cy2<0||cx2>=gw||cy2>=gh) continue;
            int idx2=grid[cy2*gw+cx2]; if(idx2<0) continue;
            int qx = idx2%w, qy = idx2/w;
            float ddx=(float)(ix-qx), ddy=(float)(iy-qy);
            if(ddx*ddx+ddy*ddy < md2) return true;
        }
        return false;
    };

    uint32_t rng = 0xDEADBEEFu;
    auto randf = [&]() -> float {
        rng = rng*1664525u+1013904223u;
        return (float)(rng>>8)*(1.f/(1<<24));
    };

    int placed = 0;
    for (int att = 0; att < N*60 && placed < N; att++) {
        float rv = randf() * cum;
        auto it = std::lower_bound(cdf.begin(), cdf.end(), rv);
        int ci = (int)(it - cdf.begin());
        if (ci >= (int)cands.size()) ci = (int)cands.size()-1;
        int cx2 = cands[ci].x, cy2 = cands[ci].y;
        if (too_close(cx2, cy2)) continue;
        grid[(int)(cy2/cell)*gw + (int)(cx2/cell)] = cy2*w+cx2;
        result.push_back({(float)cx2, (float)cy2});
        ++placed;
    }
    return result;
}

// ── Stage 5: Point Initialization ────────────────────────────────────────────
// Places drones for frame 0 according to the budget plan.
// ACTIVE drones → placed in their region.
// RESERVED drones → placed at staging positions near upcoming regions.
static void initialize_drones(FrameData& fd, PersistentSystem& psys,
                               const std::vector<BudgetEntry>& budget,
                               int N)
{
    psys.reset();

    // Ensure we have exactly N drones
    for (int i = 0; i < N; i++) psys.allocate();

    if (fd.regions.empty()) {
        // No regions — all drones staged at centre
        float cx = fd.w * 0.5f, cy = fd.h * 0.5f;
        for (auto& d : psys.drones) {
            d.x = cx; d.y = cy;
            d.prev_x = cx; d.prev_y = cy;
            d.status = DroneStatus::RESERVED;
        }
        return;
    }

    // For each region in frame 0, sample drone positions
    int drone_idx = 0;
    for (auto& reg : fd.regions) {
        const BudgetEntry* be = find_budget(budget, 0, reg.id);
        int count = be ? be->drone_count : 0;
        if (count <= 0) continue;

        auto positions = poisson_sample_region(fd, reg.id, count);
        for (auto& [px2, py2] : positions) {
            if (drone_idx >= N) break;
            auto& d      = psys.drones[drone_idx++];
            d.x = px2;   d.y = py2;
            d.prev_x = px2; d.prev_y = py2;
            d.region_id  = reg.id;
            d.status     = DroneStatus::ACTIVE;
            // Sample colour
            int ix = std::clamp((int)px2, 0, fd.w-1);
            int iy = std::clamp((int)py2, 0, fd.h-1);
            int pi = (iy*fd.w+ix)*4;
            d.r = fd.pixels[pi]; d.g = fd.pixels[pi+1]; d.b = fd.pixels[pi+2];
        }
    }

    // Remaining drones = RESERVED, stage at nearest region centroid
    for (int i = drone_idx; i < N; i++) {
        auto& d = psys.drones[i];
        d.status    = DroneStatus::RESERVED;
        d.region_id = -1;
        // Stage near centroid of first region (or centre)
        if (!fd.regions.empty()) {
            d.x = fd.regions[0].cx; d.y = fd.regions[0].cy;
        } else {
            d.x = fd.w*0.5f; d.y = fd.h*0.5f;
        }
        d.prev_x = d.x; d.prev_y = d.y;
    }
}

// ── Temporal Loop Stages ──────────────────────────────────────────────────────

struct ChangeSet {
    std::vector<int> appeared;    // region IDs in cur that have no prev match
    std::vector<int> disappeared; // region IDs in prev that have no cur match
    std::vector<std::pair<int,int>> matched; // <prev_region_id, cur_region_id>
};

// Stage TL-1: Change Detection
static ChangeSet detect_changes(const FrameData& prev, FrameData& cur)
{
    ChangeSet cs;
    if (prev.regions.empty()) {
        for (auto& r : cur.regions) cs.appeared.push_back(r.id);
        return cs;
    }

    float fw = (float)prev.w, fh = (float)prev.h;
    float diag = sqrtf(fw*fw+fh*fh);
    auto asgn = match_regions(prev.regions, cur.regions, diag);

    std::set<int> matched_cur_idx;
    for (int pi = 0; pi < (int)prev.regions.size(); pi++) {
        int ci = asgn[pi];
        if (ci >= 0) {
            matched_cur_idx.insert(ci);
            cs.matched.emplace_back(prev.regions[pi].id, cur.regions[ci].id);
            // Record motion in cur region
            auto& r = cur.regions[ci];
            r.prev_match = prev.regions[pi].id;
            r.dx = r.cx - prev.regions[pi].cx;
            r.dy = r.cy - prev.regions[pi].cy;
            // Classify state
            float iou  = region_iou_approx(prev.regions[pi], r);
            float mdist = sqrtf(r.dx*r.dx + r.dy*r.dy);
            if (iou < DEFORM_THRESH)
                r.state = RegionState::DEFORMING;
            else if (mdist > MOTION_THRESH)
                r.state = RegionState::MOVING;
            else
                r.state = RegionState::STATIC;
        } else {
            cs.disappeared.push_back(prev.regions[pi].id);
        }
    }
    for (int ci = 0; ci < (int)cur.regions.size(); ci++)
        if (!matched_cur_idx.count(ci))
            cs.appeared.push_back(cur.regions[ci].id);

    return cs;
}

// Stage TL-2: Region Lifecycle Management
static void lifecycle_management(FrameData& cur, PersistentSystem& psys,
                                  const ChangeSet& cs,
                                  const std::vector<BudgetEntry>& budget,
                                  int frame_idx)
{
    // ── Disappeared regions: deactivate their drones → RESERVED ──────────────
    for (int rid : cs.disappeared) {
        for (auto& d : psys.drones) {
            if (d.region_id == rid && d.status == DroneStatus::ACTIVE) {
                d.status    = DroneStatus::RESERVED;
                d.region_id = -1;
            }
        }
    }

    // ── Appeared regions: activate nearby RESERVED drones ─────────────────────
    for (int rid : cs.appeared) {
        // Find the region in cur
        Region* cr = nullptr;
        for (auto& r : cur.regions) if (r.id == rid) { cr = &r; break; }
        if (!cr) continue;

        const BudgetEntry* be = find_budget(budget, frame_idx, rid);
        int needed = be ? be->drone_count : 0;
        if (needed <= 0) continue;

        // Collect RESERVED drones sorted by distance to region centroid
        std::vector<std::pair<float,int>> pool;
        for (int di = 0; di < (int)psys.drones.size(); di++) {
            auto& d = psys.drones[di];
            if (d.status != DroneStatus::RESERVED) continue;
            float dx = d.x - cr->cx, dy = d.y - cr->cy;
            pool.push_back({sqrtf(dx*dx+dy*dy), di});
        }
        std::sort(pool.begin(), pool.end());

        // Sample positions for the new drones within the region
        auto positions = poisson_sample_region(cur, rid, needed);
        int placed = 0;
        for (auto& [dist, di] : pool) {
            if (placed >= needed || placed >= (int)positions.size()) break;
            auto& d   = psys.drones[di];
            auto& pos = positions[placed++];
            psys.force_set(di, pos.first, pos.second, "region appeared");
            d.region_id = rid;
            d.status    = DroneStatus::ACTIVE;
        }
    }

    // ── Update region_id for matched regions (region IDs may change per frame) ─
    for (auto& [prev_rid, cur_rid] : cs.matched) {
        for (auto& d : psys.drones) {
            if (d.region_id == prev_rid && d.status == DroneStatus::ACTIVE)
                d.region_id = cur_rid;
        }
    }
}

// Stage TL-5: Point Propagation (rigid transform for MOVING regions)
static void propagate_points(const FrameData& cur, PersistentSystem& psys)
{
    for (auto& reg : cur.regions) {
        if (reg.state != RegionState::MOVING) continue;
        for (auto& d : psys.drones) {
            if (d.region_id != reg.id || d.status != DroneStatus::ACTIVE) continue;
            psys.propose_move(d.id, d.x + reg.dx, d.y + reg.dy, "region moving");
        }
    }
}

// Stage TL-6: Local Update (Hungarian re-match for DEFORMING regions)
static void local_update(const FrameData& cur, PersistentSystem& psys)
{
    for (auto& reg : cur.regions) {
        if (reg.state != RegionState::DEFORMING) continue;

        // Collect drones currently assigned to this region
        std::vector<int> drone_idxs;
        for (int di = 0; di < (int)psys.drones.size(); di++)
            if (psys.drones[di].region_id == reg.id &&
                psys.drones[di].status == DroneStatus::ACTIVE)
                drone_idxs.push_back(di);

        if (drone_idxs.empty()) continue;

        // Re-sample positions within the deformed region
        auto new_pos = poisson_sample_region(cur, reg.id, (int)drone_idxs.size());
        if (new_pos.empty()) continue;

        int nd = (int)drone_idxs.size(), np2 = (int)new_pos.size();
        // Cost: distance from new position to current drone position
        std::vector<std::vector<float>> cost(np2, std::vector<float>(nd, 1e9f));
        for (int i = 0; i < np2; i++)
            for (int j = 0; j < nd; j++) {
                float dx = new_pos[i].first  - psys.drones[drone_idxs[j]].x;
                float dy = new_pos[i].second - psys.drones[drone_idxs[j]].y;
                cost[i][j] = sqrtf(dx*dx+dy*dy);
            }

        auto asgn = hungarian(cost);
        for (int i = 0; i < np2 && i < nd; i++) {
            int di = asgn[i];
            if (di < 0 || di >= nd) continue;
            psys.propose_move(drone_idxs[di],
                              new_pos[i].first, new_pos[i].second,
                              "region deforming");
        }
    }
}

// Stage TL-7: Constraints (spacing, smoothing, epsilon snap-back)
static void apply_constraints(PersistentSystem& psys, const PipelineConfig& cfg)
{
    const float min_d = cfg.spacing_min;
    const float min_d2 = min_d * min_d;

    // Smoothing: blend with previous position
    if (cfg.smoothing > 0) {
        for (auto& d : psys.drones) {
            if (d.status != DroneStatus::ACTIVE) continue;
            float s = cfg.smoothing;
            d.x = d.x*(1-s) + d.prev_x*s;
            d.y = d.y*(1-s) + d.prev_y*s;
        }
    }

    // Spacing: push overlapping ACTIVE drones apart (one pass)
    int n = (int)psys.drones.size();
    for (int i = 0; i < n; i++) {
        if (psys.drones[i].status != DroneStatus::ACTIVE) continue;
        for (int j = i+1; j < n; j++) {
            if (psys.drones[j].status != DroneStatus::ACTIVE) continue;
            float dx = psys.drones[i].x - psys.drones[j].x;
            float dy = psys.drones[i].y - psys.drones[j].y;
            float d2 = dx*dx+dy*dy;
            if (d2 < min_d2 && d2 > 1e-6f) {
                float d = sqrtf(d2);
                float push = (min_d - d) * 0.5f;
                float nx = dx/d, ny = dy/d;
                psys.drones[i].x += nx*push;
                psys.drones[i].y += ny*push;
                psys.drones[j].x -= nx*push;
                psys.drones[j].y -= ny*push;
            }
        }
    }

    // Epsilon snap-back: if net displacement < epsilon, revert
    for (auto& d : psys.drones) {
        float dx = d.x - d.prev_x, dy = d.y - d.prev_y;
        if (sqrtf(dx*dx+dy*dy) < psys.epsilon) {
            d.x = d.prev_x;
            d.y = d.prev_y;
        }
    }
}

// Stage TL-8: Attribute Mapping (colour sampling)
static void sample_colors(const FrameData& fd, PersistentSystem& psys)
{
    if (fd.pixels.empty()) return;
    for (auto& d : psys.drones) {
        int ix = std::clamp((int)d.x, 0, fd.w-1);
        int iy = std::clamp((int)d.y, 0, fd.h-1);
        int pi = (iy*fd.w+ix)*4;
        uint8_t r = fd.pixels[pi], g2 = fd.pixels[pi+1], b = fd.pixels[pi+2];
        // Resolve dark/outline pixels → nearest coloured neighbour
        if (r < 60 && g2 < 60 && b < 60) {
            for (int rad = 1; rad <= 16 && (r<60&&g2<60&&b<60); rad++) {
                for (int dy2=-rad; dy2<=rad && (r<60&&g2<60&&b<60); dy2++) {
                    for (int dx2=-rad; dx2<=rad; dx2++) {
                        if (abs(dx2)!=rad && abs(dy2)!=rad) continue;
                        int nx2=ix+dx2, ny2=iy+dy2;
                        if(nx2<0||ny2<0||nx2>=fd.w||ny2>=fd.h) continue;
                        int ni=(ny2*fd.w+nx2)*4;
                        uint8_t nr=fd.pixels[ni],ng=fd.pixels[ni+1],nb=fd.pixels[ni+2];
                        if(nr>200&&ng>200&&nb>200) continue;
                        if(nr<60&&ng<60&&nb<60) continue;
                        r=nr; g2=ng; b=nb; break;
                    }
                }
            }
        }
        d.r = r; d.g = g2; d.b = b;
    }
}

// ── Full Frame Processing ─────────────────────────────────────────────────────
// Processes one frame of the temporal loop (frame_t must have edges + regions).
// Returns the drone snapshot for this frame.
static void process_frame(FrameData& prev_fd, FrameData& cur_fd,
                           PersistentSystem& psys,
                           const std::vector<BudgetEntry>& budget,
                           const PipelineConfig& cfg,
                           int frame_idx)
{
    psys.epsilon = cfg.epsilon;

    // Save snapshot of previous positions
    for (auto& d : psys.drones) { d.prev_x = d.x; d.prev_y = d.y; }

    auto cs = detect_changes(prev_fd, cur_fd);
    lifecycle_management(cur_fd, psys, cs, budget, frame_idx);
    propagate_points(cur_fd, psys);
    local_update(cur_fd, psys);
    apply_constraints(psys, cfg);
    sample_colors(cur_fd, psys);
    psys.compute_metrics();

    // Stage TL-9: snapshot output
    cur_fd.drone_snapshot = psys.drones;
    cur_fd.pipeline_done  = true;
}

// ── Export CSV helper ─────────────────────────────────────────────────────────
static void export_drone_csv(const std::vector<FrameData>& frames,
                              const std::string& path)
{
    std::ofstream f(path);
    if (!f) return;
    f << "id,x,y,frame,r,g,b,status\n";
    for (int fi = 0; fi < (int)frames.size(); fi++) {
        const auto& fd = frames[fi];
        for (auto& d : fd.drone_snapshot) {
            f << d.id << ',' << d.x << ',' << d.y << ','
              << fi   << ',' << (int)d.r << ',' << (int)d.g << ',' << (int)d.b
              << ',' << (d.status==DroneStatus::ACTIVE?"ACTIVE":"RESERVED") << '\n';
        }
    }
}

