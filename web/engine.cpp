// Browser API for the original CoordLabeler / DroneShow C++ pipeline.
#include "../pipeline.hpp"

namespace {
std::vector<FrameData> frames;
PipelineConfig config;
PersistentSystem state;
std::vector<BudgetEntry> budget;
std::vector<float> output;
int stage = 0, next_frame = 0;
bool perception_only = false;
}

extern "C" {
void cl_reset() {
    frames.clear();
    state.reset();
    budget.clear();
    output.clear();
    stage = 0;
    next_frame = 0;
}

int cl_add_frame(const uint8_t* rgba, int width, int height) {
    if (!rgba || width <= 0 || height <= 0 ||
        static_cast<int64_t>(width) * height > 4000000 || frames.size() >= 240 || stage != 0)
        return -1;
    FrameData frame;
    frame.w = width;
    frame.h = height;
    frame.pixels.assign(rgba, rgba + static_cast<size_t>(width) * height * 4);
    frames.push_back(std::move(frame));
    return static_cast<int>(frames.size());
}

int cl_begin(int drones, float edge, float background, int min_region,
             float epsilon, float spacing, float smoothing, int only_perception) {
    if (frames.empty() || stage != 0) return -1;
    config = {};
    config.total_drones = std::clamp(drones, 2, 2000);
    config.edge_thresh = std::clamp(edge, 10.f, 120.f);
    config.bg_thresh = std::clamp(background, 180.f, 254.f);
    config.min_region_px = std::clamp(min_region, 10, 5000);
    config.epsilon = std::clamp(epsilon, .1f, 5.f);
    config.spacing_min = std::clamp(spacing, 1.f, 30.f);
    config.smoothing = std::clamp(smoothing, 0.f, .8f);
    perception_only = only_perception != 0;
    stage = 1;
    next_frame = 0;
    return 0;
}

// Advance one frame or planning stage. A browser worker can process this incrementally.
int cl_step() {
    const int count = static_cast<int>(frames.size());
    if (!count || !stage) return -1;
    if (stage == 1) {
        compute_edges(frames[next_frame], config);
        compute_regions(frames[next_frame], config);
        ++next_frame;
        if (next_frame == count) {
            stage = perception_only ? 4 : 2;
            if (perception_only) return 100;
        }
        return (perception_only ? 100 : 30) * next_frame / count;
    }
    if (stage == 2) {
        budget = plan_budget(frames, config.total_drones);
        state.epsilon = config.epsilon;
        initialize_drones(frames[0], state, budget, config.total_drones);
        sample_colors(frames[0], state);
        frames[0].drone_snapshot = state.drones;
        frames[0].pipeline_done = true;
        stage = count == 1 ? 4 : 3;
        next_frame = 1;
        return stage == 4 ? 100 : 40;
    }
    if (stage == 3) {
        process_frame(frames[next_frame - 1], frames[next_frame], state, budget, config, next_frame);
        ++next_frame;
        if (next_frame == count) { stage = 4; return 100; }
        return 40 + 60 * (next_frame - 1) / (count - 1);
    }
    return 100;
}

int cl_drone_count(int i) {
    return i >= 0 && i < static_cast<int>(frames.size()) ? static_cast<int>(frames[i].drone_snapshot.size()) : 0;
}
const float* cl_drones(int i) {
    output.clear();
    if (i < 0 || i >= static_cast<int>(frames.size())) return nullptr;
    for (const auto& d : frames[i].drone_snapshot) {
        output.insert(output.end(), {static_cast<float>(d.id), d.x, d.y,
            static_cast<float>(d.r), static_cast<float>(d.g), static_cast<float>(d.b),
            d.status == DroneStatus::ACTIVE ? 1.f : 0.f, static_cast<float>(d.region_id)});
    }
    return output.data();
}
int cl_region_count(int i) {
    return i >= 0 && i < static_cast<int>(frames.size()) ? static_cast<int>(frames[i].regions.size()) : 0;
}
const float* cl_regions(int i) {
    output.clear();
    if (i < 0 || i >= static_cast<int>(frames.size())) return nullptr;
    for (const auto& r : frames[i].regions) {
        output.insert(output.end(), {static_cast<float>(r.id), r.cx, r.cy, r.area,
            static_cast<float>(r.xmin), static_cast<float>(r.ymin),
            static_cast<float>(r.xmax), static_cast<float>(r.ymax)});
    }
    return output.data();
}
const uint8_t* cl_edges(int i) {
    return i >= 0 && i < static_cast<int>(frames.size()) && !frames[i].edge_map.empty()
        ? frames[i].edge_map.data() : nullptr;
}
}
