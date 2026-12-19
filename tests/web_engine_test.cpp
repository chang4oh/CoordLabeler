#include "../web/engine.cpp"
#include <cassert>
#include <iostream>

int main() {
    cl_reset();
    assert(cl_begin(20,45,230,10,.5,5,.2,0) == -1);
    constexpr int W = 64, H = 48;
    std::vector<uint8_t> rgba(W*H*4, 255);
    for (int f = 0; f < 3; ++f) {
        std::fill(rgba.begin(), rgba.end(), 255);
        for (int y=12; y<36; ++y) for (int x=10+f; x<42+f; ++x) {
            size_t i=(y*W+x)*4; rgba[i]=40; rgba[i+1]=90; rgba[i+2]=200;
        }
        assert(cl_add_frame(rgba.data(), W, H) == f+1);
    }
    assert(cl_begin(20,45,230,10,.5,5,.2,0) == 0);
    int progress=0, steps=0;
    while (progress<100 && steps++<20) progress=cl_step();
    assert(progress==100);
    for (int f=0; f<3; ++f) {
        assert(cl_region_count(f)>0);
        assert(cl_edges(f)!=nullptr);
        assert(cl_drone_count(f)==20);
        auto* d=cl_drones(f);
        std::set<int> ids;
        for (int n=0; n<20; ++n) {
            ids.insert(static_cast<int>(d[n*8]));
            assert(std::isfinite(d[n*8+1]) && std::isfinite(d[n*8+2]));
        }
        assert(ids.size()==20);
    }
    cl_reset();
    assert(cl_add_frame(rgba.data(), W, H)==1);
    assert(cl_begin(20,45,230,10,.5,5,.2,1)==0);
    assert(cl_step()==100);
    assert(cl_drone_count(0)==0);
    assert(cl_region_count(0)>0);
    std::cout << "Web engine tests passed\n";
}
