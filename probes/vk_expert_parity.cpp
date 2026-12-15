#include "vk_expert.hpp"

int main(int argc, char** argv) {
    require(argc > 1, "Usage: vk_expert_parity layer.slab ...");
    for (int i = 1; i < argc; ++i) {
        Slab slab(argv[i]);
        Fixture fixture(slab, argv[i]);
        Gpu gpu(slab, fixture.input, 1);
        gpu.parity(slab, fixture);
    }
}
