#include "expert.hpp"

int main(int argc, char** argv) {
    require(argc > 1, "Usage: expert_reference layer.slab ...");
    for (int i = 1; i < argc; ++i) {
        Slab slab(argv[i]);
        Fixture fixture(slab, argv[i]);
    }
}
