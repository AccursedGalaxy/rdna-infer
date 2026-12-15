#include "prefill.hpp"
#include <future>
#include <sstream>

static void check_state_layout() {
    // Each shuffle exchanges one bit of the lane and vector component indices.
    for (u32 t=0; t<4; ++t) {
        u32 rows[8][4];
        for (u32 lane=0; lane<8; ++lane)
            for (u32 r=0; r<4; ++r)
                rows[lane][r] = 4*(2*(lane%4)+lane/4+8*t)+r;
        auto transpose = [&] {
            for (u32 bit : {1u,2u})
                for (u32 lane=0; lane<8; ++lane)
                    for (u32 r=0; r<4; ++r)
                        if (!(lane&bit) && (r&bit))
                            std::swap(rows[lane][r],rows[lane^bit][r^bit]);
        };
        transpose();
        for (u32 lane=0; lane<8; ++lane)
            for (u32 r=0; r<4; ++r)
                require(rows[lane][r]==8*(4*t+r)+lane,"GDN reduction order changed");
        transpose();
        for (u32 lane=0; lane<8; ++lane)
            for (u32 r=0; r<4; ++r)
                require(rows[lane][r]==4*(2*(lane%4)+lane/4+8*t)+r,"GDN store order changed");
    }
}

static void check_lookup(const fs::path& root, const Prefill& input) {
    std::ifstream index(root/"full.tsv"), dense(root/"dense.slab",std::ios::binary);
    Lookup heads{};
    std::string line;
    while (std::getline(index,line)) {
        std::istringstream row(line);
        std::string key, slab;
        uint64_t offset;
        require(bool(row>>key>>slab>>offset),"Invalid index");
        auto read = [&](auto& a) {
            dense.seekg(offset);
            require(bool(dense.read(reinterpret_cast<char*>(a.data()),sizeof a)),"Invalid parameter");
        };
        if (key=="layer_multipliers") read(heads.multipliers);
        if (key=="head_vocab_sizes") read(heads.head_sizes);
        if (key=="head_offsets") read(heads.head_offsets);
    }
    PromptInputs rows(root,input.chunk);
    std::ifstream lookup(root/"lookup.slab",std::ios::binary), embed(root/"embedding.slab",std::ios::binary);
    require(input.ids.size()>=2*input.chunk,"Need two complete chunks");
    auto other = std::async(std::launch::async,[&] {
        rows.gather(heads,input.ids,input.chunk,2*input.chunk,1);
    });
    rows.gather(heads,input.ids,0,input.chunk,0);
    other.get();
    for (u32 first : {0u,input.chunk,2*input.chunk}) {
        u32 end = std::min(u32(input.ids.size()),first+input.chunk);
        if (first==end) break;
        u32 slot = (first/input.chunk)%2;
        if (first==2*input.chunk) rows.gather(heads,input.ids,first,end,slot);
        std::vector<uint8_t> expected((end-first)*(2176+4096));
        for (u32 i=first; i<end; ++i) {
            uint64_t hash = input.ids[i]*heads.multipliers[0];
            bool cut = false;
            for (u32 h=0; h<16; ++h) {
                if (h%8==0) {
                    u32 j = h/8+1, id = i>=j ? input.ids[i-j] : 248044;
                    cut |= id==248044;
                    hash ^= (cut ? 248044 : id)*heads.multipliers[j];
                }
                lookup.seekg(136*(heads.head_offsets[h]+hash%heads.head_sizes[h]));
                lookup.read(reinterpret_cast<char*>(expected.data()+2176*(i-first)+136*h),136);
            }
            embed.seekg(4096ull*input.ids[i]);
            embed.read(reinterpret_cast<char*>(expected.data()+2176*(end-first)+4096*(i-first)),4096);
        }
        require(lookup && embed && std::equal(expected.begin(),expected.end(),rows.staging[slot].begin()),
                "Mapped lookup differs from streamed rows");
        std::printf("first=%u rows=%u bytes=%zu exact=1\n",first,end-first,expected.size());
    }
}

// CPU-only coverage for partial pools and strided Q8 planes.
int main(int argc, char** argv) {
    require(argc>=3,"Usage: prefill_state_test new_dir|--lookup slabs tokens [options]");
    check_state_layout();
    if (std::string(argv[1])=="--lookup") {
        check_lookup(argv[2],Prefill(argc-3,argv+3,262144,248320));
        return 0;
    }
    Prefill input(argc-2,argv+2,262144,248320);
    if (!input.load.empty()) {
        PromptState state(input.load,PromptState::Load,input,0,false);
        std::printf("prefix=%u\n",state.n);
        return 0;
    }
    fs::path root(argv[1]);
    require(fs::create_directory(root),"Need a new test directory");
    require(input.ids.size()>=8,"Need at least eight tokens");
    std::printf("tokens=%zu chunk=%u split=%u\n",input.ids.size(),input.chunk,input.split);
    std::vector<u32> lengths{4,5,6,7};
    if (input.split>=8 && input.split<input.ids.size()) lengths.push_back(input.split);
    for (u32 n : lengths) {
        auto dir = root/std::to_string(n);
        u32 source = n+1, target = n+6, pooled = n/4*128, total = pooled+n%4*128;
        std::vector<uint8_t> planes(2*source*272);
        for (u32 j=0; j<planes.size(); ++j) planes[j] = j%251;
        std::vector<float> raw(total);
        for (u32 j=0; j<raw.size(); ++j) raw[j] = float(j)-256;
        auto tensors = [&](PromptState& state, auto& cache, auto& keys, u32 capacity) {
            state.cache(3,"cache_k",cache.data(),capacity);
            state.tensor(3,"indexer_k-3",keys.data(),pooled);
            state.tensor(3,"prompt_indexer_k_raw-3",keys.data()+pooled,(n%4)*128);
            return state.finish();
        };
        PromptState save(dir,PromptState::Save,input,n,false);
        require(tensors(save,planes,raw,source),"Save failed");
        std::vector<uint8_t> restored(2*target*272);
        std::vector<float> tail(total);
        PromptState load(dir,PromptState::Load,input,0,false);
        require(load.n==n && tensors(load,restored,tail,target),"Load failed");
        require(raw==tail,"Tail mismatch");
        for (u32 h=0; h<2; ++h)
            require(!std::memcmp(planes.data()+h*source*272,restored.data()+h*target*272,n*272),"KV mismatch");
        PromptState compare(dir,PromptState::Compare,input,n,false);
        require(tensors(compare,restored,tail,target),"Comparison failed");

        auto swift = dir/"capture";
        fs::create_directory(swift);
        write_binary(swift/"tokens.bin",input.ids.data(),4*(n+1));
        write_binary(swift/"indexer_k-3.bin",raw.data(),total*4);
        write_binary(swift/"prompt_indexer_k_raw-3.bin",raw.data(),total*4);
        write_binary(swift/"cache_k-3.bin",planes.data(),(n+1)*544);
        write_binary(swift/"prompt_logits.bin",raw.data(),128*4);
        PromptState ref(swift,PromptState::Compare,input,n,true);
        ref.tensor(40,"prompt_logits",tail.data(),128);
        require(tensors(ref,restored,tail,target),"Swift row stride mismatch");
    }
}
