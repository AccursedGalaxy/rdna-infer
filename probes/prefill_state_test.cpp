#include "prefill.hpp"

// CPU-only coverage for partial pools and strided Q8 planes.
int main(int argc, char** argv) {
    require(argc>=3,"Usage: prefill_state_test new_dir tokens [options]");
    Prefill input(argc-2,argv+2,262144,248320);
    if (!input.load.empty()) {
        PromptState state(input.load,PromptState::Load,input.ids,0,false);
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
        PromptState save(dir,PromptState::Save,input.ids,n,false);
        require(tensors(save,planes,raw,source),"Save failed");
        std::vector<uint8_t> restored(2*target*272);
        std::vector<float> tail(total);
        PromptState load(dir,PromptState::Load,input.ids,0,false);
        require(load.n==n && tensors(load,restored,tail,target),"Load failed");
        require(raw==tail,"Tail mismatch");
        for (u32 h=0; h<2; ++h)
            require(!std::memcmp(planes.data()+h*source*272,restored.data()+h*target*272,n*272),"KV mismatch");
        PromptState compare(dir,PromptState::Compare,input.ids,n,false);
        require(tensors(compare,restored,tail,target),"Comparison failed");

        auto swift = dir/"capture";
        fs::create_directory(swift);
        write_binary(swift/"tokens.bin",input.ids.data(),4*(n+1));
        write_binary(swift/"indexer_k-3.bin",raw.data(),total*4);
        write_binary(swift/"prompt_indexer_k_raw-3.bin",raw.data(),total*4);
        write_binary(swift/"cache_k-3.bin",planes.data(),(n+1)*544);
        write_binary(swift/"prompt_logits.bin",raw.data(),128*4);
        PromptState ref(swift,PromptState::Compare,input.ids,n,true);
        ref.tensor(40,"prompt_logits",tail.data(),128);
        require(tensors(ref,restored,tail,target),"Swift row stride mismatch");
    }
}
