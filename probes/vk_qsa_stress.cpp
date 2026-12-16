#include "vk_compute.hpp"
#include "diff.hpp"
#include <string>
#include <numeric>

namespace fs = std::filesystem;
using Args = std::array<u32,12>;
constexpr auto coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr u32 picked = 2048, limit = 262144, max_pools = limit/4;
constexpr u32 query = 0, index_query = 4096, keys = index_query+512;
constexpr u32 scores = keys+max_pools*128, rows = scores+max_pools;
constexpr u32 gather = rows+picked, output = gather+picked*2*(8*12+128);
constexpr u32 scratch = output+4096, end = scratch+4096;

struct Stress : Compute {
    VkQueryPool times{};
    VkPipeline score, load, attention, control;
    static constexpr u32 slices = 8;
    std::array<VkPipeline,7> select;
    float* data;
    Buffer cache{};
    std::unique_ptr<uint8_t,decltype(&std::free)> host{nullptr,std::free};
    std::array<float,3*128> sample;
    std::array<float,64> reference;
    std::array<float,4096> baseline;
    std::array<uint8_t,4*14*272> cells;
    u32 layers;
    bool timed;

    Stress(const fs::path& dir, bool timing) : Compute(timing), timed(timing) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physical,&props);
        layers = props.limits.maxStorageBufferRange>=10ull*1088*limit ? 10 : 1;
        const u32 bytes = layers*1088*limit;
        host.reset(static_cast<uint8_t*>(std::aligned_alloc(4096,bytes)));
        require(bool(host),"Cannot allocate host KV");
        read_file(dir/"cache_k-3.bin",cells.data(),cells.size()/2);
        read_file(dir/"cache_v-3.bin",cells.data()+cells.size()/2,cells.size()/2);
        // Touch every cell. Each four-row pool repeats the same captured rows.
        for (u32 plane=0; plane<layers*4; ++plane) {
            auto* start = host.get()+size_t(plane)*limit*272;
            std::memcpy(start,cells.data()+(plane%4)*14*272,4*272);
            for (u32 n=4; n<limit; n*=2) std::memcpy(start+n*272,start,n*272);
        }
        cache = allocate(bytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,coherent,host.get());
        weights = allocate(4096,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,coherent);
        vectors = allocate(end*4,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           coherent|VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        void* mapped;
        VK_CHECK(vkMapMemory(device,vectors.memory,0,vectors.size,0,&mapped));
        data = static_cast<float*>(mapped);
        read_file(dir/"q_qsa-3.bin",data+query,4096*4);
        read_file(dir/"indexer_q-3.bin",data+index_query,512*4);
        read_file(dir/"indexer_score-3.bin",reference.data(),sizeof reference);
        require(reference[0]>reference[1] && reference[1]>reference[2],"Unexpected score order");
        std::ifstream in(dir/"indexer_k-3.bin",std::ios::binary);
        require(bool(in.read(reinterpret_cast<char*>(sample.data()),sizeof sample)),"Missing index keys");
        bind_buffers(sizeof(Args),cache);
        auto kernel = [&](const char* name, u32 op, u32 mode=0) {
            std::fprintf(stderr,"kernel %s %u %u\n",name,op,mode);
            return make_pipeline((fs::path(SHADER_DIR)/(std::string(name)+".spv")).c_str(),op,mode,64);
        };
        score=kernel("qsa",2);
        for (u32 j=0; j<select.size(); ++j) select[j]=kernel("select",j);
        load=kernel("qsa",5);
        control=kernel("qsa",6);
        attention=kernel("qsa",6,slices);
        VkQueryPoolCreateInfo info{};
        info.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        info.queryType=VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount=5*layers;
        VK_CHECK(vkCreateQueryPool(device,&info,nullptr,&times));
        std::printf("validation=%s layers=%u imported_bytes=%u\n",timed?"off":"on",layers,bytes);
    }

    ~Stress() {
        for (auto kernel : select) vkDestroyPipeline(device,kernel,nullptr);
        for (auto kernel : {score,load,attention,control}) vkDestroyPipeline(device,kernel,nullptr);
        vkDestroyQueryPool(device,times,nullptr);
        vkUnmapMemory(device,vectors.memory);
        release(cache);
    }

    void dispatch(VkCommandBuffer cmd, VkPipeline pipeline, Args args, u32 size) {
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
        vkCmdPushConstants(cmd,pipeline_layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof args,args.data());
        vkCmdDispatch(cmd,size,1,1);
        barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
    }

    void select_rows(VkCommandBuffer cmd, u32 count) {
        Args args{rows,scores,scratch,0,count};
        if (count<=2048) {
            dispatch(cmd,select[6],args,1);
            return;
        }
        dispatch(cmd,select[0],args,1);
        for (int bit=24; bit>=0; bit-=8) {
            args[5] = bit;
            dispatch(cmd,select[1],args,(count+255)/256);
            dispatch(cmd,select[2],args,1);
        }
        dispatch(cmd,select[3],args,(count+63)/64);
        dispatch(cmd,select[4],args,1);
        dispatch(cmd,select[5],args,(count+63)/64);
    }

    void check_selection() {
        for (u32 n : {512u,513u,1023u,2048u,2049u,4099u,max_pools}) {
            std::vector<u32> ids(n);
            std::iota(ids.begin(),ids.end(),0);
            std::vector<float> values(n);
            for (u32 i=0; i<n; ++i) {
                u32 h = i*2654435761u;
                values[i] = n==513 ? 0 : n==1023 || n==4099 ? float(h%11) :
                            std::bit_cast<float>(0x3f000000u|(h>>9));
            }
            std::memcpy(data+scores,values.data(),n*4);
            std::stable_sort(ids.begin(),ids.end(),[&](u32 a,u32 b) { return values[a]>values[b]; });
            ids.resize(picked/4);
            std::sort(ids.begin(),ids.end());
            auto cmd = begin();
            vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline_layout,0,1,&set,0,nullptr);
            select_rows(cmd,n);
            barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
            VK_CHECK(vkEndCommandBuffer(cmd));
            run(cmd);
            vkFreeCommandBuffers(device,pool,1,&cmd);
            for (u32 i=0; i<picked; ++i)
                require(std::bit_cast<u32>(data[rows+i])==4*ids[i/4]+i%4,"Wrong stable selection");
            std::printf("check_pools=%u stable_row_diffs=0\n",n);
        }
    }

    void test(u32 depth) {
        u32 count=depth/4, stride=depth/picked;
        auto pattern = [&](u32 i) { return i%stride==stride-1 ? 0u : 1+i%2; };
        for (u32 i=0; i<count; ++i)
            std::memcpy(data+keys+i*128,sample.data()+pattern(i)*128,128*4);
        VkCommandBuffer cmd = begin();
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline_layout,0,1,&set,0,nullptr);
        vkCmdResetQueryPool(cmd,times,0,layers*5);
        auto stamp = [&](u32 k) { vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,times,k); };
        for (u32 l=0; l<layers; ++l) {
            stamp(l*5);
            dispatch(cmd,score,{scores,index_query,keys,0x3db504f3u,count},(count+15)/16);
            stamp(l*5+1);
            select_rows(cmd,count);
            stamp(l*5+2);
            dispatch(cmd,load,{gather,rows,0,0,0,0,depth,l*limit*1088,limit},picked*4);
            stamp(l*5+3);
            dispatch(cmd,attention,{output,query,gather,0,0,0,picked},16*slices);
            stamp(l*5+4);
        }
        if (depth==picked)
            dispatch(cmd,control,{scratch,query,gather,0,0,0,picked},16);
        barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
        VK_CHECK(vkEndCommandBuffer(cmd));
        for (int rep=0; rep<(timed?9:1); ++rep) {
            run(cmd);
            std::array<uint64_t,50> ticks;
            VK_CHECK(vkGetQueryPoolResults(device,times,0,layers*5,sizeof ticks,ticks.data(),
                                           8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
            double ms[4]{};
            for (u32 l=0; l<layers; ++l)
                for (u32 j=0; j<4; ++j)
                    ms[j]+=(ticks[5*l+j+1]-ticks[5*l+j])*timestamp_ns*1e-6;
            std::printf("depth=%u rep=%d score=%.6f select=%.6f gather=%.6f attention=%.6f\n",
                        depth,rep,ms[0],ms[1],ms[2],ms[3]);
        }
        vkFreeCommandBuffers(device,pool,1,&cmd);
        Diff score_diff, attention_diff;
        for (u32 i=0; i<count; ++i)
            score_diff.add(reference[pattern(i)],data[scores+i]);
        for (u32 i=0; i<picked; ++i)
            require(std::bit_cast<u32>(data[rows+i])==4*((i/4+1)*stride-1)+i%4,"Wrong selected row");
        if (depth==picked) std::memcpy(baseline.data(),data+scratch,sizeof baseline);
        for (u32 i=0; i<4096; ++i) attention_diff.add(baseline[i],data[output+i]);
        require(score_diff.report(3,"scores") && attention_diff.report(3,"attention_vs_2k"),
                "QSA stress mismatch");
        std::printf("selected=%u row_diffs=0\n",picked);
    }
};

int main(int argc, char** argv) {
    require(argc==3 && (std::string(argv[1])=="check" || std::string(argv[1])=="bench"),
            "Usage: vk_qsa_stress check|bench fixture_dir");
    Stress stress(argv[2],std::string(argv[1])=="bench");
    if (!stress.timed) stress.check_selection();
    for (u32 depth : {2048,4096,16384,65536,262144}) stress.test(depth);
}
