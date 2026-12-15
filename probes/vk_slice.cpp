#include "vk_compute.hpp"
#include "diff.hpp"
#include <chrono>
#include <map>
#include <list>
#include <numeric>
#include <string>
#include <tuple>

namespace fs = std::filesystem;
constexpr u32 vocab = 248320;
constexpr auto coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
using Args = std::array<u32, 20>;

struct Runner : Compute {
    fs::path fixtures;
    std::map<std::tuple<std::string,u32,u32>, VkPipeline> kernels;
    float* data;
    VkCommandBuffer cmd{};
    bool exact = true;
    bool preparing = false;
    VkSemaphore copied{};
    bool pending = false;
    ExpertPool cache{};
    u32 per_bank = 0;
    VkCommandBuffer work{};
    VkFence completed{};
    bool timing;
    using Clock = std::chrono::steady_clock;
    enum Stage { Start, Dense, Gdn, Qsa, Router, Shared, Routed, Output, Sample, Dma, StageCount };
    VkQueryPool queries{};
    std::array<Stage,512> stages{};
    u32 stamps = 0;
    double submit_ms = 0, dma_submit_ms = 0, wait_ms = 0, lookup_ms = 0, import_ms = 0;

    void enable_profile() {
        VkQueryPoolCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = stages.size();
        VK_CHECK(vkCreateQueryPool(device,&info,nullptr,&queries));
    }

    void mark(Stage stage, VkCommandBuffer buffer = {}) {
        if (!queries || preparing) return;
        require(stamps<stages.size(),"Too many timestamps");
        VkCommandBuffer target = buffer ? buffer : cmd;
        if (!stamps) vkCmdResetQueryPool(target,queries,0,stages.size());
        auto start = buffer ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        vkCmdWriteTimestamp(target,stage==Start ? start : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                            queries,stamps);
        stages[stamps++] = stage;
    }

    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }

    void profile(u32 pass, u32 step, double ms) {
        std::array<uint64_t,512> ticks;
        VK_CHECK(vkGetQueryPoolResults(device,queries,0,stamps,sizeof ticks,ticks.data(),
                                       sizeof(uint64_t),VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double totals[StageCount]{};
        for (u32 j=1; j<stamps; ++j) {
            if (stages[j]==Start) continue;
            require(ticks[j]>=ticks[j-1],"Unordered timestamps");
            totals[stages[j]] += (ticks[j]-ticks[j-1])*timestamp_ns*1e-6;
        }
        double gpu = std::accumulate(totals,totals+StageCount,0.0);
        std::printf("profile=%u index=%u dense=%.6f gdn=%.6f qsa=%.6f router=%.6f shared=%.6f "
                    "routed=%.6f output=%.6f sample=%.6f dma=%.6f residual=%.6f "
                    "submit=%.6f dma_submit=%.6f wait=%.6f lookup=%.6f imports=%.6f\n",pass,step,
                    totals[Dense],totals[Gdn],totals[Qsa],totals[Router],totals[Shared],
                    totals[Routed],totals[Output],totals[Sample],totals[Dma],ms-gpu,
                    submit_ms,dma_submit_ms,wait_ms,lookup_ms,import_ms);
    }
    static constexpr u32 depth = 80;
    static constexpr u32 kv_bytes = depth*1088;

    void* map(Buffer buf) {
        void* p;
        VK_CHECK(vkMapMemory(device, buf.memory, 0, buf.size, 0, &p));
        return p;
    }

    Runner(const fs::path& dir, const fs::path& slab, u32 extra = 0, void* kv = nullptr,
           bool full = false, bool timed = false, bool evict = false)
        : Compute(timed), fixtures(dir), timing(timed) {
        std::printf("validation=%s\n",timed?"off":"on");
        const auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | coherent;
        weights = allocate(fs::file_size(slab) + extra, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT, local);
        read_file(slab, map(weights), fs::file_size(slab));
        vkUnmapMemory(device, weights.memory);
        vectors = allocate((full ? 144 : 16) << 20, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT, local);
        data = static_cast<float*>(map(vectors));
        if (kv) {
            history = allocate(full ? ((10*kv_bytes+4095)&~4095) : 16384,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, coherent, kv);
            per_bank = 4;
            if (full) {
                auto counter = [](const char* name) {
                    uint64_t bytes;
                    std::ifstream in(fs::path("/sys/class/drm/card1/device")/name);
                    require(bool(in>>bytes),"Missing VRAM telemetry");
                    return bytes;
                };
                uint64_t total = counter("mem_info_vram_total"), used = counter("mem_info_vram_used");
                // Leave room for pipeline allocations and desktop activity above the guard floor.
                constexpr uint64_t reserve = 2560ull<<20;
                require(total>used+reserve,"Insufficient VRAM");
                per_bank = std::min<uint64_t>(evict ? 64 : 768,(total-used-reserve)/(8*slot_size));
                require(per_bank>=1,"No expert slots");
            }
            for (auto& b : cache)
                b = allocate(per_bank*slot_size,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            std::printf("pool_slots=%u slot_bytes=%u\n",per_bank*8,slot_size);
        }
        bind_buffers(sizeof(Args), history, kv ? &cache : nullptr);
        VkFenceCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VK_CHECK(vkCreateFence(device,&fi,nullptr,&completed));
    }

    Buffer history{};
    ~Runner() {
        if (queries) vkDestroyQueryPool(device,queries,nullptr);
        for (auto& entry : kernels)
            vkDestroyPipeline(device, entry.second, nullptr);
        vkUnmapMemory(device, vectors.memory);
        if (history.handle) {
            release(history);
            for (auto b : cache) release(b);
        }
        vkDestroyFence(device,completed,nullptr);
    }

    VkPipeline kernel(const std::string& name, u32 op, u32 mode) {
        auto& pipeline = kernels[{name, op, mode}];
        if (!pipeline) {
            std::fprintf(stderr, "kernel %s %u %u\n", name.c_str(), op, mode);
            auto path = fs::path(SHADER_DIR) / (name + ".spv");
            pipeline = make_pipeline(path.c_str(), op, mode, name == "routed" ? 32 : 64);
        }
        return pipeline;
    }

    void dispatch(const std::string& name, u32 op, Args args, u32 rows, u32 mode = 0) {
        if (preparing) {
            kernel(name, op, mode);
            return;
        }
        if (!cmd) {
            if (!work) work = begin();
            else restart(work);
            cmd = work;
            mark(Start);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, nullptr);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel(name, op, mode));
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof args, args.data());
        const u32 groups = rows > 65535 ? 4 : 1;
        require(rows && rows % groups == 0 && rows/groups <= 65535, "Invalid dispatch");
        vkCmdDispatch(cmd, rows/groups, groups, 1);
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

    void restart(VkCommandBuffer buffer) {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(buffer,&bi));
    }

    void submit() {
        if (preparing) return;
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        VkSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.waitSemaphoreCount = pending;
        info.commandBufferCount = 1;
        info.pWaitSemaphores = &copied;
        info.pWaitDstStageMask = &stage;
        info.pCommandBuffers = &cmd;
        auto start = Clock::now();
        VK_CHECK(vkQueueSubmit(compute,1,&info,completed));
        submit_ms += elapsed(start);
        start = Clock::now();
        VK_CHECK(vkWaitForFences(device,1,&completed,VK_TRUE,UINT64_MAX));
        wait_ms += elapsed(start);
        VK_CHECK(vkResetFences(device,1,&completed));
        pending = false;
        cmd = VK_NULL_HANDLE;
    }

    void compare(u32 layer, const std::string& key, const float* ref, u32 at, u32 n) {
        Diff diff;
        for (u32 i = 0; i < n; ++i) diff.add(ref[i], data[at+i]);
        exact &= diff.report(layer, key.c_str());
    }

    void projection() {
        std::vector<float> logits(vocab);
        read_file(fixtures/"result_norm.bin", data, input_size*4);
        read_file(fixtures/"logits.bin", logits.data(), vocab*4);
        dispatch("projection", 0, {input_size,0,0,0,input_size}, vocab,64);
        submit();
        compare(40, "logits", logits.data(), input_size, vocab);
        auto top = [](const float* x) {
            std::vector<u32> ids(vocab);
            std::iota(ids.begin(), ids.end(), 0);
            std::partial_sort(ids.begin(), ids.begin()+5, ids.end(), [x](u32 i, u32 j) {
                return x[i] == x[j] ? i < j : x[i] > x[j];
            });
            ids.resize(5);
            return ids;
        };
        auto ref = top(logits.data()), test = top(data+input_size);
        for (u32 i = 0; i < 5; ++i)
            std::printf("rank=%u reference=%u actual=%u\n", i+1, ref[i], test[i]);
        exact &= ref==test;
        std::printf("top1=%d top5_ordered=%d\n", ref.front()==test.front(), ref==test);
    }
};

struct Slice : Runner {
    struct Record { u32 layer, at, n; std::string key; };
    struct Entry { u32 offset, size, stride, type; };
    std::map<std::string, Entry> index;
    std::vector<Record> checks;
    std::list<u32> lru;
    std::vector<std::list<u32>::iterator> locations;
    std::vector<u32> keys;
    std::array<Buffer,8> sources{};
    u32 imports = 0;
    std::vector<std::unique_ptr<uint8_t,decltype(&std::free)>> banks;
    u32 layer = 0, cursor = 0, misses = 0, bytes = 0, requested = 0, stalled = 0;
    u32 dense_size, initial, ple_history, scratch, logits_at = 0, winner_at = 0;
    u32 recurrent[40]{}, history_at[40]{}, routes[40]{}, selected[40]{};
    u32 pools[40]{}, raw_keys[40]{};
    u32 layers;
    std::vector<u32> tokens;
    std::ifstream embedding;
    std::ifstream lookup;
    uint8_t* dense;
    uint8_t* kv;
    VkCommandBuffer dma{};

    u32 alloc(u32 n) {
        u32 at = cursor;
        cursor += n;
        require(cursor*4 <= vectors.size, "Vector storage exhausted");
        return at;
    }
    u32 input(const std::string& key, u32 n) {
        u32 at = alloc(n);
        read_file(fixtures/(key+".bin"), data+at, n*4);
        return at;
    }
    std::string name(const std::string& key) const {
        if (layer==40) return key;
        return "blk."+std::to_string(layer)+"."+key;
    }
    u32 weight(const std::string& key) const {
        return index.at(name(key)).offset;
    }

    Slice(const fs::path& root, const fs::path& dir, uint8_t* history_ptr,
          bool full=false, bool timed=false, bool evict=false)
        : Runner(dir,root/"dense.slab",4096+(full?417177600:0),history_ptr,full,timed,evict),
          dense_size(fs::file_size(root/"dense.slab")), layers(full?40:4), tokens(14),
          embedding(root/"embedding.slab",std::ios::binary), lookup(root/"lookup.slab",std::ios::binary),
          kv(history_ptr) {
        dense = static_cast<uint8_t*>(map(weights));
        if (full) read_file(root/"output.slab",dense+dense_size+4096,417177600);
        std::ifstream manifest(root/(full?"full.tsv":"slice.tsv"));
        std::string key, slab, hash;
        uint64_t offset, size, count, stride;
        int type = -1;
        while (manifest >> key >> slab >> offset >> size >> count >> stride >> hash) {
            if (full) require(bool(manifest>>type),"Missing quantization type");
            if (slab == "lookup" || slab == "output" || slab=="embedding") continue;
            require(size<=stride && offset<=stride-size && stride <= (slab=="dense" ? dense_size : slot_size) &&
                    count == (slab=="dense" ? 1u : 256u), "Invalid slab range");
            require(index.emplace(key,Entry{u32(offset),u32(size),u32(stride),u32(type)}).second,"Duplicate tensor");
        }
        require(manifest.eof() && lookup, "Missing or malformed slice index");
        keys.resize(8*per_bank,UINT32_MAX);
        locations.resize(256*layers,lru.end());
        for (u32 slot=0; slot<keys.size(); ++slot) lru.push_back(slot);
        VkSemaphoreCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VK_CHECK(vkCreateSemaphore(device,&si,nullptr,&copied));
        for (layer = 0; layer < layers; ++layer) {
            auto path = root/("bank"+std::to_string(layer)+".slab");
            size_t length = fs::file_size(path);
            require(length == index.at(name("ffn_gate_exps.weight")).stride*256 && length%(256*4096)==0,
                    "Invalid expert bank");
            banks.emplace_back(static_cast<uint8_t*>(std::aligned_alloc(4096,length)),std::free);
            require(bool(banks[layer]),"Cannot allocate bank");
            read_file(path,banks[layer].get(),length);
        }
        restore();
    }

    u32 capacity() const { return layers==40 ? depth : 14; }

    void restore() {
        cursor = 0;
        tokens.resize(14);
        read_file(fixtures/"tokens.bin",tokens.data(),14*4);
        initial = layers==40 ? alloc(8192) : input("hc_init",8192);
        ple_history = input("conv_state_at-1",9*8192);
        for (u32 l=0; l<layers; ++l) {
            auto suffix = "-"+std::to_string(l);
            if (l%4!=3) {
                history_at[l] = input("conv_state_at"+suffix+(l==1?".2":""),3*8192);
                recurrent[l] = input("state_predelta"+suffix,32*128*128);
                continue;
            }
            pools[l] = alloc(capacity()/4*128);
            std::ifstream keys_in(fixtures/("indexer_k"+suffix+".bin"),std::ios::binary);
            require(bool(keys_in.read(reinterpret_cast<char*>(data+pools[l]),3*128*4)),"Missing index pools");
            raw_keys[l] = alloc(5*128);
            if (layers==40) {
                std::ifstream raw(fixtures/("prompt_indexer_k_raw"+suffix+".bin"),std::ios::binary);
                raw.seekg(12*128*4);
                require(bool(raw.read(reinterpret_cast<char*>(data+raw_keys[l]+512),128*4)),"Missing tail key");
            }
            for (u32 k=0; k<2; ++k) {
                std::ifstream file(fixtures/((k?"cache_v":"cache_k")+suffix+".bin"),std::ios::binary);
                for (u32 head=0; head<2; ++head) {
                    file.seekg(head*14*272);
                    auto dest = kv+((l/4)*4+k*2+head)*capacity()*272;
                    require(bool(file.read(reinterpret_cast<char*>(dest),13*272)),"Short KV history");
                }
            }
        }
        scratch = cursor;
    }

    ~Slice() {
        VK_CHECK(vkDeviceWaitIdle(device));
        vkUnmapMemory(device,weights.memory);
        release_imports();
        vkDestroySemaphore(device,copied,nullptr);
    }

    void note(const std::string& key, u32 at, u32 n, bool second = false) {
        if (!preparing) return;
        auto file = layer==40 || key=="hc_init" || key == "ple_embd" ? key : key+"-"+std::to_string(layer)+(second?".2":"");
        checks.push_back({layer,at,n,file});
    }

    u32 matrix(const std::string& key, u32 type, u32 x, u32 width, u32 rows) {
        const auto& t = index.at(name(key+".weight"));
        if (layers==40) type = t.type;
        u32 block = type == 0 ? 1024 : type == 30 ? 512 : type == 8 ? 272 :
                    type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : 136;
        require(t.size == width/256*rows*block,"Wrong matrix shape");
        if ((type == 13 || type == 23) && width>=4096) {
            u32 packed = alloc(width/32*9);
            dispatch("block",14,{packed,x},width/256);
            x = packed;
        }
        u32 dest = alloc(rows);
        dispatch(type==14?"projection":"dense",type==14?0:type,{dest,x,t.offset,0,width},rows,
                 width >= 4096 && rows <= 4096 ? 256 : 64);
        return dest;
    }

    u32 norm(u32 x, u32 gamma, u32 n, u32 rows, u32 stride, u32 scale_stride,
             u32 op = 0, u32 gate = 0) {
        u32 out = alloc(n*rows);
        dispatch("norm",op,{out,x,gamma,gate,n,stride,scale_stride},rows);
        return out;
    }

    u32 element(u32 op, u32 n, u32 x, u32 y = 0, u32 z = 0, u32 mode = 0) {
        u32 out = alloc(n);
        dispatch("block",op,{out,x,y,z},(n+63)/64,mode);
        return out;
    }

    u32 ple(u32 residual) {
        if (!preparing) {
            auto start = Clock::now();
            auto param = [&](const char* key, u32 i) {
                uint64_t value;
                const auto& entry = index.at(key);
                require((i+1)*8 <= entry.size,"Missing lookup parameter");
                std::memcpy(&value,dense+entry.offset+8*i,8);
                return value;
            };
            uint64_t hash = tokens.back()*param("layer_multipliers",0);
            bool cut = false;
            for (u32 j = 1; j <= 2; ++j) {
                auto token = tokens[tokens.size()-1-j];
                cut |= token == 248044;
                hash ^= (cut ? 248044u : token)*param("layer_multipliers",j);
                for (u32 h = 8*(j-1); h < 8*j; ++h) {
                    auto count = param("head_vocab_sizes",h);
                    require(count,"Empty lookup head");
                    uint64_t row = param("head_offsets",h)+hash%count;
                    lookup.seekg(row*136);
                    require(bool(lookup.read(reinterpret_cast<char*>(dense+dense_size+136*h),136)),
                            "Missing lookup row");
                }
            }
            lookup_ms = elapsed(start);
        }
        u32 emb = element(6,2048,dense_size);
        note("ple_embd",emb,2048);
        u32 key = matrix("ple_key",30,emb,2048,8192);
        u32 val = matrix("ple_value",30,emb,2048,2048);
        key = norm(key,weight("ple_norm_key.weight"),2048,4,2048,2048);
        u32 query = norm(residual,weight("ple_norm_query.weight"),2048,4,2048,2048);
        u32 gate = alloc(4);
        dispatch("block",7,{gate,key,query},4);
        note("ple_gate",gate,4);
        u32 gated = element(8,8192,val,gate);
        note("ple_gated_value",gated,8192);
        u32 normalized = norm(gated,weight("ple_norm_conv.weight"),2048,4,2048,2048);
        u32 conv = element(3,8192,normalized,ple_history,weight("ple_conv1d.weight"),1);
        conv = element(15,8192,conv);
        note("ple_conv_out",conv,8192);
        return element(9,8192,residual,gated,conv);
    }

    std::pair<u32,u32> mixer(u32 residual, bool ffn) {
        std::string prefix = ffn ? "hc_ffn_" : "hc_attn_";
        u32 normalized = norm(residual,weight(prefix+"norm.weight"),2048,4,2048,2048);
        note("hc_norm",normalized,8192,ffn);
        u32 low = matrix(prefix+"down_inject",8,normalized,8192,260);
        u32 activated = element(0,260,low);
        u32 gate = matrix(prefix+"up",8,activated,256,8192);
        note("hc_gate",gate,8192,ffn);
        u32 mixed = element(1,2048,normalized,gate);
        note("hc_mixed",mixed,2048,ffn);
        note("hc_inject",activated+256,4,ffn);
        return {mixed,activated+256};
    }

    u32 gdn(u32 x) {
        u32 qkv = matrix("attn_qkv_gate",layer==1?23:12,x,2048,12288);
        note("linear_attn_qkvz",qkv,12288);
        u32 conv = element(3,8192,qkv,history_at[layer],weight("ssm_conv1d.weight"));
        note("conv_output_silu",conv,8192);
        u32 qk = norm(conv,0,128,32,128,0,1);
        note("q_conv_predelta",qk,2048);
        note("k_conv_predelta",qk+2048,2048);
        u32 ba = matrix("ssm_beta_alpha",30,x,2048,64);
        note("beta_alpha",ba,64);
        u32 decay = element(4,64,ba,weight("ssm_dt.bias"),weight("ssm_a"));
        note("beta_sigmoid",decay,32);
        note("gate",decay+32,32);
        u32 attn = alloc(4096);
        dispatch("block",5,{attn,qk,conv+4096,recurrent[layer],decay},512);
        note("new_state",recurrent[layer],524288);
        note("attn_output",attn,4096);
        u32 gated = norm(attn,weight("ssm_norm.weight"),128,32,128,0,2,qkv+8192);
        note("final_output",gated,4096);
        u32 result = matrix("ssm_out",14-layer,gated,4096,2048);
        note("linear_attn_out",result,2048);
        return result;
    }

    u32 qsa(u32 x) {
        const u32 npos = tokens.size(), count = npos/4;
        const u32 base = layer/4*capacity()*1088;
        auto launch = [&](u32 op, Args args, u32 groups, u32 pos=0) {
            args[6] = pos ? pos : npos;
            args[7] = base;
            args[8] = capacity();
            dispatch("qsa",op,args,groups);
        };
        auto apply = [&](u32 op, u32 n, u32 src, u32 width, u32 other = 0) {
            u32 out = alloc(n);
            const auto theta = std::bit_cast<u32>(std::pow(1e7f,-2.0f/64));
            launch(op,{out,src,other,0,width,theta},op==1 ? n : n/64);
            return out;
        };
        auto rope = [&](u32 src, const std::string& field, u32 width, u32 rows, u32 stride) {
            u32 y = norm(src,weight(field+"_norm.weight"),width,rows,stride,0);
            return apply(0,width*rows,y,width);
        };
        u32 raw = matrix("indexer.k_proj",30,x,2048,128);
        note("indexer_k_raw",raw,128);
        u32 tail = raw_keys[layer];
        if (npos==14 && layers==40) launch(9,{tail,tail+512},2);
        launch(9,{tail+128*((npos-1)%4),raw},2);
        if (npos%4==0) {
            u32 mean = apply(8,128,tail,0);
            u32 normalized = norm(mean,weight("indexer.k_norm.weight"),128,1,128,0);
            u32 rotated = alloc(128);
            launch(0,{rotated,normalized,0,0,128,
                      std::bit_cast<u32>(std::pow(1e7f,-2.0f/64))},2,npos-3);
            launch(9,{pools[layer]+(count-1)*128,rotated},2);
        }
        u32 iq = matrix("indexer.q_proj",30,x,2048,512);
        iq = rope(iq,"indexer.q",128,4,128);
        note("indexer_q",iq,512);
        u32 scores = alloc(count);
        launch(2,{scores,iq,pools[layer],0x3db504f3u},count);
        note("indexer_score",scores,count);
        selected[layer] = alloc(npos);
        launch(3,{selected[layer],scores},1);
        u32 full = matrix("attn_q",23,x,2048,8192);
        note("Qcur_full",full,8192);
        u32 q = rope(full,"attn_q",256,16,512);
        note("Qcur",q,4096);
        u32 k = matrix("attn_k",30,x,2048,512);
        note("Kcur",k,512);
        k = rope(k,"attn_k",256,2,256);
        note("Kcur",k,512,true);
        u32 val = matrix("attn_v",30,x,2048,512);
        note("Vcur",val,512);
        q = apply(1,4096,q,256);
        note("q_qsa",q,4096);
        k = apply(1,512,k,256);
        val = apply(1,512,val,64);
        launch(4,{0,k,val},1);
        u32 gathered = apply(5,npos*1024,selected[layer],0);
        u32 out = alloc(4096);
        launch(6,{out,q,gathered},16);
        note("kqv_out",out,4096);
        u32 pre = apply(1,4096,out,64);
        note("attn_pregate",pre,4096);
        u32 gated = apply(7,4096,pre,0,full);
        note("attn_gated",gated,4096);
        u32 result = matrix("attn_output",13,gated,4096,2048);
        note("attn_output",result,2048);
        return result;
    }

    void release_imports() {
        auto start = Clock::now();
        while (imports) release(sources[--imports]);
        import_ms += elapsed(start);
    }

    Args stream(u32 ids) {
        Args args{};
        if (preparing) return args;
        const u32 stride = index.at(name("ffn_gate_exps.weight")).stride;
        u32 count = 0;
        requested += 8*stride;
        for (u32 i=0; i<8; ++i) {
            u32 id = std::bit_cast<u32>(data[ids+i]);
            require(id<256,"Invalid late route");
            u32 key = layer*256+id;
            auto& at = locations[key];
            bool miss = at==lru.end();
            if (miss) {
                at = lru.begin();
                if (keys[*at]!=UINT32_MAX) locations[keys[*at]]=lru.end();
                keys[*at] = key;
            }
            lru.splice(lru.end(),lru,at);
            u32 slot = *at, dest = (slot/8)*slot_size;
            args[12+i] = (dest/4096)*8+slot%8;
            if (miss) {
                if (!count++) {
                    if (dma) restart(dma);
                    else dma = begin();
                    mark(Start,dma);
                }
                // Import just the missed record. The compute fence retires the DMA wait.
                auto& source = sources[imports++];
                auto start = Clock::now();
                source = allocate(stride,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,coherent,
                                  banks[layer].get()+id*stride);
                import_ms += elapsed(start);
                VkBufferCopy copy{0,dest,stride};
                vkCmdCopyBuffer(dma,source.handle,cache[slot%8].handle,1,&copy);
            }
        }
        if (count) {
            ++stalled;
            misses += count;
            bytes += count*stride;
            mark(Dma,dma);
            VK_CHECK(vkEndCommandBuffer(dma));
            VkSubmitInfo info{};
            info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            info.commandBufferCount = info.signalSemaphoreCount = 1;
            info.pCommandBuffers = &dma;
            info.pSignalSemaphores = &copied;
            auto start = Clock::now();
            VK_CHECK(vkQueueSubmit(transfer,1,&info,VK_NULL_HANDLE));
            dma_submit_ms += elapsed(start);
            pending = true;
        }
        return args;
    }

    u32 ffn(u32 x) {
        u32 logits = matrix("ffn_gate_inp",0,x,2048,256);
        note("ffn_moe_logits",logits,256);
        u32 ids = routes[layer] = alloc(16);
        dispatch("router",0,{ids,logits},1);
        note("ffn_moe_weights_norm",ids+8,8);
        mark(Router);
        submit();
        release_imports();
        Args args = stream(ids);
        u32 gate = matrix("ffn_gate_shexp",8,x,2048,512);
        u32 up = matrix("ffn_up_shexp",8,x,2048,512);
        note("ffn_gate",gate,512);
        note("ffn_up",up,512);
        u32 hidden = element(10,512,gate,up);
        u32 shared = matrix("ffn_down_shexp",8,hidden,512,2048);
        note("ffn_shexp",shared,2048);
        u32 scale = matrix("ffn_gate_inp_shexp",0,x,2048,1);
        shared = element(11,2048,shared,scale);
        note("ffn_shexp_gated",shared,2048);
        mark(Shared);

        auto quantize = [&](u32 src, u32 blocks) {
            u32 at = alloc(blocks*65);
            dispatch("routed",0,{at,src},blocks);
            return at;
        };
        bool resident = layer>=12;
        struct Format { u32 type; const char* grid; };
        const Format in[] = {{16,"IQ2_XXS"},{29,"IQ1_M"},{16,"IQ2_XXS"},{22,"IQ2_S"}};
        const Format out[] = {{21,"IQ3_S"},{16,"IQ2_XXS"},{17,"IQ2_XS"},{22,"IQ2_S"}};
        auto expert = [&](std::string plane, u32 src, bool down) {
            const auto& t = index.at(name("ffn_"+plane+"_exps.weight"));
            Format fmt = layer<4 ? (down ? out[layer] : in[layer]) : Format{};
            if (layers==40) {
                constexpr Format types[] = {{16,"IQ2_XXS"},{17,"IQ2_XS"},{18,"IQ3_XXS"},
                                            {21,"IQ3_S"},{22,"IQ2_S"},{29,"IQ1_M"}};
                for (auto f : types) if (f.type==t.type) fmt = f;
                require(fmt.type==t.type && fmt.grid,"Unexpected expert type");
            }
            u32 rows = down?2048:512;
            args[0] = alloc(rows*8);
            args[1] = src;
            args[2] = t.offset;
            args[3] = index.at(fmt.grid).offset;
            args[4] = down?512:2048;
            args[5] = rows;
            args[6] = t.size/4096;
            dispatch("routed",fmt.type,args,rows*8,2*resident+down);
            note("ffn_moe_"+plane,args[0],rows*8);
            return args[0];
        };
        u32 packed = resident ? x : quantize(x,8);
        u32 g = expert("gate",packed,false);
        u32 u = expert("up",packed,false);
        u32 h = alloc(4096);
        dispatch("routed",1,{h,g,u},128,resident);
        note("ffn_moe_swiglu",h,4096);
        u32 down = expert("down",resident ? h : quantize(h,16),true);
        u32 terms = alloc(16384);
        u32 sum = element(12,2048,down,ids+8,terms);
        note("ffn_moe_weighted",terms,16384);
        note("ffn_moe_out",sum,2048);
        u32 result = element(13,2048,sum,shared);
        note("ffn_out",result,2048);
        return result;
    }

    void step() {
        stamps = 0;
        submit_ms = dma_submit_ms = wait_ms = lookup_ms = import_ms = 0;
        cursor = scratch;
        u32 residual = initial;
        misses = bytes = requested = stalled = 0;
        if (layers==40) {
            require(tokens.size()<=depth && tokens.back()<vocab,"Bad decode position");
            if (!preparing) {
                uint16_t row[2048];
                embedding.seekg(tokens.back()*4096ull);
                require(bool(embedding.read(reinterpret_cast<char*>(row),4096)),"Missing embedding");
                for (u32 i=0; i<8192; ++i)
                    data[initial+i] = std::bit_cast<float>(u32(row[i%2048])<<16);
            }
            layer = 0;
            note("hc_init",initial,8192);
        }
        for (layer=0; layer<layers; ++layer) {
            if (layer==1) residual = ple(residual);
            auto [x,inject] = mixer(residual,false);
            mark(Dense);
            u32 attn = layer%4==3 ? qsa(x) : gdn(x);
            mark(layer%4==3 ? Qsa : Gdn);
            residual = element(2,8192,residual,attn,inject);
            note("hc_combine",residual,8192);
            auto [y,scatter] = mixer(residual,true);
            mark(Dense);
            u32 result = ffn(y);
            residual = element(2,8192,residual,result,scatter);
            mark(Routed);
            note("l_last",residual,8192);
        }
        if (layers==40) {
            auto normalized = norm(residual,weight("output_hc_norm.weight"),2048,4,2048,2048);
            note("hc_norm",normalized,8192);
            auto low = matrix("output_hc_down",30,normalized,8192,256);
            auto gate = matrix("output_hc_up",30,element(0,256,low),256,8192);
            note("hc_gate",gate,8192);
            auto mixed = element(16,2048,normalized,gate);
            note("result_norm",mixed,2048);
            mark(Dense);
            logits_at = alloc(vocab);
            dispatch("projection",0,{logits_at,mixed,dense_size+4096,0,2048},vocab,64);
            note("logits",logits_at,vocab);
            mark(Output);
            auto partial = alloc(3*256);
            winner_at = alloc(3);
            dispatch("block",17,{partial,logits_at,0,0,vocab},256);
            dispatch("block",17,{winner_at,partial,0,0,256},1,1);
            mark(Sample);
        }
        submit();
        release_imports();
    }

    void verify(u32 positions = 14) {
        // Bulk readback avoids uncached scalar reads from the device aperture.
        auto readback = allocate(cursor*4,VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 coherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        auto copy = begin();
        barrier(copy,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy range{0,0,cursor*4};
        vkCmdCopyBuffer(copy,vectors.handle,readback.handle,1,&range);
        barrier(copy,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
        VK_CHECK(vkEndCommandBuffer(copy));
        run(copy);
        vkFreeCommandBuffers(device,pool,1,&copy);
        float* mapped = data;
        data = static_cast<float*>(map(readback));
        for (u32 l=0; l<layers; ++l) {
            if (l%4==3) continue;
            std::vector<float> window(4*8192);
            read_file(fixtures/("conv_input-"+std::to_string(l)+".bin"),window.data(),window.size()*4);
            Diff history_diff;
            for (u32 j=0; j<8192; ++j)
                for (u32 t=0; t<3; ++t)
                    history_diff.add(window[4*j+t+1],data[history_at[l]+3*j+t]);
            exact &= history_diff.report(l,"conv_history_out");
        }
        for (auto& r : checks) {
            std::vector<float> ref(r.key.starts_with("indexer_score-") ? 64 : r.n);
            read_file(fixtures/(r.key+".bin"),ref.data(),ref.size()*4);
            compare(r.layer,r.key,ref.data(),r.at,r.n);
        }
        for (u32 l = 0; l < layers; ++l) {
            u32 ids[8];
            read_file(fixtures/("ffn_moe_topk-"+std::to_string(l)+".bin"),ids,sizeof ids);
            u32 matches = 0;
            std::printf("layer=%u routes",l);
            for (u32 i=0; i<8; ++i) {
                u32 actual = std::bit_cast<u32>(data[routes[l]+i]);
                std::printf(" %u",actual);
                matches += ids[i]==actual;
            }
            std::printf(" rank_matches=%u/8\n",matches);
            exact &= matches==8;
        }
        for (u32 l=3; l<layers; l+=4) verify_kv(l,positions);
        data = mapped;
        vkUnmapMemory(device,readback.memory);
        release(readback);
    }

    void verify_kv(u32 l, u32 positions) {
        auto suffix = "-"+std::to_string(l)+".bin";
        int32_t rows[512];
        read_file(fixtures/("indexer_sel_rows"+suffix),rows,sizeof rows);
        u32 n = 0, row_diffs = 0;
        for (auto row : rows) if (row>=0) {
            require(n<positions,"Unexpected selection length");
            row_diffs += row != std::bit_cast<int32_t>(data[selected[l]+n]);
            ++n;
        }
        require(n==positions,"Short selection");
        u32 mismatch = 0;
        for (u32 kind=0; kind<2; ++kind) {
            std::vector<uint8_t> expected(positions*544);
            read_file(fixtures/((kind?"cache_v":"cache_k")+suffix),expected.data(),expected.size());
            for (u32 i=0; i<expected.size(); ++i)
                mismatch += expected[i]!=kv[((l/4)*4+2*kind+i/(positions*272))*capacity()*272+i%(positions*272)];
        }
        exact &= !mismatch && !row_diffs;
        std::printf("selected=%u row_diffs=%u kv_byte_diffs=%u\n",n,row_diffs,mismatch);
    }

    void prepare() {
        preparing = true;
        step();
        if (layers==40) {
            tokens.push_back(0);
            tokens.push_back(0);
            auto count = checks.size();
            step();
            checks.resize(count);
            tokens.resize(14);
        }
        preparing = false;
    }

    void decode() {
        prepare();
        auto start = std::chrono::steady_clock::now();
        step();
        double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        verify();
        std::printf("step_ms=%.6f misses=%u dma_bytes=%u exact=%d\n",ms,misses,bytes,exact);
    }

    void greedy(const fs::path& reference, u32 steps, u32 repeats) {
        std::array<u32,64> expected;
        read_file(reference/"greedy.bin",expected.data(),sizeof expected);
        prepare();
        for (u32 pass=0; pass<repeats; ++pass) {
            if (pass) restore();
            for (u32 i=0; i<steps; ++i) {
                auto start = Clock::now();
                step();
                u32 winner = std::bit_cast<u32>(data[winner_at+1]);
                u32 invalid = std::bit_cast<u32>(data[winner_at+2]);
                tokens.push_back(winner);
                double ms = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                std::printf("pass=%u step=%u token=%u expected=%u non_finite=%u ms=%.6f "
                            "misses=%u dma_bytes=%u requested=%u stalled=%u\n",
                            pass,i,winner,expected[i],invalid,ms,misses,bytes,requested,stalled);
                if (queries) profile(pass,i,ms);
                std::fflush(stdout);
                if (!timing && i==0) verify();
                if (!timing && i>0) {
                    std::vector<float> raw(vocab);
                    read_file(reference/("logits-"+std::to_string(i)+".bin"),raw.data(),vocab*4);
                    Diff d;
                    std::vector<float> computed(vocab);
                    std::memcpy(computed.data(),data+logits_at,vocab*4);
                    for (u32 j=0; j<vocab; ++j) d.add(raw[j],computed[j]);
                    if (!d.report(40,"greedy_logits")) {
                        exact = false;
                        if (!fs::exists(fixtures/std::to_string(i))) return;
                        fixtures /= std::to_string(i);
                        tokens.pop_back();
                        preparing = true;
                        checks.clear();
                        step();
                        preparing = false;
                        verify(i+14);
                        return;
                    }
                }
                if (invalid || winner!=expected[i]) exact=false;
                if (!exact) return;
            }
        }
    }
};

int main(int argc, char** argv) {
    if ((argc==6 || (argc==7 && std::string(argv[6])=="--profile")) &&
        (std::string(argv[1])=="greedy" || std::string(argv[1])=="evict" || std::string(argv[1])=="bench")) {
        bool timed = std::string(argv[1])=="bench";
        u32 steps = std::stoul(argv[5]);
        require(steps>0 && steps<=64,"Expected 1 to 64 greedy steps");
        alignas(4096) uint8_t history[(10*Runner::kv_bytes+4095)&~4095]{};
        Slice runner(argv[2],argv[3],history,true,timed,std::string(argv[1])=="evict");
        if (argc==7) runner.enable_profile();
        runner.greedy(argv[4],steps,timed ? 3 : 1);
        return runner.exact ? 0 : 1;
    }
    if (argc==4 && std::string(argv[1])=="full") {
        alignas(4096) uint8_t history[(10*Runner::kv_bytes+4095)&~4095]{};
        Slice runner(argv[2],argv[3],history,true);
        runner.decode();
        return runner.exact ? 0 : 1;
    }
    require(argc == 4, "Usage: rdna-infer projection|decode|full slabs fixtures, "
                       "or greedy|evict|bench slabs fixtures reference steps [--profile]");
    fs::path root(argv[2]);
    if (std::string(argv[1])=="decode") {
        alignas(4096) uint8_t history[16384]{};
        Slice runner(root,argv[3],history);
        runner.decode();
        return runner.exact ? 0 : 1;
    }
    require(std::string(argv[1]) == "projection" && fs::file_size(root/"output.slab") == 417177600,
            "Expected Q6_K output projection");
    Runner runner(argv[3], root/"output.slab");
    runner.projection();
    return runner.exact ? 0 : 1;
}
