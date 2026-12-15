#include "vk_compute.hpp"
#include "prefill.hpp"
#include <chrono>
#include <future>
#include <map>
#include <numeric>
#include <string>
#include <tuple>

constexpr u32 vocab = 248320;
constexpr u32 gather_stride = 2*(8*12+128);
constexpr auto coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
using Args = std::array<u32, 12>;

struct Runner : Compute {
    fs::path fixtures;
    std::map<std::tuple<std::string,u32,u32,u32,u32>, VkPipeline> kernels;
    static constexpr u32 token_stride = 16u<<20;
    static constexpr u32 prefill_stride = 256u<<10;
    const u32 chunk;
    u32 batch = 1, state_stride = 0;
    float* data;
    VkCommandBuffer cmd{};
    bool exact = true;
    std::vector<Buffer> banks;
    using HostMemory = std::unique_ptr<uint8_t,decltype(&std::free)>;
    std::vector<HostMemory> imported;
    ExpertPool cache{};
    u32 per_bank = 0;
    VkFence completed{};
    bool timing;
    using Clock = std::chrono::steady_clock;
    enum Stage { Start, Dense, Gdn, Qsa, Score, Select, Gather, Attention,
                 Router, Shared, Routed, Output, Sample, Dma, StageCount };
    VkQueryPool queries{};
    std::vector<Stage> stages;
    std::vector<std::string> labels;
    std::map<std::string,double> kernel_ms;
    u32 stamps = 0;
    double submit_ms = 0, wait_ms = 0, lookup_ms = 0;

    void enable_profile(bool detail) {
        stages.resize(detail ? 4096 : 512);
        if (detail) labels.resize(stages.size());
        VkQueryPoolCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = stages.size();
        VK_CHECK(vkCreateQueryPool(device,&info,nullptr,&queries));
    }

    void mark(Stage stage) {
        if (!queries) return;
        if (!labels.empty() && stage!=Start && stage!=StageCount) return;
        require(stamps<stages.size(),"Too many timestamps");
        if (!stamps) vkCmdResetQueryPool(cmd,queries,0,stages.size());
        vkCmdWriteTimestamp(cmd,stage==Start ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT :
                            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,queries,stamps);
        stages[stamps++] = stage;
    }

    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }

    void profile(u32 pass, u32 step, double ms, const std::vector<std::string>& names) {
        std::vector<uint64_t> ticks(stamps);
        VK_CHECK(vkGetQueryPoolResults(device,queries,0,stamps,ticks.size()*sizeof(uint64_t),ticks.data(),
                                       sizeof(uint64_t),VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double totals[StageCount]{};
        if (!names.empty()) {
            if (!pass && !chunk) return;
            double gpu = 0;
            for (u32 j=1; j<stamps; ++j) {
                if (stages[j]==Start) continue;
                require(ticks[j]>=ticks[j-1],"Unordered timestamps");
                double dt = (ticks[j]-ticks[j-1])*timestamp_ns*1e-6;
                kernel_ms[names[j]] += dt;
                gpu += dt;
            }
            if (chunk) std::printf("profile=%u index=%u gpu_ms=%.6f residual_ms=%.6f "
                                   "lookup_ms=%.6f submit_ms=%.6f fence_wait_ms=%.6f\n",
                                   pass,step,gpu,ms-gpu,lookup_ms,submit_ms,wait_ms);
            return;
        }
        for (u32 j=1; j<stamps; ++j) {
            if (stages[j]==Start) continue;
            require(ticks[j]>=ticks[j-1],"Unordered timestamps");
            totals[stages[j]] += (ticks[j]-ticks[j-1])*timestamp_ns*1e-6;
        }
        double gpu = std::accumulate(totals,totals+StageCount,0.0);
        double qsa = std::accumulate(totals+Qsa,totals+Attention+1,0.0);
        std::printf("profile=%u index=%u dense=%.6f gdn=%.6f qsa=%.6f router=%.6f shared=%.6f "
                    "routed=%.6f output=%.6f sample=%.6f dma=%.6f residual=%.6f "
                    "score=%.6f select=%.6f gather=%.6f attention=%.6f "
                    "submit=%.6f wait=%.6f lookup=%.6f\n",pass,step,
                    totals[Dense],totals[Gdn],qsa,totals[Router],totals[Shared],
                    totals[Routed],totals[Output],totals[Sample],totals[Dma],ms-gpu,
                    totals[Score],totals[Select],totals[Gather],totals[Attention],
                    submit_ms,wait_ms,lookup_ms);
    }
    static constexpr u32 short_depth = 80, max_depth = 262144;
    static constexpr u32 history_bytes(u32 rows, u32 count) {
        return (count*rows*1088+4095)&~4095u;
    }
    const u32 depth;
    u32 slot_bytes;
    bool speculative;

    static uint64_t free_vram() {
        auto counter = [](const char* name) {
            uint64_t bytes;
            std::ifstream in(fs::path("/sys/class/drm/card1/device")/name);
            require(bool(in>>bytes),"Missing VRAM telemetry");
            return bytes;
        };
        uint64_t total = counter("mem_info_vram_total"), used = counter("mem_info_vram_used");
        require(total>=used,"Invalid VRAM telemetry");
        return total-used;
    }

    void* map(Buffer buf) {
        void* p;
        VK_CHECK(vkMapMemory(device, buf.memory, 0, buf.size, 0, &p));
        return p;
    }

    Runner(const fs::path& dir, const fs::path& slab, u32 extra = 0, bool with_cache = false,
           bool full = false, bool timed = false, bool evict = false, bool mtp = false,
           u32 rows = short_depth, u32 width = 0)
        : Compute(timed,width!=0), fixtures(dir), chunk(width), timing(timed), depth(rows), slot_bytes(mtp ? 432*4096 : slot_size),
          speculative(mtp) {
        std::printf("validation=%s\n",timed?"off":"on");
        const auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | coherent;
        weights = allocate(fs::file_size(slab) + extra, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT, local);
        read_file(slab, map(weights), fs::file_size(slab));
        vkUnmapMemory(device, weights.memory);
        u32 vector_bytes = (mtp ? 768 : full ? 144 : 16) << 20;
        // Ten FP32 index tables, one 128-wide key per four KV rows.
        if (depth>short_depth) vector_bytes += (depth/4)*10*128*4 + (16<<20);
        if (chunk) {
            // GDN state and key rings, pooled keys, one expanded KV layer, token scratch.
            // The final vocabulary head reuses scratch after all token slices are dead.
            vector_bytes = (72u<<20) + (depth/4)*10*128*4 + depth*gather_stride*4
                         + ((chunk+3)&~3u)*prefill_stride*4;
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(physical,&props);
            require(vector_bytes<=props.limits.maxStorageBufferRange,"Prefill exceeds descriptor range");
        }
        vectors = allocate(vector_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT | (chunk ? VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT : 0), local);
        data = static_cast<float*>(map(vectors));
        if (with_cache) {
            u32 size = full ? history_bytes(depth,mtp?11:10) : 16384;
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(physical,&props);
            require(size<=props.limits.maxStorageBufferRange,"Host KV exceeds descriptor range");
            // Keep KV in mapped host RAM without resubmitting an imported user pointer.
            history = allocate(size,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               coherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        }
        if (with_cache && !chunk) {
            per_bank = 4;
            if (full) {
                const uint64_t available = free_vram();
                const uint64_t reserve = 2560ull<<20;
                require(available>reserve,"Insufficient VRAM");
                per_bank = std::min<uint64_t>(evict ? 64 : mtp ? 640 : 1024,(available-reserve)/(8*slot_bytes));
                require(per_bank>=(mtp?5u:1u),"Insufficient expert slots");
            }
            for (auto& b : cache)
                b = allocate(per_bank*slot_bytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            std::printf("pool_slots=%u slot_bytes=%u\n",per_bank*8,slot_bytes);
        }
        if (!with_cache) bind_buffers(sizeof(Args));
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
            for (auto bank : banks) release(bank);
            release(history);
            for (auto b : cache) release(b);
        }
        vkDestroyFence(device,completed,nullptr);
    }

    VkPipeline kernel(const std::string& name, u32 op, u32 mode, u32 columns, u32 tile) {
        auto& pipeline = kernels[{name, op, mode, columns, tile}];
        if (!pipeline) {
            std::fprintf(stderr, "kernel %s %u %u %u B%u\n", name.c_str(), op, mode, columns,tile);
            auto path = fs::path(SHADER_DIR) / ((chunk ? "prefill_" : "") + name + ".spv");
            bool wave32 = name=="routed" || name=="moe" || name=="moe_gu" || name=="mmq" || name=="mmq64" ||
                          name=="gdn_prepare" || name=="gdn_apply" || (name=="dense" && mode==32);
            pipeline = make_pipeline(path.c_str(),op,mode,wave32 ? 32 : 64,columns,tile);
        }
        return pipeline;
    }

    void dispatch(const std::string& name, u32 op, Args args, u32 rows, u32 mode = 0, bool sync = true,
                  u32 indirect = 0) {
        if (!cmd) {
            cmd = begin();
            mark(Start);
            if (speculative || chunk) barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT |
                                     VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, nullptr);
        }
        bool matrix = name=="dense" || name=="projection" || name=="mmq" || name=="mmq64";
        u32 columns = matrix ? args[4] : 0;
        const u32 groups = rows > 262140 ? 32 : rows > 65535 ? 4 : 1;
        require(rows && rows % groups == 0 && rows/groups <= 65535, "Invalid dispatch");
        bool tiled = name=="dense" || name=="projection" || (name=="router" && op==0) ||
                     (name=="block" && (op==3 || op==5));
        // Elementwise kernels only specialize whether the Z offset is needed.
        u32 tile = tiled || (name=="routed" && op>1) ? batch : std::min(batch,2u);
        if (name=="dense" && op==113) tile = 4;
        if (speculative && name=="block" && (op==3 || op==5)) mode |= 2;
        u32 z = tiled ? 1 : batch;
        if (chunk) {
            tile = 1;
            if (name=="mmq64") {
                tile = 64;
                z = (batch+63)/64;
                args[11] = batch;
            } else if (name=="mmq") {
                tile = 32;
                z = (batch+31)/32;
                args[11] = batch;
            } else if (matrix) {
                tile = batch==1 ? 1 : 4;
                z = (batch+tile-1)/tile;
                args[11] = batch;
            } else if (name=="gdn_prepare") {
                z = (batch+31)/32;
                args[11] = batch;
            } else if (name=="gdn_apply") {
                z = 1;
                args[11] = batch;
            } else if (name=="block" && (op==3 || op==5)) args[11] = batch;
            else if (name=="router") z = batch;
            else if (name=="group" || name=="moe" || name=="moe_gu" || (name=="qsa" && op==5)) z = 1;
            else if (name=="routed" && op>1) tile = mode>=4 ? 1 : mode<2 ? 4 : 8;
        }
        if (name=="mmq" && chunk && args[5]<=512 && args[4]>=2048 && (args[4]%512==0)) {
            vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,kernel(name,op,mode,columns,tile));
            vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof args, args.data());
            vkCmdDispatch(cmd, rows, 4, z);
            if (!labels.empty()) {
                mark(StageCount);
                labels[stamps-1] = name+" "+std::to_string(op)+" "+std::to_string(mode)+" "+std::to_string(columns)+" sk4";
            }
            if (sync) barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT |
                              VK_ACCESS_SHADER_WRITE_BIT);
            return;
        }
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,kernel(name,op,mode,columns,tile));
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof args, args.data());
        if (indirect) vkCmdDispatchIndirect(cmd,vectors.handle,4ull*indirect);
        else vkCmdDispatch(cmd, rows/groups, groups, z);
        if (!labels.empty()) {
            mark(StageCount);
            labels[stamps-1] = name+" "+std::to_string(op)+" "+std::to_string(mode)+" "+std::to_string(columns);
        }
        if (name=="group" && op==0)
            barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
        else if (sync) barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

    void finish() {
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        VK_CHECK(vkEndCommandBuffer(cmd));
    }

    void submit() {
        VkSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount = 1;
        info.pCommandBuffers = &cmd;
        auto start = Clock::now();
        VK_CHECK(vkQueueSubmit(compute,1,&info,completed));
        submit_ms += elapsed(start);
        start = Clock::now();
        VK_CHECK(vkWaitForFences(device,1,&completed,VK_TRUE,UINT64_MAX));
        wait_ms += elapsed(start);
        VK_CHECK(vkResetFences(device,1,&completed));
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
        finish();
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
    struct Record { u32 layer, at, n; std::string key; bool packed = false; };
    struct Entry { u32 offset, size, stride, type; };
    std::map<std::string, Entry> index;
    std::vector<Record> checks;
    u32 table, links, counts, position, state_start, recorded_size, iq4_pairs;
    Lookup heads;
    std::unique_ptr<PromptInputs> inputs;
    u32 strides[41]{};
    u32 layer = 0, cursor = 0, misses = 0, bytes = 0, requested = 0, stalled = 0;
    u32 dense_size, initial, ple_history, scratch, logits_at = 0, winner_at = 0;
    u32 recurrent[40]{}, history_at[40]{}, routes[41]{}, selected[41]{};
    u32 pools[41]{}, raw_keys[41]{};
    u32 prompt_rows = 13, gather_at = 0, tiles_at = 0;
    u32 group_at = 0;
    u32 layer_slots[40]{}, layer_page[40]{};
    bool sparse = false;
    bool checkpoint = false;
    u32 cpu_layers = 12;
    fs::path draft_dir;
    bool drafting = false;
    u32 layers;
    std::vector<u32> tokens;
    std::ifstream embedding;
    std::ifstream lookup;
    uint8_t* dense;
    uint8_t* kv;

    u32 alloc(u32 n) {
        u32 at = cursor;
        cursor += n;
        require(cursor*4ull <= vectors.size, "Vector storage exhausted");
        return at;
    }
    u32 input(const std::string& key, u32 n) {
        u32 at = alloc(n);
        read_file(fixtures/(key+".bin"), data+at, n*4);
        return at;
    }
    std::string name(const std::string& key) const {
        if (layer==40 && !drafting) return key;
        return "blk."+std::to_string(layer)+"."+key;
    }
    u32 weight(const std::string& key) const {
        return index.at(name(key)).offset;
    }

    Slice(const fs::path& root, const fs::path& dir,
          bool full=false, bool timed=false, bool evict=false, const fs::path& side={},
          u32 rows=0, u32 width=0)
        : Runner(dir,root/"dense.slab",(width ? width*(4096+2176) : side.empty()?4096:12288)+(full?417177600:0)+
                 (side.empty()?0:fs::file_size(side/"nextn.slab")),true,full,timed,evict,!side.empty(),
                 rows ? rows : short_depth,width),
          dense_size(fs::file_size(root/"dense.slab")), draft_dir(side/"draft"),
          layers(full?40:4),
          embedding(root/"embedding.slab",std::ios::binary),
          kv(static_cast<uint8_t*>(map(history))) {
        // Each hash selects an unrelated 136-byte row.
        lookup.rdbuf()->pubsetbuf(nullptr,0);
        lookup.open(root/"lookup.slab",std::ios::binary);
        if (rows && !chunk) {
            checkpoint = true;
            prompt_rows = fs::file_size(dir/"tokens.bin")/4-1;
            require(prompt_rows>=4 && prompt_rows<depth && full && !speculative,"Bad checkpoint");
            if (fs::exists(dir/"cpu_layers.txt")) {
                std::ifstream meta(dir/"cpu_layers.txt");
                require(bool(meta>>cpu_layers) && cpu_layers==16,"Bad expert placement");
            }
        }
        dense = static_cast<uint8_t*>(map(weights));
        if (full) read_file(root/"output.slab",dense+output_offset(),417177600);
        auto load_index = [&](fs::path file, u32 base, u32 extent) {
            std::ifstream manifest(file);
            std::string key, slab, hash;
            uint64_t offset, size, count, stride;
            int type = -1;
            while (manifest >> key >> slab >> offset >> size >> count >> stride >> hash) {
                if (full) require(bool(manifest>>type),"Missing quantization type");
                if (slab == "lookup" || slab == "output" || slab=="embedding") continue;
                bool fixed = slab==(base?"nextn":"dense");
                require(size<=stride && offset<=stride-size && stride <= (fixed ? extent : slot_bytes) &&
                        count == (fixed ? 1u : 256u), "Invalid slab range");
                if (fixed) offset += base;
                require(index.emplace(key,Entry{u32(offset),u32(size),u32(stride),u32(type)}).second,"Duplicate tensor");
            }
            require(manifest.eof() && lookup, "Missing or malformed slice index");
        };
        load_index(root/(full?"full.tsv":"slice.tsv"),0,dense_size);
        if (speculative) {
            u32 base = output_offset()+417177600;
            auto size = fs::file_size(side/"nextn.slab");
            read_file(side/"nextn.slab",dense+base,size);
            load_index(side/"mtp.tsv",base,size);
        }
        // Each IQ4_XS byte indexes a pair of signed grid values.
        constexpr int levels[] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        iq4_pairs = alloc(256);
        for (u32 i=0; i<256; ++i) {
            u32 pair = (levels[i%16]&255) | ((levels[i/16]&255)<<8);
            data[iq4_pairs+i] = std::bit_cast<float>(pair);
        }
        // Decode uses circular LRU links. Prefill stores one ordered tag list per layer.
        const u32 slots = 8*per_bank;
        u32 bank_count = layers+speculative;
        table = alloc(256*bank_count);
        links = chunk ? 0 : alloc(1+3*slots);
        counts = alloc(layers+(speculative?4:chunk?1:0));
        position = alloc(chunk ? chunk : speculative?9:1);
        if (chunk) group_at = alloc(9+512+3*256+8*chunk);
        if (!speculative && !chunk) alloc((-cursor)&31u);
        state_start = cursor;
        auto params = [&](const char* key, auto& values) {
            auto t = index.at(key);
            require(t.size>=sizeof values,"Missing lookup parameter");
            std::memcpy(values.data(),dense+t.offset,sizeof values);
        };
        params("layer_multipliers",heads.multipliers);
        params("head_vocab_sizes",heads.head_sizes);
        params("head_offsets",heads.head_offsets);
        if (chunk) inputs = std::make_unique<PromptInputs>(root,chunk);
        if (!chunk) {
            std::fill_n(data+table,256*bank_count,std::bit_cast<float>(UINT32_MAX));
            data[links] = 0;
        }
        for (u32 slot=0; slot<slots; ++slot) {
            data[links+1+3*slot] = std::bit_cast<float>((slot+slots-1)%slots);
            data[links+2+3*slot] = std::bit_cast<float>((slot+1)%slots);
            data[links+3+3*slot] = std::bit_cast<float>(UINT32_MAX);
        }
        drafting = speculative;
        for (layer = 0; layer < bank_count; ++layer) {
            auto path = (layer==40?side:root)/("bank"+std::to_string(layer)+".slab");
            size_t length = fs::file_size(path);
            require(length == index.at(name("ffn_gate_exps.weight")).stride*256 && length%(256*4096)==0,
                    "Invalid expert bank");
            strides[layer] = length/256;
            if (chunk) {
                imported.emplace_back(static_cast<uint8_t*>(std::aligned_alloc(4096,length)),std::free);
                auto* host = imported.back().get();
                require(host,"Cannot allocate expert bank");
                read_file(path,host,length);
                banks.push_back(allocate(length,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,coherent,host));
                continue;
            }
            banks.push_back(allocate(length,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                     coherent|VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
            read_file(path,map(banks.back()),length);
            vkUnmapMemory(device,banks.back().memory);
        }
        drafting = false;
        if (speculative) {
            auto path = root/"embedding.slab";
            require(fs::file_size(path)==4096ull*vocab,"Invalid embedding size");
            banks.push_back(allocate(4096ull*vocab,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                     coherent|VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
            read_file(path,map(banks.back()),4096ull*vocab);
            vkUnmapMemory(device,banks.back().memory);
        }
        if (chunk) init_prefill_cache();
        bind_buffers(sizeof(Args),history,&cache,banks);
        if (chunk) init_prefill();
        else restore();
    }

    u32 capacity() const { return layers==40 ? depth : 14; }
    u32 output_offset() const { return dense_size+(chunk ? chunk*(4096+2176) : speculative?12288:4096); }
    u32 ring_size() const { return (chunk+6)&~3u; }

    void init_prefill_cache() {
        // Stripe each layer across eight banks at its native 4 KiB-aligned stride.
        // Layer 39 only runs eight final routes. It shares the transient slots.
        // Leave 192 MiB for pipelines and desktop changes above the guard floor.
        constexpr u32 reserve_mib = 2240;
        const uint64_t available = free_vram();
        require(available > (uint64_t(reserve_mib)<<20),"Insufficient VRAM");
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physical,&props);
        const uint64_t budget = std::min<uint64_t>(props.limits.maxStorageBufferRange,
                                                   (available-(uint64_t(reserve_mib)<<20))/8);
        const uint64_t row = std::accumulate(strides,strides+39,0ull);
        // A layer may request all 256 experts, even if its persistent slice is full.
        auto transient = [&](u32 rows) { return std::max(1u,32-rows)*slot_bytes; };
        require(budget>=transient(0),"Insufficient expert slots");
        u32 rows = 0;
        while (rows<32 && (rows+1)*row+transient(rows+1)<=budget) ++rows;
        uint64_t remaining = budget-rows*row-transient(rows);
        u32 bytes = transient(rows), resident = 0;
        for (u32 l=0; l<39; ++l) {
            u32 n = rows;
            if (n<32 && remaining>=strides[l]) {
                ++n;
                remaining -= strides[l];
            }
            layer_page[l] = bytes/4096;
            layer_slots[l] = n*8;
            resident += n*8;
            bytes += n*strides[l];
            // Low byte is the local slot. Expert 256 denotes an empty slot.
            for (u32 s=0; s<n*8; ++s) put(table+256*l+s,(256u<<8)|s);
        }
        for (auto& b : cache)
            b = allocate(bytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        u32 streaming = 8*transient(rows)/slot_bytes;
        std::printf("pool_slots=%u resident_slots=%u transient_slots=%u pool_bytes=%llu\n",
                    resident+streaming,resident,streaming,8ull*bytes);
        std::printf("vectors_bytes=%llu local_buffer_bytes=%llu reserve_target_mib=%u\n",
                    (unsigned long long)vectors.size,
                    (unsigned long long)(vectors.size+weights.size+8ull*bytes),reserve_mib);
    }

    void init_prefill() {
        prompt_rows = 0;
        cursor = (cursor+3)&~3u;
        ple_history = alloc(9*8192);
        for (u32 l=0; l<40; ++l) if (l%4!=3) {
            history_at[l] = alloc(3*8192);
            recurrent[l] = alloc(32*128*128);
        }
        std::fill(data+ple_history,data+cursor,0.0f);
        for (u32 l=3; l<40; l+=4) {
            pools[l] = alloc(depth/4*128);
            raw_keys[l] = alloc((ring_size()+3)*128);
        }
        gather_at = alloc(depth*gather_stride);
        require(gather_at%4==0,"Unaligned prefill key vectors");
        initial = alloc(8192);
        require(initial+((chunk+3)&~3u)*prefill_stride<=vectors.size/4,"Prefill scratch exceeds buffer");
        scratch = cursor;
    }

    static constexpr u32 state_index(u32 i) {
        return (i/32)*32 + 4*(i%8) + (i/8)%4;
    }

    void restore() {
        cursor = state_start;
        tokens.reserve(capacity()+1);
        tokens.resize(prompt_rows+1);
        read_file(fixtures/"tokens.bin",tokens.data(),tokens.size()*4);
        if (!speculative) initial = layers==40 ? alloc(8192) : input("hc_init",8192);
        ple_history = input("conv_state_at-1",9*8192);
        constexpr u32 state_size = 32*128*128;
        std::vector<float> state(speculative ? 0 : state_size);
        for (u32 l=0; l<layers; ++l) if (l%4!=3) {
            auto suffix = "-"+std::to_string(l);
            history_at[l] = input("conv_state_at"+suffix+(l==1?".2":""),3*8192);
            if (speculative) recurrent[l] = input("state_predelta"+suffix,state_size);
            else {
                read_file(fixtures/("state_predelta"+suffix+".bin"),state.data(),state_size*4);
                recurrent[l] = alloc(state_size);
                for (u32 i=0; i<state_size; i+=32) {
                    float packed[32];
                    for (u32 j=0; j<32; ++j) packed[state_index(j)] = state[i+j];
                    std::memcpy(data+recurrent[l]+i,packed,sizeof packed);
                }
            }
        }
        if (speculative) {
            state_stride = cursor-ple_history;
            alloc(5*state_stride);
        }
        for (u32 l=0; l<layers+speculative; ++l) {
            auto suffix = "-"+std::to_string(l);
            if (l%4!=3 && l!=40) continue;
            const auto& dir = l==40 ? draft_dir : fixtures;
            pools[l] = alloc(capacity()/4*128);
            std::ifstream keys_in(dir/("indexer_k"+suffix+".bin"),std::ios::binary);
            require(bool(keys_in.read(reinterpret_cast<char*>(data+pools[l]),prompt_rows/4*128*4)),
                    "Missing index pools");
            u32 tail = prompt_rows%4;
            raw_keys[l] = alloc(((speculative ? depth : 4)+tail)*128);
            if (layers==40 && tail) {
                std::ifstream raw(dir/("prompt_indexer_k_raw"+suffix+".bin"),std::ios::binary);
                raw.seekg(-int(tail*128*4),std::ios::end);
                require(bool(raw.read(reinterpret_cast<char*>(data+raw_keys[l]+(speculative?depth:4)*128),tail*128*4)),
                        "Missing tail key");
            }
            for (u32 k=0; k<2; ++k) {
                std::ifstream file(dir/((k?"cache_v":"cache_k")+suffix+".bin"),std::ios::binary);
                for (u32 head=0; head<2; ++head) {
                    file.seekg(head*(prompt_rows+1)*272);
                    auto dest = kv+((l/4)*4+k*2+head)*capacity()*272;
                    require(bool(file.read(reinterpret_cast<char*>(dest),prompt_rows*272)),"Short KV history");
                }
            }
        }
        if (depth>short_depth) {
            gather_at = alloc(std::min(depth,2051u)*gather_stride);
            tiles_at = alloc(65*4128);
        }
        scratch = cursor;
    }

    ~Slice() {
        VK_CHECK(vkDeviceWaitIdle(device));
        vkUnmapMemory(device,history.memory);
        vkUnmapMemory(device,weights.memory);
    }

    void note(const std::string& key, u32 at, u32 n, bool second = false, bool packed = false) {
        if (chunk) return;
        auto file = (layer==40 && !drafting) || key=="hc_init" || key == "ple_embd" ? key : key+"-"+std::to_string(layer)+(second?".2":"");
        checks.push_back({layer,at,n,file,packed});
    }

    u32 matrix(const std::string& key, u32 type, u32 x, u32 width, u32 rows, bool sync = true) {
        const auto& t = index.at(name(key+".weight"));
        if (layers==40) type = t.type;
        u32 block = type == 0 ? 1024 : type == 30 ? 512 : type == 8 ? 272 :
                    type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : 136;
        require(t.size == width/256*rows*block,"Wrong matrix shape");
        if (chunk && batch>1 && rows>1 && (type==30 || type==0)) {
            if (rows<=512 && width>=2048 && width%512==0) {
                u32 tmp = alloc(4*rows);
                dispatch("mmq",type,{tmp,x,t.offset,0,width,rows},(rows+31)/32,128,true);
                u32 dest = alloc(rows);
                dispatch("block",19,{dest,tmp,0,0,rows},(rows+63)/64,width==8192?1:0,sync);
                return dest;
            }
            u32 dest = alloc(rows);
            dispatch("mmq",type,{dest,x,t.offset,0,width,rows},(rows+31)/32,128,sync);
            return dest;
        }
        if (chunk && batch>1 && rows>1 && (type==8 || type==12 || type==13 || type==14 || type==23)) {
            alloc((-cursor)&3u);
            u32 packed = alloc(width/32*9);
            dispatch("block",14,{packed,x},width/256,1);
            if (rows>=1024 && batch>=64) {
                u32 dest = alloc(rows);
                dispatch("mmq64",type,{dest,packed,t.offset,iq4_pairs,width,rows},(rows+63)/64,128,sync);
                return dest;
            }
            if (rows<=512 && width>=2048 && width%512==0) {
                u32 tmp = alloc(4*rows);
                dispatch("mmq",type,{tmp,packed,t.offset,iq4_pairs,width,rows},(rows+31)/32,128,true);
                u32 dest = alloc(rows);
                dispatch("block",19,{dest,tmp,0,0,rows},(rows+63)/64,width==8192?1:0,sync);
                return dest;
            }
            u32 dest = alloc(rows);
            dispatch("mmq",type,{dest,packed,t.offset,iq4_pairs,width,rows},(rows+31)/32,128,sync);
            return dest;
        }
        if ((type == 13 || type == 23) && width>=4096) {
            u32 packed = alloc(width/32*9);
            dispatch("block",14,{packed,x},width/256);
            x = packed;
        }
        u32 dest = alloc(rows);
        u32 group = width>=4096 && rows<=4096 ? 256 : 64;
        if (type==8 && width==256) group = 32;
        dispatch(type==14?"projection":"dense",type==14?0:type,{dest,x,t.offset,iq4_pairs,width},rows,group,sync);
        return dest;
    }

    u32 norm(u32 x, u32 gamma, u32 n, u32 rows, u32 stride, u32 scale_stride,
             u32 op = 0, u32 gate = 0, bool sync = true) {
        u32 out = alloc(n*rows);
        dispatch("norm",op,{out,x,gamma,gate,n,stride,scale_stride},rows,std::min(n,512u),sync);
        return out;
    }

    u32 element(u32 op, u32 n, u32 x, u32 y = 0, u32 z = 0, u32 mode = 0) {
        u32 out = alloc(n);
        Args args{out,x,y,z};
        if (op==3 && speculative) {
            args[10] = position;
            args[11] = state_stride;
        }
        dispatch("block",op,args,(n+63)/64,mode);
        return out;
    }

    void lookup_token(u32 b=0) {
        auto start = Clock::now();
        heads.rows(tokens,tokens.size()-1,[&](u32 h, uint64_t row) {
            lookup.seekg(row*136);
            require(bool(lookup.read(reinterpret_cast<char*>(dense+dense_size+2176*b+136*h),136)),
                    "Missing lookup row");
        });
        lookup_ms = elapsed(start);
    }

    u32 ple(u32 residual) {
        u32 emb = element(6,2048,dense_size);
        note("ple_embd",emb,2048);
        u32 key = matrix("ple_key",30,emb,2048,8192,false);
        u32 val = matrix("ple_value",30,emb,2048,2048);
        key = norm(key,weight("ple_norm_key.weight"),2048,4,2048,2048,0,0,false);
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

    std::pair<u32,u32> mixer(u32& residual, u32 attn=0, u32 inject=0) {
        bool ffn = attn!=0;
        std::string prefix = ffn ? "hc_ffn_" : "hc_attn_";
        u32 gamma = weight(prefix+"norm.weight");
        u32 normalized = alloc(8192);
        if (ffn) {
            u32 combined = alloc(8192);
            dispatch("norm",3,{normalized,residual,gamma,0,2048,2048,2048,attn,inject,combined},4,512);
            residual = combined;
            note("hc_combine",residual,8192);
        } else dispatch("norm",0,{normalized,residual,gamma,0,2048,2048,2048},4,512);
        note("hc_norm",normalized,8192,ffn);
        u32 activated = matrix(prefix+"down_inject",8,normalized,8192,260);
        u32 gate = matrix(prefix+"up",8,activated,256,8192);
        note("hc_gate",gate,8192,ffn);
        u32 pack = ffn && !drafting && !chunk && layer>=cpu_layers ? 1 : 0;
        if (!ffn && (!chunk || batch==1) && layers==40) {
            auto key = layer%4==3 || drafting ? "attn_q.weight" : "attn_qkv_gate.weight";
            if (index.at(name(key)).type==13) pack = 2;
        }
        if (pack) alloc((-cursor)&31u);
        u32 mixed = alloc(pack ? 4096 : 2048);
        dispatch("block",1,{mixed,normalized,gate},32,pack);
        note("hc_mixed",mixed,2048,ffn);
        note("hc_inject",activated+256,4,ffn);
        return {mixed,activated+256};
    }

    u32 gdn(u32 x) {
        u32 ba = matrix("ssm_beta_alpha",30,x,2048,64,false);
        u32 qkv = matrix("attn_qkv_gate",layer==1?23:12,x,2048,12288);
        note("linear_attn_qkvz",qkv,12288);
        u32 decay = alloc(64);
        dispatch("block",4,{decay,ba,weight("ssm_dt.bias"),weight("ssm_a")},1,0,false);
        u32 conv, qk;
        u32 coeff = weight("ssm_conv1d.weight");
        if (speculative || chunk) {
            conv = element(3,8192,qkv,history_at[layer],coeff);
            qk = norm(conv,0,128,32,128,0,1);
        } else {
            conv = alloc(8192);
            alloc((-cursor)&31u); // Align each eight-lane stripe to 128 bytes.
            qk = alloc(4096);
            dispatch("norm",5,{qk,qkv,coeff,history_at[layer],128,128,0,conv},64,128);
        }
        note("conv_output_silu",conv,8192);
        note("q_conv_predelta",qk,2048,false,!speculative);
        note("k_conv_predelta",qk+2048,2048,false,!speculative);
        note("beta_alpha",ba,64);
        note("beta_sigmoid",decay,32);
        note("gate",decay+32,32);
        u32 attn = alloc(4096);
        if (chunk && batch>1) {
            u32 saved = cursor;
            u32 wy = alloc(32*2112);
            require(cursor-initial<=prefill_stride,"GDN scratch overflow");
            Args args{attn,qk,conv+4096,recurrent[layer],decay,wy};
            dispatch("gdn_prepare",0,args,32);
            dispatch("gdn_apply",0,args,256);
            cursor = saved;
        } else {
            dispatch("block",5,{attn,qk,conv+4096,recurrent[layer],decay,0,0,0,0,0,
                                speculative?position:0,state_stride},512);
        }
        note("new_state",recurrent[layer],524288,false,!speculative);
        note("attn_output",attn,4096);
        u32 gated = norm(attn,weight("ssm_norm.weight"),128,32,128,0,2,qkv+8192);
        note("final_output",gated,4096);
        u32 result = matrix("ssm_out",14-layer,gated,4096,2048);
        note("linear_attn_out",result,2048);
        return result;
    }

    void select_rows(u32 scores, u32 count) {
        u32 tiles = (count+63)/64;
        Args args{selected[layer],scores,alloc(258+2*tiles),0,count,0,position};
        dispatch("select",0,args,1);
        for (int bit=24; bit>=0; bit-=8) {
            args[5] = bit;
            dispatch("select",1,args,(count+255)/256);
            dispatch("select",2,args,1);
        }
        dispatch("select",3,args,tiles);
        dispatch("select",4,args,1);
        dispatch("select",5,args,tiles,0,bool(queries));
    }

    u32 qsa(u32 x, bool kv_only=false) {
        const u32 base = layer/4*capacity()*1088;
        auto launch = [&](u32 op, Args args, u32 groups, u32 back=0, bool sync=true) {
            args[9] = position;
            args[10] = back;
            args[11] = speculative;
            args[7] = base;
            args[8] = capacity();
            // Score and selection write disjoint outputs in the short decode.
            bool do_sync = sync && (op!=2 || depth>2048 || chunk) && (chunk || op!=3) && (chunk || op!=9 || args[2]!=1);
            dispatch("qsa",op,args,groups,0,do_sync);
        };
        auto apply = [&](u32 op, u32 n, u32 src, u32 width, u32 other = 0, bool sync = true) {
            u32 out = alloc(n);
            const auto theta = std::bit_cast<u32>(std::pow(1e7f,-2.0f/64));
            launch(op,{out,src,other,0,width,theta},op==1 ? n : n/64,0,sync);
            return out;
        };
        u32 iq = kv_only ? 0 : matrix("indexer.q_proj",30,x,2048,512,false);
        u32 full = kv_only ? 0 : matrix("attn_q",23,x,2048,8192,false);
        u32 k = matrix("attn_k",30,x,2048,512,false);
        u32 val = matrix("attn_v",30,x,2048,512,false);
        u32 raw = matrix("indexer.k_proj",30,x,2048,128);
        note("indexer_k_raw",raw,128);
        // The raw-key update also synchronizes the independent head norms.
        u32 q = 0;
        if (!kv_only) {
            note("Qcur_full",full,8192);
            note("Kcur",k,512);
            q = norm(full,weight("attn_q_norm.weight"),256,16,512,0,0,0,false);
            iq = norm(iq,weight("indexer.q_norm.weight"),128,4,128,0,0,0,false);
        }
        k = norm(k,weight("attn_k_norm.weight"),256,2,256,0,0,0,false);
        u32 tail = raw_keys[layer];
        if (chunk && prompt_rows%4)
            launch(9,{tail+((prompt_rows&~3u)%ring_size())*128,tail+ring_size()*128,1,0,0,0,prompt_rows+1},
                   2*(prompt_rows%4));
        else if (layers==40 && prompt_rows%4)
            launch(9,{tail+(speculative?12*128:0),tail+(speculative?depth:4)*128,1,0,0,0,prompt_rows+1},
                   2*(prompt_rows%4),0,bool(chunk));
        launch(9,{tail,raw,2,ring_size(),tail+ring_size()*128,position+batch-1},2);
        if (!kv_only) {
            q = apply(0,4096,q,256,0,false);
            iq = apply(0,512,iq,128,0,false);
        }
        k = apply(0,512,k,256,0,layers!=40);
        if (layers==40) {
            u32 mean = alloc(128);
            launch(8,{mean,tail,0,ring_size()},2);
            u32 normalized = norm(mean,weight("indexer.k_norm.weight"),128,1,128,0);
            u32 rotated = alloc(128);
            launch(0,{rotated,normalized,0,0,128,
                      std::bit_cast<u32>(std::pow(1e7f,-2.0f/64))},2,3);
            launch(9,{pools[layer],rotated,3},2);
        }
        if (kv_only) {
            k = apply(1,512,k,256,0,false);
            val = apply(1,512,val,64);
            launch(4,{0,k,val},1);
            return 0;
        }
        note("indexer_q",iq,512);
        u32 scores = alloc(capacity()/4);
        if (checkpoint || chunk) mark(Qsa);
        // Radix initialization does not consume scores. Its barrier covers both writes.
        if (!chunk || sparse)
            launch(2,{scores,iq,pools[layer],0x3db504f3u},(capacity()/4+15)/16,0,bool(queries) || bool(chunk));
        if (checkpoint || chunk) mark(Score);
        note("indexer_score",scores,capacity()/4);
        u32 cells = std::min(capacity(),2051u);
        selected[layer] = alloc(cells);
        if (chunk ? sparse : depth>2048) select_rows(scores,depth/4);
        else launch(3,{selected[layer],scores},1,0,bool(chunk));
        if (checkpoint || chunk) mark(Select);
        note("Qcur",q,4096);
        note("Kcur",k,512,true);
        note("Vcur",val,512);
        q = apply(1,4096,q,256,0,false);
        note("q_qsa",q,4096);
        k = apply(1,512,k,256,0,false);
        val = apply(1,512,val,64);
        launch(4,{0,k,val},1);
        if (checkpoint || chunk) mark(Qsa);
        u32 gathered = gather_at ? gather_at : alloc(cells*gather_stride);
        if (chunk) {
            // Rebuild this layer's live prefix before consuming the shared expansion.
            dispatch("qsa",5,{gathered,0,0,0,0,0,0,base,depth,position+batch-1},((depth+7)&~7u)*4);
        } else launch(5,{gathered,selected[layer]},cells*4);
        if (checkpoint || chunk) mark(Gather);
        u32 out = alloc(4096);
        if (chunk) {
            launch(6,{out,q,gathered,0,0,0,selected[layer]},8);
        } else if (tiles_at) {
            launch(10,{tiles_at,q,gathered,0,0,0,selected[layer]},16*((std::min(depth,2048u)+31)/32+1));
            launch(11,{out,tiles_at},512);
        } else dispatch("qsa",6,{out,q,gathered,0,0,0,0,base,capacity(),position},16*8,8);
        if (checkpoint || chunk) mark(Attention);
        note("kqv_out",out,4096);
        u32 pre = apply(1,4096,out,64);
        note("attn_pregate",pre,4096);
        u32 gated = apply(7,4096,pre,0,full);
        note("attn_gated",gated,4096);
        u32 result = matrix("attn_output",13,gated,4096,2048);
        note("attn_output",result,2048);
        return result;
    }

    u32 ffn(u32 x, u32 residual, u32 scatter) {
        u32 logits = matrix("ffn_gate_inp",0,x,2048,256);
        note("ffn_moe_logits",logits,256);
        u32 ids = routes[layer] = alloc(speculative?32:24);
        dispatch("router",0,{ids,logits,table,links,layer,counts},1);
        note("ffn_moe_weights_norm",ids+8,8);
        bool resident = layer>=cpu_layers;
        if (chunk) {
            dispatch("group",0,{group_at,ids,table+layer*256,layer_page[layer],layer,counts,batch,
                                layer_slots[layer],strides[layer]/4096},1);
        }
        mark(Router);
        // Profiling isolates the fill. Normal execution overlaps shared projections.
        u32 unit = chunk ? 4096 : slot_bytes;
        dispatch(chunk?"group":"router",1,{chunk?group_at:ids,layer,strides[layer]/16,unit/16},
                 8*64,0,bool(queries),group_at);
        mark(Dma);
        Args args{};
        args[7] = chunk ? group_at+9+512 : ids+16;
        args[8] = unit;
        u32 scale = matrix("ffn_gate_inp_shexp",0,x,2048,1,false);
        u32 gate = matrix("ffn_gate_shexp",8,x,2048,512,false);
        u32 up = matrix("ffn_up_shexp",8,x,2048,512);
        note("ffn_gate",gate,512);
        note("ffn_up",up,512);
        u32 hidden = element(10,512,gate,up);
        u32 shared = matrix("ffn_down_shexp",8,hidden,512,2048,bool(queries));
        note("ffn_shexp",shared,2048);
        u32 gated = alloc(2048);
        note("ffn_shexp_gated",gated,2048);
        mark(Shared);

        auto quantize = [&](u32 src, u32 blocks) {
            u32 at = alloc(blocks*65);
            dispatch("routed",0,{at,src},blocks);
            return at;
        };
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
                require((fmt.type==t.type && fmt.grid) || (drafting && t.type==12),"Unexpected expert type");
            }
            u32 rows = down?2048:512;
            args[0] = alloc(rows*8);
            args[1] = src;
            args[2] = t.offset;
            args[3] = drafting ? 0 : index.at(fmt.grid).offset;
            args[4] = down?512:2048;
            args[6] = t.size/4096;
            bool paired = (!chunk && !resident) || (resident && down && fmt.type==21);
            if (drafting) {
                args[5] = rows;
                dispatch("dense",112,args,rows*8,64,plane!="gate");
            } else if (chunk) {
                dispatch("moe",fmt.type,args,64,1,true,group_at+6);
            } else dispatch("routed",fmt.type,args,rows*(paired ? 4 : 8),2*resident+down,plane!="gate");
            note("ffn_moe_"+plane,args[0],rows*8);
            return args[0];
        };
        // The mixer and SwiGLU also emit interleaved quads for resident weights.
        const bool interleaved = resident && !drafting && !chunk;
        auto prepare = [&](u32 src, u32 width) {
            if (chunk || !resident) return quantize(src,width/256);
            return interleaved ? src+width : src;
        };
        u32 packed = prepare(x,2048);
        u32 g, u;
        if (chunk && !drafting) {
            const auto& tg = index.at(name("ffn_gate_exps.weight"));
            const auto& tu = index.at(name("ffn_up_exps.weight"));
            require(tg.type==tu.type && tg.size==tu.size && tu.offset==tg.offset+tg.size,"Non-contiguous gate/up");
            Format fmt = layer<4 ? in[layer] : Format{};
            if (layers==40) {
                constexpr Format types[] = {{16,"IQ2_XXS"},{17,"IQ2_XS"},{18,"IQ3_XXS"},
                                            {21,"IQ3_S"},{22,"IQ2_S"},{29,"IQ1_M"}};
                for (auto f : types) if (f.type==tg.type) fmt = f;
                require(fmt.type==tg.type && fmt.grid,"Unexpected expert type");
            }
            g = alloc(512*8);
            u = alloc(512*8);
            args[0] = g;
            args[1] = packed;
            args[2] = tg.offset;
            args[3] = index.at(fmt.grid).offset;
            args[4] = u;
            args[6] = tg.size/4096;
            dispatch("moe_gu",fmt.type,args,32,0,true,group_at+3);
        } else {
            g = expert("gate",packed,false);
            u = expert("up",packed,false);
        }
        u32 h = alloc(interleaved ? 8192 : 4096);
        dispatch("routed",1,{h,g,u},128,drafting || (resident && chunk) ? 2 : resident);
        note("ffn_moe_swiglu",h,4096);
        u32 down = expert("down",prepare(h,4096),true);
        u32 terms = alloc(16384);
        u32 sum = alloc(2048), result = alloc(2048), combined = chunk ? initial : alloc(8192);
        dispatch("block",12,{sum,down,ids+8,terms,shared,result,combined,residual,scatter,scale,gated,counts+40},32);
        note("ffn_moe_weighted",terms,16384);
        note("ffn_moe_out",sum,2048);
        note("ffn_out",result,2048);
        return combined;
    }

    std::pair<u32,u32> head(u32 residual) {
        std::string prefix = drafting ? "nextn.hc_head_" : "output_hc_";
        auto normalized = norm(residual,weight(prefix+"norm.weight"),2048,4,2048,2048);
        auto low = matrix(prefix+"down",30,normalized,8192,256);
        auto gate = matrix(prefix+"up",30,low,256,8192);
        auto mixed = element(drafting?1:16,2048,normalized,gate);
        if (drafting) {
            checks.push_back({40,normalized,8192,"hc_norm-40.3"});
            checks.push_back({40,gate,8192,"hc_gate-40.3"});
            checks.push_back({40,mixed,2048,"result_norm"});
        } else {
            note("hc_norm",normalized,8192);
            note("hc_gate",gate,8192);
            note("result_norm",mixed,2048);
        }
        mark(Dense);
        u32 logits = alloc(vocab);
        dispatch("projection",0,{logits,mixed,output_offset(),0,2048},vocab,64);
        if (!drafting) note("logits",logits,vocab);
        mark(Output);
        auto partial = alloc(3*256);
        u32 winner = alloc(3);
        dispatch("block",17,{partial,logits,0,0,vocab},256);
        dispatch("block",17,{winner,partial,0,0,256},1,1);
        mark(Sample);
        return {logits,winner};
    }

    u32 draft_input(u32 id, u32 h) {
        u32 tok = alloc(2048);
        dispatch("nextn",0,{tok,id},32);
        note("mtp_tok_embd",tok,2048);
        u32 hn = norm(h,weight("nextn.hnorm.weight"),8192,1,8192,0,4);
        note("mtp_hnorm",hn,8192);
        u32 en = norm(tok,weight("nextn.enorm.weight"),2048,1,2048,0);
        u32 eh = alloc(16384);
        dispatch("nextn",1,{eh,en,hn},256);
        u32 packed = alloc(4*4096/32*9);
        dispatch("block",14,{packed,eh},64);
        u32 out = alloc(8192);
        // Swift quantizes all four streams to Q8_1 for the input projection.
        dispatch("dense",113,{out,packed,weight("nextn.eh_proj.weight"),0,4096},2048,256);
        note("mtp_eh_proj",out,8192);
        return out;
    }

    u32 proposals[4]{}, draft_logits[4]{}, draft_hidden[4]{}, pending, committed;
    u32 target_hidden = 0, accepted = 0, draft_start = 0;
    void draft(u32 catchup=0) {
        drafting = true;
        layer = 40;
        // The first draft KV row already used target h. Replace the rest of the accepted prefix.
        u32 pos = position;
        for (u32 j=0; j<catchup; ++j) {
            position = pos+5+j;
            cursor = draft_start;
            u32 residual = draft_input(committed+1+j,target_hidden+j*token_stride);
            qsa(mixer(residual).first,true);
        }
        position = pos;
        cursor = draft_start;
        u32 id = committed, h = pending;
        for (u32 d=0; d<4; ++d) {
            u32 residual = draft_input(id,h);
            auto [x,inject] = mixer(residual);
            auto attn = qsa(x);
            auto [y,scatter] = mixer(residual,attn,inject);
            h = draft_hidden[d] = ffn(y,residual,scatter);
            note("h_nextn",h,8192);
            auto [logits,winner] = head(h);
            proposals[d] = id = winner+1;
            draft_logits[d] = logits;
            ++position;
            ++counts;
        }
        counts -= 4;
        position -= 4;
        drafting = false;
        finish();
    }

    void prepare_draft() {
        pending = alloc(8192);
        committed = alloc(5);
        accepted = alloc(1);
        draft_start = cursor;
        read_file(draft_dir/"prompt_h.bin",data+pending,8192*4);
        data[committed] = std::bit_cast<float>(tokens.back());
        for (u32 j=0; j<5; ++j) data[position+j] = std::bit_cast<float>(14+j);
    }

    void check_draft() {
        prepare_draft();
        draft();
        submit();
        u32 ids[4];
        read_file(draft_dir/"draft.bin",ids,sizeof ids);
        std::vector<float> raw(vocab);
        for (auto& r : checks) {
            if (r.key.starts_with("indexer_score")) continue;
            read_file(draft_dir/(r.key+".bin"),raw.data(),r.n*4);
            compare(40,r.key,raw.data(),r.at,r.n);
            if (r.key=="result_norm") break;
        }
        for (u32 j=0; j<4; ++j) {
            auto id = std::bit_cast<u32>(data[proposals[j]]);
            auto invalid = std::bit_cast<u32>(data[proposals[j]+1]);
            std::printf("draft=%u token=%u expected=%u non_finite=%u\n",j,id,ids[j],invalid);
            exact &= id==ids[j] && !invalid;
            read_file(draft_dir/("draft-"+std::to_string(j)+".bin"),raw.data(),vocab*4);
            compare(40,"draft_logits",raw.data(),draft_logits[j],vocab);
            auto suffix = j ? "."+std::to_string(j+1) : "";
            read_file(draft_dir/("h_nextn-40"+suffix+".bin"),raw.data(),8192*4);
            compare(40,"draft_hidden",raw.data(),draft_hidden[j],8192);
        }
    }

    void record() {
        stamps = 0;
        cursor = scratch;
        if (speculative) {
            initial = alloc(8192);
            dispatch("nextn",0,{initial,committed},128);
        }
        u32 residual = initial;
        if (layers==40) {
            layer = 0;
            note("hc_init",initial,8192);
        }
        for (layer=0; layer<layers; ++layer) {
            if (layer==1) residual = ple(residual);
            auto [x,inject] = mixer(residual);
            mark(Dense);
            u32 attn = layer%4==3 ? qsa(x) : gdn(x);
            mark(layer%4==3 ? Qsa : Gdn);
            auto [y,scatter] = mixer(residual,attn,inject);
            mark(Dense);
            residual = ffn(y,residual,scatter);
            mark(Routed);
            note("l_last",residual,8192);
        }
        if (layers==40) std::tie(logits_at,winner_at) = head(residual);
        if (speculative) {
            require(cursor-scratch<=token_stride && (cursor+4*token_stride)*4<=vectors.size,
                    "Batch exceeds scratch capacity");
            target_hidden = residual;
            u32 width = batch;
            batch = 1;
            dispatch("nextn",2,{accepted,committed,winner_at,residual,width,pending},128);
            mark(Sample);
        }
        finish();
        recorded_size = cursor;
    }

    void step() {
        submit_ms = wait_ms = lookup_ms = 0;
        misses = bytes = requested = stalled = 0;
        cursor = recorded_size;
        require(tokens.size()<=capacity() && tokens.back()<vocab,"Bad decode position");
        data[position] = std::bit_cast<float>(u32(tokens.size()));
        if (layers==40) {
            uint16_t row[2048];
            embedding.seekg(tokens.back()*4096ull);
            require(bool(embedding.read(reinterpret_cast<char*>(row),4096)),"Missing embedding");
            for (u32 i=0; i<8192; ++i)
                data[initial+i] = std::bit_cast<float>(u32(row[i%2048])<<16);
        }
        lookup_token();
        submit();
        u32 fills[40];
        std::memcpy(fills,data+counts,layers*4);
        for (u32 l=0; l<layers; ++l) {
            require(fills[l]<=8,"Invalid route count");
            requested += 8*strides[l];
            stalled += fills[l]!=0;
            misses += fills[l];
            bytes += fills[l]*strides[l];
        }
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
            bool score = r.key.starts_with("indexer_score-");
            std::vector<float> ref(score ? 64 : r.n);
            read_file(fixtures/(r.key+".bin"),ref.data(),ref.size()*4);
            if (r.packed) {
                Diff diff;
                for (u32 i=0; i<r.n; ++i) diff.add(ref[i],data[r.at+state_index(i)]);
                exact &= diff.report(r.layer,r.key.c_str());
            } else compare(r.layer,r.key,ref.data(),r.at,score ? positions/4 : r.n);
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
        auto path = fixtures/("indexer_sel_rows"+suffix);
        auto length = fs::file_size(path);
        require(length%4==0 && length<=2304*4,"Invalid row list");
        std::vector<int32_t> rows(length/4);
        read_file(path,rows.data(),length);
        u32 live = std::min(positions/4,512u)*4+positions%4;
        u32 n = 0, row_diffs = 0;
        for (auto row : rows) if (row>=0) {
            require(n<live,"Unexpected selection length");
            row_diffs += row != std::bit_cast<int32_t>(data[selected[l]+n]);
            ++n;
        }
        require(n==live,"Short selection");
        u32 mismatch = 0;
        for (u32 kind=0; kind<2; ++kind) {
            std::vector<uint8_t> expected(positions*544);
            read_file(fixtures/((kind?"cache_v":"cache_k")+suffix),expected.data(),expected.size());
            for (u32 head=0; head<2; ++head) {
                auto* plane = kv+((l/4)*4+2*kind+head)*capacity()*272;
                auto* ref = expected.data()+head*positions*272;
                if (std::memcmp(ref,plane,positions*272))
                    for (u32 i=0; i<positions*272; ++i) mismatch += ref[i]!=plane[i];
            }
        }
        exact &= !mismatch && !row_diffs;
        std::printf("selected=%u row_diffs=%u kv_byte_diffs=%u\n",n,row_diffs,mismatch);
    }

    void decode() {
        record();
        auto start = std::chrono::steady_clock::now();
        step();
        double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        verify();
        std::printf("step_ms=%.6f misses=%u dma_bytes=%u exact=%d\n",ms,misses,bytes,exact);
    }

    struct Pass {
        VkCommandBuffer buffer;
        std::vector<Stage> marks;
    };
    std::vector<Record> target_checks;
    Pass capture_pass() {
        Pass pass{cmd,{stages.begin(),stages.begin()+stamps}};
        cmd = {};
        stamps = 0;
        checks.clear();
        return pass;
    }

    void transfer_state(PromptState& state) {
        state.tensor(1,"conv_state_at-1",data+ple_history,9*8192);
        for (u32 l=0; l<40; ++l) {
            std::string suffix = "-"+std::to_string(l);
            if (l%4!=3) {
                state.tensor(l,"conv_state_at"+suffix+(l==1?".2":""),data+history_at[l],3*8192);
                state.tensor(l,"state_predelta"+suffix,data+recurrent[l],32*128*128);
            } else {
                state.tensor(l,"indexer_k"+suffix,data+pools[l],state.n/4*128);
                state.tensor(l,"prompt_indexer_k_raw"+suffix,data+raw_keys[l]+ring_size()*128,state.n%4*128);
                for (u32 k=0; k<2; ++k)
                    state.cache(l,k?"cache_v":"cache_k",kv+(l/4*4+k*2)*depth*272,depth);
            }
        }
        if (state.has_logits && state.action!=PromptState::Load)
            state.tensor(40,"prompt_logits",data+logits_at,vocab);
        exact &= state.finish();
    }

    struct PromptPass {
        std::vector<VkCommandBuffer> buffers;
        std::vector<Stage> marks;
        std::vector<std::string> names;
    };

    PromptPass record_prefill(u32 count, bool select, bool last) {
        PromptPass pass;
        auto flush = [&] {
            finish();
            pass.buffers.push_back(cmd);
            cmd = {};
        };
        // Keep each submission well under GPU TDR while minimizing vkQueueSubmit overhead.
        const u32 layers_per_submit = count<=256 ? 40 : count<=512 ? 20 : 8;
        batch = count;
        sparse = select;
        dispatch("block",18,{initial,dense_size+chunk*2176},128);
        for (layer=0; layer<40; ++layer) {
            // The final residual write replaces this layer's input in each token slice.
            cursor = scratch;
            u32 residual = layer==1 ? ple(initial) : initial;
            auto [x,inject] = mixer(residual);
            mark(Dense);
            // Layer 39 has no recurrent successor. Only the output row needs its FFN.
            if (layer==39 && !last) {
                qsa(x,true);
                mark(Qsa);
                require(cursor-initial<=prefill_stride,"KV exceeds prefill stride");
                continue;
            }
            u32 attn = layer%4==3 ? qsa(x) : gdn(x);
            mark(layer%4==3 ? Qsa : Gdn);
            if (layer==39) {
                u32 offset = (count-1)*prefill_stride;
                residual += offset;
                attn += offset;
                inject += offset;
                batch = 1;
            }
            auto [y,scatter] = mixer(residual,attn,inject);
            mark(Dense);
            ffn(y,residual,scatter);
            mark(Routed);
            require(cursor-initial<=prefill_stride,"Layer exceeds prefill stride");
            if ((layer+1)%layers_per_submit==0 && layer!=39) flush();
        }
        if (last) {
            cursor = scratch;
            std::tie(logits_at,winner_at) = head(initial);
        }
        flush();
        pass.marks.assign(stages.begin(),stages.begin()+stamps);
        if (!labels.empty()) pass.names.assign(labels.begin(),labels.begin()+stamps);
        stamps = 0;
        return pass;
    }

    void prefill(const Prefill& options) {
        const bool detail = std::getenv("RDNA_DETAIL") != nullptr;
        if (options.profile) enable_profile(detail);
        const u32 total = options.ids.size();
        double load_ms = 0, save_ms = 0, ms = 0;
        if (!options.load.empty()) {
            auto start = Clock::now();
            PromptState state(options.load,PromptState::Load,options,0,false);
            require(state.n<total,"Checkpoint needs a nonempty prompt suffix");
            transfer_state(state);
            prompt_rows = state.n;
            load_ms = elapsed(start);
        }
        const u32 prefix = prompt_rows;
        require(!options.split || options.split>prefix,"Save position must follow the restored prefix");
        using Shape = std::tuple<u32,bool,bool,bool>;
        std::map<Shape,PromptPass> passes;
        std::vector<std::pair<u32,PromptPass*>> plan;
        std::array<std::future<double>,2> pending;
        auto queue_read = [&](u32 slot, u32 first, u32 end) {
            pending[slot] = std::async(std::launch::async,[&,slot,first,end] {
                auto start = Clock::now();
                inputs->gather(heads,options.ids,first,end,slot);
                return elapsed(start);
            });
        };
        for (u32 first=prefix; first<total;) {
            u32 end = std::min(first+chunk,first<options.split ? options.split : total);
            for (u32 i=first+1; i<end; ++i)
                if (options.math[i]!=options.math[first]) { end=i; break; }
            if (plan.size()<2) queue_read(plan.size(),first,end);
            // The first restored chunk may need to seed a partial four-key ring.
            Shape key{end-first,end>2048,prefix && first==prefix,end==total};
            auto [it,inserted] = passes.try_emplace(key);
            if (inserted) it->second = record_prefill(end-first,end>2048,end==total);
            plan.emplace_back(end,&it->second);
            first = end;
            prompt_rows = 0;
        }

        uint64_t fills = 0, dma = 0, requests = 0;
        u32 winner = 0, invalid = 0;
        for (size_t step=0; step<plan.size(); ++step) {
            auto [end,pass] = plan[step];
            auto start = Clock::now();
            require(free_vram()>=(2048ull<<20),"Prefill VRAM reserve below 2048 MiB");
            u32 first = step ? plan[step-1].first : prefix;
            u32 slot = step%2;
            auto wait_start = Clock::now();
            double read_ms = pending[slot].get();
            double slab_wait_ms = elapsed(wait_start);
            put(counts+39,0);
            put(counts+40,0);
            for (u32 i=first; i<end; ++i) put(position+i-first,i+1);
            auto* src = inputs->staging[slot].data();
            std::memcpy(dense+dense_size,src,(end-first)*2176);
            std::memcpy(dense+dense_size+chunk*2176,src+(end-first)*2176,(end-first)*4096);
            lookup_ms = elapsed(start);
            // Only reuse a slot after both copies into the mapped device buffer.
            if (step+2<plan.size()) queue_read(slot,plan[step+1].first,plan[step+2].first);
            submit_ms = wait_ms = 0;
            for (auto buffer : pass->buffers) {
                cmd = buffer;
                submit();
            }
            u32 stats[41];
            std::memcpy(stats,data+counts,sizeof stats);
            if (stats[40]) {
                std::printf("chunk_start=%u non_finite=%u\n",first,stats[40]);
                exact = false;
                return;
            }
            u32 jobs = 0, missed = 0;
            uint64_t transferred = 0;
            for (u32 l=0; l<40; ++l) {
                u32 active = stats[l]>>16, misses = stats[l]&65535;
                require(active<=256 && misses<=active,"Invalid prefill routing or nonfinite activation");
                jobs += active;
                missed += misses;
                transferred += uint64_t(misses)*strides[l];
            }
            requests += jobs;
            fills += missed;
            dma += transferred;
            if (end==total) {
                winner = bits(winner_at+1);
                invalid = bits(winner_at+2);
                exact &= winner<vocab && !invalid;
            }
            double wall = elapsed(start);
            ms += wall;
            if (queries) {
                std::printf("chunk_start=%u slab_read_ms=%.6f slab_wait_ms=%.6f wall_ms=%.6f "
                            "submits=%zu expert_jobs=%u misses=%u dma_bytes=%llu\n",
                            first,read_ms,slab_wait_ms,wall,pass->buffers.size(),jobs,missed,(unsigned long long)transferred);
                stamps = pass->marks.size();
                std::copy(pass->marks.begin(),pass->marks.end(),stages.begin());
                profile(step,first,wall,pass->names);
            }
            if (end==options.split && exact) {
                auto save_start = Clock::now();
                PromptState state(options.save,PromptState::Save,options,end,end==total);
                transfer_state(state);
                save_ms = elapsed(save_start);
            }
        }
        if (!options.logits.empty()) write_binary(options.logits,data+logits_at,vocab*4);
        if (!options.compare.empty()) {
            PromptState state(options.compare,PromptState::Compare,options,total,true);
            transfer_state(state);
        }
        if (detail && !kernel_ms.empty()) {
            std::vector<std::pair<double,std::string>> ranked;
            for (auto& [k,v] : kernel_ms) ranked.emplace_back(v,k);
            std::sort(ranked.begin(),ranked.end(),std::greater<>());
            for (auto& [v,k] : ranked) std::printf("kernel_ms=%.3f %s\n",v,k.c_str());
        }
        std::printf("chunk=%u prompt_tokens=%u restored_tokens=%u saved_tokens=%u prefill_tokens=%u "
                    "prefill_ms=%.6f prefill_tok_s=%.4f ttft_ms=%.6f load_ms=%.6f save_ms=%.6f "
                    "winner=%u non_finite=%u misses=%llu dma_bytes=%llu expert_jobs=%llu\n",
                    chunk,total,prefix,options.split,total-prefix,ms,1000*(total-prefix)/ms,load_ms+ms,
                    load_ms,save_ms,winner,invalid,(unsigned long long)fills,(unsigned long long)dma,
                    (unsigned long long)requests);
    }

    struct Round {
        u32 offset, width, k, invalid = 0, misses = 0, bytes = 0;
        u32 output[5]{};
        double draft_ms = 0, verify_ms = 0, fill_ms = 0, wall = 0;
    };
    void execute(const Pass& pass, Round& r, double& compute_ms) {
        cmd = pass.buffer;
        submit();
        if (!queries) return;
        std::vector<uint64_t> ticks(pass.marks.size());
        VK_CHECK(vkGetQueryPoolResults(device,queries,0,ticks.size(),ticks.size()*8,ticks.data(),
                                       8,VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        for (size_t j=1; j<ticks.size(); ++j) {
            require(ticks[j]>=ticks[j-1],"Unordered timestamps");
            auto& ms = pass.marks[j]==Dma ? r.fill_ms : compute_ms;
            ms += (ticks[j]-ticks[j-1])*timestamp_ns*1e-6;
        }
    }

    u32 bits(u32 at) const { return std::bit_cast<u32>(data[at]); }
    void put(u32 at, u32 x) { data[at] = std::bit_cast<float>(x); }

    void verify_round(const fs::path& ref, const Round& r) {
        std::vector<float> raw(vocab), gpu(vocab);
        for (u32 j=0; j<r.k; ++j) {
            u32 step = r.offset+j;
            auto file = step ? "logits-"+std::to_string(step)+".bin" : "logits.bin";
            read_file(ref/file,raw.data(),vocab*4);
            std::memcpy(gpu.data(),data+logits_at+j*token_stride,vocab*4);
            Diff diff;
            for (u32 i=0; i<vocab; ++i) diff.add(raw[i],gpu[i]);
            exact &= diff.report(40,"accepted_logits");
            if (!exact && step<32) {
                auto dir = step ? fixtures/std::to_string(step) : fixtures;
                for (auto& c : target_checks) {
                    if (c.key.starts_with("new_state") || c.key.starts_with("indexer_score")) continue;
                    auto path = dir/(c.key+".bin");
                    if (!fs::exists(path) || fs::file_size(path)!=4*c.n) continue;
                    read_file(path,raw.data(),c.n*4);
                    std::memcpy(gpu.data(),data+c.at+j*token_stride,c.n*4);
                    Diff trace;
                    for (u32 i=0; i<c.n; ++i) trace.add(raw[i],gpu[i]);
                    if (!trace.report(c.layer,c.key.c_str())) break;
                }
                return;
            }
        }
        auto last = r.offset+r.k-1;
        read_file(draft_dir.parent_path()/"hidden"/("h-"+std::to_string(last)+".bin"),raw.data(),8192*4);
        compare(40,"pending_h",raw.data(),pending,8192);
    }

    void speculate(const fs::path& ref, u32 steps, bool forced) {
        std::array<u32,64> expected;
        read_file(ref/"greedy.bin",expected.data(),sizeof expected);
        prepare_draft();
        // Scratch for draft intermediates never aliases a target hidden row.
        scratch = draft_start+(4u<<20);
        Pass verify[5], propose[5];
        for (u32 j=0; j<5; ++j) {
            batch = j+1;
            record();
            if (!timing && !j) target_checks = checks;
            verify[j] = capture_pass();
            draft(j);
            require(cursor<=scratch,"Draft exceeds scratch capacity");
            propose[j] = capture_pass();
        }
        for (u32 pass=0; pass<(forced?5u:timing?3u:1u); ++pass) {
            if (pass) {
                restore();
                prepare_draft();
            }
            std::vector<Round> rounds;
            rounds.reserve(steps);
            u32 previous = 1;
            auto begin_pass = Clock::now();
            for (u32 offset=0; offset<steps;) {
                auto start = Clock::now();
                u32 width = std::min(5u,steps-offset);
                Round r{offset,width,0};
                u32 n = tokens.size();
                require(n+std::max(width,4u)-1<=depth,"Short KV capacity");
                for (u32 j=0; j<5; ++j) put(position+j,n+j);
                put(committed,tokens.back());
                for (u32 j=1; j<previous; ++j) {
                    put(position+4+j,n-previous+j);
                    put(committed+j,tokens[n-1-previous+j]);
                }
                execute(propose[previous-1],r,r.draft_ms);
                for (u32 j=0; j<4; ++j) r.invalid += bits(proposals[j]+1);
                lookup_token();
                for (u32 j=1; j<width; ++j) {
                    u32 id = bits(proposals[j-1]);
                    if (forced && !offset) {
                        if (j<=pass) id = expected[j-1];
                        if (j==pass+1) id = (expected[j-1]+1)%vocab;
                    }
                    require(id<vocab,"Invalid draft ID");
                    put(committed+j,id);
                    tokens.push_back(id);
                    lookup_token(j);
                }
                execute(verify[width-1],r,r.verify_ms);
                r.k = bits(accepted);
                require(r.k>=1 && r.k<=width,"Invalid acceptance count");
                if (forced && !offset) require(r.k==pass+1,"Forced depth mismatch");
                tokens.resize(n);
                for (u32 j=0; j<width; ++j) {
                    r.invalid += bits(winner_at+j*token_stride+2);
                    if (j<r.k) {
                        r.output[j] = bits(winner_at+j*token_stride+1);
                        tokens.push_back(r.output[j]);
                    }
                }
                u32 fills[44];
                std::memcpy(fills,data+counts,sizeof fills);
                for (u32 l=0; l<44; ++l) {
                    require(fills[l]<=(l<40?width:1)*8,"Invalid route count");
                    r.misses += fills[l];
                    r.bytes += fills[l]*strides[std::min(l,40u)];
                }
                previous = r.k;
                offset += r.k;
                r.wall = elapsed(start);
                rounds.push_back(r);
                if (!timing) {
                    verify_round(ref,r);
                    if (!exact) break;
                }
            }
            double wall = elapsed(begin_pass);
            u32 hist[5]{}, emitted = 0;
            for (auto& r : rounds) {
                ++hist[r.k-1];
                emitted += r.k;
                std::printf("pass=%u offset=%u B=%u k=%u non_finite=%u misses=%u dma_bytes=%u ms=%.6f",
                            pass,r.offset,r.width,r.k,r.invalid,r.misses,r.bytes,r.wall);
                if (queries) std::printf(" draft=%.6f verify=%.6f fill=%.6f residual=%.6f",
                                          r.draft_ms,r.verify_ms,r.fill_ms,r.wall-r.draft_ms-r.verify_ms-r.fill_ms);
                exact &= !r.invalid;
                for (u32 j=0; j<r.k; ++j) {
                    std::printf(" id=%u",r.output[j]);
                    exact &= r.output[j]==expected[r.offset+j];
                }
                std::puts("");
            }
            exact &= emitted==steps;
            std::printf("run=%u emitted=%u rounds=%zu accepted_mean=%.4f depths=%u,%u,%u,%u,%u exact=%d",
                        pass,emitted,rounds.size(),double(emitted)/rounds.size(),
                        hist[0],hist[1],hist[2],hist[3],hist[4],exact);
            if (timing) std::printf(" wall_ms=%.6f tok_s=%.4f",wall,1000*emitted/wall);
            std::puts("");
            if (!exact) return;
        }
    }

    void verify_checkpoint() {
        u32 n = tokens.size()-1;
        for (auto& r : checks) {
            bool score = r.key.starts_with("indexer_score-");
            if (!score && !r.key.starts_with("kqv_out-") && !r.key.starts_with("l_last-")) continue;
            u32 count = score ? n/4 : r.n;
            std::vector<float> raw(count);
            std::ifstream input(fixtures/(r.key+".bin"),std::ios::binary);
            require(bool(input.read(reinterpret_cast<char*>(raw.data()),count*4)),"Missing checkpoint tensor");
            compare(r.layer,r.key,raw.data(),r.at,count);
            if (score) verify_kv(r.layer,n);
        }
    }

    void greedy(const fs::path& reference, u32 steps, u32 repeats) {
        std::vector<u32> expected(steps);
        std::ifstream file(reference/"greedy.bin",std::ios::binary);
        require(bool(file.read(reinterpret_cast<char*>(expected.data()),steps*4)),"Missing greedy IDs");
        record();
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
                if (queries) profile(pass,i,ms,labels);
                std::fflush(stdout);
                if (!timing && i==0) {
                    if (checkpoint) verify_checkpoint();
                    else verify();
                }
                if (!timing && (i>0 || checkpoint)) {
                    std::vector<float> raw(vocab);
                    auto name = i ? "logits-"+std::to_string(i)+".bin" : "logits.bin";
                    read_file(reference/name,raw.data(),vocab*4);
                    Diff d;
                    std::vector<float> computed(vocab);
                    std::memcpy(computed.data(),data+logits_at,vocab*4);
                    for (u32 j=0; j<vocab; ++j) d.add(raw[j],computed[j]);
                    if (!d.report(40,"greedy_logits")) {
                        exact = false;
                        if (!fs::exists(fixtures/std::to_string(i))) return;
                        fixtures /= std::to_string(i);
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
    if (argc>=2 && std::string(argv[1])=="prefill") {
        Prefill options(argc-3,argv+3,Runner::max_depth,vocab);
        u32 rows = (u32(options.ids.size())+3)&~3u;
        Slice runner(argv[2],{},true,options.timed,false,{},rows,
                     std::min(options.chunk,u32(options.ids.size())));
        runner.prefill(options);
        return runner.exact ? 0 : 1;
    }
    if (argc>=5 && argc<=6) {
        std::string mode(argv[1]);
        if (mode=="mtp" || mode=="rollback" || mode=="mtp-bench") {
            bool timed = mode=="mtp-bench";
            require(argc==5 || (timed && std::string(argv[5])=="--profile"),"Expected --profile");
            u32 steps = std::stoul(argv[4]);
            require(steps>=(mode=="rollback"?6u:1u) && steps<=64,"Invalid emission budget");
            fs::path base(argv[2]);
            Slice runner(base,base/"trace",true,timed,false,argv[3]);
            if (argc==6) runner.enable_profile(false);
            runner.speculate(base/"greedy",steps,mode=="rollback");
            return runner.exact ? 0 : 1;
        }
    }
    if (argc==4 && std::string(argv[1])=="draft") {
        Slice runner(argv[2],fs::path(argv[2])/"trace",true,false,false,argv[3]);
        runner.check_draft();
        return runner.exact ? 0 : 1;
    }
    if ((argc==6 || (argc==7 && (std::string(argv[6])=="--profile" ||
                                 std::string(argv[6])=="--dispatch-profile"))) &&
        (std::string(argv[1])=="greedy" || std::string(argv[1])=="evict" || std::string(argv[1])=="bench")) {
        bool timed = std::string(argv[1])=="bench";
        auto steps = std::stoul(argv[5]);
        require(steps>0 && steps<=256,"Expected 1 to 256 greedy steps");
        auto bytes = fs::file_size(fs::path(argv[3])/"tokens.bin");
        require(bytes>=5*4 && bytes%4==0 && bytes/4-1+steps<=Runner::max_depth,"Bad prompt extent");
        u32 rows = bytes/4-1+steps;
        bool legacy = bytes==14*4 && rows<=Runner::short_depth &&
                      fs::exists(fs::path(argv[3])/"conv_input-0.bin");
        if (legacy) rows = Runner::short_depth;
        std::printf("prompt=%zu capacity=%u host_kv_bytes=%u\n",size_t(bytes/4-1),rows,
                    Runner::history_bytes(rows,10));
        Slice runner(argv[2],argv[3],true,timed,std::string(argv[1])=="evict",{},
                     legacy ? 0 : rows);
        if (argc==7) runner.enable_profile(std::string(argv[6])=="--dispatch-profile");
        runner.greedy(argv[4],steps,timed ? 3 : legacy ? 1 : 2);
        for (auto& [label,ms] : runner.kernel_ms)
            std::printf("kernel_ms %s %.6f\n",label.c_str(),ms);
        return runner.exact ? 0 : 1;
    }
    if (argc==4 && std::string(argv[1])=="full") {
        Slice runner(argv[2],argv[3],true);
        runner.decode();
        return runner.exact ? 0 : 1;
    }
    require(argc == 4, "Usage: rdna-infer prefill slabs tokens [options], projection|decode|full slabs fixtures, "
                       "greedy|evict|bench slabs fixtures reference steps [--profile|--dispatch-profile], "
                       "draft slabs sidecar, or mtp|rollback|mtp-bench slabs sidecar steps [--profile]");
    fs::path root(argv[2]);
    if (std::string(argv[1])=="decode") {
        Slice runner(root,argv[3]);
        runner.decode();
        return runner.exact ? 0 : 1;
    }
    require(std::string(argv[1]) == "projection" && fs::file_size(root/"output.slab") == 417177600,
            "Expected Q6_K output projection");
    Runner runner(argv[3], root/"output.slab");
    runner.projection();
    return runner.exact ? 0 : 1;
}
