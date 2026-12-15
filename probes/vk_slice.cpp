#include "vk_compute.hpp"
#include "diff.hpp"
#include <chrono>
#include <map>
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

    void* map(Buffer buf) {
        void* p;
        VK_CHECK(vkMapMemory(device, buf.memory, 0, buf.size, 0, &p));
        return p;
    }

    Runner(const fs::path& dir, const fs::path& slab, u32 extra = 0, void* kv = nullptr)
        : fixtures(dir) {
        const auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | coherent;
        weights = allocate(fs::file_size(slab) + extra, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT, local);
        read_file(slab, map(weights), fs::file_size(slab));
        vkUnmapMemory(device, weights.memory);
        vectors = allocate(16 << 20, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, local);
        data = static_cast<float*>(map(vectors));
        if (kv)
            history = allocate(16384, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, coherent, kv);
        bind_buffers(sizeof(Args), history);
    }

    Buffer history{};
    ~Runner() {
        for (auto& entry : kernels)
            vkDestroyPipeline(device, entry.second, nullptr);
        vkUnmapMemory(device, vectors.memory);
        if (history.handle) release(history);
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
            cmd = begin();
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

    void submit() {
        if (preparing) return;
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        VK_CHECK(vkEndCommandBuffer(cmd));
        if (pending) {
            VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            VkSubmitInfo info{};
            info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            info.waitSemaphoreCount = info.commandBufferCount = 1;
            info.pWaitSemaphores = &copied;
            info.pWaitDstStageMask = &stage;
            info.pCommandBuffers = &cmd;
            VK_CHECK(vkQueueSubmit(compute, 1, &info, VK_NULL_HANDLE));
            VK_CHECK(vkQueueWaitIdle(compute));
            pending = false;
        } else run(cmd);
        vkFreeCommandBuffers(device, pool, 1, &cmd);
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
    static constexpr u32 slot_bytes = 1 << 20, capacity = 32;
    struct Slot { u32 key = UINT32_MAX, age = 0; };
    struct Record { u32 layer, at, n; std::string key; };
    struct Entry { u32 offset, size, stride; };
    std::map<std::string, Entry> index;
    std::vector<Record> checks;
    std::array<Slot,capacity> slots{};
    std::array<Buffer,4> sources{};
    std::array<std::unique_ptr<uint8_t,decltype(&std::free)>,4> banks{
        {{nullptr,std::free},{nullptr,std::free},{nullptr,std::free},{nullptr,std::free}}};
    u32 layer = 0, cursor = 0, clock = 0, misses = 0, bytes = 0;
    u32 dense_size, initial, ple_history, pools, scratch;
    u32 recurrent[3], history_at[3], routes[4], selected;
    std::array<u32,14> tokens;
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
        return "blk."+std::to_string(layer)+"."+key;
    }
    u32 weight(const std::string& key) const {
        return index.at(name(key)).offset;
    }

    Slice(const fs::path& root, const fs::path& dir, uint8_t* history_ptr)
        : Runner(dir,root/"dense.slab",4096+capacity*slot_bytes,history_ptr),
          dense_size(fs::file_size(root/"dense.slab")), lookup(root/"lookup.slab",std::ios::binary),
          kv(history_ptr) {
        dense = static_cast<uint8_t*>(map(weights));
        std::ifstream manifest(root/"slice.tsv");
        std::string key, slab, hash;
        uint64_t offset, size, count, stride;
        while (manifest >> key >> slab >> offset >> size >> count >> stride >> hash) {
            if (slab == "lookup" || slab == "output") continue;
            require(offset+size <= stride && stride <= (slab=="dense" ? dense_size : slot_bytes) &&
                    count == (slab=="dense" ? 1u : 256u), "Invalid slab range");
            require(index.emplace(key,Entry{u32(offset),u32(size),u32(stride)}).second,"Duplicate tensor");
        }
        require(manifest.eof() && lookup, "Missing or malformed slice index");
        VkSemaphoreCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VK_CHECK(vkCreateSemaphore(device,&si,nullptr,&copied));
        for (layer = 0; layer < 4; ++layer) {
            auto path = root/("bank"+std::to_string(layer)+".slab");
            size_t length = fs::file_size(path);
            require(length == index.at(name("ffn_gate_exps.weight")).stride*256 && length%4096==0,
                    "Invalid expert bank");
            banks[layer].reset(static_cast<uint8_t*>(std::aligned_alloc(4096,length)));
            require(bool(banks[layer]),"Cannot allocate bank");
            read_file(path,banks[layer].get(),length);
            sources[layer] = allocate(length,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,coherent,banks[layer].get());
        }
        initial = input("hc_init",8192);
        ple_history = input("conv_state_at-1",9*8192);
        for (u32 l = 0; l < 3; ++l) {
            auto suffix = "-"+std::to_string(l);
            history_at[l] = input("conv_state_at"+suffix+(l==1?".2":""),3*8192);
            recurrent[l] = input("state_predelta"+suffix,32*128*128);
        }
        read_file(fixtures/"tokens.bin",tokens.data(),sizeof tokens);
        // Only complete pools and prior KV cells are inputs. Position 13 is recomputed.
        pools = alloc(3*128);
        std::ifstream keys(fixtures/"indexer_k-3.bin",std::ios::binary);
        require(bool(keys.read(reinterpret_cast<char*>(data+pools),3*128*4)),"Missing index pools");
        for (u32 k = 0; k < 2; ++k) {
            std::ifstream file(fixtures/(k?"cache_v-3.bin":"cache_k-3.bin"),std::ios::binary);
            for (u32 head = 0; head < 2; ++head) {
                file.seekg(head*14*272);
                require(bool(file.read(reinterpret_cast<char*>(kv+(k*2+head)*14*272),13*272)),
                        "Short KV history");
            }
        }
        scratch = cursor;
    }

    ~Slice() {
        VK_CHECK(vkDeviceWaitIdle(device));
        vkUnmapMemory(device,weights.memory);
        for (auto buf : sources) release(buf);
        vkDestroySemaphore(device,copied,nullptr);
    }

    void note(const std::string& key, u32 at, u32 n, bool second = false) {
        if (!preparing) return;
        auto file = key == "ple_embd" ? key : key+"-"+std::to_string(layer)+(second?".2":"");
        checks.push_back({layer,at,n,file});
    }

    u32 matrix(const std::string& key, u32 type, u32 x, u32 width, u32 rows) {
        const auto& t = index.at(name(key+".weight"));
        u32 block = type == 0 ? 1024 : type == 30 ? 512 : type == 8 ? 272 :
                    type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : 136;
        require(t.size == width/256*rows*block,"Wrong matrix shape");
        if (type == 13) {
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
        auto apply = [&](u32 op, u32 n, u32 src, u32 width, u32 other = 0) {
            u32 out = alloc(n);
            const auto theta = std::bit_cast<u32>(std::pow(1e7f,-2.0f/64));
            dispatch("qsa",op,{out,src,other,0,width,theta},op==1 ? n : n/64);
            return out;
        };
        auto rope = [&](u32 src, const std::string& field, u32 width, u32 rows, u32 stride) {
            u32 y = norm(src,weight(field+"_norm.weight"),width,rows,stride,0);
            return apply(0,width*rows,y,width);
        };
        u32 raw = matrix("indexer.k_proj",30,x,2048,128);
        note("indexer_k_raw",raw,128);
        u32 iq = matrix("indexer.q_proj",30,x,2048,512);
        iq = rope(iq,"indexer.q",128,4,128);
        note("indexer_q",iq,512);
        u32 scores = alloc(3);
        dispatch("qsa",2,{scores,iq,pools},3);
        note("indexer_score",scores,3);
        selected = alloc(14);
        dispatch("qsa",3,{selected,scores},1);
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
        dispatch("qsa",4,{0,k,val},1);
        u32 gathered = apply(5,14*1024,selected,0);
        u32 out = alloc(4096);
        dispatch("qsa",6,{out,q,gathered},16);
        note("kqv_out",out,4096);
        u32 pre = apply(1,4096,out,64);
        note("attn_pregate",pre,4096);
        u32 gated = apply(7,4096,pre,0,full);
        note("attn_gated",gated,4096);
        u32 result = matrix("attn_output",13,gated,4096,2048);
        note("attn_output",result,2048);
        return result;
    }

    Args stream(u32 ids) {
        Args args{};
        if (preparing) return args;
        const u32 stride = index.at(name("ffn_gate_exps.weight")).stride;
        std::array<VkBufferCopy,8> copies{};
        u32 count = 0;
        for (u32 i = 0; i < 8; ++i) {
            u32 id = std::bit_cast<u32>(data[ids+i]);
            require(id < 256,"Invalid late route");
            u32 key = layer*256+id;
            auto hit = std::find_if(slots.begin(),slots.end(),[&](Slot s){return s.key==key;});
            bool miss = hit==slots.end();
            if (miss) {
                hit = std::min_element(slots.begin(),slots.end(),[](Slot a,Slot b){return a.age<b.age;});
                hit->key = key;
            }
            hit->age = ++clock;
            u32 dest = dense_size+4096+slot_bytes*(hit-slots.begin());
            args[12+i] = dest;
            if (miss) copies[count++] = {id*stride,dest,stride};
        }
        if (count) {
            misses += count;
            bytes += count*stride;
            dma = begin();
            vkCmdCopyBuffer(dma,sources[layer].handle,weights.handle,count,copies.data());
            VK_CHECK(vkEndCommandBuffer(dma));
            VkSubmitInfo info{};
            info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            info.commandBufferCount = info.signalSemaphoreCount = 1;
            info.pCommandBuffers = &dma;
            info.pSignalSemaphores = &copied;
            VK_CHECK(vkQueueSubmit(transfer,1,&info,VK_NULL_HANDLE));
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
        submit();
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
            Format fmt = down ? out[layer] : in[layer];
            u32 rows = down?2048:512;
            args[0] = alloc(rows*8);
            args[1] = src;
            args[2] = t.offset;
            args[3] = index.at(fmt.grid).offset;
            args[4] = down?512:2048;
            args[5] = rows;
            args[6] = t.size/4096;
            dispatch("routed",fmt.type,args,rows*8,down);
            note("ffn_moe_"+plane,args[0],rows*8);
            return args[0];
        };
        u32 packed = quantize(x,8);
        u32 g = expert("gate",packed,false);
        u32 u = expert("up",packed,false);
        u32 h = alloc(4096);
        dispatch("routed",1,{h,g,u},128);
        note("ffn_moe_swiglu",h,4096);
        u32 down = expert("down",quantize(h,16),true);
        u32 terms = alloc(16384);
        u32 sum = element(12,2048,down,ids+8,terms);
        note("ffn_moe_weighted",terms,16384);
        note("ffn_moe_out",sum,2048);
        u32 result = element(13,2048,sum,shared);
        note("ffn_out",result,2048);
        return result;
    }

    void step() {
        cursor = scratch;
        u32 residual = initial;
        for (layer=0; layer<4; ++layer) {
            if (layer==1) residual = ple(residual);
            auto [x,inject] = mixer(residual,false);
            u32 attn = layer==3 ? qsa(x) : gdn(x);
            residual = element(2,8192,residual,attn,inject);
            note("hc_combine",residual,8192);
            auto [y,scatter] = mixer(residual,true);
            u32 result = ffn(y);
            residual = element(2,8192,residual,result,scatter);
            note("l_last",residual,8192);
            submit();
            if (dma) {
                VK_CHECK(vkQueueWaitIdle(transfer));
                vkFreeCommandBuffers(device,pool,1,&dma);
                dma = VK_NULL_HANDLE;
            }
        }
    }

    void verify() {
        for (u32 l=0; l<3; ++l) {
            std::vector<float> window(4*8192);
            read_file(fixtures/("conv_input-"+std::to_string(l)+".bin"),window.data(),window.size()*4);
            Diff history_diff;
            for (u32 j=0; j<8192; ++j)
                for (u32 t=0; t<3; ++t)
                    history_diff.add(window[4*j+t+1],data[history_at[l]+3*j+t]);
            exact &= history_diff.report(l,"conv_history_out");
        }
        for (auto& r : checks) {
            std::vector<float> ref(r.key=="indexer_score-3" ? 64 : r.n);
            read_file(fixtures/(r.key+".bin"),ref.data(),ref.size()*4);
            compare(r.layer,r.key,ref.data(),r.at,r.n);
        }
        for (u32 l = 0; l < 4; ++l) {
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
        int32_t rows[512];
        read_file(fixtures/"indexer_sel_rows-3.bin",rows,sizeof rows);
        u32 n = 0, row_diffs = 0;
        for (auto row : rows) if (row>=0) {
            require(n<14,"Unexpected selection length");
            row_diffs += row != std::bit_cast<int32_t>(data[selected+n]);
            ++n;
        }
        require(n==14,"Short selection");
        u32 mismatch = 0;
        for (u32 kind=0; kind<2; ++kind) {
            uint8_t expected[14*544];
            read_file(fixtures/(kind?"cache_v-3.bin":"cache_k-3.bin"),expected,sizeof expected);
            for (u32 i=0; i<sizeof expected; ++i) mismatch += expected[i]!=kv[kind*sizeof expected+i];
        }
        exact &= !mismatch && !row_diffs;
        std::printf("selected=%u row_diffs=%u kv_byte_diffs=%u\n",n,row_diffs,mismatch);
    }

    void decode() {
        preparing = true;
        step();
        preparing = false;
        auto start = std::chrono::steady_clock::now();
        step();
        double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        verify();
        std::printf("step_ms=%.6f misses=%u dma_bytes=%u exact=%d\n",ms,misses,bytes,exact);
    }
};

int main(int argc, char** argv) {
    require(argc == 4, "Usage: vk_slice projection|decode slab_dir fixture_dir");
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
