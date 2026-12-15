#pragma once

#include "diff.hpp"
#include <charconv>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

namespace fs = std::filesystem;

struct Lookup {
    std::array<uint64_t,3> multipliers;
    std::array<uint64_t,16> head_sizes, head_offsets;

    template<class Copy>
    void rows(const std::vector<u32>& ids, u32 pos, Copy copy) const {
        uint64_t hash = ids[pos]*multipliers[0];
        bool cut = false;
        for (u32 j=1; j<=2; ++j) {
            u32 token = pos>=j ? ids[pos-j] : 248044;
            cut |= token==248044;
            hash ^= (cut ? 248044u : token)*multipliers[j];
            for (u32 h=8*(j-1); h<8*j; ++h) {
                require(head_sizes[h],"Empty lookup head");
                copy(h,head_offsets[h]+hash%head_sizes[h]);
            }
        }
    }
};

struct PromptSlab {
    int fd;
    size_t bytes;
    const uint8_t* data;
    explicit PromptSlab(const fs::path& path) : fd(open(path.c_str(),O_RDONLY|O_CLOEXEC)), bytes(fs::file_size(path)) {
        require(fd>=0,"Missing input slab");
        void* p = mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);
        require(p!=MAP_FAILED,"Cannot map input slab");
        madvise(p,bytes,MADV_RANDOM);
        data = static_cast<const uint8_t*>(p);
    }
    PromptSlab(const PromptSlab&) = delete;
    PromptSlab& operator=(const PromptSlab&) = delete;
    ~PromptSlab() {
        munmap(const_cast<uint8_t*>(data),bytes);
        close(fd);
    }
    template<size_t Width>
    void copy(uint8_t* dst, uint64_t row) const {
        require(row<bytes/Width,"Invalid input row");
        std::memcpy(dst,data+row*Width,Width);
    }
};

struct PromptInputs {
    PromptSlab lookup, embedding;
    std::vector<uint8_t> staging;
    PromptInputs(const fs::path& root, u32 chunk)
        : lookup(root/"lookup.slab"), embedding(root/"embedding.slab"), staging(chunk*(2176+4096)) {}

    void gather(const Lookup& heads, const std::vector<u32>& ids, u32 first, u32 end) {
        rusage before{}, after{};
        getrusage(RUSAGE_THREAD,&before);
        for (u32 i=first; i<end; ++i) {
            heads.rows(ids,i,[&](u32 h, uint64_t row) {
                lookup.copy<136>(staging.data()+(i-first)*2176+h*136,row);
            });
            embedding.copy<4096>(staging.data()+(end-first)*2176+(i-first)*4096,ids[i]);
            // On a cold mapping queue independent reads instead of faulting in series.
            if (i==first && getrusage(RUSAGE_THREAD,&after)==0 && after.ru_majflt>before.ru_majflt) {
                for (u32 j=i+1; j<end; ++j) {
                    heads.rows(ids,j,[&](u32, uint64_t row) {
                        posix_fadvise(lookup.fd,row*136,136,POSIX_FADV_WILLNEED);
                    });
                    posix_fadvise(embedding.fd,ids[j]*4096ull,4096,POSIX_FADV_WILLNEED);
                }
            }
        }
    }
};

struct Prefill {
    fs::path save, load, compare, logits;
    std::vector<u32> ids;
    enum Math : uint8_t { Decode, Narrow, Wide };
    std::vector<Math> math;
    u32 chunk = 128, limit = 0, split = 0;
    bool profile = false, timed = false;

    Prefill(int argc, char** argv, u32 depth, u32 vocab) {
        require(argc>=1,"Usage: prefill slabs tokens.bin|tokens.txt|tokens.json [--chunk N] [--max-tokens N] "
                "[--save-ckpt dir [--save-at N]] [--load-ckpt dir] [--compare-ckpt dir] "
                "[--logits file] [--profile] [--timed] [--decode-math]");
        bool serial = false;
        for (int i=1; i<argc; ++i) {
            std::string option = argv[i];
            if (option=="--decode-math") { serial = true; continue; }
            if (option=="--timed") { timed = true; continue; }
            if (option=="--profile") { profile = true; continue; }
            require(++i<argc && argv[i][0],"Missing prefill option value");
            auto number = [&]() {
                u32 n = 0;
                auto end = argv[i]+std::strlen(argv[i]);
                auto parsed = std::from_chars(argv[i],end,n);
                require(parsed.ptr==end && parsed.ec==std::errc{} && n>0,"Expected a positive integer");
                return n;
            };
            if (option=="--chunk") chunk = number();
            else if (option=="--max-tokens") limit = number();
            else if (option=="--save-at") split = number();
            else if (option=="--save-ckpt") save = argv[i];
            else if (option=="--load-ckpt") load = argv[i];
            else if (option=="--compare-ckpt") compare = argv[i];
            else if (option=="--logits") logits = argv[i];
            else require(false,"Unknown prefill option");
        }
        require(chunk<=1024 && limit<=depth,"Chunk exceeds 1024 or prompt exceeds capacity");
        fs::path path(argv[0]);
        std::ifstream in(path,std::ios::binary);
        require(bool(in),"Missing token file");
        // Swift selects arithmetic by logical batch width, independent of GPU chunking.
        auto close_batch = [&] {
            size_t width = ids.size()-math.size();
            math.resize(ids.size(),serial || width==1 ? Decode : width<=8 ? Narrow : Wide);
        };
        if (path.extension()==".txt" || path.extension()==".json") {
            bool json = path.extension()==".json";
            char sep;
            if (json) require((in>>sep) && sep=='[',"Expected token array");
            do {
                u32 id;
                require((in>>id) && id<vocab && ids.size()<=depth,"Invalid token ID or count");
                ids.push_back(id);
                if (json) {
                    require((in>>sep) && (sep==',' || sep==']'),"Invalid token array");
                    if (sep==']') break;
                } else {
                    while (in.peek()==' ' || in.peek()=='\t' || in.peek()=='\r') in.get();
                    if (in.peek()=='\n') close_batch();
                    if ((in>>std::ws).eof()) break;
                }
            } while (true);
            require((in>>std::ws).eof(),"Trailing token data");
        } else {
            auto bytes = fs::file_size(path);
            require(bytes%4==0 && bytes/4<=depth+1,"Bad binary token extent");
            ids.resize(bytes/4);
            require(bool(in.read(reinterpret_cast<char*>(ids.data()),bytes)),"Short token file");
        }
        close_batch();
        if (limit) {
            require(limit<=ids.size(),"Token file shorter than --max-tokens");
            ids.resize(limit);
            math.resize(limit);
        }
        require(!ids.empty() && ids.size()<=depth && *std::max_element(ids.begin(),ids.end())<vocab,
                "Empty prompt or invalid token IDs");
        require(!split || (!save.empty() && split<=ids.size()),"Bad --save-at or missing --save-ckpt");
        if (!save.empty() && !split) split = ids.size();
        if (!save.empty()) require(!fs::exists(save) || (fs::is_directory(save) && fs::is_empty(save)),
                                   "Save checkpoint needs a new or empty directory");
        if (!logits.empty()) require(!fs::exists(logits),"Logits file already exists");
    }
};

inline void write_binary(const fs::path& path, const void* src, size_t bytes) {
    std::ofstream out(path,std::ios::binary);
    out.write(static_cast<const char*>(src),bytes);
    out.close();
    require(out.good(),"Checkpoint or logits write failed");
}

// Native files omit the first decode row present in Swift captures.
struct PromptState {
    enum Action { Save, Load, Compare };
    fs::path dir;
    Action action;
    u32 n;
    bool swift, has_logits;
    size_t differences = 0, invalid = 0, kv_diffs = 0;

    PromptState(fs::path path, Action mode, const Prefill& input, u32 count, bool final)
        : dir(path), action(mode), n(count), swift(false), has_logits(final) {
        const auto& ids = input.ids;
        auto file = dir/"prefill.bin";
        if (action==Save) {
            fs::create_directories(dir);
            require(fs::is_empty(dir),"Checkpoint directory is not empty");
            write_binary(dir/"tokens.bin",ids.data(),n*4);
            write_binary(dir/"math.bin",input.math.data(),n);
            return;
        }
        swift = !fs::exists(file);
        if (swift) {
            require(action==Compare,"Restore requires a native prefill checkpoint");
            has_logits = true;
        } else {
            u32 header[4];
            read_file(file,header,sizeof header);
            require(header[0]==0x31465052 && (header[1]==1 || header[1]==2) && header[2] && header[2]<=ids.size() &&
                    header[3]<=1,"Bad prefill checkpoint");
            if (action==Load) n = header[2];
            else require(n==header[2],"Comparison prompt length differs");
            has_logits = header[3];
            std::vector<Prefill::Math> math(n,Prefill::Decode);
            if (header[1]==2) read_file(dir/"math.bin",math.data(),n);
            require(std::equal(math.begin(),math.end(),input.math.begin()),"Checkpoint batch arithmetic differs");
        }
        std::vector<u32> saved(n+swift);
        read_file(dir/"tokens.bin",saved.data(),saved.size()*4);
        require(std::equal(saved.begin(),saved.begin()+n,ids.begin()),"Checkpoint token prefix differs");
    }

    void tensor(u32 layer, const std::string& key, float* value, u32 size) {
        if (!size) return;
        auto file = dir/(key+".bin");
        if (action==Save) write_binary(file,value,size*4);
        else if (action==Load) read_file(file,value,size*4);
        else {
            std::vector<float> ref(size), actual(size);
            if (swift && (key.starts_with("indexer_k-") || key.starts_with("prompt_indexer_k_raw-"))) {
                std::ifstream in(file,std::ios::binary);
                if (key.starts_with("prompt_")) in.seekg(-std::streamoff(size)*4,std::ios::end);
                require(bool(in.read(reinterpret_cast<char*>(ref.data()),size*4)),"Missing index keys");
            } else read_file(file,ref.data(),size*4);
            std::memcpy(actual.data(),value,size*4);
            Diff diff;
            for (u32 j=0; j<size; ++j) diff.add(ref[j],actual[j]);
            diff.report(layer,key.c_str());
            differences += diff.mismatches;
            invalid += diff.nonfinite;
        }
    }

    void cache(u32 layer, const std::string& key, uint8_t* plane, u32 capacity) {
        auto file = dir/(key+"-"+std::to_string(layer)+".bin");
        size_t bytes = n*272;
        std::vector<uint8_t> packed(2*(n+swift)*272);
        if (action!=Save) read_file(file,packed.data(),packed.size());
        for (u32 head=0; head<2; ++head) {
            auto* src = plane+head*capacity*272;
            auto* dst = packed.data()+head*(n+swift)*272;
            if (action==Save) std::memcpy(dst,src,bytes);
            else if (action==Load) std::memcpy(src,dst,bytes);
            else if (std::memcmp(src,dst,bytes))
                for (u32 j=0; j<bytes; ++j) kv_diffs += src[j]!=dst[j];
        }
        if (action==Save) write_binary(file,packed.data(),packed.size());
    }

    bool finish() const {
        if (action==Save) {
            const u32 header[] = {0x31465052,2,n,has_logits};
            write_binary(dir/"prefill.bin",header,sizeof header);
        }
        if (action==Compare)
            std::printf("ckpt_tokens=%u ckpt_bit_diffs=%zu kv_byte_diffs=%zu ckpt_non_finite=%zu "
                        "compared_logits=%d exact=%d\n",n,differences,kv_diffs,invalid,has_logits,
                        !differences && !kv_diffs && !invalid);
        return !differences && !kv_diffs && !invalid;
    }
};
