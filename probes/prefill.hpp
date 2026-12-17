#pragma once

#include "diff.hpp"
#include <charconv>
#include <fcntl.h>
#include <optional>
#include <string>
#include <sys/mman.h>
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
    struct Request {
        uint64_t row;
        u32 dst;
    };
    void prefetch(std::vector<Request>& requests, size_t width) const {
        std::sort(requests.begin(),requests.end(),[](auto a, auto b) { return a.row<b.row; });
        const uint64_t page = getpagesize();
        uint64_t first = 0, end = 0;
        for (auto request : requests) {
            require(request.row<bytes/width,"Invalid input row");
            uint64_t at = request.row*width;
            if (!end || at/page > (end-1)/page+1) {
                if (end) posix_fadvise(fd,first,end-first,POSIX_FADV_WILLNEED);
                first = at;
            }
            end = at+width;
        }
        if (end) posix_fadvise(fd,first,end-first,POSIX_FADV_WILLNEED);
    }
    void scatter(uint8_t* out, const std::vector<Request>& requests, size_t width) const {
        uint64_t previous = UINT64_MAX;
        const uint8_t* src = nullptr;
        for (auto [row,dst] : requests) {
            if (row!=previous) src = data+row*width;
            std::memcpy(out+dst,src,width);
            src = out+dst;
            previous = row;
        }
    }
    template<size_t Width>
    void prefetch(std::vector<Request>& requests) const { prefetch(requests, Width); }
    template<size_t Width>
    void scatter(uint8_t* out, const std::vector<Request>& requests) const { scatter(out, requests, Width); }
};

struct PromptInputs {
    std::optional<PromptSlab> lookup;
    PromptSlab embedding;
    u32 embd_bytes;
    std::array<std::vector<uint8_t>,2> staging;
    PromptInputs(const fs::path& root, u32 chunk, bool has_lookup = true, u32 embd_row_bytes = 4096)
        : embedding(root/"embedding.slab"), embd_bytes(embd_row_bytes) {
        if (has_lookup) lookup.emplace(root/"lookup.slab");
        for (auto& buffer : staging) buffer.resize(chunk*(embd_bytes + (has_lookup ? 2176 : 0)));
    }

    void gather(const Lookup& heads, const std::vector<u32>& ids, u32 first, u32 end, u32 slot) {
        std::vector<PromptSlab::Request> rows, tokens;
        const u32 lookup_bytes = lookup ? (end-first)*2176 : 0;
        if (lookup) rows.reserve(16*(end-first));
        tokens.reserve(end-first);
        for (u32 i=first; i<end; ++i) {
            if (lookup) {
                heads.rows(ids,i,[&](u32 h, uint64_t row) {
                    rows.push_back({row,(i-first)*2176+h*136});
                });
            }
            tokens.push_back({ids[i],lookup_bytes+(i-first)*embd_bytes});
        }
        // Queue both files before touching a potentially cold mapped page.
        embedding.prefetch(tokens, embd_bytes);
        if (lookup) lookup->prefetch<136>(rows);
        auto* out = staging[slot].data();
        embedding.scatter(out, tokens, embd_bytes);
        if (lookup) lookup->scatter<136>(out,rows);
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
