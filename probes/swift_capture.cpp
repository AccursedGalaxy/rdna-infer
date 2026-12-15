#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

static void write_bytes(const fs::path& path, const void* data, size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char*>(data), bytes);
    out.close();
    check(out.good(), "Cannot write fixture");
}

struct Capture {
    fs::path dir;
    std::string mode;
    std::ofstream manifest;
    std::map<std::string, int> counts;
    int positions = 0;
    bool got_kv = false;
    int attention = 0;
    ggml_tensor* routes = nullptr;

    Capture(fs::path path, std::string kind) : dir(path), mode(kind) {
        check(fs::create_directory(dir), "Need a new capture directory");
        manifest.open(dir / "tensors.tsv");
    }

    // Write logical rows in ne[0]-fastest order, excluding all padding and unused KV cells.
    void save(std::string key, ggml_tensor* t, int rows = 0) {
        check(!key.empty() && key.find('/') == std::string::npos, "Invalid tensor name");
        int n = ++counts[key];
        if (n > 1)
            key += "." + std::to_string(n);
        auto ne1 = rows ? rows : t->ne[1];
        check(ne1 <= t->ne[1] && t->nb[0] == ggml_type_size(t->type), "Unsupported tensor stride");
        const size_t width = ggml_row_size(t->type, t->ne[0]);
        size_t bytes = width + (ne1-1)*t->nb[1] + (t->ne[2]-1)*t->nb[2] + (t->ne[3]-1)*t->nb[3];
        check(bytes <= 16*1024*1024 && bytes <= ggml_nbytes(t), "Unexpected tensor extent");
        std::vector<char> src(bytes), packed;
        ggml_backend_tensor_get(t, src.data(), 0, bytes);
        packed.reserve(width * ne1 * t->ne[2] * t->ne[3]);
        for (int l = 0; l < t->ne[3]; ++l)
            for (int k = 0; k < t->ne[2]; ++k)
                for (int j = 0; j < ne1; ++j) {
                    const char* p = src.data() + l*t->nb[3] + k*t->nb[2] + j*t->nb[1];
                    packed.insert(packed.end(), p, p + width);
                }
        write_bytes(dir / (key + ".bin"), packed.data(), packed.size());
        auto* storage = t->view_src ? t->view_src : t;
        manifest << key << '\t' << ggml_type_name(t->type) << '\t' << t->ne[0] << '\t'
                 << ne1 << '\t' << t->ne[2] << '\t' << t->ne[3] << '\t' << ggml_op_name(t->op)
                 << '\t' << ggml_backend_buffer_name(storage->buffer) << std::endl;
        check(manifest.good(), "Cannot write tensor manifest");
    }

    static bool eval(ggml_tensor* t, bool ask, void* user) {
        auto& c = *static_cast<Capture*>(user);
        std::string name = t->name;
        const bool draft = c.mode == "mtp";
        const bool trunk = c.mode == "trunk" || draft;
        if (!c.positions) {
            if (!trunk || !name.starts_with("indexer_k_raw-")) return false;
            if (!ask) c.save("prompt_" + name,t);
            return true;
        }
        const bool flash = t->op == GGML_OP_FLASH_ATTN_EXT && (trunk || !c.got_kv);
        const bool group = name.ends_with("-0") || name.ends_with("-1") ||
                           name.ends_with("-2") || name.ends_with("-3");
        const bool boundary = name == "hc_init" || name == "l_last-36" ||
            name == "l_last-37" || name == "h_nextn" || name == "result_norm" ||
            name == "result_output" || (group && name.starts_with("l_last-"));
        // Keep fused chains intact. Read both router outputs after normalization.
        if (c.routes && t->op == GGML_OP_RESHAPE && t->src[0] &&
            std::string_view(t->src[0]->name).starts_with("ffn_moe_weights_norm-")) {
            if (!ask) {
                c.save(c.routes->name, c.routes);
                c.save(t->src[0]->name, t->src[0]);
                c.routes = nullptr;
            }
            return true;
        }
        auto dash = name.rfind('-');
        bool numbered = dash != std::string::npos && dash+1 < name.size() &&
                        name.find_first_not_of("0123456789",dash+1) == std::string::npos;
        const bool detail = (c.mode == "full" && (group || name.ends_with("-37"))) ||
            (trunk && (numbered || name == "hc_norm" || name == "hc_gate"));
        if (ask && detail) {
            if (name.starts_with("conv_output_raw-") || name.starts_with("norm-") ||
                name.starts_with("shared_expert_gate_sigmoid-") ||
                name.starts_with("Qcur_normed-") || name.starts_with("Kcur_normed-") ||
                name.starts_with("a_softplus-") || name.starts_with("gate_sigmoid-"))
                return false;
            if (name.starts_with("ffn_moe_topk-"))
                c.routes = t;
            if (name.starts_with("ffn_moe_probs-") || name.starts_with("ffn_moe_argsort-") ||
                name.starts_with("ffn_moe_topk-") || name.starts_with("ffn_moe_weights-") ||
                name.starts_with("ffn_moe_weights_"))
                return false;
        }
        if (ask)
            return boundary || detail || ((trunk || c.mode == "full") &&
                   (flash || name == "ple_embd" || name == "model.input_embed"));
        if (flash) {
            c.got_kv = true;
            auto suffix = "-" + std::to_string(draft ? 40 : 4*c.attention + 3);
            ++c.attention;
            c.save("cache_k"+suffix, t->src[1], c.positions);
            c.save("cache_v"+suffix, t->src[2], c.positions);
        }
        // The last three columns of the four-tap window are the new cache state.
        if (name.starts_with("conv_output_silu-")) {
            check(t->src[0]->op == GGML_OP_SSM_CONV, "Expected GDN convolution");
            c.save("conv_input" + name.substr(name.rfind('-')), t->src[0]->src[0]);
        }
        c.save(name, t);
        return true;
    }
};

int main(int argc, char** argv) {
    check(argc == 5 || (argc==6 && std::string(argv[4])=="trunk"),
          "Usage: swift_capture model.gguf lookup.gguf_file new_dir full|group|plain|trunk|greedy|mtp|hidden [steps]");
    check(std::getenv("SAFE_GPU_RUN_ACTIVE"), "Use scripts/safe_gpu_run.sh");
    Capture capture(argv[3], argv[4]);
    check(capture.mode == "plain" || capture.mode == "group" || capture.mode == "full" ||
          capture.mode == "trunk" || capture.mode == "greedy" || capture.mode == "mtp" ||
          capture.mode == "hidden", "Bad mode");
    setenv("VK_QSA_HISTORY", "1", 1);
    llama_backend_init();
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name("Vulkan0"), nullptr};
    check(devices[0], "Vulkan0 unavailable");
    llama_model_tensor_buft_override overrides[] = {
        {R"(blk\.([0-9]|1[01])\.ffn_(up|down|gate|gate_up)_(ch|)exps)", ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr}
    };
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = 99;
    mp.tensor_buft_overrides = overrides;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    const char* paths[] = {argv[1], argv[2]};
    auto* model = llama_model_load_from_splits(paths, 2, mp);
    check(model, "Model load failed");
    auto cp = llama_context_default_params();
    cp.n_ctx = 262144;
    cp.n_batch = cp.n_ubatch = 1024;
    cp.n_seq_max = 1;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    bool mtp = capture.mode == "mtp";
    bool hidden = capture.mode == "hidden";
    if (capture.mode != "plain" && capture.mode != "greedy" && !mtp && !hidden) {
        cp.cb_eval = Capture::eval;
        cp.cb_eval_user_data = &capture;
    }
    auto* ctx = llama_init_from_model(model, cp);
    check(ctx, "Context creation failed");
    const auto* vocab = llama_model_get_vocab(model);
    constexpr int logits = 248320;
    check(llama_vocab_n_tokens(vocab) == logits, "Wrong vocabulary");
    const std::string prompt = "Write a C function that returns the larger of two integers.\n";
    std::vector<llama_token> ids(128);
    int n = llama_tokenize(vocab, prompt.data(), prompt.size(), ids.data(), ids.size(), true, false);
    check(n > 0, "Tokenization failed");
    ids.resize(n);
    llama_pos pos = 0;
    auto decode = [&](llama_token* tokens, int count, const char* file, const float* state = nullptr) {
        auto* batch = llama_batch_ext_init(ctx);
        for (int i = 0; i < count; ++i, ++pos) {
            check(llama_batch_ext_add_token(batch, 0, tokens[i]) == i &&
                  llama_batch_ext_set_pos(batch, i, &pos) &&
                  llama_batch_ext_set_output_logits(batch, i, i == count - 1), "Invalid batch");
            if (state) check(llama_batch_ext_set_embd_state(batch,i,{state+8192*i,1,8192}),
                             "Invalid draft state");
        }
        check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "Decode failed");
        llama_batch_ext_free(batch);
        auto* raw = llama_get_logits_ith(ctx, -1);
        check(raw && std::all_of(raw, raw + logits, [](float f) { return std::isfinite(f); }),
              "Invalid logits");
        write_bytes(capture.dir / file, raw, logits * sizeof(float));
        return llama_token(std::max_element(raw, raw + logits) - raw);
    };
    // Greedy selection consumes no random draws.
    if (mtp || hidden) llama_set_embeddings_nextn(ctx,true,hidden);
    auto next = decode(ids.data(), n, "prompt_logits.bin");
    if (mtp) {
        check(n==13,"Unexpected prompt length");
        std::vector<float> h(8192*(n+1));
        auto* prompt = llama_get_embeddings_nextn(ctx);
        check(prompt,"Missing prompt hidden states");
        std::copy_n(prompt,8192*n,h.data()+8192);
        write_bytes(capture.dir/"prompt_h.bin",h.data()+8192*n,8192*4);
        // Release target KV before loading the draft weights.
        llama_free(ctx);
        llama_model_free(model);
        mp.load_mtp = true;
        model = llama_model_load_from_splits(paths,2,mp);
        check(model && llama_model_n_layer_nextn(model)==1,"Missing NextN block");
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.cb_eval = Capture::eval;
        cp.cb_eval_user_data = &capture;
        ctx = llama_init_from_model(model,cp);
        check(ctx,"Draft context creation failed");
        llama_set_embeddings_nextn(ctx,true,false);
        pos = 0;
        decode(ids.data(),n,"draft_prompt_logits.bin",h.data());
        std::vector<llama_token> proposed;
        const float* state = h.data()+8192*n;
        for (int d=0; d<4; ++d) {
            capture.positions = pos+1;
            auto file = "draft-"+std::to_string(d)+".bin";
            next = decode(&next,1,file.c_str(),state);
            proposed.push_back(next);
            auto* out = llama_get_embeddings_nextn(ctx);
            check(out,"Missing draft hidden state");
            std::copy_n(out,8192,h.data());
            state = h.data();
            std::printf("draft=%d token=%d\n",d,next);
        }
        check(capture.attention==4,"Missing draft KV");
        write_bytes(capture.dir/"draft.bin",proposed.data(),4*sizeof(llama_token));
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }
    ids.push_back(next);
    capture.positions = n + 1;
    auto winner = decode(&ids.back(), 1, "logits.bin");
    write_bytes(capture.dir / "tokens.bin", ids.data(), ids.size() * sizeof(llama_token));
    std::printf("seed=13 greedy prompt=%d input=%d winner=%d\n", n, next, winner);
    if (capture.mode == "trunk") check(capture.attention == 10, "Incomplete KV capture");
    if (argc==6) {
        int steps = std::stoi(argv[5]);
        check(steps>0 && steps<=64,"Expected 1 to 64 steps");
        auto root = capture.dir;
        for (int step=1; step<steps; ++step) {
            capture.dir = root/std::to_string(step);
            check(fs::create_directory(capture.dir),"Need a new capture directory");
            capture.manifest.close();
            capture.manifest.open(capture.dir/"tensors.tsv");
            capture.counts.clear();
            capture.attention = 0;
            ++capture.positions;
            winner = decode(&winner,1,"logits.bin");
            check(capture.attention==10,"Incomplete KV capture");
        }
    }
    if (capture.mode == "greedy" || hidden) {
        std::vector<llama_token> generated{winner};
        for (int step = 0; step < 64; ++step) {
            if (step) {
                const auto file = "logits-" + std::to_string(step) + ".bin";
                winner = decode(&winner, 1, file.c_str());
                generated.push_back(winner);
            }
            if (hidden) {
                auto* h = llama_get_embeddings_nextn(ctx);
                check(h,"Missing target hidden state");
                write_bytes(capture.dir/("h-"+std::to_string(step)+".bin"),h,8192*4);
            }
        }
        write_bytes(capture.dir/"greedy.bin",generated.data(),generated.size()*sizeof(llama_token));
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
