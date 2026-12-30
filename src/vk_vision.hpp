#pragma once

#include "image.hpp"
#include "manifest.hpp"
#include "vk_compute.hpp"

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rdna {

// Zero-permanent-VRAM Vulkan Vision Transformer runner for Qwen3-VL / Qwen3.5 / Qwen4.
// Weights live in HOST_CACHED GTT; transient activation VRAM is allocated only during encode().
class VkVision {
public:
    struct Entry {
        uint32_t offset = 0, size = 0, rows = 0, stride = 0, type = 0;
    };

    VkVision() = default;
    ~VkVision() { destroy(); }
    VkVision(const VkVision &) = delete;
    VkVision &operator=(const VkVision &) = delete;

    bool loaded() const { return loaded_; }
    uint32_t projection_dim() const { return proj_dim_; }

    void init(Compute &vk, const std::filesystem::path &model_dir, const ModelManifest &manifest) {
        if (!manifest.has_vision()) return;
        vk_ = &vk;
        const auto &vp = *manifest.vision_params;
        auto u32 = [&](std::string_view k, uint32_t def = 0) {
            auto p = vp.find(k);
            return (p && p->is<int64_t>()) ? uint32_t(p->get<int64_t>()) : def;
        };
        n_layers_ = u32("block_count");
        hidden_ = u32("embedding_length");
        ffn_dim_ = u32("feed_forward_length");
        n_heads_ = u32("attention.head_count");
        head_dim_ = u32("attention.head_dim", n_heads_ ? hidden_ / n_heads_ : 0);
        patch_size_ = u32("patch_size", 16);
        merge_size_ = u32("spatial_merge_size", 2);
        proj_dim_ = u32("projection_dim");
        pos_embd_count_ = u32("position_embd_count");
        pos_side_ = uint32_t(std::lround(std::sqrt(double(pos_embd_count_))));
        if (auto e = vp.find("layer_norm_epsilon"); e && e->is<double>()) eps_ = float(e->get<double>());

        if (!n_layers_ || !hidden_ || !ffn_dim_ || !n_heads_ || head_dim_ * n_heads_ != hidden_ ||
            head_dim_ > 128 || merge_size_ != 2 || !proj_dim_ || pos_side_ * pos_side_ != pos_embd_count_)
            throw std::invalid_argument("Unsupported vision_params geometry in manifest.json");

        std::ifstream tsv(model_dir / *manifest.vision_index);
        if (!tsv) throw std::runtime_error("Cannot open vision index: " + (model_dir / *manifest.vision_index).string());
        std::string line;
        while (std::getline(tsv, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            std::string name, slab, digest;
            Entry e{};
            if (!(iss >> name >> slab >> e.offset >> e.size >> e.rows >> e.stride >> digest >> e.type))
                throw std::runtime_error("Malformed vision.tsv entry");
            index_[name] = e;
        }

        const auto slab_path = model_dir / "vision.slab";
        const auto slab_size = std::filesystem::file_size(slab_path);
        constexpr auto host_cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                     VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        weights_ = vk_->allocate(slab_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 host_cached);
        void *mapped = nullptr;
        VK_CHECK(vkMapMemory(vk_->device, weights_.memory, 0, slab_size, 0, &mapped));
        std::ifstream slab_in(slab_path, std::ios::binary);
        if (!slab_in.read(static_cast<char *>(mapped), std::streamsize(slab_size))) {
            vkUnmapMemory(vk_->device, weights_.memory);
            throw std::runtime_error("Failed reading vision.slab");
        }
        vkUnmapMemory(vk_->device, weights_.memory);

        // Create descriptor set layout, pipeline layout, and pipelines for vit_ops, vit_attn, vit_gemm.
        VkDescriptorSetLayoutBinding bindings[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dl{};
        dl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dl.bindingCount = 2;
        dl.pBindings = bindings;
        VK_CHECK(vkCreateDescriptorSetLayout(vk_->device, &dl, nullptr, &dsl_));

        VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
        VkPipelineLayoutCreateInfo pl{};
        pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &dsl_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pc;
        VK_CHECK(vkCreatePipelineLayout(vk_->device, &pl, nullptr, &layout_));

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
        VkDescriptorPoolCreateInfo dp{};
        dp.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dp.maxSets = 1;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &ps;
        VK_CHECK(vkCreateDescriptorPool(vk_->device, &dp, nullptr, &dpool_));

        VkDescriptorSetAllocateInfo da{};
        da.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        da.descriptorPool = dpool_;
        da.descriptorSetCount = 1;
        da.pSetLayouts = &dsl_;
        VK_CHECK(vkAllocateDescriptorSets(vk_->device, &da, &dset_));

        const std::filesystem::path spv_dir = std::filesystem::read_symlink("/proc/self/exe").parent_path();
        for (uint32_t op = 0; op < 5; ++op)
            ops_pipe_[op] = make_pipe(spv_dir / "vit_ops.spv", op, true);
        attn_pipe_ = make_pipe(spv_dir / "vit_attn.spv", 0, false);
        gemm_pipe_[0] = make_pipe(spv_dir / "vit_gemm.spv", 0, true); // F16 weights
        gemm_pipe_[1] = make_pipe(spv_dir / "vit_gemm.spv", 1, true); // F32 weights (patch conv)

        VkFenceCreateInfo fc{};
        fc.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VK_CHECK(vkCreateFence(vk_->device, &fc, nullptr, &fence_));
        loaded_ = true;
    }

    // Encode a preprocessed image into [img.n_tokens * proj_dim] FP32 embeddings.
    std::vector<float> encode(const PreparedImage &img) {
        if (!loaded_) throw std::runtime_error("Vision encoder is not loaded");
        const bool prof = std::getenv("RDNA_VISION_PROFILE") != nullptr;
        const auto t_start = std::chrono::steady_clock::now();
        const uint32_t n_pos = img.n_patches;
        const uint32_t n_tok = img.n_tokens;
        const uint32_t patch_in = 3u * patch_size_ * patch_size_;

        // Layout transient activation arena (float offsets).
        auto align16 = [](uint32_t x) { return (x + 15u) & ~15u; };
        uint32_t off = 0;
        const uint32_t patch_off = off; off = align16(off + n_pos * patch_in);
        const uint32_t hidden_off = off; off = align16(off + n_pos * hidden_);
        const uint32_t norm_off = off; off = align16(off + n_pos * hidden_);
        const uint32_t qkv_off = off; off = align16(off + n_pos * 3u * hidden_);
        const uint32_t attn_off = off; off = align16(off + n_pos * hidden_);
        const uint32_t tmp_off = off; off = align16(off + n_pos * hidden_);
        const uint32_t ffn_off = off; off = align16(off + std::max(n_pos * ffn_dim_, n_tok * 4u * hidden_));
        const uint32_t out_off = off; off = align16(off + n_tok * proj_dim_);
        const VkDeviceSize arena_bytes = VkDeviceSize(off) * sizeof(float);

        // Compute max contiguous stage slice in vision.slab so we DMA each stage once into transient VRAM.
        auto stage_span = [&](const std::string &first_k, const std::string &last_k) -> std::pair<uint32_t, uint32_t> {
            const auto &a = index_.at(first_k);
            const auto &b = index_.at(last_k);
            const uint32_t end = (b.offset + b.size + 4095u) & ~4095u;
            return {a.offset, end - a.offset};
        };
        const auto patch_span = stage_span("v.patch_embd_still.weight",
                                           index_.contains("v.pre_ln.bias") ? "v.pre_ln.bias" : "v.position_embd.weight");
        std::vector<std::pair<uint32_t, uint32_t>> layer_spans(n_layers_);
        uint32_t max_stage_bytes = patch_span.second;
        for (uint32_t l = 0; l < n_layers_; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            layer_spans[l] = stage_span(p + "ln1.weight", p + "ffn_down.bias");
            max_stage_bytes = std::max(max_stage_bytes, layer_spans[l].second);
        }
        const auto merger_span = stage_span(index_.contains("v.post_ln.weight") ? "v.post_ln.weight" : "mm.0.weight",
                                            "mm.2.bias");
        max_stage_bytes = std::max(max_stage_bytes, merger_span.second);

        constexpr auto host_cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                     VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        const VkDeviceSize io_bytes = std::max<VkDeviceSize>(img.patches.size() * sizeof(float),
                                                             size_t(n_tok) * proj_dim_ * sizeof(float));
        Buffer arena = vk_->allocate(arena_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buffer vram_w = vk_->allocate(max_stage_bytes,
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buffer stage = vk_->allocate(io_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     host_cached);

        struct Guard {
            Compute *vk;
            Buffer a, w, s;
            ~Guard() {
                if (s.handle) { vkDestroyBuffer(vk->device, s.handle, nullptr); vkFreeMemory(vk->device, s.memory, nullptr); }
                if (w.handle) { vkDestroyBuffer(vk->device, w.handle, nullptr); vkFreeMemory(vk->device, w.memory, nullptr); }
                if (a.handle) { vkDestroyBuffer(vk->device, a.handle, nullptr); vkFreeMemory(vk->device, a.memory, nullptr); }
            }
        } guard{vk_, arena, vram_w, stage};

        void *mapped = nullptr;
        VK_CHECK(vkMapMemory(vk_->device, stage.memory, 0, img.patches.size() * sizeof(float), 0, &mapped));
        std::memcpy(mapped, img.patches.data(), img.patches.size() * sizeof(float));
        vkUnmapMemory(vk_->device, stage.memory);

        VkDescriptorBufferInfo bi[2] = {
            {vram_w.handle, 0, vram_w.size},
            {arena.handle, 0, arena.size},
        };
        VkWriteDescriptorSet wd[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            wd[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wd[i].dstSet = dset_;
            wd[i].dstBinding = i;
            wd[i].descriptorCount = 1;
            wd[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wd[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(vk_->device, 2, wd, 0, nullptr);

        VkCommandBuffer cmd{};
        VkCommandBufferAllocateInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ca.commandPool = vk_->pool;
        ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ca.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(vk_->device, &ca, &cmd));

        VkCommandBufferBeginInfo bi_cmd{};
        bi_cmd.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi_cmd.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi_cmd));

        auto barrier = [&](VkPipelineStageFlags src, VkPipelineStageFlags dst, VkAccessFlags sa, VkAccessFlags da) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, sa, da};
            vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
        };
        auto comp_barrier = [&] {
            barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        };

        VkBufferCopy upload{0, VkDeviceSize(patch_off) * sizeof(float), img.patches.size() * sizeof(float)};
        vkCmdCopyBuffer(cmd, stage.handle, arena.handle, 1, &upload);
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &dset_, 0, nullptr);

        VkQueryPool qpool = VK_NULL_HANDLE;
        std::vector<uint32_t> qkind; // 0=copy, 1=gemm, 2=attn, 3=ops
        if (prof) {
            VkQueryPoolCreateInfo qi{};
            qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qi.queryCount = 1024;
            VK_CHECK(vkCreateQueryPool(vk_->device, &qi, nullptr, &qpool));
            vkCmdResetQueryPool(cmd, qpool, 0, 1024);
        }
        auto stamp = [&](uint32_t kind) {
            if (!qpool || qkind.size() * 2 + 2 > 1024) return uint32_t(UINT32_MAX);
            uint32_t slot = uint32_t(qkind.size());
            qkind.push_back(kind);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, slot * 2u);
            return slot;
        };
        auto end_stamp = [&](uint32_t slot) {
            if (slot != UINT32_MAX)
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, slot * 2u + 1u);
        };

        uint32_t stage_base = 0;
        auto load_stage = [&](std::pair<uint32_t, uint32_t> sp) {
            barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            uint32_t st = stamp(0);
            VkBufferCopy copy{sp.first, 0, sp.second};
            vkCmdCopyBuffer(cmd, weights_.handle, vram_w.handle, 1, &copy);
            end_stamp(st);
            barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            stage_base = sp.first;
        };
        auto woff = [&](const std::string &k) -> uint32_t { return index_.at(k).offset - stage_base; };

        auto dispatch_gemm = [&](uint32_t mode, uint32_t dst, uint32_t x, const std::string &w_key,
                                 const std::string &b_key, uint32_t M, uint32_t N, uint32_t K) {
            uint32_t pc[8] = {dst, x, woff(w_key),
                              b_key.empty() ? 0xffffffffu : woff(b_key), M, N, K, 0};
            uint32_t st = stamp(1);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gemm_pipe_[mode]);
            vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc);
            vkCmdDispatch(cmd, (M + 63u) / 64u, (N + 63u) / 64u, 1);
            end_stamp(st);
            comp_barrier();
        };
        auto dispatch_op = [&](uint32_t op, uint32_t pc0, uint32_t pc1, uint32_t pc2, uint32_t pc3,
                               uint32_t pc4, uint32_t pc5, uint32_t pc6, uint32_t pc7,
                               uint32_t gx, uint32_t gy = 1) {
            uint32_t pc[8] = {pc0, pc1, pc2, pc3, pc4, pc5, pc6, pc7};
            uint32_t st = stamp(3);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ops_pipe_[op]);
            vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc);
            vkCmdDispatch(cmd, gx, gy, 1);
            end_stamp(st);
            comp_barrier();
        };

        // 1. Patch projection + bias + bilinear position embeddings.
        load_stage(patch_span);
        dispatch_gemm(1, tmp_off, patch_off, "v.patch_embd_still.weight", "", hidden_, n_pos, patch_in);
        dispatch_op(4, hidden_off, tmp_off, woff("v.position_embd.weight"),
                    woff("v.patch_embd.bias"), hidden_, img.grid_w, img.grid_h, pos_side_, n_pos);

        const uint32_t eps_bits = std::bit_cast<uint32_t>(eps_);
        if (index_.contains("v.pre_ln.weight")) {
            dispatch_op(0, hidden_off, hidden_off, woff("v.pre_ln.weight"),
                        woff("v.pre_ln.bias"), hidden_, n_pos, 0, eps_bits, n_pos);
        }

        // 2. ViT transformer layers (one PCIe DMA per layer into transient VRAM).
        const uint32_t scale_bits = std::bit_cast<uint32_t>(1.0f / std::sqrt(float(head_dim_)));
        for (uint32_t l = 0; l < n_layers_; ++l) {
            load_stage(layer_spans[l]);
            const std::string p = "v.blk." + std::to_string(l) + ".";
            dispatch_op(0, norm_off, hidden_off, woff(p + "ln1.weight"),
                        woff(p + "ln1.bias"), hidden_, n_pos, 0, eps_bits, n_pos);
            dispatch_gemm(0, qkv_off, norm_off, p + "attn_qkv.weight", p + "attn_qkv.bias",
                          3u * hidden_, n_pos, hidden_);
            dispatch_op(1, qkv_off, qkv_off, 0, 0, n_heads_, head_dim_, img.grid_w, merge_size_,
                        n_pos, 2u * n_heads_);
            {
                uint32_t pc[8] = {attn_off, qkv_off, n_pos, n_heads_, head_dim_, scale_bits, 0, 0};
                uint32_t st = stamp(2);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, attn_pipe_);
                vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc);
                vkCmdDispatch(cmd, (n_pos + 31u) / 32u, n_heads_, 1);
                end_stamp(st);
                comp_barrier();
            }
            dispatch_gemm(0, tmp_off, attn_off, p + "attn_out.weight", p + "attn_out.bias",
                          hidden_, n_pos, hidden_);
            dispatch_op(3, hidden_off, hidden_off, tmp_off, 0, n_pos * hidden_, 0, 0, 0,
                        (n_pos * hidden_ + 63u) / 64u);

            dispatch_op(0, norm_off, hidden_off, woff(p + "ln2.weight"),
                        woff(p + "ln2.bias"), hidden_, n_pos, 0, eps_bits, n_pos);
            dispatch_gemm(0, ffn_off, norm_off, p + "ffn_up.weight", p + "ffn_up.bias",
                          ffn_dim_, n_pos, hidden_);
            dispatch_op(2, ffn_off, ffn_off, 0, 0, n_pos * ffn_dim_, 0, 0, 0,
                        (n_pos * ffn_dim_ + 63u) / 64u);
            dispatch_gemm(0, tmp_off, ffn_off, p + "ffn_down.weight", p + "ffn_down.bias",
                          hidden_, n_pos, ffn_dim_);
            dispatch_op(3, hidden_off, hidden_off, tmp_off, 0, n_pos * hidden_, 0, 0, 0,
                        (n_pos * hidden_ + 63u) / 64u);
        }

        // 3. Post-LayerNorm + 2x2 spatial merger MLP (zero-copy [n_tok, 4 * hidden_]).
        load_stage(merger_span);
        if (index_.contains("v.post_ln.weight")) {
            dispatch_op(0, hidden_off, hidden_off, woff("v.post_ln.weight"),
                        woff("v.post_ln.bias"), hidden_, n_pos, 0, eps_bits, n_pos);
        }
        const uint32_t merged_dim = 4u * hidden_;
        dispatch_gemm(0, ffn_off, hidden_off, "mm.0.weight", "mm.0.bias", merged_dim, n_tok, merged_dim);
        dispatch_op(2, ffn_off, ffn_off, 0, 0, n_tok * merged_dim, 0, 0, 0, (n_tok * merged_dim + 63u) / 64u);
        dispatch_gemm(0, out_off, ffn_off, "mm.2.weight", "mm.2.bias", proj_dim_, n_tok, merged_dim);

        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        const VkDeviceSize out_bytes = VkDeviceSize(n_tok) * proj_dim_ * sizeof(float);
        VkBufferCopy download{VkDeviceSize(out_off) * sizeof(float), 0, out_bytes};
        vkCmdCopyBuffer(cmd, arena.handle, stage.handle, 1, &download);
        VK_CHECK(vkEndCommandBuffer(cmd));

        VK_CHECK(vkResetFences(vk_->device, 1, &fence_));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(vk_->compute, 1, &si, fence_));
        VK_CHECK(vkWaitForFences(vk_->device, 1, &fence_, VK_TRUE, UINT64_MAX));
        if (qpool) {
            std::vector<uint64_t> ts(qkind.size() * 2u);
            VK_CHECK(vkGetQueryPoolResults(vk_->device, qpool, 0, uint32_t(ts.size()),
                                           ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            double ms[4]{};
            for (size_t i = 0; i < qkind.size(); ++i)
                ms[qkind[i]] += double(ts[i * 2u + 1u] - ts[i * 2u]) * double(vk_->timestamp_ns) * 1e-6;
            double total_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_start)
                                  .count();
            std::cerr << "vit_profile total_ms=" << total_ms << " copy_ms=" << ms[0]
                      << " gemm_ms=" << ms[1] << " attn_ms=" << ms[2] << " ops_ms=" << ms[3] << '\n';
            vkDestroyQueryPool(vk_->device, qpool, nullptr);
        }
        vkFreeCommandBuffers(vk_->device, vk_->pool, 1, &cmd);

        std::vector<float> result(size_t(n_tok) * proj_dim_);
        VK_CHECK(vkMapMemory(vk_->device, stage.memory, 0, out_bytes, 0, &mapped));
        std::memcpy(result.data(), mapped, out_bytes);
        vkUnmapMemory(vk_->device, stage.memory);
        return result;
    }

    void destroy() {
        if (!vk_ || !vk_->device) return;
        for (auto &p : ops_pipe_)
            if (p) { vkDestroyPipeline(vk_->device, p, nullptr); p = VK_NULL_HANDLE; }
        if (attn_pipe_) { vkDestroyPipeline(vk_->device, attn_pipe_, nullptr); attn_pipe_ = VK_NULL_HANDLE; }
        for (auto &p : gemm_pipe_)
            if (p) { vkDestroyPipeline(vk_->device, p, nullptr); p = VK_NULL_HANDLE; }
        if (fence_) { vkDestroyFence(vk_->device, fence_, nullptr); fence_ = VK_NULL_HANDLE; }
        if (dpool_) { vkDestroyDescriptorPool(vk_->device, dpool_, nullptr); dpool_ = VK_NULL_HANDLE; }
        if (layout_) { vkDestroyPipelineLayout(vk_->device, layout_, nullptr); layout_ = VK_NULL_HANDLE; }
        if (dsl_) { vkDestroyDescriptorSetLayout(vk_->device, dsl_, nullptr); dsl_ = VK_NULL_HANDLE; }
        if (weights_.handle) {
            vkDestroyBuffer(vk_->device, weights_.handle, nullptr);
            vkFreeMemory(vk_->device, weights_.memory, nullptr);
            weights_ = {};
        }
        loaded_ = false;
        vk_ = nullptr;
    }

private:
    VkPipeline make_pipe(const std::filesystem::path &spv, uint32_t spec_val, bool has_spec) {
        auto code = read_spv(spv);
        VkShaderModuleCreateInfo sm{};
        sm.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm.codeSize = code.size() * sizeof(uint32_t);
        sm.pCode = code.data();
        VkShaderModule mod{};
        VK_CHECK(vkCreateShaderModule(vk_->device, &sm, nullptr, &mod));

        VkSpecializationMapEntry entry{0, 0, sizeof(uint32_t)};
        VkSpecializationInfo spec{1, &entry, sizeof(uint32_t), &spec_val};
        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        if (has_spec) ci.stage.pSpecializationInfo = &spec;
        ci.layout = layout_;

        VkPipeline pipe{};
        VK_CHECK(vkCreateComputePipelines(vk_->device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipe));
        vkDestroyShaderModule(vk_->device, mod, nullptr);
        return pipe;
    }

    static std::vector<uint32_t> read_spv(const std::filesystem::path &path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("Cannot open vision shader: " + path.string());
        auto sz = in.tellg();
        if (sz <= 0 || sz % 4 != 0) throw std::runtime_error("Invalid SPIR-V size: " + path.string());
        std::vector<uint32_t> out(size_t(sz) / 4);
        in.seekg(0);
        in.read(reinterpret_cast<char *>(out.data()), sz);
        return out;
    }

    Compute *vk_ = nullptr;
    bool loaded_ = false;
    uint32_t n_layers_ = 0, hidden_ = 0, ffn_dim_ = 0, n_heads_ = 0, head_dim_ = 0;
    uint32_t patch_size_ = 16, merge_size_ = 2, proj_dim_ = 0, pos_embd_count_ = 0, pos_side_ = 0;
    float eps_ = 1e-6f;
    std::map<std::string, Entry> index_;
    Buffer weights_{};
    VkDescriptorSetLayout dsl_{};
    VkPipelineLayout layout_{};
    VkDescriptorPool dpool_{};
    VkDescriptorSet dset_{};
    VkPipeline ops_pipe_[5]{};
    VkPipeline attn_pipe_{};
    VkPipeline gemm_pipe_[2]{};
    VkFence fence_{};
};

} // namespace rdna
