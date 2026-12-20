#pragma once

#include "engine.hpp"
#include "ngram_draft.hpp"
#include "sampler.hpp"

#include <optional>

namespace rdna {

// The last emitted token is the input to the next decode or verify pass.
// The output callback and sampler see only the confirmed prefix.
template <class RNG, class Force, class Emit>
void decode_tokens(Engine &engine, std::vector<uint32_t> &ids, std::span<const float> logits,
                   const SamplingParams &sampling, RNG &rng, uint32_t limit, uint32_t max_k,
                   bool commit_last, Force force, Emit emit) {
    const auto &m = engine.manifest();
    const auto context = engine.max_context();
    const size_t end = std::min<size_t>(context, ids.size() + limit);
    const bool enabled = max_k && engine.supports_spec_verify();
    const auto mode = engine.draft_mode();
    NgramDrafter drafter(mode == DraftMode::mtp ? 0 : max_k);
    bool from_ngram = false;
    if (enabled) ids.reserve(end);
    std::span<const uint32_t> draft;
    while (ids.size() < end) {
        uint32_t accepted = 0;
        bool stopped = false;
        try {
            for (;;) {
                auto forced = force();
                uint32_t proposal = accepted < draft.size() ? draft[accepted] : UINT32_MAX;
                auto row = logits.subspan(size_t(accepted) * m.vocab_size, m.vocab_size);
                auto id = forced ? *forced
                          : draft.empty() && sampling.temperature <= 0 ? engine.greedy_token()
                          : sampling.sample(row, ids, rng, proposal);
                if (int64_t(id) == m.eos_token_id ||
                    std::ranges::find(m.stop_token_ids, id) != m.stop_token_ids.end()) {
                    stopped = true;
                    break;
                }
                ids.push_back(id);
                if (id == proposal) ++accepted;
                stopped = emit(id);
                if (stopped || id != proposal || ids.size() == end) break;
            }
        } catch (...) {
            if (!draft.empty()) engine.commit_verified(accepted);
            throw;
        }
        if (!draft.empty()) {
            engine.commit_verified(accepted);
            if (from_ngram) drafter.observe(accepted, draft.size());
        }
        if (stopped || ids.size() == end) {
            if (commit_last && ids.size() > engine.current_pos()) engine.decode(ids);
            break;
        }
        if (enabled) {
            size_t rem = end - ids.size();
            size_t draft_budget = commit_last ? rem : (rem > 1 ? rem - 1 : 0);
            draft = {};
            if (draft_budget && mode != DraftMode::mtp)
                draft = drafter.propose(ids, draft_budget, context, mode == DraftMode::hybrid ? 5 : 3);
            from_ngram = !draft.empty();
            if (draft_budget && !from_ngram && mode != DraftMode::ngram) {
                auto depth = mode == DraftMode::mtp ? std::min(3u, max_k) : 1u;
                draft = engine.draft_mtp(ids.back(), std::min<size_t>(depth, draft_budget));
            }
        }
        if (draft.empty()) {
            logits = engine.decode(ids);
        } else {
            // N-gram proposals alias the reserved history. Hide drafts before sampling.
            size_t base = ids.size();
            ids.resize(base + draft.size());
            std::copy(draft.begin(), draft.end(), ids.begin() + base);
            logits = engine.verify_draft(ids, draft.size());
            ids.resize(base);
            if (logits.size() != (draft.size() + 1) * m.vocab_size) {
                engine.commit_verified(0);
                throw std::logic_error("Invalid verification logits");
            }
        }
    }
}

} // namespace rdna
