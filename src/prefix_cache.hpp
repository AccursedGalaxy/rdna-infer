#pragma once

#include "engine.hpp"

#include <algorithm>
#include <list>

namespace rdna {

// One cache per model session. The front is the most recently used prefix.
class PrefixCache {
    using Tokens = std::span<const uint32_t>;
    std::vector<uint32_t> live_tokens_;
    std::list<StateSnapshot> saved_;
    size_t limit_, used_ = 0;

    static bool prefix(Tokens a, Tokens b) {
        return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
    }

public:
    explicit PrefixCache(size_t max_bytes = size_t{2} << 30) : limit_(max_bytes) {}

    size_t byte_size() const { return used_; }
    size_t size() const { return saved_.size(); }

    uint32_t prepare(Engine &engine, Tokens prompt) {
        if (prompt.size() > engine.max_context()) throw std::length_error("Prompt exceeds context");
        if (!live_tokens_.empty() && live_tokens_.size() == engine.current_pos() &&
            prefix(live_tokens_, prompt))
            return engine.current_pos();

        auto best = saved_.end();
        for (auto it = saved_.begin(); it != saved_.end(); ++it) {
            if (it->pos < prompt.size() && (best == saved_.end() || it->pos > best->pos) &&
                prefix(it->token_history, prompt))
                best = it;
        }
        if (best == saved_.end()) {
            if (engine.current_pos() || !live_tokens_.empty()) engine.reset();
            live_tokens_.clear();
            return 0;
        }
        engine.restore(*best);
        live_tokens_ = best->token_history;
        saved_.splice(saved_.begin(), saved_, best);
        return engine.current_pos();
    }

    void record_live(Tokens tokens) { live_tokens_.assign(tokens.begin(), tokens.end()); }

    void save_checkpoint(const Engine &engine, Tokens tokens) {
        if (tokens.size() != engine.current_pos()) throw std::invalid_argument("Wrong checkpoint position");
        if (!limit_ || tokens.empty()) return;
        auto snap = engine.snapshot();
        if (snap.pos != tokens.size() || !std::ranges::equal(snap.token_history, tokens))
            throw std::invalid_argument("Checkpoint tokens differ from live state");
        const auto bytes = snap.byte_size();
        if (bytes > limit_) return;
        for (auto it = saved_.begin(); it != saved_.end(); ++it) {
            if (it->token_history == snap.token_history) {
                used_ -= it->byte_size();
                saved_.erase(it);
                break;
            }
        }
        while (used_ > limit_ - bytes) {
            used_ -= saved_.back().byte_size();
            saved_.pop_back();
        }
        saved_.push_front(std::move(snap));
        used_ += bytes;
    }

    // An interval of zero saves only the turn boundary.
    std::span<const float> prefill(Engine &engine, Tokens prompt, uint32_t interval = 0) {
        if (prompt.empty()) throw std::invalid_argument("Empty prompt");
        uint32_t start = prepare(engine, prompt);
        while (interval && prompt.size() - start > interval) {
            auto part = prompt.first(start + interval);
            engine.prefill(part, start);
            record_live(part);
            save_checkpoint(engine, part);
            start += interval;
        }
        auto logits = engine.prefill(prompt, start);
        record_live(prompt);
        save_checkpoint(engine, prompt);
        return logits;
    }
};

} // namespace rdna
