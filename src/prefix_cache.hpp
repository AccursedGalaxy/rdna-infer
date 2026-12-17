#pragma once

#include "engine.hpp"

#include <algorithm>
#include <list>

namespace rdna {

// One cache per model session. The front is the most recently used prefix.
class PrefixCache {
    using Tokens = std::span<const uint32_t>;
    std::vector<uint32_t> live_tokens_;
    using Snapshots = std::list<StateSnapshot>;
    Snapshots saved_, systems_;
    static constexpr size_t system_slots = 3;
    size_t limit_, used_ = 0, system_bytes_ = 0;

    static bool prefix(Tokens a, Tokens b) {
        return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
    }

public:
    explicit PrefixCache(size_t max_bytes = size_t{2} << 30) : limit_(max_bytes) {}

    size_t byte_size() const { return used_; }
    size_t size() const { return saved_.size() + systems_.size(); }
    size_t system_count() const { return systems_.size(); }

    uint32_t prepare(Engine &engine, Tokens prompt) {
        if (prompt.size() > engine.max_context()) throw std::length_error("Prompt exceeds context");
        if (!live_tokens_.empty() && live_tokens_.size() == engine.current_pos() &&
            prefix(live_tokens_, prompt))
            return engine.current_pos();

        Snapshots *source = nullptr;
        Snapshots::iterator best;
        for (auto list : {&systems_, &saved_}) {
            for (auto it = list->begin(); it != list->end(); ++it) {
                if (it->pos < prompt.size() && (!source || it->pos > best->pos) &&
                    prefix(it->token_history, prompt)) {
                    best = it;
                    source = list;
                }
            }
        }
        if (!source) {
            if (engine.current_pos() || !live_tokens_.empty()) engine.reset();
            live_tokens_.clear();
            return 0;
        }
        engine.restore(*best);
        live_tokens_ = best->token_history;
        source->splice(source->begin(), *source, best);
        return engine.current_pos();
    }

    void record_live(Tokens tokens) { live_tokens_.assign(tokens.begin(), tokens.end()); }

    void save_checkpoint(const Engine &engine, Tokens tokens, bool system = false) {
        if (tokens.size() != engine.current_pos()) throw std::invalid_argument("Wrong checkpoint position");
        if (!limit_ || tokens.empty()) return;
        const auto available = system ? limit_ : limit_ - system_bytes_;
        if (engine.snapshot_bytes(engine.current_pos()) > available) return;
        auto snap = engine.snapshot();
        if (snap.pos != tokens.size() || !std::ranges::equal(snap.token_history, tokens))
            throw std::invalid_argument("Checkpoint tokens differ from live state");
        const auto bytes = snap.byte_size();
        // Turn and stride checkpoints can only use the remaining host memory.
        if (bytes > available) return;
        auto &list = system ? systems_ : saved_;
        for (auto it = list.begin(); it != list.end(); ++it) {
            if (it->token_history == snap.token_history) {
                used_ -= it->byte_size();
                if (system) system_bytes_ -= it->byte_size();
                list.erase(it);
                break;
            }
        }
        if (system) {
            while (systems_.size() >= system_slots || system_bytes_ > limit_ - bytes) {
                system_bytes_ -= systems_.back().byte_size();
                used_ -= systems_.back().byte_size();
                systems_.pop_back();
            }
            system_bytes_ += bytes;
        }
        while (used_ > limit_ - bytes) {
            used_ -= saved_.back().byte_size();
            saved_.pop_back();
        }
        list.push_front(std::move(snap));
        used_ += bytes;
    }

    std::span<const float> prefill(Engine &engine, Tokens prompt, uint32_t interval = 0, size_t system = 0,
                                   const Engine::CheckCancel &check = {}) {
        if (prompt.empty()) throw std::invalid_argument("Empty prompt");
        if (check) check();
        if (!limit_ || system >= prompt.size()) system = 0;
        // A live or longer turn hit also counts as use of the project's system prompt.
        for (auto it = systems_.begin(); it != systems_.end(); ++it) {
            if (it->pos == system && prefix(it->token_history, prompt)) {
                systems_.splice(systems_.begin(), systems_, it);
                break;
            }
        }
        uint32_t start = prepare(engine, prompt);
        while (start < system || (interval && prompt.size() - start > interval)) {
            size_t end = interval ? size_t(start) + interval : system;
            if (start < system) end = std::min(end, system);
            auto part = prompt.first(end);
            engine.prefill(part, start, check);
            record_live(part);
            if (check) check();
            save_checkpoint(engine, part, end == system);
            start = end;
        }
        auto logits = engine.prefill(prompt, start, check);
        record_live(prompt);
        if (check) check();
        // A short question already has a system snapshot and the reply gets its own checkpoint.
        if (!system || start != system || prompt.size() - start > EngineConfig{}.prefill_chunk)
            save_checkpoint(engine, prompt);
        return logits;
    }
};

} // namespace rdna
