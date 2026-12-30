#pragma once

#include "prefix_cache.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <mutex>

namespace rdna {

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string api_key;
    std::string cors_origin;
    std::string default_reasoning_effort = "high";
    std::optional<bool> default_enable_thinking;
    uint32_t prefix_checkpoint_stride = 4096;
    float default_temperature = 1.0f;
    float default_presence_penalty = 0.0f;
    float default_frequency_penalty = 0.0f;
    bool think_loop_breaker = true;
    size_t think_loop_window = 2048;
    size_t think_loop_gram = 24;
    size_t think_loop_stride = 256;
    uint32_t spec_max_k = 8;
    bool stats = false;
};

class Server {
public:
    Server(Engine &, const Tokenizer &, PrefixCache &, ServerConfig = {});
    ~Server();
    uint16_t bound_port() const { return port_; }
    void run();
    void stop() noexcept { stopping_.store(true); }

private:
    Engine &engine_;
    const Tokenizer &tokenizer_;
    PrefixCache &cache_;
    ServerConfig config_;
    int listener_ = -1;
    uint16_t port_ = 0;
    std::atomic<bool> stopping_{false};
    std::mutex owner_;
    uint64_t request_seq_ = 0, call_seq_ = 0;
    VisionEmbeddingCache vision_cache_;
    struct TurnEnd {
        size_t rendered, generated;
    };
    std::vector<TurnEnd> turns_;
    std::vector<uint32_t> rendered_, generated_;

    void handle(int fd);
};

} // namespace rdna
