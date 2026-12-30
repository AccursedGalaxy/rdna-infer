#pragma once

#include "json.hpp"
#include "tokenizer.hpp"
#include "vision_cache.hpp"

#include <optional>

namespace rdna {

struct ToolSpec {
    json::Value schema; // A function schema or its {"type":"function","function":...} wrapper.
};

struct ToolCall {
    std::string id, name;
    json::Value arguments = json::Value::Object{};
};

struct ChatImagePart {
    size_t text_offset = 0; // Byte offset inside ChatMessage::content where this image appears.
    uint32_t n_tokens = 0;
    uint32_t grid_w = 0;
    uint32_t grid_h = 0;
    std::array<uint8_t, 32> key_hash{};
};

struct ChatMessage {
    std::string role, content;
    std::string reasoning_content{};
    std::vector<ToolCall> tool_calls{};
    std::string tool_call_id{};
    std::vector<ChatImagePart> images{};
};

struct ChatRequest {
    std::optional<std::string> reasoning_effort{};
    bool preserve_thinking = true;
    std::optional<bool> enable_thinking{};
    std::string format = "qwen4";
    std::string effort() const;
};

std::vector<uint32_t> tokenize_chat(const Tokenizer &tokenizer, std::span<const ChatMessage> messages,
                                    std::span<const ToolSpec> tools = {}, const ChatRequest &options = {},
                                    size_t *system_tokens = nullptr,
                                    std::vector<ImageSpan> *image_spans = nullptr);

// Assistant history after the generation prompt, including the turn terminator.
std::vector<uint32_t> tokenize_reply(const Tokenizer &, const ChatMessage &, const ChatRequest &);

struct StreamDelta {
    std::string reasoning_delta, content_delta;
    std::vector<ToolCall> tool_calls;
};

class StreamParser {
public:
    explicit StreamParser(bool inside_think = false, std::span<const ToolSpec> tools = {}, bool nano = false);
    StreamDelta feed(std::string_view chunk);
    StreamDelta finish();

private:
    enum class State { content, reasoning, tool };
    State state_;
    bool nano_;
    enum class Body { start, xml, parameter, json, quoted, escaped };
    Body mode_ = Body::start;
    bool tool_complete(char c);
    std::vector<ToolSpec> tools_;
    std::string pending_, body_;
};

} // namespace rdna
