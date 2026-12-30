#include "chat.hpp"

#include <algorithm>
#include <unordered_map>

namespace rdna {
namespace {

using json::Value;
using namespace std::string_view_literals;

constexpr auto tool_open = "<tool_call>"sv;
constexpr auto tool_close = "</tool_call>"sv;
constexpr auto think_open = "<think>"sv;
constexpr auto think_close = "</think>"sv;

std::string_view trim(std::string_view text) {
    auto rest = text;
    size_t begin = text.size(), end = 0;
    while (!rest.empty()) {
        size_t pos = text.size() - rest.size();
        if (!utf8::space(utf8::take(rest))) {
            begin = std::min(pos, begin);
            end = text.size() - rest.size();
        }
    }
    return end ? text.substr(begin, end - begin) : std::string_view{};
}

const Value &function(const ToolSpec &spec) {
    if (auto f = spec.schema.find("function")) return *f;
    return spec.schema;
}

std::string signature(const ToolSpec &spec) {
    if (!function(spec).is<Value::Object>()) throw std::invalid_argument("Invalid tool schema");
    auto type = spec.schema.find("type");
    if (type && *type == "function" && spec.schema.find("function")) return spec.schema.dump(true);
    return Value(Value::Object{{"type", "function"}, {"function", function(spec)}}).dump(true);
}

class Prompt {
    const Tokenizer &tokenizer;
    std::string data;
    std::vector<uint32_t> ids;

    void append(std::string_view s, bool special) {
        auto part = tokenizer.encode(s, special);
        ids.insert(ids.end(), part.begin(), part.end());
    }

public:
    explicit Prompt(const Tokenizer &t) : tokenizer(t) {}

    void text(std::string_view s) { data += s; }
    size_t flush() {
        if (!data.empty()) {
            append(data, false);
            data.clear();
        }
        return ids.size();
    }
    void control(std::string_view tag) {
        flush();
        append(tag, true);
    }
    std::vector<uint32_t> finish() {
        append(data, false);
        return std::move(ids);
    }
    void tools(std::span<const ToolSpec> specs) {
        text("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
             "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (const auto &spec : specs) {
            text(signature(spec));
            text("\n");
        }
        text("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        control(tool_open);
        text("\n<function={function-name}>\n<parameter={parameter-name}>\n"
             "{parameter-value}\n</parameter>\n</function>\n");
        control(tool_close);
    }
    void qwen35_tools(std::span<const ToolSpec> specs) {
        text("# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
        for (const auto &spec : specs) {
            text(signature(spec));
            text("\n");
        }
        text("</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n");
        control(tool_open);
        text("\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
             "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\n"
             "multiple lines\n</parameter>\n</function>\n");
        control(tool_close);
        text("\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner "
             "<function=...></function> block must be nested within ");
        control(tool_open);
        control(tool_close);
        text(" XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your "
             "function call in natural language BEFORE the function call, but NOT after\n- If there is no function "
             "call available, answer the question like normal with your current knowledge and do not tell the user "
             "about function calls\n</IMPORTANT>");
    }
    void call(const ToolCall &call, bool qwen35) {
        control(tool_open);
        text("\n<function=");
        text(call.name);
        text(">\n");
        for (const auto &[name, value] : call.arguments.get<Value::Object>()) {
            text("<parameter=");
            text(name);
            text(">\n");
            if (value.is<std::string>())
                text(value.get<std::string>());
            else if (qwen35 && value.is<bool>())
                text(value.get<bool>() ? "True" : "False");
            else if (qwen35 && value.is<std::nullptr_t>())
                text("None");
            else
                text(value.dump(true));
            text("\n</parameter>\n");
        }
        text("</function>\n");
        control(tool_close);
    }
    void generation(bool thinking, bool qwen35) {
        control(think_open);
        if (qwen35) text(thinking ? "\n" : "\n\n");
        if (!thinking) {
            control(think_close);
            if (qwen35) text("\n\n");
        }
        // Keep the generation boundary even when the reply starts with a newline.
        flush();
    }
    void reply(const ChatMessage &msg, bool thinking, bool preserve, bool qwen35) {
        auto content = trim(msg.content);
        auto reasoning = trim(msg.reasoning_content);
        if (qwen35 && msg.reasoning_content.empty()) {
            // Some clients replay the original inline reasoning instead of a separate field.
            if (auto end = content.find(think_close); end != content.npos) {
                reasoning = content.substr(0, end);
                if (auto start = reasoning.rfind(think_open); start != reasoning.npos)
                    reasoning.remove_prefix(start + think_open.size());
                reasoning = trim(reasoning);
                content.remove_prefix(content.rfind(think_close) + think_close.size());
                while (content.starts_with('\n')) content.remove_prefix(1);
            }
        }
        if (thinking) {
            if (preserve) text(reasoning);
            if (qwen35) text("\n");
            control(think_close);
            if (qwen35) text("\n\n");
        }
        text(content);
        for (size_t i = 0; i < msg.tool_calls.size(); ++i) {
            if (qwen35) text(i ? "\n" : content.empty() ? "" : "\n\n");
            call(msg.tool_calls[i], qwen35);
        }
    }
    void start(std::string_view role) {
        control("<|im_start|>");
        text(role);
        text("\n");
    }
    void end() {
        control("<|im_end|>");
        text("\n");
    }
    void image(const ChatImagePart &img, std::vector<ImageSpan> *spans) {
        control("<|vision_start|>");
        const size_t start = flush();
        auto pad = tokenizer.encode("<|image_pad|>", true);
        if (pad.size() != 1) throw std::invalid_argument("Tokenizer is missing <|image_pad|> special token");
        ids.insert(ids.end(), img.n_tokens, pad[0]);
        if (spans) {
            spans->push_back(ImageSpan{
                uint32_t(start), img.n_tokens, img.grid_w, img.grid_h, img.key_hash, nullptr,
            });
        }
        control("<|vision_end|>");
    }
    void text_with_images(std::string_view content, std::span<const ChatImagePart> imgs,
                          std::vector<ImageSpan> *spans) {
        if (imgs.empty()) {
            text(content);
            return;
        }
        size_t pos = 0;
        for (const auto &img : imgs) {
            const size_t at = std::min(img.text_offset, content.size());
            if (at > pos) text(content.substr(pos, at - pos));
            image(img, spans);
            pos = at;
        }
        if (pos < content.size()) text(content.substr(pos));
    }
};

const Value *parameter_type(std::span<const ToolSpec> tools, std::string_view name, std::string_view key) {
    for (const auto &tool : tools) {
        auto &f = function(tool);
        auto n = f.find("name");
        if (!n || !n->is<std::string>() || n->get<std::string>() != name) continue;
        auto params = f.find("parameters");
        auto props = params ? params->find("properties") : nullptr;
        auto prop = props ? props->find(key) : nullptr;
        return prop ? prop->find("type") : nullptr;
    }
    return nullptr;
}

Value parameter(std::string_view raw, const Value *type) {
    if (type && type->is<std::string>() && *type != "string") {
        try {
            auto v = json::parse(raw);
            if ((*type == "integer" && v.is<int64_t>()) ||
                (*type == "number" && (v.is<double>() || v.is<int64_t>())) ||
                (*type == "boolean" && v.is<bool>()) || (*type == "object" && v.is<Value::Object>()) ||
                (*type == "array" && v.is<Value::Array>()) || (*type == "null" && v.is<std::nullptr_t>()))
                return v;
        } catch (const std::invalid_argument &) {
            // Preserve a model's malformed value for the caller to validate.
        }
    }
    return std::string(raw);
}

std::optional<ToolCall> parse_call(std::string_view body, std::span<const ToolSpec> tools) {
    body = trim(body);
    ToolCall call;
    if (body.starts_with('{')) {
        auto obj = json::parse(body);
        auto name = obj.find("name");
        auto args = obj.find("arguments");
        if (!name || !name->is<std::string>() || name->get<std::string>().empty()) return {};
        call.name = name->get<std::string>();
        if (args) {
            call.arguments = args->is<std::string>() ? json::parse(args->get<std::string>()) : *args;
            if (!call.arguments.is<Value::Object>()) return {};
            for (auto &[key, value] : call.arguments.get<Value::Object>()) {
                if (value.is<std::string>())
                    value = parameter(value.get<std::string>(), parameter_type(tools, call.name, key));
            }
        }
        if (auto id = obj.find("id"); id && id->is<std::string>()) call.id = id->get<std::string>();
        return call;
    }
    auto consume = [&](std::string_view tag) {
        if (!body.starts_with(tag)) return false;
        body.remove_prefix(tag.size());
        return true;
    };
    auto skip_space = [&] {
        auto pos = body.find_first_not_of(" \n\t\r");
        body.remove_prefix(std::min(pos, body.size()));
    };
    auto name = [&] {
        size_t n = body.find_first_of("<>\r\n");
        if (n == body.npos || body[n] != '>') return std::string{};
        auto result = std::string(trim(body.substr(0, n)));
        body.remove_prefix(n + 1);
        return result;
    };
    if (!consume("<function=")) return {};
    call.name = name();
    if (call.name.empty()) return {};
    skip_space();
    while (consume("<parameter=")) {
        auto key = name();
        if (key.empty() || call.arguments.find(key)) return {};
        if (!consume("\r\n")) consume("\n");
        constexpr auto close = "</parameter>"sv;
        auto pos = body.find(close);
        if (pos == body.npos) return {};
        auto raw = body.substr(0, pos);
        if (raw.ends_with("\r\n"))
            raw.remove_suffix(2);
        else if (raw.ends_with('\n'))
            raw.remove_suffix(1);
        auto type = parameter_type(tools, call.name, key);
        call.arguments.get<Value::Object>().emplace_back(key, parameter(raw, type));
        body.remove_prefix(pos + close.size());
        skip_space();
    }
    if (!consume("</function>") || !body.empty()) return {};
    return call;
}

} // namespace

std::string ChatRequest::effort() const {
    auto result = reasoning_effort.value_or(enable_thinking.value_or(true) ? "high" : "off");
    if (format == "nemochonk") {
        if (enable_thinking == false || (result != "low" && result != "high" && result != "max"))
            throw std::invalid_argument("NemoChonk requires low, high or max reasoning effort");
        return result;
    }
    if (result != "off" && result != "low" && result != "high" && result != "xhigh")
        throw std::invalid_argument("Invalid reasoning effort");
    if (enable_thinking && *enable_thinking != (result != "off"))
        throw std::invalid_argument("Conflicting thinking settings");
    return result;
}

static void nano_assistant(Prompt &p, const ChatMessage &msg, bool strip) {
    if (!msg.tool_calls.empty()) throw std::invalid_argument("NemoChonk text chat does not support tool calls");
    if (!msg.reasoning_content.empty()) {
        p.control("[THINK]");
        p.text(msg.reasoning_content);
        p.control("[/THINK]");
    }
    std::string_view s = msg.content;
    if (strip) while (s.ends_with(' ')) s.remove_suffix(1);
    p.text(s);
}

std::vector<uint32_t> tokenize_reply(const Tokenizer &tokenizer, const ChatMessage &message, const ChatRequest &options) {
    Prompt p(tokenizer);
    if (options.format == "nemochonk") {
        nano_assistant(p, message, message.reasoning_content.empty());
        p.control("</s>");
        return p.finish();
    }
    p.reply(message, options.effort() != "off", true, options.format == "qwen35");
    p.end();
    return p.finish();
}

std::vector<uint32_t> tokenize_chat(const Tokenizer &tokenizer, std::span<const ChatMessage> messages,
                                    std::span<const ToolSpec> tools, const ChatRequest &options, size_t *system_tokens,
                                    std::vector<ImageSpan> *image_spans) {
    if (image_spans) image_spans->clear();
    Prompt p(tokenizer);
    auto effort = options.effort();
    if (options.format == "nemochonk") {
        if (!tools.empty()) throw std::invalid_argument("NemoChonk text chat does not support tools");
        p.control("<s>");
        bool settings = false;
        if (system_tokens) *system_tokens = 0;
        for (size_t i = 0; i < messages.size();) {
            const auto &role = messages[i].role;
            if (role == "system" || role == "developer") {
                p.control("[SYSTEM_PROMPT]");
                p.text(messages[i++].content);
                p.control("[/SYSTEM_PROMPT]");
                if (system_tokens) *system_tokens = p.flush();
                continue;
            }
            if (role != "user" && role != "assistant") throw std::invalid_argument("Invalid NemoChonk role");
            if (role == "user" && !settings) {
                p.control("[MODEL_SETTINGS]");
                p.text("{\"reasoning_effort\": \"" + effort + "\"}");
                p.control("[/MODEL_SETTINGS]");
                settings = true;
            }
            size_t end = i + 1;
            while (end < messages.size() && messages[end].role == role) ++end;
            bool strip = std::none_of(messages.begin()+i, messages.begin()+end,
                                      [](const auto &msg) { return !msg.reasoning_content.empty(); });
            if (role == "user") p.control("[INST]");
            bool has_text = false;
            for (; i < end; ++i) {
                const auto &msg = messages[i];
                if (has_text && !msg.content.empty() && msg.reasoning_content.empty()) p.text("\n\n");
                if (role == "user") p.text(msg.content);
                else nano_assistant(p, msg, strip && i+1 == end);
                has_text |= !msg.content.empty();
            }
            p.control(role == "user" ? "[/INST]" : "</s>");
        }
        return p.finish();
    }
    const bool qwen35 = options.format == "qwen35";
    size_t first = 0;
    if (!qwen35) {
        p.start("system");
        p.text("Reasoning effort is set to ");
        p.text(effort);
        p.text(".");
        if (!tools.empty()) p.tools(tools);
        p.end();
    } else if (!tools.empty()) {
        p.start("system");
        p.qwen35_tools(tools);
        if (!messages.empty() && (messages.front().role == "system" || messages.front().role == "developer")) {
            auto content = trim(messages.front().content);
            if (!content.empty()) {
                p.text("\n\n");
                p.text(content);
            }
            ++first;
        }
        p.end();
    }

    size_t last_user = 0;
    if (!options.preserve_thinking)
        for (size_t i = 0; i < messages.size(); ++i)
            if (messages[i].role == "user") {
                auto content = trim(messages[i].content);
                if (!qwen35 || !content.starts_with("<tool_response>") || !content.ends_with("</tool_response>"))
                    last_user = i;
            }

    std::unordered_map<std::string, size_t> positions;
    if (system_tokens) *system_tokens = 0;
    for (size_t i = first; i < messages.size();) {
        auto &msg = messages[i];
        if (system_tokens && msg.role != "system" && msg.role != "developer") {
            if (i || !tools.empty()) *system_tokens = p.flush();
            system_tokens = nullptr;
        }
        if (msg.role == "tool") {
            std::vector<const ChatMessage *> run;
            bool resolved = true;
            while (i < messages.size() && messages[i].role == "tool") {
                if (!positions.contains(messages[i].tool_call_id)) resolved = false;
                run.push_back(&messages[i++]);
            }
            if (resolved && !qwen35)
                std::stable_sort(run.begin(), run.end(), [&](auto a, auto b) {
                    return positions.at(a->tool_call_id) < positions.at(b->tool_call_id);
                });
            if (qwen35) {
                p.start("user");
                for (auto *result : run) {
                    if (result != run.front()) p.text("\n");
                    p.control("<tool_response>");
                    p.text("\n");
                    p.text(trim(result->content));
                    p.text("\n");
                    p.control("</tool_response>");
                }
                p.end();
            } else {
                for (auto *result : run) {
                    p.start("tool");
                    p.text(result->content);
                    p.text("\n");
                    p.end();
                }
            }
            continue;
        }
        if (msg.role == "system" || msg.role == "developer" || msg.role == "user") {
            p.start(msg.role == "developer" ? "system" : msg.role);
            if (!msg.images.empty()) {
                p.text_with_images(msg.content, msg.images, image_spans);
            } else {
                p.text(qwen35 ? trim(msg.content) : std::string_view(msg.content));
            }
        } else if (msg.role == "assistant") {
            p.start("assistant");
            const bool include = !qwen35 || options.preserve_thinking || i > last_user;
            const bool thinking = !qwen35 || effort != "off" || !msg.reasoning_content.empty() ||
                                  msg.content.find(think_close) != std::string::npos;
            if (include) p.generation(thinking, qwen35);
            p.reply(msg, include && thinking, i >= last_user, qwen35);
            positions.clear();
            for (size_t j = 0; j < msg.tool_calls.size(); ++j) {
                const auto &call = msg.tool_calls[j];
                if (!call.id.empty()) positions.emplace(call.id, j);
            }
        } else
            throw std::invalid_argument("Unexpected message role");
        p.end();
        ++i;
    }
    p.start("assistant");
    p.generation(effort != "off", qwen35);
    return p.finish();
}

StreamParser::StreamParser(bool inside_think, std::span<const ToolSpec> tools, bool nano)
    : state_(inside_think && !nano ? State::reasoning : State::content), nano_(nano),
      tools_(tools.begin(), tools.end()) {}

bool StreamParser::tool_complete(char c) {
    body_ += c;
    // A closing tag in a quoted JSON value or XML parameter is data.
    switch (mode_) {
    case Body::start:
        if (utf8::space(uint8_t(c))) return false;
        mode_ = c == '{' ? Body::json : Body::xml;
        break;
    case Body::xml:
        if (body_.ends_with("<parameter=")) mode_ = Body::parameter;
        break;
    case Body::parameter:
        if (body_.ends_with("</parameter>")) mode_ = Body::xml;
        return false;
    case Body::json:
        if (c == '"') mode_ = Body::quoted;
        break;
    case Body::quoted:
        if (c == '\\')
            mode_ = Body::escaped;
        else if (c == '"')
            mode_ = Body::json;
        return false;
    case Body::escaped: mode_ = Body::quoted; return false;
    }
    return body_.ends_with(tool_close);
}

StreamDelta StreamParser::feed(std::string_view chunk) {
    StreamDelta delta;
    const std::string_view opening = nano_ ? "[THINK]" : think_open;
    const std::string_view closing = nano_ ? "[/THINK]" : think_close;
    for (char c : chunk) {
        if (state_ == State::tool) {
            if (!tool_complete(c)) continue;
            std::string_view body(body_.data(), body_.size() - tool_close.size());
            std::optional<ToolCall> call;
            try {
                call = parse_call(body, tools_);
            } catch (const std::invalid_argument &) {
            }
            if (call)
                delta.tool_calls.push_back(std::move(*call));
            else {
                delta.content_delta += tool_open;
                delta.content_delta += body_;
            }
            body_.clear();
            state_ = State::content;
            continue;
        }
        pending_ += c;
        // Hold only a potential delimiter. A mismatch may itself start another tag.
        while (!pending_.empty()) {
            if (pending_ == opening)
                state_ = State::reasoning;
            else if (state_ == State::reasoning && pending_ == closing)
                state_ = State::content;
            else if (!nano_ && state_ == State::content && pending_ == tool_open) {
                state_ = State::tool;
                mode_ = Body::start;
            } else {
                bool thinking = state_ == State::reasoning;
                if (opening.starts_with(pending_) ||
                    (thinking ? closing.starts_with(pending_) : !nano_ && tool_open.starts_with(pending_)))
                    break;
                (thinking ? delta.reasoning_delta : delta.content_delta) += pending_.front();
                pending_.erase(0, 1);
                continue;
            }
            pending_.clear();
        }
    }
    return delta;
}

StreamDelta StreamParser::finish() {
    StreamDelta delta;
    if (state_ == State::tool) {
        delta.content_delta = tool_open;
        delta.content_delta += body_;
    } else if (state_ == State::reasoning)
        delta.reasoning_delta = pending_;
    else
        delta.content_delta = pending_;
    body_.clear();
    pending_.clear();
    state_ = State::content;
    return delta;
}

} // namespace rdna
