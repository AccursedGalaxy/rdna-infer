#include "server.hpp"

#include "chat.hpp"
#include "image.hpp"
#include "spec_decode.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <ctime>
#include <iostream>
#include <system_error>
#include <thread>
#include <unordered_set>

namespace rdna {
namespace {

using json::Value;
using Object = Value::Object;
using Array = Value::Array;
using Tokens = std::vector<uint32_t>;
using Clock = std::chrono::steady_clock;

struct Disconnected {};
struct BadRequest {
    std::string message;
    const char *status = "400 Bad Request";
};

constexpr size_t max_body = 64 << 20;
constexpr size_t max_headers = 64 << 10;

bool is_loopback(std::string_view host) {
    return host == "127.0.0.1" || host == "localhost" || host == "::1";
}

bool constant_time_equal(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    return diff == 0;
}

std::string cors_headers(std::string_view origin) {
    std::string out;
    if (!origin.empty()) {
        out += "Access-Control-Allow-Origin: ";
        out += origin;
        out += "\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
               "Access-Control-Allow-Headers: Authorization, Content-Type, Accept\r\n";
    }
    out += "Connection: close\r\n";
    return out;
}

std::string lower(std::string text) {
    for (auto &c : text)
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return text;
}

size_t body_size(std::string_view text, int base) {
    size_t n = 0;
    auto end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, n, base);
    if (result.ec != std::errc{} || result.ptr != end) throw BadRequest{"Invalid body length"};
    if (n > max_body) throw BadRequest{"Request body too large", "413 Payload Too Large"};
    return n;
}

struct Request {
    std::string method, path, body, authorization;
};

class Connection {
    int fd_;
    const std::atomic<bool> &stopping_;
    std::string headers_;
    char buffer_[16384];
    std::string_view input_;

    void wait(short events) const {
        pollfd p{fd_, events, 0};
        auto deadline = Clock::now() + std::chrono::seconds(30);
        while (!stopping_ && Clock::now() < deadline) {
            int n = poll(&p, 1, 100);
            if (n > 0) return;
            if (n < 0 && errno != EINTR) break;
        }
        throw Disconnected{};
    }

    void fill() {
        while (input_.empty()) {
            wait(POLLIN);
            auto n = recv(fd_, buffer_, sizeof buffer_, 0);
            if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
            if (n <= 0) throw Disconnected{};
            input_ = {buffer_, size_t(n)};
        }
    }

    std::string line(size_t &budget) {
        std::string result;
        for (;;) {
            fill();
            auto pos = input_.find('\n');
            size_t count = pos == input_.npos ? input_.size() : pos + 1;
            if (count > budget) throw BadRequest{"HTTP headers too large"};
            budget -= count;
            result += input_.substr(0, count);
            input_.remove_prefix(count);
            if (pos != input_.npos) break;
        }
        if (!result.ends_with("\r\n")) throw BadRequest{"Expected CRLF"};
        result.resize(result.size() - 2);
        return result;
    }

    void append(std::string &body, size_t count) {
        if (count > max_body - body.size()) throw BadRequest{"Request body too large", "413 Payload Too Large"};
        while (count) {
            fill();
            auto n = std::min(count, input_.size());
            body += input_.substr(0, n);
            input_.remove_prefix(n);
            count -= n;
        }
    }

public:
    bool streaming = false;
    Connection(int fd, const std::atomic<bool> &stopping, std::string headers)
        : fd_(fd), stopping_(stopping), headers_(std::move(headers)) {}

    void check() const {
        pollfd p{fd_, POLLRDHUP, 0};
        if (stopping_ || (poll(&p, 1, 0) > 0 && (p.revents & (POLLERR | POLLHUP | POLLRDHUP))))
            throw Disconnected{};
    }

    void send_all(std::string_view data) const {
        while (!data.empty()) {
            auto n = send(fd_, data.data(), data.size(), MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && errno == EAGAIN) {
                wait(POLLOUT);
                continue;
            }
            if (n <= 0) throw Disconnected{};
            data.remove_prefix(n);
        }
    }

    Request read() {
        Request req;
        size_t budget = max_headers;
        auto first = line(budget);
        auto a = first.find(' '), b = first.rfind(' ');
        if (!a || a == first.npos || b <= a + 1 || first.substr(b + 1) != "HTTP/1.1")
            throw BadRequest{"Invalid HTTP request line"};
        req.method = first.substr(0, a);
        req.path = first.substr(a + 1, b - a - 1);
        req.path = req.path.substr(0, req.path.find('?'));
        std::optional<size_t> length;
        bool chunked = false, expect = false;
        for (;;) {
            auto header = line(budget);
            if (header.empty()) break;
            auto sep = header.find(':');
            if (!sep || sep == header.npos || header.find_first_of(" \t") < sep)
                throw BadRequest{"Invalid HTTP header"};
            auto name = lower(header.substr(0, sep));
            auto value = header.substr(sep + 1);
            value.erase(0, value.find_first_not_of(" \t"));
            value.erase(value.find_last_not_of(" \t") + 1);
            if (name == "content-length") {
                if (length || chunked) throw BadRequest{"Ambiguous body length"};
                length = body_size(value, 10);
            } else if (name == "transfer-encoding") {
                if (length || chunked || lower(value) != "chunked") throw BadRequest{"Invalid transfer encoding"};
                chunked = true;
            } else if (name == "authorization") {
                req.authorization = value;
            } else if (name == "expect") {
                if (lower(value) != "100-continue") throw BadRequest{"Invalid expectation", "417 Expectation Failed"};
                expect = true;
            }
        }
        if (expect) send_all("HTTP/1.1 100 Continue\r\n\r\n");
        if (chunked) {
            for (;;) {
                size_t overhead = 8192;
                auto size = line(overhead);
                auto n = body_size(std::string_view(size).substr(0, size.find(';')), 16);
                if (!n) break;
                append(req.body, n);
                size_t crlf = 2;
                if (!line(crlf).empty()) throw BadRequest{"Invalid chunk terminator"};
            }
            while (!line(budget).empty()) {}
        } else if (length) {
            req.body.reserve(*length);
            append(req.body, *length);
        }
        return req;
    }

    void reply(const char *status, const Value &value) const {
        auto body = value.dump();
        send_all(std::string("HTTP/1.1 ") + status + "\r\n" + headers_ +
                 "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                 "\r\n\r\n" + body);
    }

    void begin_stream() {
        streaming = true;
        send_all("HTTP/1.1 200 OK\r\n" + headers_ +
                 "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\n\r\n");
    }

    void event(const Value &data) const { send_all("data: " + data.dump() + "\n\n"); }
};

const Value *field(const Value &v, std::string_view key) {
    auto p = v.find(key);
    return p && !p->is<std::nullptr_t>() ? p : nullptr;
}

struct ParsedContent {
    std::string text;
    std::vector<ChatImagePart> images;
    std::vector<PreparedImage> prepared;
};

VisionPreprocConfig preproc_from_manifest(const ModelManifest &manifest) {
    VisionPreprocConfig cfg{};
    if (!manifest.vision_params) return cfg;
    const auto &vp = *manifest.vision_params;
    auto u32 = [&](std::string_view k, uint32_t def) {
        auto p = vp.find(k);
        return (p && p->is<int64_t>() && p->get<int64_t>() > 0) ? uint32_t(p->get<int64_t>()) : def;
    };
    auto u64 = [&](std::string_view k, uint64_t def) {
        auto p = vp.find(k);
        return (p && p->is<int64_t>() && p->get<int64_t>() > 0) ? uint64_t(p->get<int64_t>()) : def;
    };
    cfg.patch_size = u32("patch_size", 16);
    cfg.spatial_merge = u32("spatial_merge_size", 2);
    cfg.min_pixels = u64("image_min_pixels", 65536);
    cfg.max_pixels = u64("image_max_pixels", 1048576);
    auto vec3 = [&](std::string_view k, std::array<float, 3> def) {
        auto p = vp.find(k);
        if (!p || !p->is<Array>() || p->get<Array>().size() != 3) return def;
        const auto &a = p->get<Array>();
        for (size_t i = 0; i < 3; ++i)
            def[i] = a[i].is<double>() ? float(a[i].get<double>()) : float(a[i].get<int64_t>());
        return def;
    };
    cfg.mean = vec3("image_mean", cfg.mean);
    cfg.std = vec3("image_std", cfg.std);
    return cfg;
}

ParsedContent parse_content(const Value &msg, const VisionPreprocConfig &base_cfg, bool vision_enabled) {
    ParsedContent out;
    auto v = field(msg, "content");
    if (!v) return out;
    if (v->is<std::string>()) {
        out.text = v->get<std::string>();
        return out;
    }
    for (auto &part : v->get<Array>()) {
        const auto &type = part.at("type").get<std::string>();
        if (type == "text") {
            out.text += part.at("text").get<std::string>();
        } else if (type == "image_url") {
            if (!vision_enabled)
                throw BadRequest{"Model bundle has no vision weights (pack mmproj with tools/pack_slab.py --mmproj-only)"};
            const auto &iu = part.at("image_url");
            std::string url;
            std::string detail = "auto";
            if (iu.is<std::string>()) {
                url = iu.get<std::string>();
            } else {
                url = iu.at("url").get<std::string>();
                if (auto d = field(iu, "detail")) detail = d->get<std::string>();
            }
            auto raw = decode_image_data_uri(url);
            auto rgb = decode_image_bytes(raw);
            auto prep = prepare_qwen_image(rgb, raw, vision_budget(base_cfg, detail));
            out.images.push_back(ChatImagePart{
                out.text.size(), prep.n_tokens, prep.grid_w, prep.grid_h, prep.key_hash,
            });
            out.prepared.push_back(std::move(prep));
        } else {
            throw BadRequest{"Unsupported content part type: " + type};
        }
    }
    return out;
}

ChatMessage message(const Value &v, const VisionPreprocConfig &base_cfg, bool vision_enabled,
                    std::vector<PreparedImage> *prepared_out = nullptr) {
    auto parsed = parse_content(v, base_cfg, vision_enabled);
    ChatMessage m{v.at("role").get<std::string>(), std::move(parsed.text)};
    m.images = std::move(parsed.images);
    if (prepared_out) {
        for (auto &p : parsed.prepared) prepared_out->push_back(std::move(p));
    }
    if (m.role == "assistant") {
        auto reasoning = field(v, "reasoning_content");
        if (!reasoning) reasoning = field(v, "reasoning");
        if (reasoning) m.reasoning_content = reasoning->get<std::string>();
        if (auto calls = field(v, "tool_calls")) {
            for (auto &item : calls->get<Array>()) {
                auto &fn = item.at("function");
                auto &args = fn.at("arguments");
                ToolCall call;
                if (auto id = field(item, "id")) call.id = id->get<std::string>();
                call.name = fn.at("name").get<std::string>();
                call.arguments = args.is<std::string>() ? json::parse(args.get<std::string>()) : args;
                if (call.name.empty() || !call.arguments.is<Object>()) throw BadRequest{"Invalid tool call"};
                m.tool_calls.push_back(std::move(call));
            }
        }
    } else if (m.role == "tool") {
        if (auto id = field(v, "tool_call_id")) m.tool_call_id = id->get<std::string>();
    } else if (!field(v, "content")) {
        throw BadRequest{"Missing message content"};
    }
    return m;
}

constexpr std::pair<const char *, const char *> aliases[] = {{"Swift-Low", "low"}, {"Swift-High", "high"}};

ChatRequest thinking(const Value &v, const ServerConfig &config, std::string &alias) {
    ChatRequest opts;
    if (auto model = field(v, "model")) {
        for (auto [name, effort] : aliases) {
            if (*model == name) {
                alias = name;
                opts.reasoning_effort = effort;
            }
        }
    }
    auto kwargs = field(v, "chat_template_kwargs");
    if (kwargs && !kwargs->is<Object>()) throw BadRequest{"Invalid chat_template_kwargs"};
    auto option = [&](const char *key) {
        auto p = field(v, key);
        return p || !kwargs ? p : field(*kwargs, key);
    };
    if (auto p = option("preserve_thinking")) opts.preserve_thinking = p->get<bool>();
    if (auto p = option("enable_thinking")) opts.enable_thinking = p->get<bool>();
    if (auto p = option("reasoning_effort")) {
        opts.reasoning_effort = p->get<std::string>();
    } else if (!opts.reasoning_effort) {
        if (!opts.enable_thinking) opts.enable_thinking = config.default_enable_thinking;
        opts.reasoning_effort = config.default_reasoning_effort;
        if (opts.enable_thinking == false) opts.reasoning_effort = "off";
        if (opts.enable_thinking == true && opts.reasoning_effort == "off") opts.reasoning_effort = "high";
    }
    return opts;
}

struct Completion {
    ChatRequest chat;
    std::string alias;
    size_t system_tokens = 0;
    SamplingParams sampling;
    std::vector<ToolSpec> tools;
    Tokens prompt, response_prefix;
    std::vector<ImageSpan> images;
    std::vector<PreparedImage> prepared_images;
    uint32_t limit;
    bool stream = false, include_usage = false;
};

Completion parse_completion(std::string_view body, const ServerConfig &config, const Tokenizer &tokenizer,
                            uint32_t context, const ModelManifest &manifest, bool vision_enabled) {
    try {
        auto v = json::parse(body);
        Completion r;
        r.chat = thinking(v, config, r.alias);
        if (!manifest.chat_format.empty()) r.chat.format = manifest.chat_format;
        r.chat.effort();
        if (auto p = field(v, "stream")) r.stream = p->get<bool>();
        if (auto opts = field(v, "stream_options")) {
            if (!opts->is<Object>()) throw BadRequest{"Invalid stream_options"};
            if (auto p = field(*opts, "include_usage")) r.include_usage = p->get<bool>();
        }
        auto number = [&](const char *key, float fallback) {
            auto p = field(v, key);
            if (!p) return fallback;
            double n = p->is<double>() ? p->get<double>() : double(p->get<int64_t>());
            if (std::abs(n) > std::numeric_limits<float>::max()) throw BadRequest{"Number out of range"};
            return float(n);
        };
        auto &s = r.sampling;
        s.temperature = number("temperature", config.default_temperature);
        s.top_p = number("top_p", 0.95f);
        s.min_p = number("min_p", 0);
        s.repeat_penalty = number(field(v, "repeat_penalty") ? "repeat_penalty" : "repetition_penalty", 1);
        s.presence_penalty = number("presence_penalty", config.default_presence_penalty);
        s.frequency_penalty = number("frequency_penalty", config.default_frequency_penalty);
        auto k = field(v, "top_k");
        auto top_k = k ? k->get<int64_t>() : 20;
        auto last_n = field(v, "repeat_last_n");
        auto repeat_last_n = last_n ? last_n->get<int64_t>() : 64;
        if (s.temperature < 0 || s.min_p < 0 || s.min_p > 1 || s.top_p < 0 || s.top_p > 1 ||
            s.repeat_penalty <= 0 || s.presence_penalty < -2 || s.presence_penalty > 2 ||
            s.frequency_penalty < -2 || s.frequency_penalty > 2 || repeat_last_n < 0 ||
            !std::in_range<uint32_t>(top_k))
            throw BadRequest{"Invalid sampling parameters"};
        s.top_k = uint32_t(top_k);
        s.repeat_last_n = size_t(repeat_last_n);
        auto seed = field(v, "seed");
        s.seed = seed ? uint64_t(seed->get<int64_t>()) : std::random_device{}();
        if (auto stop = field(v, "stop")) {
            if (stop->is<std::string>())
                s.stop_strings.push_back(stop->get<std::string>());
            else
                for (auto &item : stop->get<Array>()) s.stop_strings.push_back(item.get<std::string>());
            for (auto &word : s.stop_strings)
                if (word.empty()) throw BadRequest{"Empty stop string"};
        }
        auto max = field(v, "max_completion_tokens");
        if (!max) max = field(v, "max_tokens");
        int64_t limit = max ? max->get<int64_t>() : 2048;
        if (limit <= 0) throw BadRequest{"Token limit must be positive"};

        const auto base_cfg = preproc_from_manifest(manifest);
        std::vector<ChatMessage> messages;
        for (auto &item : v.at("messages").get<Array>())
            messages.push_back(message(item, base_cfg, vision_enabled, &r.prepared_images));
        if (messages.empty()) throw BadRequest{"Expected at least one message"};
        if (auto tools = field(v, "tools")) {
            for (auto &item : tools->get<Array>()) {
                auto fn = field(item, "function");
                if ((field(item, "type") && item.at("type") != "function") ||
                    (fn ? *fn : item).at("name").get<std::string>().empty())
                    throw BadRequest{"Invalid function definition"};
                r.tools.push_back({item});
            }
        }
        r.prompt = tokenize_chat(tokenizer, messages, r.tools, r.chat, &r.system_tokens, &r.images);
        if (r.prompt.size() >= context) throw BadRequest{"Prompt exceeds context"};
        if (auto p = field(v, "response_prefix")) {
            if (r.chat.effort() != "off" || !r.tools.empty())
                throw BadRequest{"response_prefix requires reasoning off and no tools"};
            r.response_prefix = tokenizer.encode(p->get<std::string>());
        }
        r.limit = uint32_t(std::min<int64_t>(limit, context));
        return r;
    } catch (const std::bad_variant_access &) {
        throw BadRequest{"Invalid request field type"};
    } catch (const std::logic_error &e) {
        throw BadRequest{e.what()};
    }
}

Value tool_json(const ToolCall &call, size_t index) {
    return Object{{"id", call.id}, {"index", index}, {"type", "function"},
                  {"function", Object{{"name", call.name}, {"arguments", call.arguments.dump()}}}};
}

class Response {
    Connection &conn_;
    const std::string &model_;
    const std::string id_;
    const int64_t created_ = std::time(nullptr);
    uint64_t &call_seq_;

    Value envelope(Array choices, Value usage = nullptr) const {
        Object out{{"id", id_}, {"created", created_}, {"model", model_},
                   {"object", conn_.streaming ? "chat.completion.chunk" : "chat.completion"},
                   {"choices", std::move(choices)}};
        if (!usage.is<std::nullptr_t>()) out.emplace_back("usage", std::move(usage));
        return out;
    }

    void chunk(Object delta, Value reason = nullptr) const {
        conn_.event(envelope({Object{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", reason}}}));
    }

public:
    ChatMessage assistant{"assistant", ""};

    Response(Connection &conn, const std::string &model, uint64_t seq, uint64_t &call_seq)
        : conn_(conn), model_(model), id_("chatcmpl-" + std::to_string(seq)), call_seq_(call_seq) {}

    void begin() {
        conn_.begin_stream();
        chunk({{"role", "assistant"}});
    }

    void emit(StreamDelta delta) {
        Object data;
        if (!delta.reasoning_delta.empty()) {
            assistant.reasoning_content += delta.reasoning_delta;
            if (conn_.streaming) data.emplace_back("reasoning_content", std::move(delta.reasoning_delta));
        }
        if (!delta.content_delta.empty()) {
            assistant.content += delta.content_delta;
            if (conn_.streaming) data.emplace_back("content", std::move(delta.content_delta));
        }
        Array calls;
        for (auto &call : delta.tool_calls) {
            call.id = "call_" + std::to_string(++call_seq_);
            if (conn_.streaming) calls.push_back(tool_json(call, assistant.tool_calls.size()));
            assistant.tool_calls.push_back(std::move(call));
        }
        if (!calls.empty()) data.emplace_back("tool_calls", std::move(calls));
        if (!data.empty()) chunk(std::move(data));
    }

    void finish(const char *reason, size_t prompt, size_t cached, size_t generated, bool include_usage) const {
        Value usage = Object{{"prompt_tokens", prompt}, {"completion_tokens", generated},
                             {"total_tokens", prompt + generated},
                             {"prompt_tokens_details", Object{{"cached_tokens", cached}}}};
        if (conn_.streaming) {
            chunk({}, reason);
            if (include_usage) conn_.event(envelope({}, usage));
            conn_.send_all("data: [DONE]\n\n");
            return;
        }
        Object msg{{"role", "assistant"}, {"content", assistant.content}};
        if (!assistant.reasoning_content.empty()) msg.emplace_back("reasoning_content", assistant.reasoning_content);
        Array calls;
        for (auto &call : assistant.tool_calls) calls.push_back(tool_json(call, calls.size()));
        if (!calls.empty()) msg.emplace_back("tool_calls", std::move(calls));
        Object choice{{"index", 0}, {"message", std::move(msg)}, {"finish_reason", reason}};
        conn_.reply("200 OK", envelope({std::move(choice)}, usage));
    }
};

// Retain only suffixes that can still complete a stop string.
class Output {
    StreamingDecoder decoder_;
    StreamParser parser_;
    Response &response_;
    const std::vector<std::string> &stops_;
    std::string pending_;

    bool feed(std::string text) {
        if (stops_.empty()) {
            response_.emit(parser_.feed(text));
            return false;
        }
        pending_ += text;
        size_t end = std::string::npos, keep = 0;
        for (auto &stop : stops_) {
            end = std::min(end, pending_.find(stop));
            for (size_t n = std::min(pending_.size(), stop.size() - 1); n > keep; --n) {
                if (pending_.ends_with(std::string_view(stop).substr(0, n))) {
                    keep = n;
                    break;
                }
            }
        }
        bool found = end != std::string::npos;
        if (!found) end = pending_.size() - keep;
        response_.emit(parser_.feed(std::string_view(pending_).substr(0, end)));
        pending_.erase(0, found ? std::string::npos : end);
        return found;
    }

public:
    Output(const Tokenizer &t, const Completion &r, Response &response)
        : decoder_(t), parser_(r.chat.effort() != "off", r.tools, r.chat.format == "nemochonk"), response_(response),
          stops_(r.sampling.stop_strings) {}

    bool push(uint32_t token) { return feed(decoder_.push(token)); }

    bool finish(bool matched) {
        if (!matched) {
            matched = feed(decoder_.finish());
            response_.emit(parser_.feed(pending_));
        }
        response_.emit(parser_.finish());
        return matched;
    }
};

class ThinkLoopDetector {
    size_t window_, gram_, stride_, next_check_, streak_ = 0;

    static uint64_t mix(uint64_t h, uint32_t id) {
        h ^= uint64_t(id) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    }

public:
    ThinkLoopDetector(size_t window, size_t gram, size_t stride)
        : window_(window), gram_(gram), stride_(std::max<size_t>(1, stride)), next_check_(window) {}

    bool check(std::span<const uint32_t> generated) {
        if (window_ <= gram_ || generated.size() < next_check_) return false;
        next_check_ += stride_;
        auto span = generated.last(window_);
        size_t total = window_ - gram_ + 1;
        std::unordered_set<uint64_t> seen;
        seen.reserve(total);
        size_t dups = 0;
        for (size_t i = 0; i < total; ++i) {
            uint64_t h = 0xcbf29ce484222325ull;
            for (size_t j = 0; j < gram_; ++j) h = mix(h, span[i + j]);
            if (!seen.insert(h).second) ++dups;
        }
        if (dups * 100 >= total * 45) return ++streak_ >= 2;
        streak_ = 0;
        return false;
    }
};

void error_response(const Connection &conn, const char *status, const std::string &message) {
    auto type = status[0] == '5' ? "server_error" : "invalid_request_error";
    Value error = Object{{"error", Object{{"message", message}, {"type", type}}}};
    if (conn.streaming) {
        conn.event(error);
        conn.send_all("data: [DONE]\n\n");
    } else {
        conn.reply(status, error);
    }
}

} // namespace

Server::Server(Engine &engine, const Tokenizer &tokenizer, PrefixCache &cache, ServerConfig config)
    : engine_(engine), tokenizer_(tokenizer), cache_(cache), config_(std::move(config)) {
    ChatRequest defaults{config_.default_reasoning_effort};
    defaults.format = engine_.manifest().chat_format;
    defaults.effort();
    if (!is_loopback(config_.host) && config_.api_key.empty())
        throw std::invalid_argument("Non-loopback --host requires --api-key");
    if (config_.cors_origin.empty() && is_loopback(config_.host)) config_.cors_origin = "*";
    addrinfo hints{}, *list = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    int rc = getaddrinfo(config_.host.c_str(), std::to_string(config_.port).c_str(), &hints, &list);
    if (rc) throw std::invalid_argument(gai_strerror(rc));
    std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> addresses(list, freeaddrinfo);
    int error = EADDRNOTAVAIL;
    for (auto *a = list; a; a = a->ai_next) {
        int fd = socket(a->ai_family, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
        if (fd < 0) {
            error = errno;
            continue;
        }
        int one = 1;
        sockaddr_storage addr{};
        socklen_t len = sizeof addr;
        if (!setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) &&
            !bind(fd, a->ai_addr, a->ai_addrlen) && !listen(fd, 64) &&
            !getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len)) {
            listener_ = fd;
            port_ = ntohs(addr.ss_family == AF_INET ? reinterpret_cast<sockaddr_in *>(&addr)->sin_port
                                                    : reinterpret_cast<sockaddr_in6 *>(&addr)->sin6_port);
            return;
        }
        error = errno;
        close(fd);
    }
    throw std::system_error(error, std::generic_category(), "Cannot listen");
}

Server::~Server() {
    if (listener_ >= 0) close(listener_);
}

void Server::run() {
    // A speculative connection must not block other clients. Only one worker owns the engine.
    std::atomic<int> error{0};
    auto worker = [&] {
        while (!stopping_) {
            pollfd p{listener_, POLLIN, 0};
            int ready = poll(&p, 1, 100);
            if (!ready || (ready < 0 && errno == EINTR)) continue;
            int fd = ready < 0 ? -1 : accept4(listener_, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
            if (fd < 0) {
                if (errno == EAGAIN || errno == EINTR || errno == ECONNABORTED) continue;
                error = errno;
                stop();
                break;
            }
            int one = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            try {
                handle(fd);
            } catch (const Disconnected &) {
            } catch (const std::exception &e) {
                std::cerr << "HTTP error: " << e.what() << '\n';
            }
            close(fd);
        }
    };
    std::jthread other(worker);
    worker();
    other.join();
    close(std::exchange(listener_, -1));
    if (error) throw std::system_error(error.load(), std::generic_category(), "Accept failed");
}

void Server::handle(int fd) {
    auto hdrs = cors_headers(config_.cors_origin);
    Connection conn(fd, stopping_, hdrs);
    try {
        auto req = conn.read();
        if (req.method == "OPTIONS") {
            conn.send_all("HTTP/1.1 204 No Content\r\n" + hdrs + "\r\n");
            return;
        }
        if (!config_.api_key.empty()) {
            const std::string expected = "Bearer " + config_.api_key;
            if (!constant_time_equal(req.authorization, expected))
                throw BadRequest{"Unauthorized", "401 Unauthorized"};
        }
        const auto &m = engine_.manifest();
        auto context = engine_.max_context();
        if (req.method == "GET" && req.path == "/health") {
            std::lock_guard lock(owner_);
            auto stats = engine_.stats();
            conn.reply("200 OK", Object{{"status", "ok"}, {"model", m.name}, {"arch", m.arch},
                                        {"max_context", context}, {"free_vram_mib", stats.free_vram_bytes >> 20},
                                        {"cache_slots", stats.cache_slots}});
            return;
        }
        if (req.method == "GET" && req.path == "/v1/models") {
            auto model = [](const std::string &id) {
                return Object{{"id", id}, {"object", "model"}, {"created", 0}, {"owned_by", "rdna-infer"}};
            };
            Array models{model(m.name)};
            for (auto [name, effort] : aliases)
                if (m.name != name) models.emplace_back(model(name));
            conn.reply("200 OK", Object{{"object", "list"}, {"data", std::move(models)}});
            return;
        }
        if (req.method != "POST" || req.path != "/v1/chat/completions")
            throw BadRequest{"Unknown endpoint", "404 Not Found"};

        auto r = parse_completion(req.body, config_, tokenizer_, context, m, engine_.supports_vision());
        std::lock_guard lock(owner_);
        if (stopping_) return;
        // The template normalizes whitespace and rewrites JSON tool calls as XML.
        // Reuse sampled IDs only for an exact match of the entire rendered turn.
        auto common = std::ranges::mismatch(rendered_, r.prompt);
        size_t shared = common.in1 - rendered_.begin();
        size_t retained = turns_.size();
        TurnEnd prefix{};
        while (retained) {
            auto end = turns_[retained - 1];
            if (end.rendered <= shared && end.generated + r.prompt.size() - end.rendered < context) {
                prefix = end;
                break;
            }
            --retained;
        }
        Tokens ids(generated_.begin(), generated_.begin() + prefix.generated);
        ids.insert(ids.end(), r.prompt.begin() + prefix.rendered, r.prompt.end());
        const size_t prompt = ids.size();
        const size_t limit = std::min<size_t>(r.limit, context - prompt);
        if (r.response_prefix.size() > limit) throw BadRequest{"Response prefix exceeds completion budget"};
        Response response(conn, r.alias.empty() ? m.name : r.alias, ++request_seq_, call_seq_);
        Output output(tokenizer_, r, response);
        std::mt19937_64 rng(r.sampling.seed);
        if (r.stream) {
            conn.check();
            response.begin();
        }

        auto before = engine_.stats();
        size_t cached = 0;
        const char *reason = "stop";
        bool loop_broken = false;
        bool prefilled = false;
        try {
            std::span<const float> logits;
            if (r.images.empty()) {
                logits = cache_.prefill(engine_, ids, config_.prefix_checkpoint_stride, r.system_tokens,
                                        [&] { conn.check(); });
            } else {
                // Encode any uncached images into host-RAM LRU cache and run multimodal prefill.
                for (size_t idx = 0; idx < r.images.size(); ++idx) {
                    auto &span = r.images[idx];
                    const auto *hit = vision_cache_.find(span.key_hash);
                    if (!hit) {
                        auto emb = engine_.encode_image(r.prepared_images[idx]);
                        const uint32_t embd_dim = span.n_tokens ? uint32_t(emb.size() / span.n_tokens) : 0;
                        hit = vision_cache_.put(VisionEmbeddingCache::Entry{
                            span.key_hash, span.grid_w, span.grid_h, span.n_tokens, embd_dim, std::move(emb),
                        });
                    }
                    if (!hit) throw std::runtime_error("Image embedding exceeds vision cache capacity");
                    span.embeddings = hit->data.data();
                }
                if (engine_.current_pos()) engine_.reset();
                logits = engine_.prefill_multimodal(ids, r.images, 0, [&] { conn.check(); });
                cache_.record_live(ids);
            }
            prefilled = true;
            auto count = engine_.stats().prefill_tokens - before.prefill_tokens;
            cached = prompt - count;
            bool matched = false;
            bool thinking = r.chat.effort() != "off";
            auto end_marker = r.chat.format == "nemochonk" ? "[/THINK]" : "</think>";
            auto close_think = thinking && config_.think_loop_breaker ? tokenizer_.encode(end_marker, true) : Tokens{};
            const std::optional<uint32_t> close_think_id =
                close_think.size() == 1 ? std::optional<uint32_t>(close_think.front()) : std::nullopt;
            ThinkLoopDetector loop_detector(config_.think_loop_window, config_.think_loop_gram,
                                            config_.think_loop_stride);
            auto force = [&]() -> std::optional<uint32_t> {
                if (r.stream) conn.check();
                if (stopping_) throw Disconnected{};
                // Commit supplied text through the normal decoder, stop handling and usage counters.
                size_t step = ids.size() - prompt;
                bool force_close =
                    thinking && close_think_id && step >= r.response_prefix.size() &&
                    loop_detector.check(std::span(ids).subspan(prompt));
                if (force_close) {
                    loop_broken = true;
                    return close_think_id;
                }
                if (step < r.response_prefix.size()) return r.response_prefix[step];
                return std::nullopt;
            };
            auto emit = [&](uint32_t id) {
                if (close_think_id && id == *close_think_id) thinking = false;
                matched = output.push(id);
                if (r.stream) conn.check();
                return matched;
            };
            decode_tokens(engine_, ids, logits, r.sampling, rng, limit, config_.spec_max_k, true, force, emit);
            matched = output.finish(matched);
            cache_.record_live(ids);
            if (ids.size() > prompt) cache_.save_checkpoint(engine_, ids);
            if (!response.assistant.tool_calls.empty())
                reason = "tool_calls";
            else if (!matched && ids.size() - prompt == limit)
                reason = "length";

            if (!matched && ids.size() - prompt < limit && r.chat.preserve_thinking) {
                auto reply = tokenize_reply(tokenizer_, response.assistant, r.chat);
                auto end = tokenizer_.encode("<|im_end|>\n", true);
                r.prompt.insert(r.prompt.end(), reply.begin(), reply.end());
                Tokens history = ids;
                history.insert(history.end(), end.begin(), end.end());
                turns_.resize(retained);
                turns_.push_back({r.prompt.size(), history.size()});
                generated_ = std::move(history);
                rendered_ = std::move(r.prompt);
            }
            response.finish(reason, prompt, cached, ids.size() - prompt, r.include_usage);
        } catch (const Disconnected &) {
            if (!prefilled) {
                cache_.record_live({});
                engine_.reset();
                return;
            }
            cache_.record_live(std::span(ids).first(engine_.current_pos()));
            ids.resize(engine_.current_pos());
            reason = "disconnected";
        } catch (...) {
            cache_.record_live({});
            engine_.reset();
            throw;
        }
        auto after = engine_.stats();
        double ms = after.decode_ms - before.decode_ms;
        std::cerr << "prompt_tok=" << prompt << " cached_tok=" << cached << " effort=" << r.chat.effort()
                  << " prefill_ms=" << after.prefill_ms - before.prefill_ms << " gen_tok=" << ids.size() - prompt
                  << " decode_tok_s=" << (ms > 0 ? 1000 * (after.decode_tokens - before.decode_tokens) / ms : 0)
                  << " finish_reason=" << reason
                  << (loop_broken ? " think_loop_break=1" : "");
        if (config_.stats) std::cerr << " decode_ms=" << ms;
        if (config_.stats && after.l3_reads)
            std::cerr << " l1_hits=" << after.lru_hits - before.lru_hits
                      << " l2_hits=" << after.l2_hits - before.l2_hits
                      << " l3_misses=" << after.l3_reads - before.l3_reads
                      << " expert_read_bytes=" << after.expert_read_bytes - before.expert_read_bytes
                      << " pf_nvme_wait_ms=" << after.nvme_wait_ms - before.nvme_wait_ms;
        if (config_.stats && after.spec_drafted > before.spec_drafted)
            std::cerr << " spec_steps=" << after.spec_steps - before.spec_steps
                      << " spec_drafted=" << after.spec_drafted - before.spec_drafted
                      << " spec_accepted=" << after.spec_accepted - before.spec_accepted
                      << " mtp_ms=" << after.mtp_ms - before.mtp_ms;
        std::cerr << '\n';
    } catch (const BadRequest &e) {
        error_response(conn, e.status, e.message);
    } catch (const std::exception &e) {
        std::cerr << "Completion failed: " << e.what() << '\n';
        error_response(conn, "500 Internal Server Error", "Internal server error");
    }
}

} // namespace rdna
