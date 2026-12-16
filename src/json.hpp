#pragma once

#include "utf8.hpp"

#include <charconv>
#include <cmath>
#include <concepts>
#include <limits>
#include <utility>
#include <variant>
#include <vector>

namespace rdna::json {

struct Value {
    using Array = std::vector<Value>;
    using Object = std::vector<std::pair<std::string, Value>>;
    std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object> data;

    Value(std::nullptr_t = nullptr) : data(nullptr) {}
    Value(bool v) : data(v) {}
    template <std::integral T> Value(T v) : data(int64_t(v)) {
        if (!std::in_range<int64_t>(v)) throw std::out_of_range("JSON integer");
    }
    Value(double v) : data(v) {}
    Value(const char *v) : data(std::string(v)) {}
    Value(std::string v) : data(std::move(v)) {}
    Value(Array v) : data(std::move(v)) {}
    Value(Object v) : data(std::move(v)) {}

    bool operator==(const Value &) const = default;
    template <class T> bool is() const { return std::holds_alternative<T>(data); }
    template <class T> const T &get() const { return std::get<T>(data); }
    template <class T> T &get() { return std::get<T>(data); }

    const Value *find(std::string_view key) const {
        if (is<Object>())
            for (const auto &[name, value] : get<Object>())
                if (name == key) return &value;
        return nullptr;
    }
    const Value &at(std::string_view key) const {
        if (auto v = find(key)) return *v;
        throw std::out_of_range("Missing JSON key: " + std::string(key));
    }

    std::string dump(bool spaced = false) const;
};

namespace detail {

class Parser {
    std::string_view s;

    [[noreturn]] static void fail() { throw std::invalid_argument("Invalid JSON"); }
    char peek() const { return s.empty() ? '\0' : s.front(); }
    bool take(char c) {
        if (s.empty() || s.front() != c) return false;
        s.remove_prefix(1);
        return true;
    }
    void require(char c) {
        if (!take(c)) fail();
    }
    void ws() {
        while (peek() == ' ' || peek() == '\n' || peek() == '\r' || peek() == '\t') s.remove_prefix(1);
    }
    char32_t hex4() {
        char32_t cp = 0;
        for (int i = 0; i < 4; ++i) {
            char c = peek();
            cp *= 16;
            if (c >= '0' && c <= '9')
                cp += c - '0';
            else if (c >= 'a' && c <= 'f')
                cp += c - 'a' + 10;
            else if (c >= 'A' && c <= 'F')
                cp += c - 'A' + 10;
            else
                fail();
            s.remove_prefix(1);
        }
        return cp;
    }
    std::string string() {
        require('"');
        std::string out;
        while (!take('"')) {
            if (static_cast<unsigned char>(peek()) < 32) fail();
            if (!take('\\')) {
                auto before = s;
                utf8::take(s);
                out.append(before.substr(0, before.size() - s.size()));
                continue;
            }
            if (s.empty()) fail();
            char c = peek();
            s.remove_prefix(1);
            switch (c) {
            case '"':
            case '/':
            case '\\': out += c; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                char32_t cp = hex4();
                if (cp >= 0xd800 && cp <= 0xdbff) {
                    require('\\');
                    require('u');
                    char32_t low = hex4();
                    if (low < 0xdc00 || low > 0xdfff) fail();
                    cp = 0x10000 + (cp - 0xd800) * 1024 + low - 0xdc00;
                }
                utf8::append(out, cp);
                break;
            }
            default: fail();
            }
        }
        return out;
    }
    void digits() {
        if (peek() < '0' || peek() > '9') fail();
        while (peek() >= '0' && peek() <= '9') s.remove_prefix(1);
    }
    Value number() {
        const char *begin = s.data();
        take('-');
        if (!take('0')) digits();
        bool real = take('.');
        if (real) digits();
        if (take('E') || take('e')) {
            real = true;
            if (!take('+')) take('-');
            digits();
        }
        if (!real) {
            int64_t i;
            if (std::from_chars(begin, s.data(), i).ec != std::errc{}) fail();
            return i;
        }
        double d;
        auto [p, ec] = std::from_chars(begin, s.data(), d);
        if (ec != std::errc{} || p != s.data() || !std::isfinite(d)) fail();
        return d;
    }
    Value value(unsigned depth) {
        if (depth > 512) fail();
        ws();
        if (peek() == '"') return string();
        if (take('[')) {
            Value::Array items;
            ws();
            if (take(']')) return items;
            do {
                items.push_back(value(depth + 1));
                ws();
            } while (take(','));
            require(']');
            return items;
        }
        if (take('{')) {
            Value obj(Value::Object{});
            ws();
            if (take('}')) return obj;
            do {
                ws();
                auto key = string();
                if (obj.find(key)) fail();
                ws();
                require(':');
                obj.get<Value::Object>().emplace_back(std::move(key), value(depth + 1));
                ws();
            } while (take(','));
            require('}');
            return obj;
        }
        if (s.starts_with("true")) {
            s.remove_prefix(4);
            return true;
        }
        if (s.starts_with("false")) {
            s.remove_prefix(5);
            return false;
        }
        if (s.starts_with("null")) {
            s.remove_prefix(4);
            return nullptr;
        }
        return number();
    }

public:
    explicit Parser(std::string_view text) : s(text) {}
    Value parse() {
        auto v = value(0);
        ws();
        if (!s.empty()) fail();
        return v;
    }
};

inline void quote(std::string &out, std::string_view s) {
    constexpr char hex[] = "0123456789abcdef";
    out += '"';
    while (!s.empty()) {
        auto before = s;
        auto c = utf8::take(s);
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 32) {
                out += "\\u00";
                out += hex[c >> 4];
                out += hex[c & 15];
            } else
                out.append(before.substr(0, before.size() - s.size()));
        }
    }
    out += '"';
}

inline void write(std::string &out, const Value &v, bool spaced) {
    if (v.is<std::nullptr_t>())
        out += "null";
    else if (v.is<bool>())
        out += v.get<bool>() ? "true" : "false";
    else if (v.is<int64_t>())
        out += std::to_string(v.get<int64_t>());
    else if (v.is<double>()) {
        double d = v.get<double>();
        if (!std::isfinite(d)) throw std::invalid_argument("Non-finite JSON number");
        char buf[64];
        auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::general);
        if (ec != std::errc{}) throw std::runtime_error("JSON number formatting failed");
        std::string_view number(buf, end);
        out += number;
        if (number.find_first_of(".eE") == number.npos) out += ".0";
    } else if (v.is<std::string>())
        quote(out, v.get<std::string>());
    else {
        const bool array = v.is<Value::Array>();
        out += array ? '[' : '{';
        bool first = true;
        auto separator = [&] {
            if (!first) out += spaced ? ", " : ",";
            first = false;
        };
        if (array) {
            for (const auto &item : v.get<Value::Array>()) {
                separator();
                write(out, item, spaced);
            }
        } else {
            for (const auto &[key, item] : v.get<Value::Object>()) {
                separator();
                quote(out, key);
                out += spaced ? ": " : ":";
                write(out, item, spaced);
            }
        }
        out += array ? ']' : '}';
    }
}

} // namespace detail

inline Value parse(std::string_view text) {
    return detail::Parser(text).parse();
}
inline std::string Value::dump(bool spaced) const {
    std::string out;
    detail::write(out, *this, spaced);
    return out;
}
inline std::string dump(const Value &v) {
    return v.dump();
}

} // namespace rdna::json
