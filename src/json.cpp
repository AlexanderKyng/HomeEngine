#include "homeengine/json.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>

namespace homeengine::json {

std::string Value::format_number(double d) {
    if (std::isnan(d) || std::isinf(d)) return "null";
    char buf[40];
    if (d == std::floor(d) && std::fabs(d) < 1e15) {
        std::snprintf(buf, sizeof(buf), "%.0f", d);
        return buf;
    }
    std::snprintf(buf, sizeof(buf), "%.17g", d);
    return buf;
}

std::string Value::escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string Value::dump() const {
    switch (kind_) {
        case Kind::Null: return "null";
        case Kind::Bool: return bool_ ? "true" : "false";
        case Kind::Number: return raw_;
        case Kind::String: return "\"" + escape(string_) + "\"";
        case Kind::Array: {
            std::string out = "[";
            for (std::size_t i = 0; i < array_.size(); ++i) {
                if (i) out += ",";
                out += array_[i].dump();
            }
            return out + "]";
        }
        case Kind::Object: {
            std::string out = "{";
            bool first = true;
            for (const auto& [k, v] : object_) {
                if (!first) out += ",";
                first = false;
                out += "\"" + escape(k) + "\":" + v.dump();
            }
            return out + "}";
        }
    }
    return "null";
}

namespace {

struct Parser {
    std::string_view text;
    std::size_t pos = 0;

    [[noreturn]] void fail(const std::string& msg) {
        throw std::runtime_error("JSON parse error at offset " + std::to_string(pos) + ": " + msg);
    }

    void skip_ws() {
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r'))
            ++pos;
    }

    char peek() {
        skip_ws();
        if (pos >= text.size()) fail("unexpected end of input");
        return text[pos];
    }

    void expect(char c) {
        if (peek() != c) fail(std::string("expected '") + c + "'");
        ++pos;
    }

    Value parse_value() {
        const char c = peek();
        switch (c) {
            case '{': return parse_object();
            case '[': return parse_array();
            case '"': return Value::string(parse_string());
            case 't':
                if (text.substr(pos, 4) != "true") fail("invalid literal");
                pos += 4;
                return Value::boolean(true);
            case 'f':
                if (text.substr(pos, 5) != "false") fail("invalid literal");
                pos += 5;
                return Value::boolean(false);
            case 'n':
                if (text.substr(pos, 4) != "null") fail("invalid literal");
                pos += 4;
                return Value();
            default: return parse_number();
        }
    }

    Value parse_object() {
        expect('{');
        std::map<std::string, Value> obj;
        if (peek() == '}') { ++pos; return Value::object(std::move(obj)); }
        while (true) {
            std::string key = parse_string();
            expect(':');
            obj[std::move(key)] = parse_value();
            const char c = peek();
            if (c == ',') { ++pos; continue; }
            if (c == '}') { ++pos; break; }
            fail("expected ',' or '}' in object");
        }
        return Value::object(std::move(obj));
    }

    Value parse_array() {
        expect('[');
        std::vector<Value> arr;
        if (peek() == ']') { ++pos; return Value::array(std::move(arr)); }
        while (true) {
            arr.push_back(parse_value());
            const char c = peek();
            if (c == ',') { ++pos; continue; }
            if (c == ']') { ++pos; break; }
            fail("expected ',' or ']' in array");
        }
        return Value::array(std::move(arr));
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            if (pos >= text.size()) fail("unterminated string");
            const char c = text[pos++];
            if (c == '"') break;
            if (c == '\\') {
                if (pos >= text.size()) fail("unterminated escape");
                const char e = text[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos + 4 > text.size()) fail("short \\u escape");
                        unsigned code = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = text[pos++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
                            else fail("invalid \\u hex digit");
                        }
                        // Encode as UTF-8 (surrogate pairs handled by combining two \u escapes).
                        if (code >= 0xD800 && code <= 0xDBFF && pos + 6 <= text.size() &&
                            text[pos] == '\\' && text[pos + 1] == 'u') {
                            unsigned low = 0;
                            std::size_t save = pos;
                            pos += 2;
                            bool ok = true;
                            for (int i = 0; i < 4; ++i) {
                                const char h = text[pos++];
                                low <<= 4;
                                if (h >= '0' && h <= '9') low |= static_cast<unsigned>(h - '0');
                                else if (h >= 'a' && h <= 'f') low |= static_cast<unsigned>(h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') low |= static_cast<unsigned>(h - 'A' + 10);
                                else { ok = false; break; }
                            }
                            if (ok && low >= 0xDC00 && low <= 0xDFFF)
                                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                            else
                                pos = save;
                        }
                        if (code < 0x80) {
                            out.push_back(static_cast<char>(code));
                        } else if (code < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        } else if (code < 0x10000) {
                            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xF0 | (code >> 18)));
                            out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        }
                        break;
                    }
                    default: fail("invalid escape character");
                }
            } else {
                out.push_back(c);
            }
        }
        return out;
    }

    Value parse_number() {
        skip_ws();
        const std::size_t start = pos;
        if (pos < text.size() && (text[pos] == '-' || text[pos] == '+')) ++pos;
        bool digits = false;
        while (pos < text.size() &&
               (std::isdigit(static_cast<unsigned char>(text[pos])) || text[pos] == '.' || text[pos] == 'e' ||
                text[pos] == 'E' || text[pos] == '+' || text[pos] == '-')) {
            if (std::isdigit(static_cast<unsigned char>(text[pos]))) digits = true;
            ++pos;
        }
        if (!digits) fail("invalid number");
        const std::string raw(text.substr(start, pos - start));
        double value = 0.0;
        const auto result = std::from_chars(raw.data(), raw.data() + raw.size(), value);
        if (result.ec != std::errc() || result.ptr != raw.data() + raw.size()) fail("invalid number");
        return Value::number(value, raw);
    }
};

}  // namespace

Value Value::parse(std::string_view text) {
    Parser p{text, 0};
    Value v = p.parse_value();
    p.skip_ws();
    if (p.pos != text.size()) p.fail("trailing characters after JSON value");
    return v;
}

}  // namespace homeengine::json
