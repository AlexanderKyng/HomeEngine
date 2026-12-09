#pragma once

// Minimal JSON value/parser/writer for the OpenAI-compatible server.
// Supports objects, arrays, strings (with escapes), numbers, bool, null.
// Numbers are stored as double plus the raw literal to preserve integers.

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace homeengine::json {

class Value {
public:
    enum class Kind { Null, Bool, Number, String, Array, Object };

    Value() : kind_(Kind::Null) {}
    static Value boolean(bool b) { Value v; v.kind_ = Kind::Bool; v.bool_ = b; return v; }
    static Value number(double d, std::string raw = {}) {
        Value v;
        v.kind_ = Kind::Number;
        v.number_ = d;
        v.raw_ = std::move(raw);
        if (v.raw_.empty()) v.raw_ = format_number(d);
        return v;
    }
    static Value integer(std::int64_t i) { return number(static_cast<double>(i), std::to_string(i)); }
    static Value string(std::string s) { Value v; v.kind_ = Kind::String; v.string_ = std::move(s); return v; }
    static Value array(std::vector<Value> a) { Value v; v.kind_ = Kind::Array; v.array_ = std::move(a); return v; }
    static Value object(std::map<std::string, Value> o) {
        Value v;
        v.kind_ = Kind::Object;
        v.object_ = std::move(o);
        return v;
    }

    [[nodiscard]] Kind kind() const noexcept { return kind_; }
    [[nodiscard]] bool is_null() const noexcept { return kind_ == Kind::Null; }
    [[nodiscard]] bool is_bool() const noexcept { return kind_ == Kind::Bool; }
    [[nodiscard]] bool is_number() const noexcept { return kind_ == Kind::Number; }
    [[nodiscard]] bool is_string() const noexcept { return kind_ == Kind::String; }
    [[nodiscard]] bool is_array() const noexcept { return kind_ == Kind::Array; }
    [[nodiscard]] bool is_object() const noexcept { return kind_ == Kind::Object; }

    [[nodiscard]] bool as_bool() const { return bool_; }
    [[nodiscard]] double as_number() const { return number_; }
    [[nodiscard]] std::int64_t as_integer() const { return static_cast<std::int64_t>(number_); }
    [[nodiscard]] const std::string& as_string() const { return string_; }
    [[nodiscard]] const std::vector<Value>& as_array() const { return array_; }
    [[nodiscard]] std::vector<Value>& as_array() { return array_; }
    [[nodiscard]] const std::map<std::string, Value>& as_object() const { return object_; }
    [[nodiscard]] std::map<std::string, Value>& as_object() { return object_; }

    // Object accessors: return nullptr when absent or wrong type.
    [[nodiscard]] const Value* find(std::string_view key) const {
        if (kind_ != Kind::Object) return nullptr;
        auto it = object_.find(std::string(key));
        return it == object_.end() ? nullptr : &it->second;
    }
    [[nodiscard]] const Value* get(std::string_view key) const { return find(key); }
    [[nodiscard]] bool get_bool(std::string_view key, bool fallback = false) const {
        const Value* v = find(key);
        return (v && v->is_bool()) ? v->as_bool() : fallback;
    }
    [[nodiscard]] double get_number(std::string_view key, double fallback = 0.0) const {
        const Value* v = find(key);
        return (v && v->is_number()) ? v->as_number() : fallback;
    }
    [[nodiscard]] std::int64_t get_integer(std::string_view key, std::int64_t fallback = 0) const {
        const Value* v = find(key);
        return (v && v->is_number()) ? v->as_integer() : fallback;
    }
    [[nodiscard]] std::string get_string(std::string_view key, std::string fallback = {}) const {
        const Value* v = find(key);
        return (v && v->is_string()) ? v->as_string() : fallback;
    }

    [[nodiscard]] std::string dump() const;
    [[nodiscard]] static std::string escape(std::string_view s);
    [[nodiscard]] static Value parse(std::string_view text);  // throws std::runtime_error on error

private:
    static std::string format_number(double d);

    Kind kind_ = Kind::Null;
    bool bool_ = false;
    double number_ = 0.0;
    std::string raw_;
    std::string string_;
    std::vector<Value> array_;
    std::map<std::string, Value> object_;
};

}  // namespace homeengine::json
