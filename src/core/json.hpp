// Minimal JSON value, parser and serializer (RFC 8259).
//
// Objects keep insertion order. Duplicate keys in parsed input resolve to the
// last occurrence. Serialization always emits valid UTF-8: invalid byte
// sequences are replaced with U+FFFD, so tool output can be sent to an API
// without further cleaning.
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace sledge::json {

class Value;
struct Member;
using Array = std::vector<Value>;
using Object = std::vector<Member>;

enum class Type { Null, Bool, Int, Double, String, Array, Object };

class Value {
public:
    Value() noexcept;
    Value(std::nullptr_t) noexcept;
    Value(bool b) noexcept;
    Value(int v) noexcept;
    Value(long v) noexcept;
    Value(long long v) noexcept;
    Value(unsigned v) noexcept;
    Value(unsigned long v) noexcept;
    Value(unsigned long long v) noexcept;
    Value(float v) noexcept;
    Value(double v) noexcept;
    Value(const char* s);
    Value(std::string_view s);
    Value(std::string s);
    Value(Array a);
    Value(Object o);

    Value(const Value& other);
    Value(Value&& other) noexcept;
    Value& operator=(const Value& other);
    Value& operator=(Value&& other) noexcept;
    ~Value();

    static Value array();
    static Value object();

    Type type() const noexcept;
    bool is_null() const noexcept { return type() == Type::Null; }
    bool is_bool() const noexcept { return type() == Type::Bool; }
    bool is_int() const noexcept { return type() == Type::Int; }
    bool is_double() const noexcept { return type() == Type::Double; }
    bool is_number() const noexcept { return is_int() || is_double(); }
    bool is_string() const noexcept { return type() == Type::String; }
    bool is_array() const noexcept { return type() == Type::Array; }
    bool is_object() const noexcept { return type() == Type::Object; }

    // Typed accessors. Mismatched types return the fallback instead of throwing.
    bool as_bool(bool fallback = false) const noexcept;
    int64_t as_int(int64_t fallback = 0) const noexcept;
    double as_double(double fallback = 0.0) const noexcept;
    const std::string& as_string() const noexcept;
    std::string string_or(std::string_view fallback) const;

    const Array& as_array() const noexcept;
    Array& as_array();  // converts a non-array into an empty array first
    const Object& as_object() const noexcept;
    Object& as_object();  // converts a non-object into an empty object first

    size_t size() const noexcept;
    bool empty() const noexcept { return size() == 0; }

    // Arrays.
    void push_back(Value v);
    const Value& operator[](size_t index) const noexcept;
    Value& operator[](size_t index);

    // Objects.
    const Value* find(std::string_view key) const noexcept;
    Value* find(std::string_view key) noexcept;
    bool contains(std::string_view key) const noexcept { return find(key) != nullptr; }
    const Value& get(std::string_view key) const noexcept;  // null when missing
    const Value& operator[](std::string_view key) const noexcept { return get(key); }
    Value& operator[](std::string_view key);  // insert-or-get
    Value& set(std::string_view key, Value v);  // insert or replace; returns *this
    bool erase(std::string_view key);

    std::string dump(int indent = -1) const;
    void dump_to(std::string& out, int indent = -1) const;

    friend bool operator==(const Value& a, const Value& b);
    friend bool operator!=(const Value& a, const Value& b) { return !(a == b); }

private:
    void dump_impl(std::string& out, int indent, int depth) const;

    std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object> v_;
};

struct Member {
    std::string key;
    Value value;
};

// Builders: json::obj({{"name", "x"}, {"n", 3}}), json::arr({1, 2, 3}).
Value obj(std::initializer_list<std::pair<std::string_view, Value>> members);
Value arr(std::initializer_list<Value> items);

struct ParseError {
    std::string message;
    size_t offset = 0;
    size_t line = 1;
    size_t column = 1;
    std::string to_string() const;
};

struct ParseOptions {
    size_t max_depth = 512;
    bool allow_trailing_commas = false;
    bool allow_comments = false;
};

std::optional<Value> parse(std::string_view text, ParseError* error = nullptr,
                           const ParseOptions& options = {});

// Appends `s` as a quoted JSON string literal.
void escape_into(std::string& out, std::string_view s);
std::string quote(std::string_view s);

// Formats a double the way dump() does: shortest form that round-trips.
std::string format_double(double v);

}  // namespace sledge::json
