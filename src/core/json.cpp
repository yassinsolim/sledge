#include "core/json.hpp"

#include "core/util.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace sledge::json {

namespace {

const std::string kEmptyString;
const Array kEmptyArray;
const Object kEmptyObject;
const Value kNull;

}  // namespace

Value::Value() noexcept : v_(std::in_place_index<0>, nullptr) {}
Value::Value(std::nullptr_t) noexcept : v_(std::in_place_index<0>, nullptr) {}
Value::Value(bool b) noexcept : v_(std::in_place_index<1>, b) {}
Value::Value(int v) noexcept : v_(std::in_place_index<2>, static_cast<int64_t>(v)) {}
Value::Value(long v) noexcept : v_(std::in_place_index<2>, static_cast<int64_t>(v)) {}
Value::Value(long long v) noexcept : v_(std::in_place_index<2>, static_cast<int64_t>(v)) {}
Value::Value(unsigned v) noexcept : v_(std::in_place_index<2>, static_cast<int64_t>(v)) {}
Value::Value(unsigned long v) noexcept {
    if (static_cast<unsigned long long>(v) <= static_cast<unsigned long long>(INT64_MAX)) {
        v_.emplace<2>(static_cast<int64_t>(v));
    } else {
        v_.emplace<3>(static_cast<double>(v));
    }
}
Value::Value(unsigned long long v) noexcept {
    if (v <= static_cast<unsigned long long>(INT64_MAX)) {
        v_.emplace<2>(static_cast<int64_t>(v));
    } else {
        v_.emplace<3>(static_cast<double>(v));
    }
}
Value::Value(float v) noexcept : v_(std::in_place_index<3>, static_cast<double>(v)) {}
Value::Value(double v) noexcept : v_(std::in_place_index<3>, v) {}
Value::Value(const char* s) : v_(std::in_place_index<4>, s ? s : "") {}
Value::Value(std::string_view s) : v_(std::in_place_index<4>, s) {}
Value::Value(std::string s) : v_(std::in_place_index<4>, std::move(s)) {}
Value::Value(Array a) : v_(std::in_place_index<5>, std::move(a)) {}
Value::Value(Object o) : v_(std::in_place_index<6>, std::move(o)) {}

Value::Value(const Value& other) = default;
Value::Value(Value&& other) noexcept = default;
Value& Value::operator=(const Value& other) = default;
Value& Value::operator=(Value&& other) noexcept = default;
Value::~Value() = default;

Value Value::array() { return Value(Array{}); }
Value Value::object() { return Value(Object{}); }

Type Value::type() const noexcept {
    switch (v_.index()) {
        case 0: return Type::Null;
        case 1: return Type::Bool;
        case 2: return Type::Int;
        case 3: return Type::Double;
        case 4: return Type::String;
        case 5: return Type::Array;
        default: return Type::Object;
    }
}

bool Value::as_bool(bool fallback) const noexcept {
    if (const bool* b = std::get_if<bool>(&v_)) return *b;
    return fallback;
}

int64_t Value::as_int(int64_t fallback) const noexcept {
    if (const int64_t* i = std::get_if<int64_t>(&v_)) return *i;
    if (const double* d = std::get_if<double>(&v_)) {
        if (std::isfinite(*d) && *d >= -9.2233720368547758e18 && *d < 9.2233720368547758e18) {
            return static_cast<int64_t>(*d);
        }
    }
    return fallback;
}

double Value::as_double(double fallback) const noexcept {
    if (const double* d = std::get_if<double>(&v_)) return *d;
    if (const int64_t* i = std::get_if<int64_t>(&v_)) return static_cast<double>(*i);
    return fallback;
}

const std::string& Value::as_string() const noexcept {
    if (const std::string* s = std::get_if<std::string>(&v_)) return *s;
    return kEmptyString;
}

std::string Value::string_or(std::string_view fallback) const {
    if (const std::string* s = std::get_if<std::string>(&v_)) return *s;
    return std::string(fallback);
}

const Array& Value::as_array() const noexcept {
    if (const Array* a = std::get_if<Array>(&v_)) return *a;
    return kEmptyArray;
}

Array& Value::as_array() {
    if (!is_array()) v_.emplace<5>();
    return std::get<5>(v_);
}

const Object& Value::as_object() const noexcept {
    if (const Object* o = std::get_if<Object>(&v_)) return *o;
    return kEmptyObject;
}

Object& Value::as_object() {
    if (!is_object()) v_.emplace<6>();
    return std::get<6>(v_);
}

size_t Value::size() const noexcept {
    if (const Array* a = std::get_if<Array>(&v_)) return a->size();
    if (const Object* o = std::get_if<Object>(&v_)) return o->size();
    return 0;
}

void Value::push_back(Value v) { as_array().push_back(std::move(v)); }

const Value& Value::operator[](size_t index) const noexcept {
    const Array* a = std::get_if<Array>(&v_);
    if (!a || index >= a->size()) return kNull;
    return (*a)[index];
}

Value& Value::operator[](size_t index) {
    Array& a = as_array();
    if (index >= a.size()) a.resize(index + 1);
    return a[index];
}

const Value* Value::find(std::string_view key) const noexcept {
    const Object* o = std::get_if<Object>(&v_);
    if (!o) return nullptr;
    for (const Member& m : *o) {
        if (m.key == key) return &m.value;
    }
    return nullptr;
}

Value* Value::find(std::string_view key) noexcept {
    Object* o = std::get_if<Object>(&v_);
    if (!o) return nullptr;
    for (Member& m : *o) {
        if (m.key == key) return &m.value;
    }
    return nullptr;
}

const Value& Value::get(std::string_view key) const noexcept {
    const Value* v = find(key);
    return v ? *v : kNull;
}

Value& Value::operator[](std::string_view key) {
    Object& o = as_object();
    for (Member& m : o) {
        if (m.key == key) return m.value;
    }
    o.push_back(Member{std::string(key), Value()});
    return o.back().value;
}

Value& Value::set(std::string_view key, Value v) {
    (*this)[key] = std::move(v);
    return *this;
}

bool Value::erase(std::string_view key) {
    Object* o = std::get_if<Object>(&v_);
    if (!o) return false;
    for (auto it = o->begin(); it != o->end(); ++it) {
        if (it->key == key) {
            o->erase(it);
            return true;
        }
    }
    return false;
}

bool operator==(const Value& a, const Value& b) {
    if (a.is_number() && b.is_number()) {
        if (a.is_int() && b.is_int()) return a.as_int() == b.as_int();
        return a.as_double() == b.as_double();
    }
    if (a.type() != b.type()) return false;
    switch (a.type()) {
        case Type::Null: return true;
        case Type::Bool: return a.as_bool() == b.as_bool();
        case Type::String: return a.as_string() == b.as_string();
        case Type::Array: return a.as_array() == b.as_array();
        case Type::Object: {
            const Object& oa = a.as_object();
            const Object& ob = b.as_object();
            if (oa.size() != ob.size()) return false;
            for (const Member& m : oa) {
                const Value* other = b.find(m.key);
                if (!other || !(*other == m.value)) return false;
            }
            return true;
        }
        default: return false;
    }
}

Value obj(std::initializer_list<std::pair<std::string_view, Value>> members) {
    Value v = Value::object();
    Object& o = v.as_object();
    o.reserve(members.size());
    for (const auto& [key, value] : members) o.push_back(Member{std::string(key), value});
    return v;
}

Value arr(std::initializer_list<Value> items) { return Value(Array(items)); }

// ---------------------------------------------------------------------------
// Serialization

namespace {

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

void newline_indent(std::string& out, int indent, int depth) {
    out.push_back('\n');
    out.append(static_cast<size_t>(indent) * static_cast<size_t>(depth), ' ');
}

}  // namespace

void escape_into(std::string& out, std::string_view s) {
    static const char kHex[] = "0123456789abcdef";
    out.push_back('"');
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c >= 0x80) {
            const size_t len = utf8_sequence_length(s, i);
            if (len == 0) {
                out.append("\xEF\xBF\xBD");  // U+FFFD
                ++i;
            } else {
                out.append(s.substr(i, len));
                i += len;
            }
            continue;
        }
        switch (c) {
            case '"': out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20 || c == 0x7F) {
                    out.append("\\u00");
                    out.push_back(kHex[c >> 4]);
                    out.push_back(kHex[c & 0xF]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
        ++i;
    }
    out.push_back('"');
}

std::string quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    escape_into(out, s);
    return out;
}

std::string format_double(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[40];
    for (int precision = 15; precision <= 17; ++precision) {
        std::snprintf(buf, sizeof(buf), "%.*g", precision, v);
        if (std::strtod(buf, nullptr) == v) break;
    }
    std::string s(buf);
    // Keep doubles recognizable as doubles after a round trip.
    if (s.find_first_of(".eE") == std::string::npos) s.append(".0");
    return s;
}

void Value::dump_impl(std::string& out, int indent, int depth) const {
    switch (v_.index()) {
        case 0: out.append("null"); break;
        case 1: out.append(std::get<1>(v_) ? "true" : "false"); break;
        case 2: {
            char buf[24];
            auto res = std::to_chars(buf, buf + sizeof(buf), std::get<2>(v_));
            out.append(buf, res.ptr);
            break;
        }
        case 3: out.append(format_double(std::get<3>(v_))); break;
        case 4: escape_into(out, std::get<4>(v_)); break;
        case 5: {
            const Array& a = std::get<5>(v_);
            if (a.empty()) {
                out.append("[]");
                break;
            }
            out.push_back('[');
            for (size_t i = 0; i < a.size(); ++i) {
                if (i) out.push_back(',');
                if (indent >= 0) newline_indent(out, indent, depth + 1);
                a[i].dump_impl(out, indent, depth + 1);
            }
            if (indent >= 0) newline_indent(out, indent, depth);
            out.push_back(']');
            break;
        }
        default: {
            const Object& o = std::get<6>(v_);
            if (o.empty()) {
                out.append("{}");
                break;
            }
            out.push_back('{');
            for (size_t i = 0; i < o.size(); ++i) {
                if (i) out.push_back(',');
                if (indent >= 0) newline_indent(out, indent, depth + 1);
                escape_into(out, o[i].key);
                out.append(indent >= 0 ? ": " : ":");
                o[i].value.dump_impl(out, indent, depth + 1);
            }
            if (indent >= 0) newline_indent(out, indent, depth);
            out.push_back('}');
            break;
        }
    }
}

void Value::dump_to(std::string& out, int indent) const { dump_impl(out, indent, 0); }

std::string Value::dump(int indent) const {
    std::string out;
    dump_impl(out, indent, 0);
    return out;
}

// ---------------------------------------------------------------------------
// Parsing

std::string ParseError::to_string() const {
    return message + " at line " + std::to_string(line) + ", column " + std::to_string(column);
}

namespace {

class Parser {
public:
    Parser(std::string_view text, const ParseOptions& options) : s_(text), opt_(options) {}

    bool parse_document(Value& out) {
        skip_ws();
        if (!parse_value(out)) return false;
        skip_ws();
        if (pos_ != s_.size()) return fail("unexpected trailing characters");
        return true;
    }

    ParseError error() const { return error_; }

private:
    bool fail(const char* message) {
        if (!failed_) {
            failed_ = true;
            error_.message = message;
            error_.offset = pos_;
            size_t line = 1, col = 1;
            for (size_t i = 0; i < pos_ && i < s_.size(); ++i) {
                if (s_[i] == '\n') {
                    ++line;
                    col = 1;
                } else {
                    ++col;
                }
            }
            error_.line = line;
            error_.column = col;
        }
        return false;
    }

    bool at_end() const { return pos_ >= s_.size(); }
    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }

    void skip_ws() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else if (opt_.allow_comments && c == '/' && pos_ + 1 < s_.size() && s_[pos_ + 1] == '/') {
                while (pos_ < s_.size() && s_[pos_] != '\n') ++pos_;
            } else if (opt_.allow_comments && c == '/' && pos_ + 1 < s_.size() && s_[pos_ + 1] == '*') {
                const size_t end = s_.find("*/", pos_ + 2);
                pos_ = end == std::string_view::npos ? s_.size() : end + 2;
            } else {
                break;
            }
        }
    }

    bool consume_literal(std::string_view lit) {
        if (s_.substr(pos_, lit.size()) != lit) return fail("invalid literal");
        pos_ += lit.size();
        return true;
    }

    bool parse_value(Value& out) {
        if (at_end()) return fail("unexpected end of input");
        switch (peek()) {
            case '{': return parse_object(out);
            case '[': return parse_array(out);
            case '"': {
                std::string s;
                if (!parse_string(s)) return false;
                out = Value(std::move(s));
                return true;
            }
            case 't':
                if (!consume_literal("true")) return false;
                out = Value(true);
                return true;
            case 'f':
                if (!consume_literal("false")) return false;
                out = Value(false);
                return true;
            case 'n':
                if (!consume_literal("null")) return false;
                out = Value();
                return true;
            default:
                if (peek() == '-' || (peek() >= '0' && peek() <= '9')) return parse_number(out);
                return fail("unexpected character");
        }
    }

    bool enter() {
        if (++depth_ > opt_.max_depth) return fail("maximum nesting depth exceeded");
        return true;
    }

    bool parse_array(Value& out) {
        if (!enter()) return false;
        ++pos_;  // '['
        Array items;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            --depth_;
            out = Value(std::move(items));
            return true;
        }
        while (true) {
            skip_ws();
            if (opt_.allow_trailing_commas && peek() == ']' && !items.empty()) {
                ++pos_;
                break;
            }
            Value item;
            if (!parse_value(item)) return false;
            items.push_back(std::move(item));
            skip_ws();
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            if (peek() == ']') {
                ++pos_;
                break;
            }
            return fail(at_end() ? "unterminated array" : "expected ',' or ']'");
        }
        --depth_;
        out = Value(std::move(items));
        return true;
    }

    bool parse_object(Value& out) {
        if (!enter()) return false;
        ++pos_;  // '{'
        Value result = Value::object();
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            --depth_;
            out = std::move(result);
            return true;
        }
        while (true) {
            skip_ws();
            if (opt_.allow_trailing_commas && peek() == '}' && !result.empty()) {
                ++pos_;
                break;
            }
            if (peek() != '"') return fail(at_end() ? "unterminated object" : "expected string key");
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (peek() != ':') return fail("expected ':'");
            ++pos_;
            skip_ws();
            Value value;
            if (!parse_value(value)) return false;
            result.set(key, std::move(value));  // last duplicate wins
            skip_ws();
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            if (peek() == '}') {
                ++pos_;
                break;
            }
            return fail(at_end() ? "unterminated object" : "expected ',' or '}'");
        }
        --depth_;
        out = std::move(result);
        return true;
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > s_.size()) return fail("truncated \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<uint32_t>(c - 'A' + 10);
            } else {
                --pos_;
                return fail("invalid hex digit in \\u escape");
            }
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        ++pos_;  // opening quote
        while (true) {
            // Copy runs of plain characters in one go.
            const size_t run_start = pos_;
            while (pos_ < s_.size()) {
                const unsigned char c = static_cast<unsigned char>(s_[pos_]);
                if (c == '"' || c == '\\' || c < 0x20) break;
                ++pos_;
            }
            out.append(s_.substr(run_start, pos_ - run_start));
            if (at_end()) return fail("unterminated string");
            const unsigned char c = static_cast<unsigned char>(s_[pos_]);
            if (c == '"') {
                ++pos_;
                return true;
            }
            if (c < 0x20) return fail("unescaped control character in string");
            // Backslash escape.
            ++pos_;
            if (at_end()) return fail("unterminated escape");
            const char e = s_[pos_++];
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
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        // High surrogate: needs a following low surrogate.
                        if (pos_ + 6 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            const size_t save = pos_;
                            pos_ += 2;
                            uint32_t low = 0;
                            if (!parse_hex4(low)) return false;
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                            } else {
                                pos_ = save;  // not a pair; re-read the second escape normally
                                cp = 0xFFFD;
                            }
                        } else {
                            cp = 0xFFFD;
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        cp = 0xFFFD;  // lone low surrogate
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    --pos_;
                    return fail("invalid escape sequence");
            }
        }
    }

    bool parse_number(Value& out) {
        const size_t start = pos_;
        bool is_integer = true;
        if (peek() == '-') ++pos_;
        if (peek() == '0') {
            ++pos_;
            if (peek() >= '0' && peek() <= '9') return fail("leading zeros are not allowed");
        } else if (peek() >= '1' && peek() <= '9') {
            while (peek() >= '0' && peek() <= '9') ++pos_;
        } else {
            return fail("invalid number");
        }
        if (peek() == '.') {
            is_integer = false;
            ++pos_;
            if (!(peek() >= '0' && peek() <= '9')) return fail("expected digit after decimal point");
            while (peek() >= '0' && peek() <= '9') ++pos_;
        }
        if (peek() == 'e' || peek() == 'E') {
            is_integer = false;
            ++pos_;
            if (peek() == '+' || peek() == '-') ++pos_;
            if (!(peek() >= '0' && peek() <= '9')) return fail("expected digit in exponent");
            while (peek() >= '0' && peek() <= '9') ++pos_;
        }
        const std::string_view token = s_.substr(start, pos_ - start);
        if (is_integer && token != "-0") {
            int64_t v = 0;
            auto res = std::from_chars(token.data(), token.data() + token.size(), v);
            if (res.ec == std::errc() && res.ptr == token.data() + token.size()) {
                out = Value(v);
                return true;
            }
            // Out of int64 range: fall through to double.
        }
        const std::string copy(token);
        out = Value(std::strtod(copy.c_str(), nullptr));
        return true;
    }

    std::string_view s_;
    ParseOptions opt_;
    size_t pos_ = 0;
    size_t depth_ = 0;
    bool failed_ = false;
    ParseError error_;
};

}  // namespace

std::optional<Value> parse(std::string_view text, ParseError* error, const ParseOptions& options) {
    Parser parser(text, options);
    Value out;
    if (!parser.parse_document(out)) {
        if (error) *error = parser.error();
        return std::nullopt;
    }
    return out;
}

}  // namespace sledge::json
