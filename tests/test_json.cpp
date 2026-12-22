// JSON parser/serializer: round trips, escapes, numbers, errors and limits.
#include <cmath>
#include <limits>
#include <string>

#include "core/json.hpp"
#include "test_framework.hpp"

using sledge::json::Value;
namespace json = sledge::json;

namespace {

Value must_parse(const std::string& text) {
    auto v = json::parse(text);
    if (!v) {
        std::fprintf(stderr, "  unexpected parse failure for: %s\n", text.c_str());
        ++sledge_test::failures();
        return Value();
    }
    return *v;
}

bool fails(const std::string& text) { return !json::parse(text).has_value(); }

}  // namespace

TEST(parses_literals) {
    CHECK(must_parse("null").is_null());
    CHECK(must_parse("true").as_bool() == true);
    CHECK(must_parse("false").is_bool());
    CHECK(must_parse(" \t\r\n true \n").as_bool());
}

TEST(parses_integers_and_doubles) {
    CHECK_EQ(must_parse("0").as_int(), 0);
    CHECK(must_parse("0").is_int());
    CHECK_EQ(must_parse("-45").as_int(), -45);
    CHECK_EQ(must_parse("9223372036854775807").as_int(), std::numeric_limits<int64_t>::max());
    CHECK_EQ(must_parse("-9223372036854775808").as_int(), std::numeric_limits<int64_t>::min());
    const Value big = must_parse("9223372036854775808");
    CHECK(big.is_double());
    CHECK_NEAR(big.as_double(), 9.223372036854775808e18, 1e4);
    CHECK(must_parse("1.5").is_double());
    CHECK_NEAR(must_parse("1.5").as_double(), 1.5, 0);
    CHECK_NEAR(must_parse("-2.5e3").as_double(), -2500.0, 0);
    CHECK_NEAR(must_parse("1E-2").as_double(), 0.01, 1e-18);
    CHECK_NEAR(must_parse("1e+2").as_double(), 100.0, 0);
    const Value neg_zero = must_parse("-0");
    CHECK(neg_zero.is_double());
    CHECK(std::signbit(neg_zero.as_double()));
    CHECK(std::isinf(must_parse("1e400").as_double()));
}

TEST(string_escapes) {
    CHECK_EQ(must_parse(R"("a\"b\\c\/d")").as_string(), std::string("a\"b\\c/d"));
    CHECK_EQ(must_parse(R"("\b\f\n\r\t")").as_string(), std::string("\b\f\n\r\t"));
    CHECK_EQ(must_parse(R"("\u0041\u00e9")").as_string(), std::string("A\xC3\xA9"));
    CHECK_EQ(must_parse(R"("\u20AC")").as_string(), std::string("\xE2\x82\xAC"));
    CHECK_EQ(must_parse(R"("\ud83d\ude00")").as_string(), std::string("\xF0\x9F\x98\x80"));
    CHECK_EQ(must_parse(R"("\ud800")").as_string(), std::string("\xEF\xBF\xBD"));
    CHECK_EQ(must_parse(R"("\udc00x")").as_string(), std::string("\xEF\xBF\xBDx"));
    CHECK_EQ(must_parse(R"("\ud800\u0041")").as_string(), std::string("\xEF\xBF\xBD" "A"));
    CHECK_EQ(must_parse("\"h\xC3\xA9llo\"").as_string(), std::string("h\xC3\xA9llo"));
    CHECK_EQ(must_parse(R"("")").as_string(), std::string());
}

TEST(nested_structures) {
    const Value v = must_parse(R"({"a":[1,2,{"b":null}],"c":{"d":[[]],"e":{}},"f":"x"})");
    REQUIRE(v.is_object());
    CHECK_EQ(v.size(), size_t(3));
    CHECK_EQ(v["a"].size(), size_t(3));
    CHECK(v["a"][2]["b"].is_null());
    CHECK(v["a"][2].contains("b"));
    CHECK(v["c"]["d"][0].is_array());
    CHECK(v["c"]["d"][0].empty());
    CHECK(v["c"]["e"].is_object());
    CHECK_EQ(v["f"].as_string(), std::string("x"));
    CHECK(v["missing"].is_null());
    CHECK(v["a"][99].is_null());
}

TEST(object_order_and_duplicates) {
    const Value v = must_parse(R"({"z":1,"a":2,"m":3,"a":4})");
    CHECK_EQ(v.size(), size_t(3));
    CHECK_EQ(v["a"].as_int(), 4);
    CHECK_EQ(v.dump(), std::string(R"({"z":1,"a":4,"m":3})"));
}

TEST(mutation_api) {
    Value v;
    v["name"] = "sledge";
    v["n"] = 3;
    v.set("ok", true).set("pi", 3.25);
    v["list"].push_back(1);
    v["list"].push_back("two");
    CHECK(v.is_object());
    CHECK_EQ(v.dump(), std::string(R"({"name":"sledge","n":3,"ok":true,"pi":3.25,"list":[1,"two"]})"));
    CHECK(v.erase("n"));
    CHECK(!v.erase("n"));
    CHECK(!v.contains("n"));
    Value arr = Value::array();
    arr[2] = 7;
    CHECK_EQ(arr.dump(), std::string("[null,null,7]"));
    const Value built = json::obj({{"a", json::arr({1, 2.5, "x", nullptr, false})}, {"b", json::Value::object()}});
    CHECK_EQ(built.dump(), std::string(R"({"a":[1,2.5,"x",null,false],"b":{}})"));
}

TEST(accessor_fallbacks) {
    const Value v = must_parse(R"({"i":3,"d":3.9,"s":"str","b":true})");
    CHECK_EQ(v["d"].as_int(), 3);
    CHECK_NEAR(v["i"].as_double(), 3.0, 0);
    CHECK_EQ(v["i"].as_string(), std::string());
    CHECK_EQ(v["missing"].string_or("fb"), std::string("fb"));
    CHECK_EQ(v["s"].string_or("fb"), std::string("str"));
    CHECK_EQ(v["s"].as_int(42), 42);
    CHECK_EQ(v["b"].as_bool(false), true);
    CHECK_EQ(v["i"].as_bool(false), false);
    CHECK(v["s"].get("x").is_null());
    CHECK(v.as_array().empty());
    CHECK_EQ(Value(std::numeric_limits<unsigned long long>::max()).is_double(), true);
}

TEST(numeric_equality) {
    CHECK(must_parse("1") == must_parse("1.0"));
    CHECK(must_parse(R"({"a":1,"b":[true]})") == must_parse(R"({"b":[true],"a":1.0})"));
    CHECK(must_parse("[1,2]") != must_parse("[2,1]"));
    CHECK(must_parse(R"({"a":1})") != must_parse(R"({"a":1,"b":2})"));
}

TEST(rejects_invalid_documents) {
    const char* bad[] = {"",
                         "   ",
                         "[1,]",
                         R"({"a":1,})",
                         "01",
                         "1.",
                         ".5",
                         "-",
                         "+1",
                         "1e",
                         "1e+",
                         "[1 2]",
                         R"({"a" 1})",
                         "{a:1}",
                         "'x'",
                         "\"unterminated",
                         R"("bad \x escape")",
                         "\"ctrl \x01 char\"",
                         "nul",
                         "tru",
                         "[1]x",
                         R"({"a":1}})",
                         R"("\u12G4")",
                         "NaN",
                         "Infinity",
                         "[",
                         "{",
                         R"({"a":)"};
    for (const char* text : bad) {
        if (!fails(text)) {
            sledge_test::report(__FILE__, __LINE__, std::string("accepted invalid JSON: ") + text);
        }
    }
}

TEST(error_positions) {
    json::ParseError err;
    auto v = json::parse("{\n  \"a\": tru\n}", &err);
    CHECK(!v);
    CHECK_EQ(err.line, size_t(2));
    CHECK_EQ(err.column, size_t(8));
    CHECK(err.to_string().find("line 2") != std::string::npos);
    auto w = json::parse("[1, 2", &err);
    CHECK(!w);
    CHECK(err.message.find("unterminated") != std::string::npos);
}

TEST(depth_limit) {
    std::string deep(600, '[');
    deep += std::string(600, ']');
    json::ParseError err;
    CHECK(!json::parse(deep, &err));
    CHECK(err.message.find("depth") != std::string::npos);
    std::string ok(100, '[');
    ok += std::string(100, ']');
    CHECK(json::parse(ok).has_value());
    json::ParseOptions opt;
    opt.max_depth = 4;
    CHECK(!json::parse("[[[[[1]]]]]", nullptr, opt));
    CHECK(json::parse("[[[[1]]]]", nullptr, opt).has_value());
}

TEST(lenient_options) {
    json::ParseOptions opt;
    opt.allow_trailing_commas = true;
    opt.allow_comments = true;
    auto v = json::parse("{\n // comment\n \"a\": [1, 2,], /* block */ \"b\": 3,\n}", nullptr, opt);
    REQUIRE(v.has_value());
    CHECK_EQ((*v)["a"].size(), size_t(2));
    CHECK_EQ((*v)["b"].as_int(), 3);
    CHECK(!json::parse("[,]", nullptr, opt));
}

TEST(serializer_escaping) {
    CHECK_EQ(Value("a\"b\\c\n\t\x01\x7f").dump(), std::string(R"("a\"b\\c\n\t\u0001\u007f")"));
    CHECK_EQ(Value("/").dump(), std::string("\"/\""));
    // Invalid UTF-8 becomes U+FFFD so APIs never reject the payload.
    CHECK_EQ(Value(std::string("ok\xff\xfe!")).dump(), std::string("\"ok\xEF\xBF\xBD\xEF\xBF\xBD!\""));
    CHECK_EQ(Value(std::string("\xC3\x28")).dump(), std::string("\"\xEF\xBF\xBD(\""));
    CHECK_EQ(Value(std::string("\xED\xA0\x80")).dump(), std::string("\"\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\""));
    CHECK_EQ(Value(std::string("\xF0\x9F\x98\x80")).dump(), std::string("\"\xF0\x9F\x98\x80\""));
    CHECK_EQ(json::quote("x"), std::string("\"x\""));
}

TEST(double_formatting) {
    CHECK_EQ(json::format_double(0.1), std::string("0.1"));
    CHECK_EQ(json::format_double(1.0), std::string("1.0"));
    CHECK_EQ(json::format_double(-0.0), std::string("-0.0"));
    CHECK_EQ(json::format_double(123456.789), std::string("123456.789"));
    CHECK_EQ(json::format_double(1e21), std::string("1e+21"));
    CHECK_EQ(json::format_double(std::nan("")), std::string("null"));
    CHECK_EQ(json::format_double(std::numeric_limits<double>::infinity()), std::string("null"));
    for (double d : {3.141592653589793, 2.718281828459045, 1.0 / 3.0, 5e-324, 1.7976931348623157e308, 8.333333333333334}) {
        auto parsed = json::parse(json::format_double(d));
        REQUIRE(parsed.has_value());
        CHECK_EQ(parsed->as_double(), d);
    }
}

TEST(pretty_printing) {
    const Value v = must_parse(R"({"a":[1,{"b":"c"}],"e":[],"o":{}})");
    const std::string expected = "{\n  \"a\": [\n    1,\n    {\n      \"b\": \"c\"\n    }\n  ],\n  \"e\": [],\n  \"o\": {}\n}";
    CHECK_EQ(v.dump(2), expected);
    CHECK(must_parse(v.dump(2)) == v);
    CHECK(must_parse(v.dump(0)) == v);
}

TEST(round_trip_document) {
    const std::string doc =
        R"({"model":"qwen","messages":[{"role":"system","content":"line1\nline2 \"quoted\" \u00e9"},)"
        R"({"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function",)"
        R"("function":{"name":"frame_stats","arguments":"{\"package\":\"com.x\",\"wait_sec\":5}"}}]}],)"
        R"("temperature":0.2,"max_tokens":4096,"stream":true,"stop":["</s>"],"n":-17,"big":1.5e300})";
    const Value v = must_parse(doc);
    const Value again = must_parse(v.dump());
    CHECK(v == again);
    CHECK_EQ(again.dump(), v.dump());
    const Value args = must_parse(v["messages"][1]["tool_calls"][0]["function"]["arguments"].as_string());
    CHECK_EQ(args["wait_sec"].as_int(), 5);
    CHECK_EQ(v["messages"][0]["content"].as_string(), std::string("line1\nline2 \"quoted\" \xC3\xA9"));
}

TEST(large_array_round_trip) {
    Value arr = Value::array();
    for (int i = 0; i < 10000; ++i) arr.push_back(i % 3 == 0 ? Value(i) : i % 3 == 1 ? Value(i * 0.5) : Value(std::to_string(i)));
    const Value again = must_parse(arr.dump());
    CHECK_EQ(again.size(), size_t(10000));
    CHECK(again == arr);
}

TEST_MAIN()
