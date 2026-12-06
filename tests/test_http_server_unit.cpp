#include "apps/http_server.h"
#include "tests/common/test_harness.h"

#include <string>
#include <vector>

ORBIQ_TEST(HttpServerUnit, Base64AndJsonEscapeSmoke) {
    std::vector<uint8_t> out;
    REQUIRE_TRUE(orbiq::apps::HttpServer::decode_base64("SGVsbG8=", out));
    EXPECT_EQ(std::string(out.begin(), out.end()), std::string("Hello"));

    EXPECT_EQ(orbiq::apps::HttpServer::json_escape("a\"b\\c\nd"),
              std::string("a\\\"b\\\\c\\nd"));
}

ORBIQ_TEST_MAIN("test_http_server_unit")
