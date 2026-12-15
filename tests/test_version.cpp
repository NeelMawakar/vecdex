#include <catch2/catch_test_macros.hpp>
#include "vecdex/version.hpp"

TEST_CASE("version is major.minor.patch") {
  auto v = vecdex::version();
  REQUIRE(!v.empty());
  int dots = 0;
  for (char c : v) {
    if (c == '.') ++dots;
    else REQUIRE(c >= '0');
    if (c != '.') REQUIRE(c <= '9');
  }
  REQUIRE(dots == 2);
}
