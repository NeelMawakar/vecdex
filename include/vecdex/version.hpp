#pragma once
#include <string_view>

namespace vecdex {

// Library version, "major.minor.patch". Taken from CMakeLists.txt.
std::string_view version() noexcept;

}  // namespace vecdex
