#pragma once
#include <cstddef>

namespace vecdex::detail {

float l2sq_scalar(const float*, const float*, std::size_t) noexcept;
float dot_scalar(const float*, const float*, std::size_t) noexcept;
void dot_norms_scalar(const float*, const float*, std::size_t, float*, float*, float*) noexcept;

#if defined(VECDEX_HAVE_AVX2)
// Defined in kernels_avx2.cpp, the only file compiled with -mavx2 -mfma.
float l2sq_avx2(const float*, const float*, std::size_t) noexcept;
float dot_avx2(const float*, const float*, std::size_t) noexcept;
void dot_norms_avx2(const float*, const float*, std::size_t, float*, float*, float*) noexcept;
#endif

}  // namespace vecdex::detail
