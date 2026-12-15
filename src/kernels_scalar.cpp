#include "kernels_impl.hpp"

namespace vecdex::detail {

float l2sq_scalar(const float* a, const float* b, std::size_t n) noexcept {
  float s = 0;
  for (std::size_t i = 0; i < n; ++i) {
    float d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

float dot_scalar(const float* a, const float* b, std::size_t n) noexcept {
  float s = 0;
  for (std::size_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

void dot_norms_scalar(const float* a, const float* b, std::size_t n, float* ab, float* aa,
                      float* bb) noexcept {
  float x = 0, y = 0, z = 0;
  for (std::size_t i = 0; i < n; ++i) {
    x += a[i] * b[i];
    y += a[i] * a[i];
    z += b[i] * b[i];
  }
  *ab = x;
  *aa = y;
  *bb = z;
}

}  // namespace vecdex::detail
