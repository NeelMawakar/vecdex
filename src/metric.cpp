#include "vecdex/metric.hpp"

#include <cmath>

namespace vecdex {

float distance(Metric m, const float* a, const float* b, std::size_t dim) noexcept {
  switch (m) {
    case Metric::L2: {
      float s = 0;
      for (std::size_t i = 0; i < dim; ++i) {
        float d = a[i] - b[i];
        s += d * d;
      }
      return s;
    }
    case Metric::InnerProduct: {
      float dot = 0;
      for (std::size_t i = 0; i < dim; ++i) dot += a[i] * b[i];
      return 1.0f - dot;
    }
    case Metric::Cosine: {
      float dot = 0, na = 0, nb = 0;
      for (std::size_t i = 0; i < dim; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
      }
      if (na == 0.0f || nb == 0.0f) return 1.0f;
      return 1.0f - dot / (std::sqrt(na) * std::sqrt(nb));
    }
  }
  return 0.0f;
}

}  // namespace vecdex
