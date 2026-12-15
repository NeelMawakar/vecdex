#pragma once
#include <cstddef>

namespace vecdex {

// How "closeness" is measured. All metrics are turned into a distance where
// smaller means nearer, so every index can use one ordering.
enum class Metric {
  L2,            // squared Euclidean distance: sum (a_i - b_i)^2
  InnerProduct,  // 1 - <a, b>
  Cosine,        // 1 - <a, b> / (|a| |b|); zero vectors are at distance 1
};

// Scalar reference implementations. These are the ground truth that faster
// kernels are tested against.
float distance(Metric m, const float* a, const float* b, std::size_t dim) noexcept;

}  // namespace vecdex
