#pragma once
#include <cstddef>

#include "vecdex/metric.hpp"

namespace vecdex {

enum class Isa { Scalar, Avx2 };

// The three primitives every metric is built from. Pointers need no alignment.
struct Kernels {
  Isa isa;
  float (*l2sq)(const float* a, const float* b, std::size_t n) noexcept;  // sum (a-b)^2
  float (*dot)(const float* a, const float* b, std::size_t n) noexcept;   // sum a*b
  // Computes dot(a,b), dot(a,a) and dot(b,b) in one pass over the data.
  void (*dot_norms)(const float* a, const float* b, std::size_t n, float* ab, float* aa,
                    float* bb) noexcept;
};

const char* isa_name(Isa isa) noexcept;

// True if this CPU and this build can run `isa`.
bool isa_supported(Isa isa) noexcept;

// Kernels for a specific ISA. Throws std::invalid_argument if unsupported.
const Kernels& kernels_for(Isa isa);

// The fastest supported kernels, detected once at runtime.
const Kernels& best_kernels() noexcept;

// Distance under metric `m` (same definition as vecdex::distance) using `k`.
float distance(const Kernels& k, Metric m, const float* a, const float* b, std::size_t n) noexcept;

}  // namespace vecdex
