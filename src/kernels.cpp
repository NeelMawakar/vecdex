#include "vecdex/kernels.hpp"

#include <cmath>
#include <stdexcept>

#include "kernels_impl.hpp"

namespace vecdex {
namespace {

const Kernels kScalar{Isa::Scalar, detail::l2sq_scalar, detail::dot_scalar,
                      detail::dot_norms_scalar};
#if defined(VECDEX_HAVE_AVX2)
const Kernels kAvx2{Isa::Avx2, detail::l2sq_avx2, detail::dot_avx2, detail::dot_norms_avx2};
#endif

}  // namespace

const char* isa_name(Isa isa) noexcept { return isa == Isa::Avx2 ? "avx2" : "scalar"; }

bool isa_supported(Isa isa) noexcept {
  if (isa == Isa::Scalar) return true;
#if defined(VECDEX_HAVE_AVX2)
  // Checks the CPU's cpuid bits and that the OS saves the wide registers.
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  return false;
#endif
}

const Kernels& kernels_for(Isa isa) {
  if (!isa_supported(isa)) throw std::invalid_argument("ISA not supported on this machine");
#if defined(VECDEX_HAVE_AVX2)
  if (isa == Isa::Avx2) return kAvx2;
#endif
  return kScalar;
}

const Kernels& best_kernels() noexcept {
  static const Kernels& k = kernels_for(isa_supported(Isa::Avx2) ? Isa::Avx2 : Isa::Scalar);
  return k;
}

float distance(const Kernels& k, Metric m, const float* a, const float* b,
               std::size_t n) noexcept {
  switch (m) {
    case Metric::L2:
      return k.l2sq(a, b, n);
    case Metric::InnerProduct:
      return 1.0f - k.dot(a, b, n);
    case Metric::Cosine: {
      float ab, aa, bb;
      k.dot_norms(a, b, n, &ab, &aa, &bb);
      if (aa == 0.0f || bb == 0.0f) return 1.0f;
      return 1.0f - ab / (std::sqrt(aa) * std::sqrt(bb));
    }
  }
  return 0.0f;
}

}  // namespace vecdex
