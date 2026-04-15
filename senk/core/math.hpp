#ifndef SENK_CORE_MATH_HPP
#define SENK_CORE_MATH_HPP

#include "senk/core/tools.hpp"

#if defined(__CUDACC__) && __has_include(<cuda/std/cmath>)
#include <cuda/std/cmath>
#else
#include <cmath>
#endif

#if defined(__CUDACC__) && __has_include(<cuda/std/complex>)
#include <cuda/std/complex>
#else
#include <complex>
#endif

#if __has_include(<cuda_fp16.h>)
#include <cuda_fp16.h>
#endif

namespace senk {

#if defined(__CUDACC__) && __has_include(<cuda/std/cmath>)

template <typename T>
SENK_LOC inline auto abs(T val) {
  return cuda::std::abs(val);
}

template <typename T>
SENK_LOC inline auto sqrt(T val) {
  return cuda::std::sqrt(val);
}

#if __has_include(<cuda_fp16.h>)
using half = __half;
template <>
SENK_LOC inline auto abs(half val) {
  return static_cast<half>(cuda::std::abs(static_cast<float>(val)));
}
template <>
SENK_LOC inline auto sqrt(half val) {
  return static_cast<half>(cuda::std::sqrt(static_cast<float>(val)));
}
#endif // __has_include(<cuda_fp16.h>)

#else

template <typename T>
SENK_LOC inline auto abs(T val) {
  return std::abs(val);
}

template <typename T>
SENK_LOC inline auto sqrt(T val) {
  return std::sqrt(val);
}

#if defined(__FLT16_MAX__)
using half = _Float16;
template <>
SENK_LOC inline auto abs(half val) {
  return static_cast<half>(std::abs(static_cast<float>(val)));
}
template <>
SENK_LOC inline auto sqrt(half val) {
  return static_cast<half>(std::sqrt(static_cast<float>(val)));
}
#endif // defined(__FLT16_MAX__)

#endif

#if defined(__CUDACC__) && __has_include(<cuda/std/complex>)

template <typename T>
using complex = cuda::std::complex<T>;
template <typename T>
SENK_LOC inline auto conj(T val) {
  return cuda::std::conj(val);
}

#else

template <typename T>
using complex = std::complex<T>;
template <typename T>
SENK_LOC auto inline conj(T val) {
  return std::conj(val);
}

#endif // defined(__CUDACC__) && __has_include(<cuda/std/complex>)

} // namespace senk

#if defined(__FLT16_MAX__) || __has_include(<cuda_fp16.h>)
template <typename T>
SENK_LOC inline T operator*(const T &lh, const senk::half &rh) {
  return lh * static_cast<T>(rh);
};
template <typename T>
SENK_LOC inline T operator*(const senk::half &lh, const T &rh) {
  return static_cast<T>(lh) * rh;
};
#endif

#if defined(__CUDACC__) && __has_include(<cuda/std/complex>)
#pragma omp declare reduction(+ : cuda::std::complex<double> : omp_out +=      \
                                  omp_in) initializer(omp_priv = omp_orig)
#pragma omp declare reduction(+ : cuda::std::complex<float> : omp_out +=       \
                                  omp_in) initializer(omp_priv = omp_orig)
#else
#pragma omp declare reduction(+ : std::complex<double> : omp_out += omp_in)    \
    initializer(omp_priv = omp_orig)
#pragma omp declare reduction(+ : std::complex<float> : omp_out += omp_in)     \
    initializer(omp_priv = omp_orig)
#endif

#endif // SENK_CORE_MATH_HPP