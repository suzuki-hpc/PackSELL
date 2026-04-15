#ifndef SENK_CORE_MEMORY_HPP
#define SENK_CORE_MEMORY_HPP

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(__CUDACC__)
#include "cuda_runtime_api.h"
#endif

#include "senk/core/tools.hpp"

namespace senk {

template <class L, SENK_ENABULER(is_locator_v<L>)>
struct memory {
  template <typename T>
  static T *alloc(size_t size);
  static void free(void *ptr);
};

template <class Lsrc, class Ldst, SENK_ENABULER(is_locator_v<Lsrc>),
    SENK_ENABULER(is_locator_v<Ldst>)>
struct communicator {
  template <typename T>
  static void to(T *dst, const T *src, size_t size);
  template <typename T>
  static void from(T *dst, const T *src, size_t size);
};

template <>
template <typename T>
inline T *memory<host>::alloc(size_t size) {
  return static_cast<T *>(std::calloc(size, sizeof(T)));
}

template <>
inline void memory<host>::free(void *ptr) {
  if (ptr) {
    std::free(ptr);
  }
}

template <>
template <typename T>
inline void communicator<host, host>::to(T *dst, const T *src, size_t size) {
  std::memcpy(dst, src, sizeof(T) * size);
}

template <>
template <typename T>
inline void communicator<host, host>::from(T *dst, const T *src, size_t size) {
  std::memcpy(dst, src, sizeof(T) * size);
}

template <class Ldst, class Lsrc, typename T, SENK_ENABULER(is_locator_v<Ldst>),
    SENK_ENABULER(is_locator_v<Lsrc>)>
inline void memcpy(T *dst, const T *src, size_t size) {
  if constexpr (std::is_same_v<Ldst, host> && std::is_same_v<Lsrc, host>) {
    std::memcpy(dst, src, sizeof(T) * size);
  }
}

#if defined(__CUDACC__)

template <>
template <typename T>
inline T *memory<device>::alloc(size_t size) {
  T *ptr;
  cudaMalloc((void **)&ptr, sizeof(T) * size);
  cudaMemset(ptr, 0, sizeof(T) * size);
  return ptr;
}

template <>
inline void memory<device>::free(void *ptr) {
  cudaFree(ptr);
}

template <>
template <typename T>
inline void communicator<device, device>::to(
    T *dst, const T *src, size_t size) {
  cudaMemcpy(dst, src, sizeof(T) * size, cudaMemcpyDeviceToDevice);
}

template <>
template <typename T>
inline void communicator<device, device>::from(
    T *dst, const T *src, size_t size) {
  cudaMemcpy(dst, src, sizeof(T) * size, cudaMemcpyDeviceToDevice);
}

template <>
template <typename T>
inline void communicator<host, device>::to(T *dst, const T *src, size_t size) {
  cudaMemcpy(dst, src, sizeof(T) * size, cudaMemcpyHostToDevice);
}

template <>
template <typename T>
inline void communicator<host, device>::from(
    T *dst, const T *src, size_t size) {
  cudaMemcpy(dst, src, sizeof(T) * size, cudaMemcpyDeviceToHost);
}

template <>
template <typename T>
inline void communicator<device, host>::to(T *dst, const T *src, size_t size) {
  cudaMemcpy(dst, src, sizeof(T) * size, cudaMemcpyDeviceToHost);
}

template <>
template <typename T>
inline void communicator<device, host>::from(
    T *dst, const T *src, size_t size) {
  cudaMemcpy(dst, src, sizeof(T) * size, cudaMemcpyHostToDevice);
}

#endif

} // namespace senk

#endif // SENK_CORE_MEMORY_HPP
