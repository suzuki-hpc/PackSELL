#ifndef SENK_CORE_SCAN_HPP
#define SENK_CORE_SCAN_HPP

#include <cstddef>
#include <utility>

#include <omp.h>

namespace senk::scan {

template <typename T>
inline void inclusive(T *ptr, size_t n) {
  std::vector<int> thread_sum(omp_get_max_threads());
#pragma omp parallel
  {
    size_t tid = omp_get_thread_num();
    size_t nth = omp_get_num_threads();
    size_t begin = (n * tid) / nth;
    size_t end = (n * (tid + 1)) / nth;
    if (begin == end)
      thread_sum[tid] = 0;
    else {
      for (size_t i = begin + 1; i < end; ++i)
        ptr[i] += ptr[i - 1];
      thread_sum[tid] = ptr[end - 1];
    }
#pragma omp barrier
#pragma omp single
    {
      size_t offset = 0;
      for (size_t i = 0; i < nth; ++i) {
        size_t tmp = thread_sum[i];
        thread_sum[i] = offset;
        offset += tmp;
      }
    }
    size_t offset = thread_sum[tid];
    for (size_t i = begin; i < end; ++i)
      ptr[i] += offset;
  }
}

} // namespace senk::scan

#endif