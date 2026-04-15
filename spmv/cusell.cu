#include "senk/core/csv.hpp"
#include "senk/core/timer.hpp"

#include "senk/matrix/csr.hpp"
#include "senk/matrix/sell.hpp"

#include "sigma.hpp"

#include <filesystem>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cusparse.h>

using namespace senk;

int main(int, char const *argv[]) {
  auto data = CSR<double, host>(argv[1]);
  auto filename = [&]() {
    std::filesystem::path filePath(argv[1]);
    return std::string(filePath.stem().string());
  }();
  data.row_scaling();
  int warmup = atoi(argv[2]);
  int iter = atoi(argv[3]);

  int sigma = 256;
  auto Re = SigO(data, {sort::order::desc, sigma});
  Re.p.apply_from_left(data);

  auto nrows = data.nrows();
  auto ncols = data.ncols();
  auto nnz = data.val.shape(0);

  double norm_A = 0.;
#pragma omp parallel for reduction(max : norm_A)
  for (size_t i = 0; i < data.val.shape(0); i++) {
    auto v = std::abs(data.val[i]);
    norm_A = (norm_A < v) ? v : norm_A;
  }

#if defined(FP16)
  auto DTYPE = CUDA_R_16F;
  auto OTYPE = CUDA_R_16F;
  auto CYPE = CUDA_R_32F;
  using dtype = half;
  using otype = half;
  using ctype = float;
  std::string method = "cusell16";
#elif defined(FPbf1632)
  auto DTYPE = CUDA_R_16BF;
  auto OTYPE = CUDA_R_32F;
  auto CYPE = CUDA_R_32F;
  using dtype = __nv_bfloat16;
  using otype = float;
  using ctype = float;
  std::string method = "cusellbf1632";
#elif defined(FP1632)
  auto DTYPE = CUDA_R_16F;
  auto OTYPE = CUDA_R_32F;
  auto CYPE = CUDA_R_32F;
  using dtype = half;
  using otype = float;
  using ctype = float;
  std::string method = "cusell1632";
#elif defined(FP32)
  auto DTYPE = CUDA_R_32F;
  auto OTYPE = CUDA_R_32F;
  auto CYPE = CUDA_R_32F;
  using dtype = float;
  using otype = float;
  using ctype = float;
  std::string method = "cusell32";
#endif

  auto cuA = cuSELL<32, dtype, device>(data);

  auto din = vector<half, host>(ncols).random(std::mt19937_64(0), -1, 1);
  auto in = vector<dtype, device>(ncols).copy(din);
  auto out = vector<otype, device>(nrows);

  cusparseHandle_t handle = NULL;
  cusparseSpMatDescr_t matA;
  cusparseDnVecDescr_t vecX, vecY;
  void *dBuffer = NULL;
  size_t bufferSize = 0;
  ctype alpha = 1.0;
  ctype beta = 0.0;

  const auto v = cuA.val;
  const auto c = cuA.col;
  const auto p = cuA.sptr;

  cusparseCreate(&handle);
  cusparseCreateSlicedEll(&matA, nrows, ncols, nnz, v.shape(0), 32, p.raw(),
      c.raw(), v.raw(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
      CUSPARSE_INDEX_BASE_ZERO, DTYPE);
  cusparseCreateDnVec(&vecX, ncols, in.raw(), DTYPE);
  cusparseCreateDnVec(&vecY, nrows, out.raw(), OTYPE);

  cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha,
      matA, vecX, &beta, vecY, CYPE, CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize);
  cudaMalloc(&dBuffer, bufferSize);
  cusparseSpMV_preprocess(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha,
      matA, vecX, &beta, vecY, CYPE, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer);

  auto t = timer();

  for (int k = 0; k < warmup; k++)
    cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX,
        &beta, vecY, CYPE, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer);
  cudaDeviceSynchronize();

  t.tick();
  for (int k = 0; k < iter; k++)
    cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX,
        &beta, vecY, CYPE, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer);
  cudaDeviceSynchronize();
  t.tock();

  double elaps = t.durations[0].count();

  auto hin = vector<double, host>(in);
  auto hout1 = vector<double, host>(nrows);
  auto hout2 = vector<double, host>(out);
  double norm = 0.;
  double norm_in = 0.;
  double gback = 0.;
  for (int i = 0; i < 10; i++) {
    din.random(std::mt19937_64(i), -1, 1);

    norm_in = 0.;
#pragma omp parallel for reduction(max : norm_in)
    for (int i = 0; i < ncols; i++) {
      auto v = std::abs(double(din[i]));
      norm_in = (norm_in < v) ? v : norm_in;
    }

    in.copy(din);
    cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX,
        &beta, vecY, CYPE, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer);
    hout2.copy(out);

    hin.copy(in);
    data.apply(hin, hout1);

    hout1 -= hout2;
    norm = 0.;
#pragma omp parallel for reduction(max : norm)
    for (size_t i = 0; i < hout1.shape(0); i++) {
      auto v = std::abs(hout1[i]);
      norm = (norm < v) ? v : norm;
    }
    gback += (norm / norm_A / norm_in);
  }

  double gflops = (double)data.val.shape(0) * 2 * iter / elaps / 1e9;

  print_csv(std::cout, filename, data.nrows(), data.ncols(), data.val.shape(0),
      cuA.val.shape(0), method, sigma, 0, elaps, gflops, gback / 10);

  return 0;
}
