#include "senk/core/csv.hpp"
#include "senk/core/timer.hpp"

#include "senk/matrix/csr.hpp"
#include "senk/matrix/sell.hpp"

#include <filesystem>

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

  auto nrows = data.nrows();
  auto ncols = data.ncols();
  auto nnz = data.val.shape(0);

  double norm_A = 0.;
#pragma omp parallel for reduction(max : norm_A)
  for (size_t i = 0; i < data.val.shape(0); i++) {
    auto v = std::abs(data.val[i]);
    norm_A = (norm_A < v) ? v : norm_A;
  }

  auto DTYPE = CUDA_R_16F;
  auto OTYPE = CUDA_R_16F;
  auto CYPE = CUDA_R_32F;
  using dtype = half;
  using otype = half;
  using ctype = float;
  std::string method = "cucoo16";

  auto t = timer();

  t.tick();
  auto hrow = vector<index_t, host>(data.val.shape(0));
  kernel<host>::parallel(data.nrows(), [&](size_t i) {
    for (auto j = data.rptr[i]; j < data.rptr[i + 1]; j++)
      hrow[j] = i;
  });
  auto _cuA_val = vector<dtype, host>(data.val);
  t.tock();

  cudaFree(0);
  t.tick();
  auto cuA_val = vector<dtype, device>(_cuA_val);
  auto cuA_col = vector<index_t, device>(data.col);
  auto row = vector<index_t, device>(hrow);
  t.tock();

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

  const auto v = cuA_val;
  const auto c = cuA_col;

  cusparseCreate(&handle);
  cusparseCreateCoo(&matA, nrows, ncols, nnz, row.raw(), c.raw(), v.raw(),
      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, DTYPE);
  cusparseCreateDnVec(&vecX, ncols, in.raw(), DTYPE);
  cusparseCreateDnVec(&vecY, nrows, out.raw(), OTYPE);

  t.tick();
  cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha,
      matA, vecX, &beta, vecY, CYPE, CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize);
  cudaMalloc(&dBuffer, bufferSize);
  cusparseSpMV_preprocess(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha,
      matA, vecX, &beta, vecY, CYPE, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer);
  cudaDeviceSynchronize();
  t.tock();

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

  double elaps_sigma = 0.;
  double elaps_conv = t.durations[0].count();
  double elaps_c2g = t.durations[1].count();
  double elaps_opt = t.durations[2].count();
  double elaps_sum = elaps_sigma + elaps_conv + elaps_c2g + elaps_opt;
  double elaps = t.durations[3].count();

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
      cuA_val.shape(0), method, 1, 0, elaps, gflops, gback / 10, elaps_c2g,
      elaps_sigma, elaps_conv, elaps_opt, elaps_sum);

  return 0;
}
