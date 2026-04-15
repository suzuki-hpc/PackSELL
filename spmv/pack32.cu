#include "senk/core/csv.hpp"
#include "senk/core/timer.hpp"

#include "senk/matrix/csr.hpp"
#include "senk/matrix/sell.hpp"

#include "senk/matrix/ordering/permutation.hpp"
#include "senk/matrix/packsell.hpp"

#include <filesystem>

#include <cuda_runtime.h>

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
  int bit = atoi(argv[4]);
  int sigma = 256;

  auto nrows = data.nrows();
  auto ncols = data.ncols();
  auto nnz = data.val.shape(0);

  double norm_A = 0.;
#pragma omp parallel for reduction(max : norm_A)
  for (size_t i = 0; i < data.val.shape(0); i++) {
    auto v = std::abs(data.val[i]);
    norm_A = (norm_A < v) ? v : norm_A;
  }

  using dtype = float;
  using otype = float;
  std::string method = "pack32";

  auto B = PackCSR<floatish<uint32_t>, host>(data, bit);

  auto p = Permutation<host>(B.nrows());
  auto pt = Permutation<host>(B.nrows());
  {
    auto card = std::vector<std::pair<int, int>>(B.nrows());
#pragma omp parallel for
    for (int i = 0; i < B.nrows(); i++)
      card[i] = {B.rptr[i + 1] - B.rptr[i], i};
#pragma omp parallel for
    for (int i = 0; i < B.nrows(); i += sigma) {
      auto strt = card.begin() + i;
      auto end =
          (i + sigma < B.nrows()) ? card.begin() + i + sigma : card.end();
      std::stable_sort(strt, end,
          [](auto left, auto right) { return left.first > right.first; });
    }
#pragma omp parallel for
    for (int i = 0; i < B.nrows(); i++) {
      p[i] = card[i].second;
      pt[p[i]] = i;
    }

    auto t_rptr = vector<serial_t, host>(B.nrows() + 1);
    auto t_delta = vector<uint32_t, host>(B.val.shape(0));
    index_t nnz = 0;
    t_rptr[0] = nnz;
    for (index_t i = 0; i < B.nrows(); ++i) {
      auto row = p[i];
      for (index_t j = B.rptr[row]; j < B.rptr[row + 1]; ++j)
        t_delta[nnz++] = B.val[j];
      t_rptr[i + 1] = nnz;
    }
    B.val.copy(t_delta);
    B.rptr.copy(t_rptr);
  }

  auto A = cuPackSELL<32, floatish<uint32_t>, device>(B);

  auto din = vector<half, host>(ncols).random(std::mt19937_64(0), -1, 1);
  auto in = vector<dtype, device>(ncols).copy(din);
  auto out = vector<otype, device>(nrows);

  auto t = timer();
  for (int k = 0; k < warmup; k++)
    A.apply(in, out);
  cudaDeviceSynchronize();

  t.tick();
  for (int k = 0; k < iter; k++) {
    A.apply(in, out);
  }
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
    A.apply(in, out);
    hout2.copy(out);
    pt.apply_from_left(hout2);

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
      A.val.shape(0), method, sigma, bit, elaps, gflops, gback / 10);

  return 0;
}
