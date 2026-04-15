#include "senk/core/csv.hpp"
#include "senk/core/timer.hpp"

#include "senk/matrix/csr.hpp"
#include "senk/matrix/sell.hpp"

#include "senk/matrix/packsell.hpp"

#include "richardson_patch.hpp"
#include "senk/preconditioner/ainv.hpp"
#include "senk/solver/cg.hpp"

#include <filesystem>

using namespace senk;

int main(int, char const *argv[]) {
  auto data = CSR<double, host>(argv[1]);
  auto filename = [&]() {
    std::filesystem::path filePath(argv[1]);
    return std::string(filePath.stem().string());
  }();
  data.scaling();
  auto rhs = vector<double, host>(data.nrows());
  rhs.random(std::mt19937_64(0), 0., 1.);

  auto [tol, alpha] = [&]() {
    return std::make_tuple(atof(argv[2]), atof(argv[3]));
  }();

  int mm = atoi(argv[4]);
  int bit = atoi(argv[5]);
  constexpr int sigma = 256;

  int rep = atoi(argv[6]);
  int log = atoi(argv[7]);

  auto nrows = data.nrows();
  auto ncols = data.ncols();
  auto nnz = data.val.shape(0);

  auto A64 = SIGMA<sigma, cuSELL32<double, device>>(data);

#if PACK
  auto Ain = SigmaPackSELL<32, floatish<uint32_t>, device>(data, bit);
  std::string method = "E8MY";
#elif FP16
  auto Ain = SIGMA<sigma, cuSELL32<half, device>>(A64);
  std::string method = "FP16";
#elif FP32
  auto Ain = SIGMA<sigma, cuSELL32<float, device>>(A64);
  std::string method = "FP32";
#elif FP64
  auto Ain = SIGMA<sigma, cuSELL32<double, device>>(A64);
  std::string method = "FP64";
#elif PCG
  std::string method = "PCG";
#endif

#if PACK | FP32 | FP16
  auto [z, w] = algorithm::sdainv(data, tol, alpha);
  auto Z = SIGMA<sigma, cuSELL32<float, device>>(z);
  auto W = SIGMA<sigma, cuSELL32<float, device>>(w);
  auto tmp = vector<float, device>(nrows);
  auto _M = lambda<device>(data.shape, [&](auto in, auto out) {
    W.apply(in, tmp);
    Z.apply(tmp, out);
  });
  auto M = Solver<CG, float, double>(Ain, _M, {mm});
  auto solver = Solver<FCG, double>(A64, M, {100});
#elif FP64
  auto [z, w] = algorithm::sdainv(data, tol, alpha);
  auto Z = SIGMA<sigma, cuSELL32<double, device>>(z);
  auto W = SIGMA<sigma, cuSELL32<double, device>>(w);
  auto tmp = vector<double, device>(nrows);
  auto _M = lambda<device>(data.shape, [&](auto in, auto out) {
    W.apply(in, tmp);
    Z.apply(tmp, out);
  });
  auto M = Solver<CG, double>(Ain, _M, {mm});
  auto solver = Solver<FCG, double>(A64, M, {100});
#elif PCG
  auto [z, w] = algorithm::sdainv(data, tol, alpha);
  auto Z = SIGMA<sigma, cuSELL32<double, device>>(z);
  auto W = SIGMA<sigma, cuSELL32<double, device>>(w);
  auto tmp = vector<double, device>(nrows);
  auto M = lambda<device>(data.shape, [&](auto in, auto out) {
    W.apply(in, tmp);
    Z.apply(tmp, out);
  });
  auto solver = Solver<CG, double>(A64, M, {10000});
#endif

  auto b = vector<double, device>(rhs);
  auto x = vector<double, device>(nrows).fill(0.);
  auto r = vector<double, device>(nrows);

  auto reduce = reducer<device>(nrows);
  scalar<double, host> norm_b, norm_r;
  norm_b = reduce.norm(b);

  solve_res_t res;
  auto t = timer();

  if (log) {
    rep = 1;
    for (int k = 0; k < rep; k++) {
      x.fill(0.);
      t.tick();
      res = solver.solve(b, x, converg::rrn_log(norm_b[0], 1.e-9));
      while (!res.is_solved && res.res_iter < (10000 / mm))
        res += solver.solve(b, x, converg::rrn_log(norm_b[0], 1.e-9));
      cudaDeviceSynchronize();
      t.tock();
    }
  } else {
    for (int k = 0; k < rep; k++) {
      x.fill(0.);
      t.tick();
      res = solver.solve(b, x, converg::rrn(norm_b[0], 1.e-9));
      while (!res.is_solved && res.res_iter < (10000 / mm))
        res += solver.solve(b, x, converg::rrn(norm_b[0], 1.e-9));
      cudaDeviceSynchronize();
      t.tock();
    }
  }

  double tsum = 0;
  for (auto time : t.durations)
    tsum += time.count();

  A64.residual(b, x, r);
  norm_r = reduce.norm(r);

  print_csv(std::cout, filename, sigma, bit, tol, alpha, method, mm,
      res.res_iter, res.res_nrm2 / norm_b[0], norm_r[0] / norm_b[0], rep, tsum);

  return 0;
}
