#include "senk/core/csv.hpp"
#include "senk/core/timer.hpp"

#include "senk/matrix/csr.hpp"
#include "senk/matrix/sell.hpp"

#include "senk/preconditioner/ainv.hpp"
#include "senk/solver/gmres.hpp"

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

  int bit = 0;
  int bit2 = 0;
  constexpr int sigma = 256;

  int rep = atoi(argv[4]);

  auto nrows = data.nrows();
  auto ncols = data.ncols();
  auto nnz = data.val.shape(0);

  auto A64 = SIGMA<sigma, cuSELL32<double, device>>(data);
  std::string method = "gmres";

  auto [z, w] = algorithm::sdainv(data, tol, alpha);
  auto Z = SIGMA<sigma, cuSELL32<double, device>>(z);
  auto W = SIGMA<sigma, cuSELL32<double, device>>(w);
  auto tmp = vector<double, device>(nrows);
  auto M = lambda<device>(data.shape, [&](auto in, auto out) {
    W.apply(in, tmp);
    Z.apply(tmp, out);
  });

  auto solver = Solver<GMRES, double>(A64, M, {100, false});

  auto b = vector<double, device>(rhs);
  auto x = vector<double, device>(nrows).fill(0.);
  auto r = vector<double, device>(nrows);

  auto reduce = reducer<device>(nrows);
  scalar<double, host> norm_b, norm_r;
  norm_b = reduce.norm(b);

  solve_res_t res;
  auto t = timer();

  for (int k = 0; k < rep; k++) {
    x.fill(0.);
    t.tick();
    res = solver.solve(b, x, converg::rrn(norm_b[0], 1.e-9));
    while (!res.is_solved && res.res_iter < 19200)
      res += solver.solve(b, x, converg::rrn(norm_b[0], 1.e-9));
    cudaDeviceSynchronize();
    t.tock();
  }

  double tsum = 0;
  for (auto time : t.durations)
    tsum += time.count();

  A64.residual(b, x, r);
  norm_r = reduce.norm(r);

  print_csv(std::cout, filename, sigma, bit, bit2, tol, alpha, method,
      res.res_iter, res.res_nrm2 / norm_b[0], norm_r[0] / norm_b[0], rep, tsum);

  return 0;
}
