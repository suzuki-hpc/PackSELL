#ifndef SENK_MATRIX_ORDERING_SIGMA_ORDERING_HPP
#define SENK_MATRIX_ORDERING_SIGMA_ORDERING_HPP

#include <algorithm>

#include "senk/core/sort.hpp"
#include "senk/matrix/ordering/permutation.hpp"

namespace senk {

namespace impl {

struct sigma_ordering_params {
  sort::order order = sort::order::asc;
  int step;
};

} // namespace impl

struct SigO : Reordering<host>, has_params<impl::sigma_ordering_params> {
  using Reordering<host>::attr;
  using Reordering<host>::p;
  using Reordering<host>::pt;

  Params prm;

  template <typename T>
  SigO(const CSR<T, host> &A, Params prm = Params{})
      : Reordering<host>(get_reorderer(A, prm)) {}

private:
  template <typename T>
  static std::tuple<attribute, Permutation<host>, Permutation<host>>
  get_reorderer(const CSR<T, host> &A, Params prm) {
    auto card = std::vector<std::pair<int, int>>(A.nrows());
    for (int i = 0; i < A.nrows(); i++)
      card[i] = {A.rptr[i + 1] - A.rptr[i], i};

    for (int i = 0; i < A.nrows(); i += prm.step) {
      auto strt = card.begin() + i;
      auto end =
          (i + prm.step < A.nrows()) ? card.begin() + i + prm.step : card.end();
      if (prm.order == sort::order::asc)
        std::stable_sort(strt, end,
            [](auto left, auto right) { return left.first < right.first; });
      else
        std::stable_sort(strt, end,
            [](auto left, auto right) { return left.first > right.first; });
    }
    auto p = Permutation<host>(A.nrows());
    auto pt = Permutation<host>(A.nrows());

    for (int i = 0; i < A.nrows(); i++) {
      p[i] = card[i].second;
      pt[p[i]] = i;
    }
    return {A.attr, p, pt};
  }
};

} // namespace senk

#endif
