#ifndef SENK_MATRIX_PACKSELL
#define SENK_MATRIX_PACKSELL

#include "senk/core/tools.hpp"

#include "senk/core/io.hpp"
#include "senk/core/scan.hpp"
#include "senk/core/tensor.hpp"
#include "senk/matrix/base.hpp"
#include "senk/models.hpp"

#include "senk/matrix/csr.hpp"
#include "senk/matrix/sigma.hpp"

#include <bit>
#include <tuple>

namespace senk {

template <class V, class L, typename I, typename S>
struct PackCSR;
template <uint16_t w, class V, class L, typename I, typename S>
struct PackSELL;

namespace impl {

template <class V, typename I, typename S>
using pack_t = std::tuple<attribute, std::array<I, 2>,
    vector<typename V::word_t, host>, vector<S, host>, I>;

template <class V, typename T, typename I, typename S>
pack_t<V, I, S> csr_to_packcsr(const CSR<T, host, I, S> &A, uint8_t bit);
template <uint16_t w, class V, typename I, typename S>
pack_t<V, I, S> packcsr_to_packsell(const PackCSR<V, host, I, S> &in);
template <uint16_t w, class V, typename I, typename S>
pack_t<V, I, S> packcsr_to_cupacksell(const PackCSR<V, host, I, S> &in);

template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename in_t, typename out_t>
void delta_sell_apply_impl(const idx_t nrows, const uint8_t m, const int left,
    const uint16_t w, const word_t *delta, const srl_t *sptr, const in_t *in,
    out_t *out);
template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename rhs_t, typename in_t, typename out_t>
void delta_sell_residual_impl(const idx_t nrows, const uint8_t m,
    const int left, const uint16_t w, const word_t *delta, const srl_t *sptr,
    const rhs_t *rhs, const in_t *in, out_t *out);

template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename in_t, typename out_t>
void cupacksell_apply_impl(const idx_t _nrows, const idx_t nrows,
    const uint8_t m, const int left, const uint16_t w, const word_t *delta,
    const srl_t *sptr, const in_t *in, out_t *out);
template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename rhs_t, typename in_t, typename out_t>
void cupacksell_residual_impl(const idx_t _nrows, const idx_t nrows,
    const uint8_t m, const int left, const uint16_t w, const word_t *delta,
    const srl_t *sptr, const rhs_t *rhs, const in_t *in, out_t *out);

template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename in_t, typename out_t>
void delta_sell_sigma_apply_impl(const idx_t nrows, const uint8_t m,
    const int left, const uint16_t w, const word_t *delta, const srl_t *sptr,
    const uint8_t *p, const in_t *in, out_t *out);
template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename rhs_t, typename in_t, typename out_t>
void delta_sell_sigma_residual_impl(const idx_t nrows, const uint8_t m,
    const int left, const uint16_t w, const word_t *delta, const srl_t *sptr,
    const uint8_t *p, const rhs_t *rhs, const in_t *in, out_t *out);

template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename in_t, typename out_t>
void cupacksell_sigma_apply_impl(const idx_t _nrows, const idx_t nrows,
    const uint8_t m, const int left, const uint16_t w, const word_t *delta,
    const srl_t *sptr, const uint8_t *p, const in_t *in, out_t *out);
template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename rhs_t, typename in_t, typename out_t>
void cupacksell_sigma_residual_impl(const idx_t _nrows, const idx_t nrows,
    const uint8_t m, const int left, const uint16_t w, const word_t *delta,
    const srl_t *sptr, const uint8_t *p, const rhs_t *rhs, const in_t *in,
    out_t *out);

} // namespace impl

template <typename W>
struct doubleish;
template <typename W>
struct floatish;
template <typename W>
struct halfish;

template <class V, class L, typename I = index_t, typename S = serial_t>
struct PackCSR : public has_val_t<typename V::val_t>,
                 public has_loc_t<L>,
                 public has_idx_t<I>,
                 public has_srl_t<S>,
                 public model::is_operator<PackCSR<V, L, I, S>> {
  using typename has_val_t<typename V::val_t>::val_t;
  using typename has_idx_t<I>::idx_t;
  using typename has_loc_t<L>::loc_t;
  using typename has_srl_t<S>::srl_t;
  using word_t = typename V::word_t;

  attribute attr;
  std::array<idx_t, 2> shape;
  vector<word_t, loc_t> val;
  vector<srl_t, loc_t> rptr;
  uint8_t bit;
  int left;

  template <typename T>
  PackCSR(const CSR<T, host, I, S> &in, uint8_t bit)
      : PackCSR(impl::csr_to_packcsr<V, T, I, S>(in, bit), bit) {}
  PackCSR(std::array<idx_t, 2> shape, srl_t nnz, attribute attr, uint8_t bit,
      int left)
      : attr(attr), shape(shape), val(nnz), rptr(shape[0] + 1), bit(bit),
        left(left) {}

private:
  PackCSR(impl::pack_t<V, I, S> &&t, uint8_t bit)
      : attr(std::get<0>(t)), shape(std::get<1>(t)), val(std::get<2>(t)),
        rptr(std::get<3>(t)), bit(bit), left(std::get<4>(t)) {}

  idx_t nrows_impl() const { return shape[0]; }
  idx_t ncols_impl() const { return shape[1]; }
  friend struct model::is_operator<PackCSR>;
};

template <uint16_t w, class V, class L, typename I = index_t,
    typename S = serial_t>
struct PackSELL : public has_val_t<typename V::val_t>,
                  public has_loc_t<L>,
                  public has_idx_t<I>,
                  public has_srl_t<S>,
                  public model::is_operator<PackSELL<w, V, L, I, S>> {
  using typename has_val_t<typename V::val_t>::val_t;
  using typename has_idx_t<I>::idx_t;
  using typename has_loc_t<L>::loc_t;
  using typename has_srl_t<S>::srl_t;
  using word_t = typename V::word_t;

  attribute attr;
  std::array<idx_t, 2> shape;
  vector<word_t, loc_t> val;
  vector<srl_t, loc_t> sptr;
  uint8_t bit;
  int left;

  PackSELL(const PackCSR<V, host, I, S> &in)
      : PackSELL(impl::packcsr_to_packsell<w, V, I, S>(in), in.bit) {}
  template <typename T>
  PackSELL(const CSR<T, host, I, S> &in, uint8_t bit)
      : PackSELL(PackCSR<V, host, I, S>(in, bit)) {}

private:
  PackSELL(impl::pack_t<V, I, S> &&t, uint8_t bit)
      : attr(std::get<0>(t)), shape(std::get<1>(t)), val(std::get<2>(t)),
        sptr(std::get<3>(t)), bit(bit), left(std::get<4>(t)) {};

  template <typename in_t, typename out_t>
  void apply_impl(
      const vector<in_t, loc_t> &in, vector<out_t, loc_t> &out) const {
    impl::delta_sell_apply_impl<V, loc_t>(
        nrows_impl(), bit, left, w, val.raw(), sptr.raw(), in.raw(), out.raw());
  }
  template <typename rhs_t, typename in_t, typename out_t>
  void residual_impl(const vector<rhs_t, loc_t> &rhs,
      const vector<in_t, loc_t> &in, vector<out_t, loc_t> &out) const {
    impl::delta_sell_residual_impl<V, loc_t>(nrows_impl(), bit, left, w,
        val.raw(), sptr.raw(), rhs.raw(), in.raw(), out.raw());
  }

  idx_t nrows_impl() const { return shape[0]; }
  idx_t ncols_impl() const { return shape[1]; }
  friend struct model::is_operator<PackSELL>;
};

template <uint16_t w, class V, class L, typename I = index_t,
    typename S = serial_t>
struct cuPackSELL : public has_val_t<typename V::val_t>,
                    public has_loc_t<L>,
                    public has_idx_t<I>,
                    public has_srl_t<S>,
                    public model::is_operator<cuPackSELL<w, V, L, I, S>> {
  using typename has_val_t<typename V::val_t>::val_t;
  using typename has_idx_t<I>::idx_t;
  using typename has_loc_t<L>::loc_t;
  using typename has_srl_t<S>::srl_t;
  using word_t = typename V::word_t;

  attribute attr;
  std::array<idx_t, 2> shape;
  vector<word_t, loc_t> val;
  vector<srl_t, loc_t> sptr;
  uint8_t bit;
  int left;
  idx_t _nrows;

  cuPackSELL(const PackCSR<V, host, I, S> &in)
      : cuPackSELL(impl::packcsr_to_cupacksell<w, V, I, S>(in), in.bit) {}
  template <typename T>
  cuPackSELL(const CSR<T, host, I, S> &in, uint8_t bit)
      : cuPackSELL(PackCSR<V, host, I, S>(in, bit)) {}
  cuPackSELL(const cuPackSELL<w, V, host, I, S> &in)
      : attr(in.attr), shape(in.shape), val(in.val), sptr(in.sptr), bit(in.bit),
        left(in.left), _nrows(in._nrows) {}

private:
  cuPackSELL(impl::pack_t<V, I, S> &&t, uint8_t bit)
      : attr(std::get<0>(t)), shape(std::get<1>(t)), val(std::get<2>(t)),
        sptr(std::get<3>(t)), bit(bit), left(std::get<4>(t)),
        _nrows((shape[0] + w - 1) / w * w) {};

  template <typename in_t, typename out_t>
  void apply_impl(
      const vector<in_t, loc_t> &in, vector<out_t, loc_t> &out) const {
    impl::cupacksell_apply_impl<V, loc_t>(_nrows, nrows_impl(), bit, left, w,
        val.raw(), sptr.raw(), in.raw(), out.raw());
  }
  template <typename rhs_t, typename in_t, typename out_t>
  void residual_impl(const vector<rhs_t, loc_t> &rhs,
      const vector<in_t, loc_t> &in, vector<out_t, loc_t> &out) const {
    impl::cupacksell_residual_impl<V, loc_t>(_nrows, nrows_impl(), bit, left, w,
        val.raw(), sptr.raw(), rhs.raw(), in.raw(), out.raw());
  }

  idx_t nrows_impl() const { return shape[0]; }
  idx_t ncols_impl() const { return shape[1]; }
  friend struct model::is_operator<cuPackSELL>;
};

template <uint16_t w, class V, class L, typename I = index_t,
    typename S = serial_t>
struct SigmaPackSELL : public has_val_t<typename V::val_t>,
                       public has_loc_t<L>,
                       public has_idx_t<I>,
                       public has_srl_t<S>,
                       public model::is_operator<SigmaPackSELL<w, V, L, I, S>> {
  using typename has_val_t<typename V::val_t>::val_t;
  using typename has_idx_t<I>::idx_t;
  using typename has_loc_t<L>::loc_t;
  using typename has_srl_t<S>::srl_t;
  using word_t = typename V::word_t;

  attribute attr;
  std::array<idx_t, 2> shape;
  vector<word_t, loc_t> val;
  vector<srl_t, loc_t> sptr;
  vector<uint8_t, loc_t> p;
  uint8_t bit;
  int left;

  SigmaPackSELL(const PackCSR<V, host, I, S> &in)
      : SigmaPackSELL(impl::sigma(in, 256), in.bit) {}
  template <typename T>
  SigmaPackSELL(const CSR<T, host, I, S> &in, uint8_t bit)
      : SigmaPackSELL(PackCSR<V, host, I, S>(in, bit)) {}

private:
  SigmaPackSELL(std::tuple<vector<uint8_t, host>, PackCSR<V, host, I, S>> &&t,
      uint8_t bit)
      : SigmaPackSELL(impl::packcsr_to_packsell<w, V, I, S>(std::get<1>(t)),
            std::get<0>(t), bit) {};
  SigmaPackSELL(
      impl::pack_t<V, I, S> &&t, const vector<uint8_t, host> &p, uint8_t bit)
      : attr(std::get<0>(t)), shape(std::get<1>(t)), val(std::get<2>(t)),
        sptr(std::get<3>(t)), p(p), bit(bit), left(std::get<4>(t)) {};

  template <typename in_t, typename out_t>
  void apply_impl(
      const vector<in_t, loc_t> &in, vector<out_t, loc_t> &out) const {
    impl::delta_sell_sigma_apply_impl<V, loc_t>(nrows_impl(), bit, left, w,
        val.raw(), sptr.raw(), p.raw(), in.raw(), out.raw());
  }
  template <typename rhs_t, typename in_t, typename out_t>
  void residual_impl(const vector<rhs_t, loc_t> &rhs,
      const vector<in_t, loc_t> &in, vector<out_t, loc_t> &out) const {
    impl::delta_sell_sigma_residual_impl<V, loc_t>(nrows_impl(), bit, left, w,
        val.raw(), sptr.raw(), p.raw(), rhs.raw(), in.raw(), out.raw());
  }

  idx_t nrows_impl() const { return shape[0]; }
  idx_t ncols_impl() const { return shape[1]; }
  friend struct model::is_operator<SigmaPackSELL>;
};

template <uint16_t w, class V, class L, typename I = index_t,
    typename S = serial_t>
struct cuSigmaPackSELL
    : public has_val_t<typename V::val_t>,
      public has_loc_t<L>,
      public has_idx_t<I>,
      public has_srl_t<S>,
      public model::is_operator<cuSigmaPackSELL<w, V, L, I, S>> {
  using typename has_val_t<typename V::val_t>::val_t;
  using typename has_idx_t<I>::idx_t;
  using typename has_loc_t<L>::loc_t;
  using typename has_srl_t<S>::srl_t;
  using word_t = typename V::word_t;

  attribute attr;
  std::array<idx_t, 2> shape;
  vector<word_t, loc_t> val;
  vector<srl_t, loc_t> sptr;
  vector<uint8_t, loc_t> p;
  uint8_t bit;
  int left;

  cuSigmaPackSELL(const PackCSR<V, host, I, S> &in)
      : cuSigmaPackSELL(impl::sigma(in, 256), in.bit) {}
  template <typename T>
  cuSigmaPackSELL(const CSR<T, host, I, S> &in, uint8_t bit)
      : cuSigmaPackSELL(PackCSR<V, host, I, S>(in, bit)) {}

private:
  idx_t _nrows;
  cuSigmaPackSELL(std::tuple<vector<uint8_t, host>, PackCSR<V, host, I, S>> &&t,
      uint8_t bit)
      : cuSigmaPackSELL(impl::packcsr_to_cupacksell<w, V, I, S>(std::get<1>(t)),
            std::get<0>(t), bit) {};
  cuSigmaPackSELL(
      impl::pack_t<V, I, S> &&t, const vector<uint8_t, host> &p, uint8_t bit)
      : attr(std::get<0>(t)), shape(std::get<1>(t)), val(std::get<2>(t)),
        sptr(std::get<3>(t)), p(p), bit(bit), left(std::get<4>(t)),
        _nrows((shape[0] + w - 1) / w * w) {};

  template <typename in_t, typename out_t>
  void apply_impl(
      const vector<in_t, loc_t> &in, vector<out_t, loc_t> &out) const {
    impl::cupacksell_sigma_apply_impl<V, loc_t>(_nrows, nrows_impl(), bit, left,
        w, val.raw(), sptr.raw(), p.raw(), in.raw(), out.raw());
  }
  template <typename rhs_t, typename in_t, typename out_t>
  void residual_impl(const vector<rhs_t, loc_t> &rhs,
      const vector<in_t, loc_t> &in, vector<out_t, loc_t> &out) const {
    impl::cupacksell_sigma_residual_impl<V, loc_t>(_nrows, nrows_impl(), bit,
        left, w, val.raw(), sptr.raw(), p.raw(), rhs.raw(), in.raw(),
        out.raw());
  }

  idx_t nrows_impl() const { return shape[0]; }
  idx_t ncols_impl() const { return shape[1]; }
  friend struct model::is_operator<cuSigmaPackSELL>;
};

template <>
struct doubleish<uint32_t> {
  using val_t = double;
  using word_t = uint32_t;
  static inline word_t effect_limit(uint8_t bit) { return (1u << bit) - 1u; }
  static inline word_t limit() { return (1u << 31) - 1u; }
  SENK_LOC static inline uint32_t pack(
      double val, uint32_t delta, uint8_t bit) {
    int exp;
    frexp(val, &exp);
    auto scale = ldexp(1.0, exp - 20 + bit);
    auto _val =
        std::bit_cast<uint64_t>(std::round(val / scale) * scale) >> 32;
    auto v = (static_cast<uint32_t>(_val) >> (bit + 1)) << (bit + 1);
    return v | delta << 1 | 0x00000001;
  }
  SENK_LOC static inline std::pair<double, uint32_t> unpack(
      uint32_t pep, uint8_t bit) {
    auto flag = pep & 0x00000001;
    auto shift = (31 - bit) * flag;
    auto delta = (pep << shift) >> (shift + 1);
    auto val = (pep & ~((1u << (bit + 1)) - 1)) * flag;
    auto _val = static_cast<uint64_t>(val) << 32;
    return {std::bit_cast<double>(_val), delta};
  }
};

template <>
struct floatish<uint32_t> {
  using val_t = float;
  using word_t = uint32_t;
  static inline word_t effect_limit(uint8_t bit) { return (1u << bit) - 1u; }
  static inline word_t limit() { return (1u << 31) - 1u; }
  SENK_LOC static inline uint32_t pack(float val, uint32_t delta, uint8_t bit) {
    // int exp;
    // frexpf(val, &exp);
    // auto scale = ldexpf(1.0, exp - 24 + bit + 1);
    // auto _val = std::round(val / scale) * scale;
    // auto v = (std::bit_cast<uint32_t>(_val) >> (bit + 1)) << (bit + 1);
    // return v | delta << 1 | 0x00000001;
    auto v = (std::bit_cast<uint32_t>(val) >> (bit + 1)) << (bit + 1);
    return v | delta << 1 | 0x00000001;
  }
  SENK_LOC static inline std::pair<float, uint32_t> unpack(
      uint32_t pep, uint8_t bit) {
    auto flag = pep & 0x00000001;
    auto shift = (31 - bit) * flag;
    auto delta = (pep << shift) >> (shift + 1);
    auto val = pep & ~((1u << (bit + 1)) - 1);
    return {std::bit_cast<float>(val * flag), delta};
  }
};

template <>
struct halfish<uint32_t> {
  using val_t = float;
  using word_t = uint32_t;
  static inline word_t effect_limit(uint8_t bit) {
    return (1u << (bit + 15)) - 1u;
  }
  static inline word_t limit() { return (1u << 31) - 1u; }
  SENK_LOC static inline uint32_t pack(val_t val, uint32_t delta, uint8_t bit) {
    // float f = (float)val;
    // int exp;
    // frexpf(f, &exp);
    // auto scale = ldexpf(1.0, exp - 11 + bit);
    // auto _val = static_cast<half>(std::round(f / scale) * scale);
    // auto v = uint32_t(std::bit_cast<uint16_t>(_val) >> (bit)) << (16 + bit);
    // return v | delta << 1 | 0x00000001;
    auto _val = static_cast<half>(val);
    auto v = uint32_t(std::bit_cast<uint16_t>(_val) >> (bit)) << (16 + bit);
    return v | delta << 1 | 0x00000001;
  }
  SENK_LOC static inline std::pair<val_t, uint32_t> unpack(
      uint32_t pep, uint8_t bit) {
    auto flag = pep & 0x00000001;
    auto shift = (16 - bit) * flag;
    auto delta = (pep << shift) >> (shift + 1);
    auto val = static_cast<uint16_t>((pep >> 16) & ~((1u << bit) - 1u) * flag);
    return {std::bit_cast<half>(val), delta};
  }
};

template <>
struct halfish<uint16_t> {
  using val_t = float;
  using word_t = uint16_t;
  static inline word_t effect_limit(uint8_t bit) { return (1u << bit) - 1u; }
  static inline word_t limit() { return (1u << 15) - 1u; }
  SENK_LOC static inline uint16_t pack(val_t val, uint16_t delta, uint8_t bit) {
    float f = (float)val;
    int exp;
    frexpf(f, &exp);
    auto scale = ldexpf(1.0, exp - 11 + bit + 1);
    auto _val = static_cast<half>(std::round(f / scale) * scale);
    uint16_t v = (std::bit_cast<uint16_t>(_val) >> (bit + 1)) << (bit + 1);
    return v | delta << 1 | 0x0001;
  }
  SENK_LOC static inline std::pair<val_t, uint16_t> unpack(
      uint16_t pep, uint8_t bit) {
    uint16_t flag = pep & 0x0001;
    uint16_t shift = (15 - bit) * flag;
    uint16_t delta = uint16_t(pep << shift) >> (shift + 1);
    uint16_t val = pep & ~((1u << (bit + 1)) - 1);
    uint16_t tmp = val * flag;
    return {std::bit_cast<half>(tmp), delta};
  }
};

namespace impl {

template <class V, typename T, typename I, typename S>
pack_t<V, I, S> csr_to_packcsr(const CSR<T, host, I, S> &A, uint8_t bit) {
  using word_t = typename V::word_t;
  using val_t = typename V::val_t;
  using idx_t = I;
  using srl_t = S;
  idx_t left = 0;
#pragma omp parallel for reduction(max : left)
  for (idx_t i = 0; i < A.nrows(); i++) {
    auto l = i - A.col[A.rptr[i]];
    left = (left < l) ? l : left;
  }

  word_t effect_limit = V::effect_limit(bit);
  word_t limit = V::limit();
  auto rrptr = vector<srl_t, host>(A.nrows() + 1);

#pragma omp parallel for
  for (idx_t i = 0; i < A.nrows(); i++) {
    auto id = i / 256 * 256;
    idx_t prev = (left < id) ? id - left : 0;
    for (auto j = A.rptr[i]; j < A.rptr[i + 1]; j++) {
      while (std::cmp_less(prev + limit, A.col[j])) {
        rrptr[i + 1]++;
        prev += limit;
      }
      if (std::cmp_less(prev + effect_limit, A.col[j])) {
        rrptr[i + 1]++;
        word_t del = A.col[j] - prev;
        prev += del;
      }
      rrptr[i + 1]++;
      word_t del = A.col[j] - prev;
      prev += del;
    }
  }

  for (idx_t i = 0; i < A.nrows(); i++)
    rrptr[i + 1] = rrptr[i + 1] + rrptr[i];

  auto delta = vector<word_t, host>(rrptr[A.nrows()]);

#pragma omp parallel for
  for (idx_t i = 0; i < A.nrows(); i++) {
    auto id = i / 256 * 256;
    idx_t prev = (left < id) ? id - left : 0;
    auto ptr = rrptr[i];
    for (auto j = A.rptr[i]; j < A.rptr[i + 1]; j++) {
      while (std::cmp_less(prev + limit, A.col[j])) {
        delta[ptr++] = limit << 1;
        prev += limit;
      }
      if (std::cmp_less(prev + effect_limit, A.col[j])) {
        word_t del = A.col[j] - prev;
        delta[ptr++] = del << 1;
        prev += del;
      }
      word_t del = A.col[j] - prev;
      delta[ptr++] = V::pack(val_t(A.val[j]), del, bit);
      prev += del;
    }
  }

  return std::make_tuple(A.attr, A.shape, delta, rrptr, left);
}

template <uint16_t w, class V, typename I, typename S>
pack_t<V, I, S> packcsr_to_packsell(const PackCSR<V, host, I, S> &in) {
  using word_t = typename V::word_t;
  // using val_t = typename V::val_t;
  using idx_t = I;
  using srl_t = S;

  auto nrows = in.nrows();
  auto n_slice = (nrows + w - 1) / w;

  auto sptr = vector<srl_t, host>(n_slice + 1);
  sptr[0] = 0;

  srl_t nnz = 0;
#pragma omp parallel for reduction(+ : nnz)
  for (idx_t i = 0; i < nrows; i += w) {
    auto t_w = (nrows % w != 0 && i / w == n_slice - 1) ? nrows % w : w;
    srl_t row_max = 0;
    for (uint16_t j = 0; j < t_w; ++j) {
      auto range = in.rptr[i + j + 1] - in.rptr[i + j];
      row_max = std::max(range, row_max);
    }
    sptr[i / w + 1] = row_max;
    nnz += row_max * t_w;
  }

  for (idx_t i = 0; i < n_slice; i++)
    sptr[i + 1] += sptr[i];

  auto delta = vector<word_t, host>(nnz);
  auto assign = [&](auto pos, auto del) mutable { delta[pos] = del; };

#pragma omp parallel for
  for (idx_t i = 0; i < nrows; i += w) {
    auto s_id = i / w;
    auto t_w = (nrows % w != 0 && i / w == n_slice - 1) ? nrows % w : w;
    auto row_max = sptr[s_id + 1] - sptr[s_id];
    srl_t off = sptr[s_id] * w;
    for (uint16_t j = 0; j < t_w; ++j) {
      idx_t cnt = 0;
      for (idx_t k = in.rptr[i + j]; k < in.rptr[i + j + 1]; ++k, ++cnt)
        assign(off + cnt * t_w + j, in.val[k]);
      for (idx_t k = cnt; k < row_max; k++) {
        assign(off + k * t_w + j, 0);
      }
    }
  }

  return std::make_tuple(in.attr, in.shape, delta, sptr, in.left);
}

template <uint16_t w, class V, typename I, typename S>
pack_t<V, I, S> packcsr_to_cupacksell(const PackCSR<V, host, I, S> &in) {
  using word_t = typename V::word_t;
  using idx_t = I;
  using srl_t = S;

  auto nrows = in.nrows();
  auto n_slice = (nrows + w - 1) / w;
  auto sptr = vector<srl_t, host>(n_slice + 1);
  sptr[0] = 0;

#pragma omp parallel for
  for (idx_t i = 0; i < nrows; i += w) {
    auto t_w = (nrows % w != 0 && i / w == n_slice - 1) ? nrows % w : w;
    srl_t row_max = 0;
    for (uint16_t j = 0; j < t_w; ++j) {
      auto range = in.rptr[i + j + 1] - in.rptr[i + j];
      row_max = std::max(range, row_max);
    }
    sptr[i / w + 1] = row_max * w;
  }

  srl_t nnz;
  scan::inclusive(sptr.raw(), n_slice + 1);
  nnz = sptr[n_slice];

  auto delta = vector<word_t, host>(nnz);
  auto assign = [&](auto pos, auto del) mutable { delta[pos] = del; };

#pragma omp parallel for
  for (idx_t i = 0; i < nrows; i += w) {
    auto s_id = i / w;
    auto t_w = (nrows % w != 0 && i / w == n_slice - 1) ? nrows % w : w;
    auto off = sptr[s_id];
    for (uint16_t j = 0; j < t_w; ++j) {
      idx_t cnt = 0;
      for (idx_t k = in.rptr[i + j]; k < in.rptr[i + j + 1]; ++k, ++cnt)
        assign(off + cnt * w + j, in.val[k]);
    }
  }

  return std::make_tuple(in.attr, in.shape, delta, sptr, in.left);
}

template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename in_t, typename out_t>
void delta_sell_sigma_apply_impl(const idx_t nrows, const uint8_t m,
    const int left, const uint16_t w, const word_t *delta, const srl_t *sptr,
    const uint8_t *p, const in_t *in, out_t *out) {
  using tmp_t =
      decltype(std::declval<in_t>() * std::declval<typename V::val_t>());
  kernel<loc_t>::parallel(nrows, [=] SENK_LOC(int i) {
    auto sig = i / 256 * 256;
    auto row = sig + p[i];
    auto id = i / 256 * 256;
    uint32_t col = (left < id) ? id - left : 0;
    idx_t sid = i / w;
    auto myid = i % w;
    auto t_w = (sid != nrows / w) ? w : nrows % w;
    auto strt = sptr[sid];
    auto size = sptr[sid + 1] - strt;
    auto tmp = static_cast<tmp_t>(0.);
    auto offset = strt * w + myid;
    for (idx_t j = 0; j < size; j++, offset += t_w) {
      auto [val, diff] = V::unpack(delta[offset], m);
      col += diff;
      tmp += val * in[col];
    }
    out[row] = static_cast<out_t>(tmp);
  });
}

template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename rhs_t, typename in_t, typename out_t>
void delta_sell_sigma_residual_impl(const idx_t nrows, const uint8_t m,
    const int left, const uint16_t w, const word_t *delta, const srl_t *sptr,
    const uint8_t *p, const rhs_t *rhs, const in_t *in, out_t *out) {
  using tmp_t =
      decltype(std::declval<in_t>() * std::declval<typename V::val_t>());
  kernel<loc_t>::parallel(nrows, [=] SENK_LOC(int i) {
    auto sig = i / 256 * 256;
    auto row = sig + p[i];
    auto id = i / 256 * 256;
    uint32_t col = (left < id) ? id - left : 0;
    idx_t sid = i / w;
    auto myid = i % w;
    auto t_w = (sid != nrows / w) ? w : nrows % w;
    auto strt = sptr[sid];
    auto size = sptr[sid + 1] - strt;
    auto tmp = static_cast<tmp_t>(0.);
    auto offset = strt * w + myid;
    for (idx_t j = 0; j < size; j++, offset += t_w) {
      auto [val, diff] = V::unpack(delta[offset], m);
      col += diff;
      tmp += val * in[col];
    }
    out[row] = static_cast<out_t>(rhs[row] - tmp);
  });
}

template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename in_t, typename out_t>
void delta_sell_apply_impl(const idx_t nrows, const uint8_t m, const int left,
    const uint16_t w, const word_t *delta, const srl_t *sptr, const in_t *in,
    out_t *out) {
  using tmp_t =
      decltype(std::declval<in_t>() * std::declval<typename V::val_t>());
  kernel<loc_t>::parallel(nrows, [=] SENK_LOC(int i) {
    auto id = i / 256 * 256;
    uint32_t col = (left < id) ? id - left : 0;
    idx_t sid = i / w;
    auto myid = i % w;
    auto t_w = (sid != nrows / w) ? w : nrows % w;
    auto strt = sptr[sid];
    auto size = sptr[sid + 1] - strt;
    auto tmp = static_cast<tmp_t>(0.);
    auto offset = strt * w + myid;
    for (idx_t j = 0; j < size; j++, offset += t_w) {
      auto [val, diff] = V::unpack(delta[offset], m);
      col += diff;
      tmp += val * in[col];
    }
    out[i] = static_cast<out_t>(tmp);
  });
}

template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename rhs_t, typename in_t, typename out_t>
void delta_sell_residual_impl(const idx_t nrows, const uint8_t m,
    const int left, const uint16_t w, const word_t *delta, const srl_t *sptr,
    const rhs_t *rhs, const in_t *in, out_t *out) {
  using tmp_t =
      decltype(std::declval<in_t>() * std::declval<typename V::val_t>());
  kernel<loc_t>::parallel(nrows, [=] SENK_LOC(int i) {
    auto id = i / 256 * 256;
    uint32_t col = (left < id) ? id - left : 0;
    idx_t sid = i / w;
    auto myid = i % w;
    auto t_w = (sid != nrows / w) ? w : nrows % w;
    auto strt = sptr[sid];
    auto size = sptr[sid + 1] - strt;
    auto tmp = static_cast<tmp_t>(0.);
    auto offset = strt * w + myid;
    for (idx_t j = 0; j < size; j++, offset += t_w) {
      auto [val, diff] = V::unpack(delta[offset], m);
      col += diff;
      tmp += val * in[col];
    }
    out[i] = static_cast<out_t>(rhs[i] - tmp);
  });
}

template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename in_t, typename out_t>
void cupacksell_apply_impl(const idx_t _nrows, const idx_t nrows,
    const uint8_t m, const int left, const uint16_t w, const word_t *delta,
    const srl_t *sptr, const in_t *in, out_t *out) {
  using val_t = typename V::val_t;
  using tmp_t = decltype(std::declval<in_t>() * std::declval<val_t>());
  kernel<loc_t>::parallel(_nrows, [=] SENK_LOC(idx_t i) {
    auto id = i / 256 * 256;
    uint32_t col = (left < id) ? id - left : 0;
    idx_t sid = i / w;
    auto myid = i % w;
    auto strt = sptr[sid];
    auto size = (sptr[sid + 1] - strt) / w;
    auto tmp = static_cast<tmp_t>(0.);
    auto offset = strt + myid;
    // for (idx_t j = 0; j < size; j++, offset += w) {
    //   auto [val, diff] = V::unpack(delta[offset], m);
    //   col += diff;
    //   tmp += val * in[col];
    // }
    const int P = 3;
    word_t p[P];
    val_t v[P];
    idx_t d[P];
    in_t x[P];

    if (size == 0) {
    } else if (size == 1) {
      p[0] = delta[offset];
      std::tie(v[0], d[0]) = V::unpack(p[0], m);
      x[0] = in[(col += d[0])];
      tmp += v[0] * x[0];
    } else {
      p[0] = delta[offset];
      std::tie(v[0], d[0]) = V::unpack(p[0], m);
      x[0] = in[(col += d[0])];
      p[1] = delta[(offset += w)];
      std::tie(v[1], d[1]) = V::unpack(p[1], m);
      x[1] = in[(col += d[1])];
      for (idx_t j = 2; j < size; j++) {
        offset += w;
        p[2] = delta[offset];
        std::tie(v[2], d[2]) = V::unpack(p[2], m);
        x[2] = in[(col += d[2])];
        tmp += v[0] * x[0];
        v[0] = v[1];
        v[1] = v[2];
        x[0] = x[1];
        x[1] = x[2];
      }
      tmp += v[0] * x[0];
      tmp += v[1] * x[1];
    }
    if (i < nrows)
      out[i] = static_cast<out_t>(tmp);
  });
}

template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename rhs_t, typename in_t, typename out_t>
void cupacksell_residual_impl(const idx_t _nrows, const idx_t nrows,
    const uint8_t m, const int left, const uint16_t w, const word_t *delta,
    const srl_t *sptr, const rhs_t *rhs, const in_t *in, out_t *out) {
  using tmp_t =
      decltype(std::declval<in_t>() * std::declval<typename V::val_t>());
  kernel<loc_t>::parallel(_nrows, [=] SENK_LOC(int i) {
    auto id = i / 256 * 256;
    uint32_t col = (left < id) ? id - left : 0;
    idx_t sid = i / w;
    auto myid = i % w;
    auto strt = sptr[sid];
    auto size = (sptr[sid + 1] - strt) / w;
    auto tmp = static_cast<tmp_t>(0.);
    auto offset = strt + myid;
    for (idx_t j = 0; j < size; j++, offset += w) {
      auto [val, diff] = V::unpack(delta[offset], m);
      col += diff;
      tmp += val * in[col];
    }
    if (i < nrows)
      out[i] = static_cast<out_t>(rhs[i] - tmp);
  });
}

template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename in_t, typename out_t>
void cupacksell_sigma_apply_impl(const idx_t _nrows, const idx_t nrows,
    const uint8_t m, const int left, const uint16_t w, const word_t *delta,
    const srl_t *sptr, const uint8_t *p, const in_t *in, out_t *out) {
  using tmp_t =
      decltype(std::declval<in_t>() * std::declval<typename V::val_t>());
  kernel<loc_t>::parallel(_nrows, [=] SENK_LOC(int i) {
    auto id = i / 256 * 256;
    idx_t col = (left < id) ? id - left : 0;
    idx_t row = (i < nrows) ? id + p[i] : 0;
    idx_t sid = i / w;
    auto myid = i % w;
    auto strt = sptr[sid];
    auto size = (sptr[sid + 1] - strt) / w;
    auto tmp = static_cast<tmp_t>(0.);
    auto offset = strt + myid;
    for (idx_t j = 0; j < size; j++, offset += w) {
      auto [val, diff] = V::unpack(delta[offset], m);
      col += diff;
      tmp += val * in[col];
    }
    if (i < nrows)
      out[row] = static_cast<out_t>(tmp);
  });
}

template <class V, typename loc_t, typename word_t, typename idx_t,
    typename srl_t, typename rhs_t, typename in_t, typename out_t>
void cupacksell_sigma_residual_impl(const idx_t _nrows, const idx_t nrows,
    const uint8_t m, const int left, const uint16_t w, const word_t *delta,
    const srl_t *sptr, const uint8_t *p, const rhs_t *rhs, const in_t *in,
    out_t *out) {
  using tmp_t =
      decltype(std::declval<in_t>() * std::declval<typename V::val_t>());
  kernel<loc_t>::parallel(_nrows, [=] SENK_LOC(int i) {
    auto id = i / 256 * 256;
    idx_t col = (left < id) ? id - left : 0;
    idx_t row = (i < nrows) ? id + p[i] : 0;
    idx_t sid = i / w;
    auto myid = i % w;
    auto strt = sptr[sid];
    auto size = (sptr[sid + 1] - strt) / w;
    auto tmp = static_cast<tmp_t>(0.);
    auto offset = strt + myid;
    for (idx_t j = 0; j < size; j++, offset += w) {
      auto [val, diff] = V::unpack(delta[offset], m);
      col += diff;
      tmp += val * in[col];
    }
    if (i < nrows)
      out[row] = static_cast<out_t>(rhs[row] - tmp);
  });
}

} // namespace impl

} // namespace senk

#endif
