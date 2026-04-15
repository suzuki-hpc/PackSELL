#include "senk/core/memory_hook.hpp"

#define SENK_CORE_CSV_HPP

namespace senk {

template <typename T>
void print_csv(std::ostream &os, const T &value) {
  os << value << "," << senk::memory<senk::host>::peak / 1.e9 << ","
     << senk::memory<senk::device>::peak / 1.e9 << std::endl;
}

template <typename T, typename... Args>
void print_csv(std::ostream &os, const T &first, const Args &...rest) {
  os << first << ",";
  print_csv(os, rest...);
}

} // namespace senk

#include HOOK_MAIN
