// Stub of Omega infra/OmegaKokkos.h + OmegaKokkosHiPar.h for the standalone
// PGrad oracle: host-serial Kokkos-view-like arrays (shallow copy, (i,j)
// indexing, row-major as LayoutRight) and serial team loops with the
// inclusive Range / inclusive-scan semantics of OmegaKokkosHiPar.h.
#pragma once
#include "DataTypes.h"
#include <array>
#include <memory>
#include <vector>
namespace OMEGA {
#define OMEGA_SCOPE(a, b) auto &a = b
#define KOKKOS_LAMBDA [=]
#define INNER_LAMBDA [&]
constexpr int VecLength = 1;

template <class T> struct View1D {
   std::shared_ptr<std::vector<T>> D;
   int N0 = 0;
   View1D() = default;
   View1D(const char *, int n0) : D(std::make_shared<std::vector<T>>(n0)), N0(n0) {}
   T &operator()(int i) const { return (*D)[i]; }
};
template <class T> struct View2D {
   std::shared_ptr<std::vector<T>> D;
   int N0 = 0, N1 = 0;
   View2D() = default;
   View2D(const char *, int n0, int n1)
       : D(std::make_shared<std::vector<T>>(std::size_t(n0) * n1)), N0(n0), N1(n1) {}
   T &operator()(int i, int j) const { return (*D)[std::size_t(i) * N1 + j]; }
};
using Array1DReal = View1D<Real>;
using Array1DI4   = View1D<I4>;
using Array2DReal = View2D<Real>;
using Array2DI4   = View2D<I4>;

struct TeamMember {};
inline void teamBarrier(const TeamMember &) {}
struct Range {
   int First, Last; // inclusive, as in OmegaKokkosHiPar.h
};
template <class F>
void parallelForOuter(const char *, std::array<int, 1> N, F &&Fn) {
   TeamMember T;
   for (int I = 0; I < N[0]; ++I)
      Fn(I, T);
}
template <class F> void parallelForInner(const TeamMember &, Range R, F &&Fn) {
   for (int I = R.First; I <= R.Last; ++I)
      Fn(I);
}
template <class F> void parallelForInner(const TeamMember &T, int UB, F &&Fn) {
   parallelForInner(T, Range{0, UB - 1}, Fn);
}
// Kokkos inclusive team scan, serial: the functor adds its own term before
// reading Accum on the final pass.
template <class F> void parallelScanInner(const TeamMember &, int UB, F &&Fn) {
   Real Accum = 0;
   for (int I = 0; I < UB; ++I)
      Fn(I, Accum, true);
}
} // namespace OMEGA
