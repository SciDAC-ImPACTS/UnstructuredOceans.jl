// Stub of Omega base/DataTypes.h for the standalone PGrad oracle (host only,
// double precision).
#pragma once
#include <cstdint>
#define KOKKOS_INLINE_FUNCTION inline
#define KOKKOS_FUNCTION
namespace OMEGA {
using I4   = std::int32_t;
using Real = double;
constexpr Real operator""_Real(long double x) { return x; }
} // namespace OMEGA
