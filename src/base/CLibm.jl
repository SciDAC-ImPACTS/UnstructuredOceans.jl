"""
    CLibm

Scalar math from the C library (glibc `libm.so.6` on Linux, `libSystem` on
macOS), for the computations where Omega's CPU build calls libm and the result
must match it to the last bit.

Julia's `Base.sin`, `Base.cos`, `^`, ... are Julia implementations (derived from
openlibm/FDLIBM), not the C library. They are within 1 ulp of glibc but not
always equal to it: on the overflow mesh `Base.sin` differs from glibc `sin` in
the last bit for 801 of the 14,400 angles of the order-3/4 least-squares
advection stencil, and `x^y` differs from glibc `pow` for some arguments of the
shear-mixing and KPP powers. Omega (C++/Kokkos) calls the C library on the CPU,
and threshold physics (the convective trigger, KPP, shear mixing) amplifies a
1-ulp seed to O(1e-3..1) differences after a few hours or days.

- `libm_sin`, `libm_cos`, `libm_acos`, `libm_asin`, `libm_atan2`: host-side
  setup code only (never called inside a kernel or differentiated).
- `libm_pow`: also used inside KernelAbstractions kernels. On the CPU backend it
  is the C library `pow`. On GPUs the backend extensions overlay it with `x^y`,
  i.e. the vendor device library (CUDA `__nv_pow`), which is also what Omega's
  GPU build uses for `Kokkos::pow`. The Enzyme extension gives the C call its
  derivative rule.

On systems without a C math library to call (Windows, musl), every function falls
back to the Julia implementation.
"""
module CLibm

const Libdl = Base.Libc.Libdl

export libm_sin, libm_cos, libm_acos, libm_asin, libm_atan2, libm_pow

const LIBM = @static Sys.islinux() ? "libm.so.6" :
                     Sys.isapple() ? "/usr/lib/libSystem.B.dylib" : ""

# set in __init__ (at load time, not precompile time)
const HAVE_LIBM = Ref(false)

function __init__()
    HAVE_LIBM[] = !isempty(LIBM) && Libdl.dlopen(LIBM; throw_error=false) !== nothing
    return nothing
end

@static if isempty(LIBM)
    c_sin(x::Float64) = sin(x)
    c_cos(x::Float64) = cos(x)
    c_acos(x::Float64) = acos(x)
    c_asin(x::Float64) = asin(x)
    c_atan2(y::Float64, x::Float64) = atan(y, x)
    c_pow(x::Float64, y::Float64) = x^y
else
    c_sin(x::Float64) = ccall((:sin, LIBM), Float64, (Float64,), x)
    c_cos(x::Float64) = ccall((:cos, LIBM), Float64, (Float64,), x)
    c_acos(x::Float64) = ccall((:acos, LIBM), Float64, (Float64,), x)
    c_asin(x::Float64) = ccall((:asin, LIBM), Float64, (Float64,), x)
    c_atan2(y::Float64, x::Float64) = ccall((:atan2, LIBM), Float64, (Float64, Float64), y, x)
    c_pow(x::Float64, y::Float64) = ccall((:pow, LIBM), Float64, (Float64, Float64), x, y)
end

"C library `sin` (`Base.sin` without one)."
libm_sin(x::Float64) = HAVE_LIBM[] ? c_sin(x) : sin(x)
"C library `cos` (`Base.cos` without one)."
libm_cos(x::Float64) = HAVE_LIBM[] ? c_cos(x) : cos(x)
"C library `acos` (`Base.acos` without one)."
libm_acos(x::Float64) = HAVE_LIBM[] ? c_acos(x) : acos(x)
"C library `asin` (`Base.asin` without one)."
libm_asin(x::Float64) = HAVE_LIBM[] ? c_asin(x) : asin(x)
"C library `atan2(y, x)` (`Base.atan(y, x)` without one)."
libm_atan2(y::Float64, x::Float64) = HAVE_LIBM[] ? c_atan2(y, x) : atan(y, x)
# other argument types: the Julia implementation
libm_sin(x) = sin(x)
libm_cos(x) = cos(x)
libm_acos(x) = acos(x)
libm_asin(x) = asin(x)
libm_atan2(y, x) = atan(y, x)

"""
    libm_pow(x, y)

`x^y` as the C library `pow` for `Float64` on the CPU (as Omega's
`Kokkos::pow` on the CPU); `x^y` for other types and on GPUs (overlaid in the
GPU extensions).
"""
@inline libm_pow(x::Float64, y::Float64) = HAVE_LIBM[] ? c_pow(x, y) : x^y
@inline libm_pow(x, y) = x^y

end # module CLibm
