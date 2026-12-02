#pragma once

#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/function_ref.h"
#include "keel/math.h"
#include "keel/md_ref.h"
#include "keel/ref.h"
#include "keel/result.h"
#include "keel/static_array.h"

namespace stem::quad {

using keel::ArrayRef;
using keel::c64;
using keel::Error;
using keel::f64;
using keel::FunctionRef;
using keel::i32;
using keel::MutArrayRef;
using keel::MutStridedVecRef;
using keel::Result;
using keel::StaticArray;
using keel::StridedVecRef;

// ============================================================================
// 15-point Gauss-Kronrod (G7/K15) nodes and weights on [-1, 1]
// Source: Davis & Rabinowitz, "Methods of Numerical Integration".
// ============================================================================

inline constexpr StaticArray<f64, 15> kKronrodX = {{
    -0.99145537112081264, -0.94910791234275852, -0.86486442335976907, -0.74153118559939444,
    -0.58608723546769113, -0.40584515137739717, -0.20778495500789847, 0.0,
    0.20778495500789847,  0.40584515137739717,  0.58608723546769113,  0.74153118559939444,
    0.86486442335976907,  0.94910791234275852,  0.99145537112081264,
}};

inline constexpr StaticArray<f64, 15> kKronrodW = {{
    0.022935322010529225, 0.063092092629978553, 0.10479001032225018,  0.14065325971552592,
    0.16900472663926790,  0.19035057806478541,  0.20443294007529889,  0.20948214108472783,
    0.20443294007529889,  0.19035057806478541,  0.16900472663926790,  0.14065325971552592,
    0.10479001032225018,  0.063092092629978553, 0.022935322010529225,
}};

inline constexpr StaticArray<f64, 7> kGaussW = {{
    0.12948496616886969, 0.27970539148927667, 0.38183005050511894, 0.41795918367346939,
    0.38183005050511894, 0.27970539148927667, 0.12948496616886969,
}};

// ============================================================================
// Adaptive Gauss-Kronrod Quadrature (1D, 2D, 3D)
// ============================================================================

using Fn1 = FunctionRef<f64(f64)>;
using Fn1C = FunctionRef<c64(f64)>;
using Fn2 = FunctionRef<f64(f64, f64)>;
using Fn2C = FunctionRef<c64(f64, f64)>;
/// Optional vectorized 15x15 (225-point) batch evaluator for 2D quadrature.
/// `xs`, `ys`, and `out` each have length 225, indexed as `j * 15 + i` where
/// `i` indexes the x-node and `j` indexes the y-node.
/// Return `true` if `out` was populated; return `false` to fall back to `scalar_fn`.
using BatchFn2C = FunctionRef<bool(ArrayRef<f64> xs, ArrayRef<f64> ys, MutArrayRef<c64> out)>;
using Fn3 = FunctionRef<f64(f64, f64, f64)>;
using Fn3C = FunctionRef<c64(f64, f64, f64)>;

/// Single-panel (non-adaptive) 15-point Gauss-Kronrod integral over [a, b].
[[nodiscard]] Result<f64> integral_gk15(Fn1 fn, f64 a, f64 b);
[[nodiscard]] Result<c64> integral_gk15_c64(Fn1C fn, f64 a, f64 b);

/// Adaptive 15-point Gauss-Kronrod definite integral over [a, b] (real integrand).
[[nodiscard]] Result<f64> integral(Fn1 fn, f64 a, f64 b, f64 abs_tol = 1e-10, i32 max_depth = 20);

/// Adaptive 15-point Gauss-Kronrod definite integral over [a, b] (complex integrand).
[[nodiscard]] Result<c64> integral_c64(Fn1C fn, f64 a, f64 b, f64 abs_tol = 1e-10,
                                       i32 max_depth = 20);

/// Adaptive 2D tensor-product 15x15 Gauss-Kronrod integral over [a, b] x [c, d] (real).
[[nodiscard]] Result<f64> integral2(Fn2 fn, f64 a, f64 b, f64 c, f64 d, f64 abs_tol = 1e-10,
                                    i32 max_depth = 18);

/// Adaptive 2D tensor-product 15x15 Gauss-Kronrod integral over [a, b] x [c, d] (complex).
[[nodiscard]] Result<c64> integral2_c64(Fn2C fn, f64 a, f64 b, f64 c, f64 d, f64 abs_tol = 1e-10,
                                        i32 max_depth = 18);

/// Adaptive 2D tensor-product 15x15 Gauss-Kronrod integral with an optional
/// 225-point vectorized batch evaluator and a scalar fallback (complex).
[[nodiscard]] Result<c64> integral2_batch_c64(BatchFn2C batch_fn, Fn2C scalar_fn, f64 a, f64 b,
                                              f64 c, f64 d, f64 abs_tol = 1e-10,
                                              i32 max_depth = 18);

/// Adaptive 3D nested Gauss-Kronrod integral over [a, b] x [c, d] x [e, f] (real).
[[nodiscard]] Result<f64> integral3(Fn3 fn, f64 a, f64 b, f64 c, f64 d, f64 e, f64 f,
                                    f64 abs_tol = 1e-10, i32 max_depth_outer = 20,
                                    i32 max_depth_inner = 18);

/// Adaptive 3D nested Gauss-Kronrod integral over [a, b] x [c, d] x [e, f] (complex).
[[nodiscard]] Result<c64> integral3_c64(Fn3C fn, f64 a, f64 b, f64 c, f64 d, f64 e, f64 f,
                                        f64 abs_tol = 1e-10, i32 max_depth_outer = 20,
                                        i32 max_depth_inner = 18);

// ============================================================================
// Discrete Trapezoidal Integration (real & complex, contiguous & strided)
// ============================================================================

/// Contiguous trapezoidal integral with uniform spacing `dx` (default `1.0`).
[[nodiscard]] f64 trapz(ArrayRef<f64> y, f64 dx = 1.0) noexcept;
[[nodiscard]] c64 trapz(ArrayRef<c64> y, f64 dx = 1.0) noexcept;

/// Contiguous trapezoidal integral with explicit coordinates `x` (`x.size() == y.size()`).
[[nodiscard]] Result<f64> trapz(ArrayRef<f64> x, ArrayRef<f64> y) noexcept;
[[nodiscard]] Result<c64> trapz(ArrayRef<f64> x, ArrayRef<c64> y) noexcept;

/// Strided trapezoidal integral with uniform spacing `dx` (default `1.0`).
[[nodiscard]] f64 trapz_strided(StridedVecRef<f64> y, f64 dx = 1.0) noexcept;
[[nodiscard]] c64 trapz_strided(StridedVecRef<c64> y, f64 dx = 1.0) noexcept;

/// Strided trapezoidal integral with explicit coordinates `x` (`x.size() == y.size()`).
[[nodiscard]] Result<f64> trapz_strided(StridedVecRef<f64> x, StridedVecRef<f64> y) noexcept;
[[nodiscard]] Result<c64> trapz_strided(StridedVecRef<f64> x, StridedVecRef<c64> y) noexcept;

/// Contiguous cumulative trapezoidal integral (`out.size() >= y.size()`, alias-safe).
[[nodiscard]] Error cumtrapz(ArrayRef<f64> y, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz(ArrayRef<f64> y, f64 dx, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz(ArrayRef<c64> y, MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error cumtrapz(ArrayRef<c64> y, f64 dx, MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error cumtrapz(ArrayRef<f64> x, ArrayRef<f64> y, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz(ArrayRef<f64> x, ArrayRef<c64> y, MutArrayRef<c64> out) noexcept;

/// Strided cumulative trapezoidal integral (`out.size() >= y.size()`, alias-safe).
[[nodiscard]] Error cumtrapz_strided(StridedVecRef<f64> y, MutStridedVecRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz_strided(StridedVecRef<f64> y, f64 dx,
                                     MutStridedVecRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz_strided(StridedVecRef<c64> y, MutStridedVecRef<c64> out) noexcept;
[[nodiscard]] Error cumtrapz_strided(StridedVecRef<c64> y, f64 dx,
                                     MutStridedVecRef<c64> out) noexcept;
[[nodiscard]] Error cumtrapz_strided(StridedVecRef<f64> x, StridedVecRef<f64> y,
                                     MutStridedVecRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz_strided(StridedVecRef<f64> x, StridedVecRef<c64> y,
                                     MutStridedVecRef<c64> out) noexcept;

// ============================================================================
// Finite-Difference Calculus (gradient, del2)
// ============================================================================

/// Contiguous 1D gradient (`out.size() >= src.size()`, alias-safe).
[[nodiscard]] Error gradient_1d(ArrayRef<f64> src, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error gradient_1d(ArrayRef<f64> src, f64 h, MutArrayRef<f64> out) noexcept;

/// Strided 1D gradient (`out.size() >= src.size()`, alias-safe).
[[nodiscard]] Error gradient_strided(StridedVecRef<f64> src, MutStridedVecRef<f64> out) noexcept;
[[nodiscard]] Error gradient_strided(StridedVecRef<f64> src, f64 h,
                                     MutStridedVecRef<f64> out) noexcept;

/// Contiguous 1D discrete-Laplacian term (`out.size() >= src.size()`, alias-safe).
[[nodiscard]] Error del2_1d(ArrayRef<f64> src, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error del2_1d(ArrayRef<f64> src, f64 h, MutArrayRef<f64> out) noexcept;

/// Strided 1D discrete-Laplacian term (`out.size() >= src.size()`, alias-safe).
[[nodiscard]] Error del2_strided(StridedVecRef<f64> src, MutStridedVecRef<f64> out) noexcept;
[[nodiscard]] Error del2_strided(StridedVecRef<f64> src, f64 h,
                                 MutStridedVecRef<f64> out) noexcept;

} // namespace stem::quad
