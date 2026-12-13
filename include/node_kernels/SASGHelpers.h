// Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC
// (NTESS), National Renewable Energy Laboratory, University of Texas Austin,
// Northwest Research Associates. Under the terms of Contract DE-NA0003525
// with NTESS, the U.S. Government retains certain rights in this software.
//
// This software is released under the BSD 3-clause license. See LICENSE file
// for more details.

#ifndef SASGHELPERS_H
#define SASGHELPERS_H

// Spalart-Allmaras versions adjusted for early or late separation:
//   Spalart, Garbaruk, Alauzet, Fitzgibbon, "New Versions of the
//   Spalart-Allmaras Model, Adjusted for Early or Late Separation",
//   AIAA J., 2026, doi:10.2514/1.J067741.
//
// VESSA, ESSA, SA92, LSSA, VLSSA differ in cb1_bar and cw2 (Table 1); cw1
// follows from cw1 = cb1/kappa^2 + (1 + cb2)/sigma. Inside boundary layers the
// version's cb1_bar is used; outside, the SA92 value is recovered:
//   cb1_hat = (1 - f_SG) 0.1355 + f_SG cb1_bar,  f_SG = tanh([c_SG r_SG]^3),
//   r_SG = (nu_t + nu) / (sqrt(U_i,j U_i,j) kappa^2 d^2),  c_SG = 32.
// VLSSA (cw2 < 0) also uses a modified g for r > 1 that keeps g, g' and g''
// continuous at r = 1.

#include "KokkosInterface.h"
#include "SimdInterface.h"

#include <array>
#include <string>

namespace sierra {
namespace kynema_ugf {
namespace sa_sg {

struct SAVersion
{
  const char* name;
  double cb1;
  double cw2;
};

// Table 1 of the paper; cb2 = 0.622, sigma = 2/3, cv1 = 7.1 for all versions
inline const std::array<SAVersion, 5>&
versions()
{
  static const std::array<SAVersion, 5> table{{
    {"VESSA", 0.0655, 1.526},
    {"ESSA", 0.1005, 0.8103},
    {"SA92", 0.1355, 0.3},
    {"LSSA", 0.1705, 0.0048},
    {"VLSSA", 0.2055, -0.1509},
  }};
  return table;
}

constexpr double cb1SA92 = 0.1355;
constexpr double cSG = 32.0;

// f_SG: ~1 inside boundary layers, ~0 in free shear flows.
// gradNorm = sqrt(U_i,j U_i,j) computed from the full velocity gradient.
template <typename T>
KOKKOS_INLINE_FUNCTION T
f_sg(
  const T& nuT, const T& nu, const T& gradNorm, const T& kappa, const T& d)
{
  const T denom = stk::math::max(gradNorm, T(1.0e-16)) * kappa * kappa * d * d;
  const T x = cSG * (nuT + nu) / stk::math::max(denom, T(1.0e-300));
  // tanh saturates at 1; cap the argument so x^3 cannot overflow
  const T xc = stk::math::min(x, T(1.0e3));
  return stk::math::tanh(xc * xc * xc);
}

// Local cb1 blended between SA92 and the version's cb1_bar
template <typename T>
KOKKOS_INLINE_FUNCTION T
cb1_hat(const T& fSG, const T& cb1Bar)
{
  return (1.0 - fSG) * cb1SA92 + fSG * cb1Bar;
}

// g and dg/dr, with the VLSSA modification for cw2 < 0 and r > 1
template <typename T>
KOKKOS_INLINE_FUNCTION void
g_function(const T& r, const T& cw2, T& g, T& dgdr)
{
  if (cw2 < 0.0 && r > 1.0) {
    const T b = 1.0 + 5.0 * cw2;
    const T a = 30.0 * cw2 / b;
    const T e = stk::math::exp(a * (r - 1.0));
    g = 1.0 - b * b / (30.0 * cw2) * (1.0 - e);
    dgdr = b * e;
  } else {
    const T r2 = r * r;
    const T r5 = r2 * r2 * r;
    g = r + cw2 * (r5 * r - r);
    dgdr = 1.0 + cw2 * (6.0 * r5 - 1.0);
  }
}

} // namespace sa_sg
} // namespace kynema_ugf
} // namespace sierra

#endif /* SASGHELPERS_H */
