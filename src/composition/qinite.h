#ifndef TIEGCM_COMPOSITION_QINITE_H_
#define TIEGCM_COMPOSITION_QINITE_H_

#include <array>

#include "constants.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// bndcmp from lbc.F:525-593: lower-boundary relation for composition (o2, o, he):
// psi(-1/2) = b*psi(1/2) + fb. The three quantities e/f/g are hardcoded in
// Fortran and only dz comes from the grid, so this matrix depends solely on dz.
// qinite uses it to populate the bottom-most interface level's mixing ratios,
// and WP5's comp uses the same matrix for the implicit lower boundary
// (comp.F:19 `use lbc,only: b,fb`).
struct SpeciesBoundary {
  std::array<std::array<double, 3>, 3> b;
  std::array<double, 3> fb;
};

[[nodiscard]] SpeciesBoundary SpeciesBoundaryMatrix(double dz);

// pshelb from lbc.F:36. When calc_helium=0, the non-escaping helium flux is
// disabled entirely (comp.F:129-131 zeros flx_he, so the top exospheric flux
// correction for helium is identically +0). Fortran therefore pins He back to
// this background value in two places: on read (rdsource.F:178-183; the
// constant of the same name in io/source.cc) and at the end of each step
// (comp.F:923-926, major_species.cc).
inline constexpr double kPshelb = 0.1154e-5;

// qinite.F: **adds** background ionization rates onto qo2p/qop/qn2p/qnp/qtef/
// qnop already written by qrj. This is accumulation rather than overwrite, so
// the call site must follow SolarHeating -- in dynamics.F the sequence is
// qrj(216) -> qinite(248) -> aurora(264), all accumulating into the same arrays.
void Qinite(const DerivedConstants& constants, const State& state,
            int time_level, int lev0, int lev1, int lon0, int lon1, int lat,
            ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_QINITE_H_
