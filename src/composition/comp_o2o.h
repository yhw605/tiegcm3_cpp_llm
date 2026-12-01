#ifndef TIEGCM_COMPOSITION_COMP_O2O_H_
#define TIEGCM_COMPOSITION_COMP_O2O_H_

#include <array>
#include <cstddef>

#include "constants.h"
#include "field.h"
#include "grid.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// `fs` from chemrates_module (declared at chemrates.F:84, allocated at 154 as
// lon0:lon1/nlevp1/3/0:3/lat0:lat1): implicit chemistry chain coefficients for
// major species O2, O, He. Fortran uses a 5-index array `fs(i,k,isp,m,lat)`,
// split here into one Field<4> per species row, each indexed as (k, i, m, lat):
//   at(isp, k, i, m, lat), where isp=1..3 selects the O2/O/He row; m=0 is the
//   net source of that row, and m=1..3 are the three columns of the loss matrix.
// Across the entire tree there are only two users: writer comp_o2o (comp_o2o.F,
// 18 sites) and reader comp (comp.F, 6 sites), plus the declaration and
// allocation in chemrates.F — no third reader exists, so it does not live in
// State and instead is owned by the orchestration layer and threaded between
// those two calls like MinorScratch.
//
// Fortran **never writes** the top level k=lev1 (comp_o2o.F's k loop ends at
// lev1-1), and comp only reads up to lev1-1. Mirrored here: zero-initialized on
// construction and remains 0 thereafter.
class MajorChemistry {
 public:
  MajorChemistry() = default;
  MajorChemistry(const Grid& grid, int lon0, int lon1, int lat0, int lat1);

  [[nodiscard]] double& at(const int isp, const int k, const int i, const int m,
                           const int lat) {
    return rows_[static_cast<std::size_t>(isp - 1)](k, i, m, lat);
  }
  [[nodiscard]] const double& at(const int isp, const int k, const int i,
                                 const int m, const int lat) const {
    return rows_[static_cast<std::size_t>(isp - 1)](k, i, m, lat);
  }

  // Whole species row. Index bounds of (k, i, m, lat) are fixed at construction;
  // tests rely on it to compare the two call paths elementwise, so Field is
  // exposed directly instead of only at(). The non-const overload lets tests
  // seed sentinels (Fortran has no whole-array zeroing on fs; comp_o2o
  // overwrites every cell it touches).
  [[nodiscard]] Field<4>& row(const int isp) {
    return rows_[static_cast<std::size_t>(isp - 1)];
  }
  [[nodiscard]] const Field<4>& row(const int isp) const {
    return rows_[static_cast<std::size_t>(isp - 1)];
  }

 private:
  std::array<Field<4>, 3> rows_;
};

// comp_o2o (comp_o2o.F:2-168): assembles fs. Called per latitude
// (dynamics.F:938-953) after duv (893) and before comp (960), forming the
// final preparation step for chemistry and transport in the current step.
//
// Time levels of arguments are uniform: all twelve time-dependent quantities
// take time_level, which dynamics.F passes as itp (940-948), including o2p
// even though elden already wrote its itc level in this step — unlike nearby
// comp_no which mixes "n2d at itc, n4s at itp", there is no mixing here. The
// three time-independent fields (n2p/nplus/nop) are 3D fields written by elden.
//
// Three places easy to transcribe incorrectly by habit all involve interface averaging:
//   - rj/qo2p/qop use arithmetic mean 0.5*(f(k)+f(k+1)); beta8 also uses
//     arithmetic mean, and is the only term in the entire file without any
//     density factor (third line of pox1).
//   - Electron density in bulk recombination uses the **geometric** mean
//     sqrt(ne(k)*ne(k+1)) (comp_o2o.F:87), not squared arithmetic mean or
//     adjacent-level interpolation.
//   - Two forms of molecular mass coexist in this file: production/loss use
//     division (`n4s/rmass_n4s`, `no/rmass_no`, `n2d/rmass_n2d`), whereas the
//     six lines writing into fs use multiplication (`rmassinv_o1`, `rmass_o2`,
//     `rmassinv_o2`). Division and multiplying by a precomputed reciprocal are
//     not bitwise equivalent, so keep each form verbatim rather than unifying
//     — unlike comp_no/comp_n4s which use rmassinv multiplication throughout.
//
// The He row and column are hardcoded to 0 (comp_o2o.F:130-136, comment
// `Helium prod/loss set to zero for now`) => He has no chemistry in the major
// species chain, only diffusion.
void CompO2O(const DerivedConstants& constants, const State& state,
             int time_level, const ThermalWorkspace& work, int lev0, int lev1,
             int lon0, int lon1, int lat, MajorChemistry* fs);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_COMP_O2O_H_
