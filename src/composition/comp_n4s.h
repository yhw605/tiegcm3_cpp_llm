#ifndef TIEGCM_COMPOSITION_COMP_N4S_H_
#define TIEGCM_COMPOSITION_COMP_N4S_H_

#include "constants.h"
#include "minor_species.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// Species constants for N4S (comp_n4s.F:35-36 and minor_n4s at
// dynamics.F:538-551): rmass_n4s=14, phi_n4s has the exact same four numbers as
// phi_n2d (Fortran writes a separate copy per species; 0.627 is noted in
// comments as estimated from binary diffusion tables), alfa_n4s=0.
inline constexpr MinorSpecies kMinorN4S{
    "N4S", 14.0, 0.0, {{0.651, 0.731, 0.627, 0.741}}};

// comp_n4s (comp_n4s.F:72-168): N(4S) production, loss, and two boundary
// conditions. Scheduled after minor_n2d (dynamics.F:489) and before minor_n4s
// (538), called per latitude.
//
// Time level is the most critical detail in this kernel: `n2d` is passed at
// **itc** (`n2d(levd0,lond0,lat,itc)` at dynamics.F:524, commented "from sub
// comp_n2d") -- the slice just written by minor_n2d in this step, so this
// must be called after minor_n2d; all other time-dependent inputs
// (o2/o1/no/ne/o2p/op/xnmbar/xnmbari) use `time_level` (`itp` in dynamics.F).
// n2/nplus/n2p/nop are timeless 3D fields.
//
// Three numerical differences from comp_n2d live in the equations rather than
// tables: N2 ionization is multiplied by `(1-brn2d)` (`brn2d=0.6` goes to N2D,
// remainder to N4S), dissociative recombination branching ratios are 0.15 and
// 1.1 (0.85 and 0.9 for N2D), and the beta5 term uses the arithmetic mean
// `0.5*(ne(k)+ne(k+1))` whereas the `ra1/ra3` term uses `sqrt(ne(k)ne(k+1))` --
// both interface averages coexist in the same function.
//
// Only writes prod/loss for k=lev0..lev1-1, leaving the top level untouched;
// loss is negative (Fortran sign convention).
void CompN4S(const DerivedConstants& constants, const State& state,
             int time_level, const ThermalWorkspace& work, int lev0, int lev1,
             int lon0, int lon1, int lat, MinorSpeciesData* data);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_COMP_N4S_H_
