#ifndef TIEGCM_COMPOSITION_COMP_NO_H_
#define TIEGCM_COMPOSITION_COMP_NO_H_

#include "constants.h"
#include "minor_species.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// Species constants for NO (comp_no.F:25-26 and minor_no in dynamics.F:580-593):
// rmass_no=30, phi_no=(0.814,0.866,0.662,0.926) (the 3rd entry NO~He uses
// Langenberg 2020 per comp_no.F:21-24, differing from 0.627 in the prior two
// species), alfa_no=0.
inline constexpr MinorSpecies kMinorNO{
    "NO", 30.0, 0.0, {{0.814, 0.866, 0.662, 0.926}}};

// comp_no (comp_no.F:62-129): production, loss, and both boundary conditions
// for NO. Called per latitude after minor_n4s (dynamics.F:538) and before
// minor_no (580).
//
// Both time levels coexist in the argument list and must be checked per
// parameter (dynamics.F:566-575): `n2d` takes `itc` (line 573, written by
// minor_n2d in the current step), while `n4s` takes `itp` (line 572, previous
// step value). Other time-indexed arguments (o2/o1/xnmbar/xnmbari/o2p) take
// time_level (dynamics.F passes itp); n2, like no, is a 3D field without a time
// dimension — note `no` itself is absent from the argument list, as its loss
// term uses the xnmbar-scaled rate formulation.
//
// Two structural quirks: (1) the lower-boundary C is `-nob*rmass_no/xnmbari(lev0,i)`,
// where nob=4.0e6 (cons.F:39) is the lower-boundary number density of NO,
// unlike the photochemical-equilibrium ratio used by the first two species;
// (2) in loss, `beta3/beta6` are multiplied by xnmbar, whereas `beta8/beta9/
// beta9n` are interface averages $0.5(f^k+f^{k+1})$ with no density factor, and
// `rk5*o2p` stands outside the parentheses — three different scalings combined
// in a single expression.
void CompNO(const DerivedConstants& constants, const State& state,
            int time_level, const ThermalWorkspace& work, int lev0, int lev1,
            int lon0, int lon1, int lat, MinorSpeciesData* data);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_COMP_NO_H_
