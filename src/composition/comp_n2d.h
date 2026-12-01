#ifndef TIEGCM_COMPOSITION_COMP_N2D_H_
#define TIEGCM_COMPOSITION_COMP_N2D_H_

#include "constants.h"
#include "minor_species.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// Species constants for N2D (comp_n2d.F:26-27 and minor_n2d at dynamics.F:489-502):
// molecular weight rmass_n2d=14, diffusion vector phi_n2d, thermal diffusion coeff alfa_n2d=0.
inline constexpr MinorSpecies kMinorN2D{
    "N2D", 14.0, 0.0, {{0.651, 0.731, 0.627, 0.741}}};

// comp_n2d (comp_n2d.F:65-143): N(2D) production, loss, and two boundary conditions, written into
// data — corresponding to Fortran's four module arrays n2d_prod/n2d_loss/n2d_lbc/n2d_ubc.
// Scheduled after elden (dynamics.F:371) and before minor_n2d (489), called per latitude.
//
// Time levels: o2/o1/no/ne/op/xnmbar/xnmbari all use time_level (dynamics.F passes itp);
// n2p/nop are timeless 3D fields written every step by elden. qtef/rk3/ra1/ra3/beta2/beta5 come from
// ThermalWorkspace (outputs of qrj+qinite and chemrates_tdep), so the call site must follow them
// — qtef is the electron pair production from N2 photodissociation; missing a layer drops N2D production.
//
// Only writes prod/loss for k=lev0..lev1-1 (Fortran's `do k=lev0,lev1-1`), leaving the top level
// untouched: minor's coefficient assembly only uses up to lev1-1.
void CompN2D(const DerivedConstants& constants, const State& state,
             int time_level, const ThermalWorkspace& work, int lev0, int lev1,
             int lon0, int lon1, int lat, MinorSpeciesData* data);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_COMP_N2D_H_
