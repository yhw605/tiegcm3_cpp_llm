#ifndef TIEGCM_COMPOSITION_COMP_AR_H_
#define TIEGCM_COMPOSITION_COMP_AR_H_

#include <vector>

#include "grid.h"
#include "minor_species.h"

namespace tiegcm {

// Argon species constants (comp_ar.F:83-84 and minor_ar in dynamics.F:616-629):
// rmass_ar=40, phi_ar=(1.042,1.509,0.732,1.176) (third entry Ar~He=0.732 is
// noted as Wasik & McCulloh 1969 in comp_ar.F:81-82), alfa_ar=0.17.
// alfa is the only non-zero one among the four minor species: the thermal
// diffusion term in minor.F:379-388 only applies to AR.
inline constexpr MinorSpecies kMinorAR{
    "AR", 40.0, 0.17, {{1.042, 1.509, 0.732, 1.176}}};

// `ar_glbm(nlevp1)` from alloc_ar (comp_ar.F:111-121): 29-point, 0.5 km
// resolution Argon global-mean profile (taken from an August 2014 glbmean run,
// per comments at comp_ar.F:106-109), interpolated onto model interface levels
// following interp1d's "clamp outside range to first/last segment" rule and
// exponentiated. Fortran computes this once when allocating module variables
// and keeps it constant for the entire run; it depends only on the grid.
//
// comp_ar only uses the first two levels (comp_ar.F:41), while rdsource.F:169-170
// uses the full profile as initial condition when Argon is absent from the
// history file, so the complete nlevp1-point profile is provided here.
[[nodiscard]] std::vector<double> ArgonGlcmProfile(const Grid& grid);

// comp_ar (comp_ar.F:28-51): Argon's two boundary conditions and sources/sinks,
// called per latitude before minor_ar (dynamics.F:616). No fields in the
// parameter list -- Fortran's comp_ar only `use`s its own module variables, and
// the only numerical input read is the first two levels of the profile above.
//
// Production and loss are identically 0: Argon does not participate in
// chemistry, so its budget is solely driven by the lower-boundary diffusive flux,
// C = -sqrt(ar_glbm(1)*ar_glbm(2)) (comp_ar.F:41). The three coefficients enter
// minor's lower-boundary formulation A*(psi0-psi-1)/dz + B*(psi0+psi-1)/2 + C = 0
// (minor.F:451-455); A=0, B=1 reduces this to a Dirichlet condition where the
// mixing ratio at the bottom interface equals -C = the geometric mean of the
// first two profile levels. Fortran zeroes all of `ar_prod = 0.` every call
// (comp_ar.F:48-49); here we zero each level over the actual shape of prod/loss,
// which is equivalent.
void CompAR(const std::vector<double>& ar_glbm, int lon0, int lon1, int lat,
            MinorSpeciesData* data);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_COMP_AR_H_
