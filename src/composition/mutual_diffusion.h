#ifndef TIEGCM_COMPOSITION_MUTUAL_DIFFUSION_H_
#define TIEGCM_COMPOSITION_MUTUAL_DIFFUSION_H_

namespace tiegcm {

// Mutual diffusion coefficient table for major species. minor.F:131-136 and
// comp.F:82-87 define the exact same numbers for the same purpose (both use
// it to build the 3x3 alpha/alfa matrix), so a single copy is kept here.
//
// Fortran writes column-wise: `phi(:,1)=(/0.,0.673,0.270/)` means phi(1,1)=0,
// phi(2,1)=0.673, phi(3,1)=0.270. Stored here as kPhi[idx1-1][idx2-1], where
// idx1 is the species row and idx2 (1..4) corresponds to the four Fortran columns.
//
// The fourth column (1.11/0.769/0.322) belongs to this table itself, NOT the
// minor-species phix(4): the alpha matrix uses this fourth column, whereas
// minor's salfax and ax denominator use each species' own phix (the per-species
// table at comp_n2d.F:26). Mixing the two up raises no error and shifts all four
// minor species together.
//
// Both files use the third index as the He row (minor.F:323-340 pairs alfa(3,:)
// with pshe; comp.F:292 uses the same row for alpha(ihe,3)), while Fortran's
// own comments on ss(3)=1.718 say `for o2,o,n2` (minor.F:136, comp.F:87) and
// `Correction factors for mutual diffusion of helium with o2,o,n2` (minor.F:318,
// comp.F:163) -- i.e. mutual diffusion correction of He uses the N2 exponent.
// That is the source code's structure, not our choice, so it is copied verbatim.
constexpr double kPhi[3][4] = {
    {0.0, 1.35, 2.16, 1.11},     // row 1 = o2
    {0.673, 0.0, 1.616, 0.769},  // row 2 = o
    {0.270, 0.404, 0.0, 0.322},  // row 3 = he (labeled n2 in the table)
};
// ss = (/1.710, 1.749, 1.718/): exponent in diff_fac = (T_interface/273)^(1.75-ss(n)).
constexpr double kSs[3] = {1.710, 1.749, 1.718};

// Two scalars on the same mutual-diffusion chain, also identical between
// minor.F:82 and comp.F:89/94: tau=1.86e3 is the 1/tau in ak, and t00=273 is
// the reference temperature for diff_fac and (t00/T)^0.25. By contrast, the
// density floor small is NOT shared: minor uses 1e-12 (minor.F:82), while comp
// uses 1e-9 (comp.F:95) -- three orders of magnitude apart, so it stays in each
// implementation file.
constexpr double kTau = 1.86e+3;
constexpr double kT00 = 273.;

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_MUTUAL_DIFFUSION_H_
