#ifndef TIEGCM_COMPOSITION_CHEMRATES_H_
#define TIEGCM_COMPOSITION_CHEMRATES_H_

#include "state.h"
#include "workspace.h"

namespace tiegcm {

// Temperature-independent reaction rates from chemrates.F:26-43, shared by
// elden and downstream oplus/comp. In Fortran these are parameters in
// chemrates_module, so define named constants here rather than repeating
// literals at each call site.
// Units: cm^3/s for two-body reactions; s^-1 for unimolecular (radiative) paths
// as noted below.
inline constexpr double kRk4 = 1.0e-10;   // O2+ + N4S -> NO+ + O
inline constexpr double kRk5 = 4.4e-10;   // O2+ + NO  -> NO+ + O2
inline constexpr double kRk6 = 4.0e-10;   // N+  + O2  -> O2+ + N4S
inline constexpr double kRk7 = 2.0e-10;   // N+  + O2  -> NO+ + O
inline constexpr double kRk8 = 1.0e-12;   // N+  + O   -> O+  + N
inline constexpr double kRk9 = 6.0e-11;   // N2+ + O2  -> O2+ + N2
inline constexpr double kRk10 = 1.3e-10;  // O+  + N2D -> N+  + O
inline constexpr double kRk16 = 4.8e-10;  // O+(2P) + N2 -> N2+ + O
// The six below (17/18/21/22/24/27) are used only by oplus's xiop2p/xiop2d and
// op_prod (oplus.F:497-521); elden ignores them, so they were omitted in WP3-3.
inline constexpr double kRk17 = 1.0e-10;  // O+(2P) + N2 -> N+ + NO
inline constexpr double kRk18 = 4.0e-10;  // O+(2P) + O  -> O+ + O
inline constexpr double kRk21 = 0.047;    // O+(2P) -> O+ + hv (2470A), s^-1
inline constexpr double kRk22 = 0.171;    // O+(2P) -> O+ + hv (7320A), s^-1
inline constexpr double kRk23 = 8.0e-10;  // O+(2D)   -> N2 + O
inline constexpr double kRk24 = 5.0e-12;  // O+(2D) + O -> O+(4S) + e
inline constexpr double kRk26 = 7.0e-10;  // O+(2D) + O2 -> O2 + O
inline constexpr double kRk27 = 7.7e-5;   // Unimolecular loss of O+(2D), s^-1
                                          // (no comment in Fortran for this rate)
// N2D reactions and beta7 photolytic/radiative loss (chemrates.F:48-50). Used
// only by WP4 comp_n2d (not elden/oplus); beta4/beta6 are two-body (cm^3/s),
// beta7 is unimolecular (s^-1).
inline constexpr double kBeta4 = 7.0e-13;  // N2D + O  -> N4S + O + 2.38 eV
inline constexpr double kBeta6 = 7.0e-11;  // N2D + NO -> N2 + O + 5.63 eV
inline constexpr double kBeta7 = 1.06e-5;  // N2D      -> N4S + hv

// chemrates_tdep. fno2 and fnvo2 use Chapman O2 slant and vertical columns.
void ChemRatesTdep(const State& state, int time_level, int lev0, int lev1,
                   int lon0, int lon1, int lat, double f107, double sfeps,
                   bool duff, ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_CHEMRATES_H_
