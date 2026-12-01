#ifndef TIEGCM_COMPOSITION_AURORA_H_
#define TIEGCM_COMPOSITION_AURORA_H_

#include <array>
#include <span>

#include "constants.h"
#include "grid.h"
#include "oplus.h"
#include "saps.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// Auroral-oval parameters from aurora.F aurora_cons (excluding heelis-only offc..rr1).
// Index 0 = southern hemisphere, 1 = northern hemisphere. Angles are in radians, energy flux in erg/cm^2/s.
// Non-AMIE, non-MAGE. power is in GW, ctpoten in kV, by_imf in nT.
// When heelis is true, by is clamped to [-11, 7], matching potential_model == 'HEELIS'.
// Formulas for theta0 and phid match AuroraConsHeelis in heelis.cc; updating one requires updating the other.
struct AuroraOval {
  std::array<double, 2> theta0{};
  std::array<double, 2> offa{};
  std::array<double, 2> dskofa{};
  std::array<double, 2> phid{};
  std::array<double, 2> rrad{};
  double alfa0 = 0;
  double ralfa = 0;
  double rrote = 0;
  double rroth = 0;
  double h0 = 0;
  double rh = 0;
  double e0 = 0;
  double ree = 0;
  // Four parameters written to history in output.F:480-487. h0/rh and e0/ree are
  // normalized shapes; these four are raw values (degrees, erg/cm^2/s).
  double e1 = 0;
  double e2 = 0;
  double h1 = 0;
  double h2 = 0;
  double alfa20 = 0;
  double ralfa2 = 0;
  double e20 = 0;
  double re2 = 0;
  double alfac = 0;
  double alfad = 0;
  double fc = 0;
  double fd = 0;
  // mkdiag_CUSP / mkdiag_DRIZZLE multiply the unscaled shape (without fc/fd) by these two column energies.
  double ec = 0;
  double ed = 0;
  // When iamie>0, aurora_cons overwrites theta0/phid/h0/rrote/rroth/rrad and additionally stores rradp.
  bool from_amie = false;
  std::array<double, 2> rradp{};
};

// aurora.F:375-412. hp takes the average of the two hemispheres' HPI; alog is natural log.
void ApplyAmieAuroraCons(AuroraOval* oval, const std::array<double, 2>& crad,
                         const std::array<double, 2>& phida, double hpi_south,
                         double hpi_north);

[[nodiscard]] AuroraOval AuroraConsOval(double power, double ctpoten,
                                        double by_imf, bool heelis);

// aion from aurora.F:947. si and so have equal length corresponding to lev0..lev1-1; top level is not written.
void Aion(std::span<const double> si, std::span<double> so);

// bion from aurora.F:981: solar-proton deposition function.
void Bion(std::span<const double> si, std::span<double> so);

// cion from aurora.F:1011. alpha is characteristic energy (keV); writes 0 for the whole column when < 0.1.
void Cion(std::span<const double> si, std::span<double> so, double alpha);

// External forcing for this step. sunlon_rad is the solar magnetic longitude (rad)
// shared across the latitude band, i.e., the value written into sunlons(:) by sunloc_apex.
// wei05loc overrides aurora_cons geometry; energy fluxes (alfa/e/h) are still determined by power.
struct AuroraGeometry {
  std::array<double, 2> theta0{};
  std::array<double, 2> offa{};
  std::array<double, 2> dskofa{};
  std::array<double, 2> phid{};
  std::array<double, 2> rrad{};
};

struct AuroraForcing {
  double power = 0;
  double ctpoten = 0;
  double by_imf = 0;
  bool heelis = false;
  double sunlon_rad = 0;
  // When non-null, overrides AuroraConsOval's theta0/offa/dskofa/phid/rrad.
  const AuroraGeometry* geometry = nullptr;
  // The four flags below default to off, matching aurora.F / input.F defaults. When off, ionization expressions are unchanged.
  bool add_sproton = false;
  bool add_helectron = false;
  bool use_cion = false;
  bool saps = false;
  // 1e36 when kp is unset. In that case SAPS uses GPI's fkp, or module default 0 if GPI is absent.
  double kp = 1.0e36;
  const SapsTable* saps_table = nullptr;
  // Geographic energy and flux from getamie. j of ekvg/efxg is 0-based; Fortran efxg(i,lat)
  // lands at index lat * nlonp1 + (i-1). aurbound is hem * nlon + (i-1).
  bool amie = false;
  const double* amie_ekvg = nullptr;
  const double* amie_efxg = nullptr;
  const double* amie_aurbound = nullptr;
  int amie_nlonp1 = 0;
  std::array<double, 2> amie_crad{};
  std::array<double, 2> amie_phida{};
  double amie_hpi_south = 0;
  double amie_hpi_north = 0;
  // #ifdef GAMERA: appears after the AMIE block, so it takes precedence when both are enabled.
  // geng/gflx share the same lat/lon indexing as alfa: [(lat-1)*nlonp4 + (i-1)].
  bool gamera = false;
  const double* gamera_geng = nullptr;
  const double* gamera_gflx = nullptr;
};

// Final oval from aurora_cons: AuroraConsOval plus Weimer geometry and AMIE overrides.
// Both e1/e2/h1/h2 in history and crit1/crit2 in colath must use this single result rather than recomputing separately.
[[nodiscard]] AuroraOval ResolveAuroraOval(const AuroraForcing& forcing);

// Critical colatitude (deg) from colath.F. Non-GAMERA/non-AMIE computes from the average
// of both hemispheres' theta0; AMIE fixes 35/40 in aurora_cons; GAMERA uses auroral
// colatitude with crit2 adding only 10°.
[[nodiscard]] std::array<double, 2> AuroraCriticalDegrees(
    const AuroraOval& oval, bool gamera, double aurllb_n_deg,
    double aurllb_s_deg);

// aurora from dynamics.F:264. Reads o2/o1/he/xnmbar/scht at itp and time-independent n2,
// adds auroral ionization into work's qo2p/qop/qn2p/qnp/qtef (the copy already written by
// qrj and qinite), and writes qteaur to work->qteaur for settei's upper-boundary heat flux.
//
// When AMIE is enabled, replaces alfa/flux with ekvg/efxg and recomputes the oval with crad/phida.
// GAMERA follows AMIE, overriding alfa/flux with geng/gflx and recomputing eflux.
// When saps is true and Kp is in [0, 9], SAPS adds subaur_drift to ui/vi (m/s -> cm/s).
// add_sproton / add_helectron add into qsum; use_cion replaces aion with cion.
// |geographic latitude| < 30° skips aurora_ions, while qteaur is written at every latitude.
// Magnetic lat/lon use the full grid from SampleOplusMagnetic (model longitude, including periodic columns).
void ApplyAurora(const DerivedConstants& constants, const Grid& grid,
                 State& state, int time_level, const OplusMagnetic& magnetic,
                 const AuroraForcing& forcing, int lev0, int lev1, int lon0,
                 int lon1, int lat0, int lat1, ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_AURORA_H_
