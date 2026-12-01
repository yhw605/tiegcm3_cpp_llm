#ifndef TIEGCM_DYNAMICS_CONSTANTS_H_
#define TIEGCM_DYNAMICS_CONSTANTS_H_

#include <cmath>
#include <vector>

#include "grid.h"

namespace tiegcm {

// `zbound` from cons.F = 136.291/sqrt(2)*1e5 cm. Lower boundary geopotential
// before adding tides.
[[nodiscard]] inline double BackgroundGeopotential() {
  return 136.291 / std::sqrt(2.0) * 1.0e5;
}

// Constants from cons.F used in this step. t0 is zeroed in init_lbc and kept 0 here.
class DerivedConstants {
 public:
  // eddy_dif: 0/1 flag (input.F:750-753, >0 uses DOY-dependent eddy diffusion).
  static constexpr int kEddyDays = 366;
  DerivedConstants(const Grid& grid, int step_seconds, int eddy_dif);

  [[nodiscard]] double RmassO2() const { return 32; }
  [[nodiscard]] double RmassO1() const { return 16; }
  [[nodiscard]] double RmassHe() const { return 4; }
  [[nodiscard]] double RmassN2() const { return 28; }
  [[nodiscard]] double RmassNo() const { return 30; }
  // Molar mass of N(4S), written as 14 in cons.F:63 (not 28 as in N2).
  // qjoule_ti uses it to compute the N+-weighted mean ion mass (qjoule.F:63-64).
  [[nodiscard]] double RmassN4s() const { return 14; }
  // Molecular masses of N2D and Ar (cons.F:64). Kept separate despite sharing
  // value 14 with RmassN4s so each minor species maps back to its own line.
  [[nodiscard]] double RmassN2d() const { return 14; }
  [[nodiscard]] double RmassAr() const { return 40; }
  // brn2d = 0.6 (cons.F:33): branching ratio of N2 photodissociation into
  // N(2D); both the production term and lower boundary in comp_n2d multiply by it.
  [[nodiscard]] double Brn2d() const { return 0.6; }
  // hor(nlat) = 0.25 (cons.F:41): horizontal variation amplitude of eddy
  // diffusion. Never modified anywhere in the tree, so stored as a scalar
  // rather than a j-array; dfactor in minor (minor.F:400-410) and comp use
  // this same value.
  [[nodiscard]] double Hor() const { return 0.25; }
  // nob(nlat) = 4.0e6 (cons.F:39, comment: "N(NO) LBC from old /RUNMDS/"):
  // lower boundary number density of NO (cm^-3). Declared as a latitude array
  // in Fortran, initialized by scalar broadcast, and only read at comp_no.F:99
  // with no other writes, so stored as a scalar like Hor().
  [[nodiscard]] double Nob() const { return 4.0e6; }
  // Relative atomic mass of O+, cons.F:64. oplus uses it for ambipolar
  // diffusion dj = k_B/(m_p*rmass_op*vni) and gmr = G*rmass_op/(2*R) (oplus.F:374/446).
  [[nodiscard]] double RmassOp() const { return 16; }
  [[nodiscard]] double RmassCo2() const { return 44; }
  [[nodiscard]] double RmassInvO2() const { return 1.0 / 32; }
  [[nodiscard]] double RmassInvO1() const { return 1.0 / 16; }
  [[nodiscard]] double RmassInvHe() const { return 1.0 / 4; }
  [[nodiscard]] double RmassInvN2() const { return 1.0 / 28; }
  [[nodiscard]] double RmassInvNo() const { return 1.0 / 30; }
  // Molar mass of N2D is written as 14 in Fortran (cons.F:64), not 28 as for N2.
  // Keep it verbatim rather than "fixing" it — it enters the nplus denominator
  // in elden and the n2 production term.
  [[nodiscard]] double RmassInvN2d() const { return 1.0 / 14; }
  [[nodiscard]] double RmassInvN4s() const { return 1.0 / 14; }

  [[nodiscard]] double Avo() const { return 6.023e23; }
  [[nodiscard]] double Boltz() const { return 1.38e-16; }
  [[nodiscard]] double P0() const { return 5.0e-4; }
  [[nodiscard]] double Gask() const { return 8.314e7; }
  [[nodiscard]] double Grav() const { return 870; }
  [[nodiscard]] double Re() const { return 6.37122e8; }
  [[nodiscard]] double ReInv() const { return 1.0 / 6.37122e8; }
  [[nodiscard]] double Tsurplus() const { return 5.11 * 1.602e-12; }
  // cons.F:45 evergs = 1.602e-12 (1 eV = 1.602e-12 erg). qjion and settei
  // multiply ionization/heating rates in eV by this to convert to erg/s/g.
  [[nodiscard]] double Evergs() const { return 1.602e-12; }
  [[nodiscard]] double Dtsmooth() const { return 0.95; }
  [[nodiscard]] double DtsmoothDiv2() const { return 0.5 * (1.0 - 0.95); }
  [[nodiscard]] double Zbound() const { return zbound_; }

  // cons.F:269/271-272: pi=4*atan(1), rtd=180/pi, dtr=pi/180. oplus uses dtr to
  // put solar zenith angle and the 80/100 deg day/night criterion in the same
  // units (oplus.F:287-292), and uses rtd to convert magnetic latitude from
  // radians to degrees for the O+ floor latitude Gaussian (oplus.F:1031).
  [[nodiscard]] static double Pi() { return 4.0 * std::atan(1.0); }
  [[nodiscard]] static double Dtr() { return Pi() / 180.0; }
  [[nodiscard]] static double Rtd() { return 180.0 / Pi(); }

  [[nodiscard]] double Dz() const { return dz_; }
  [[nodiscard]] double Dzgrav() const { return grav_ / gask_; }
  [[nodiscard]] double Dtx2inv() const { return dtx2inv_; }
  [[nodiscard]] double Shapiro() const { return shapiro_; }
  [[nodiscard]] double Expzmid() const { return expzmid_; }
  [[nodiscard]] double ExpzmidInv() const { return expzmid_inv_; }

  [[nodiscard]] double Dphi() const { return dphi_; }
  // cons.F:286 dipmin = sin(dlat*2*dtr). dlat*dtr is the latitude spacing in
  // radians dphi_, so dipmin = sin(2*dphi_). Both settei (settei.F:307-310) and
  // magfield use it as a lower bound on dip angle to prevent 1/sin blow-up near
  // the equator.
  [[nodiscard]] double Dipmin() const { return std::sin(2.0 * dphi_); }
  [[nodiscard]] double Dlamda() const { return dlamda_; }
  [[nodiscard]] double Dphi2div3() const { return dphi_2div3_; }
  [[nodiscard]] double Dphi1div12() const { return dphi_1div12_; }
  [[nodiscard]] double Dlamda2div3() const { return dlamda_2div3_; }
  [[nodiscard]] double Dlamda1div12() const { return dlamda_1div12_; }

  // 1-based indexing matching Fortran. expz at k = nlev+1 is 0.
  [[nodiscard]] double Expz(int k) const;
  [[nodiscard]] double T0(int k) const;
  // Eddy diffusion background. `day` is day-of-year 1..366 (Fortran iday,
  // wrapped by advance_day; out-of-range values are clamped to [1,366], which
  // Fortran iday never leaves).
  // When eddy_dif<=0, all 366 days share the same constant profile (cons.F:243-254);
  // when eddy_dif>0, uses daily 9-term Fourier + per-level expdz (cons.F:208-235).
  // difk and dift are identical under prndtl=1 (cons.F:44), xmue(k)=difk(k),
  // and at k = nlev+1 takes difk(nlev) — the alias below is not a second profile:
  // comp reads difk(k,iday) (comp.F:489-493), minor reads the same (minor.F:428-441).
  [[nodiscard]] double Dift(int k, int day) const;
  [[nodiscard]] double Difk(int k, int day) const { return Dift(k, day); }
  // j may be -1, 0, nlat+1, nlat+2.
  [[nodiscard]] double Cs(int j) const;
  [[nodiscard]] double Racs(int j) const;
  // cor = 2*omega*sin(phi), tan(phi). j runs from 1 to nlat. When eddy_dif = 0,
  // xmue(k) = difk(k), and at k = nlev+1 equals difk(nlev).
  [[nodiscard]] double Cor(int j) const;
  [[nodiscard]] double TanPhi(int j) const;
  [[nodiscard]] double Xmue(int k, int day) const;

  // Polar extent and chunk counts for ringfilter, cons.F:331-361.
  [[nodiscard]] int NlatFilter() const { return nlat_filter_; }
  // nchnk from ringfilter.F:27-38: if `lat` falls within `nlat_filter` rings
  // of either pole, returns the corresponding chunk_array entry; otherwise
  // returns 0 so callers skip the entire latitude circle.
  [[nodiscard]] int FilterChunks(int lat) const;

  // Solar irradiance variation due to Sun-Earth distance. Matches init.F / advance_day.
  [[nodiscard]] static double SolarDistanceFactor(int day);
  // CO2 mixing ratio in newton.F. `seconds` is universal time in seconds.
  [[nodiscard]] static double Co2MixingRatio(int year, int day, double seconds);

 private:
  double grav_ = 870;
  double gask_ = 8.314e7;
  double zbound_ = 0;
  double dz_ = 0;
  double dtx2inv_ = 0;
  double shapiro_ = 0;
  double expzmid_ = 0;
  double expzmid_inv_ = 0;
  double dphi_ = 0;
  double dlamda_ = 0;
  double dphi_2div3_ = 0;
  double dphi_1div12_ = 0;
  double dlamda_2div3_ = 0;
  double dlamda_1div12_ = 0;
  int nlev_ = 0;
  int nlat_ = 0;
  int nlat_filter_ = 0;
  std::vector<int> chunk_array_;
  std::vector<double> expz_;
  std::vector<double> dift_;
  std::vector<double> cs_;
  std::vector<double> racs_;
  std::vector<double> cor_;
  std::vector<double> tanphi_;
};

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_CONSTANTS_H_
