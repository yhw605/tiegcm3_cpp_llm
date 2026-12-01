#ifndef TIEGCM_ELECTRODYNAMICS_WEIMER_H_
#define TIEGCM_ELECTRODYNAMICS_WEIMER_H_

#include <array>
#include <expected>
#include <string>
#include <vector>

namespace tiegcm {

// Fixed dimension parameters from wei05sc.F (dimensions in NetCDF file wei05sc.nc).
inline constexpr int kWeiNa = 6;        // bndya
inline constexpr int kWeiNb = 7;        // bndyb (unused in this model)
inline constexpr int kWeiNex = 2;       // exponential fit constants
inline constexpr int kWeiN1Scha = 19;   // 1st dimension of allnkm
inline constexpr int kWeiN2Scha = 7;    // 2nd dimension of allnkm
inline constexpr int kWeiN3Scha = 68;   // 3rd dimension of allnkm / length of th0s
inline constexpr int kWeiCsize = 28;    // number of SCHA coefficients
inline constexpr int kWeiNSchfits = 15;  // number of EOF fit terms
inline constexpr int kWeiMaxTable = 500; // max row count of plmtable

// Model coefficients read from wei05sc.nc. Arrays are stored flat with Fortran 1-based
// semantics; indexing helpers match Fortran column-major read order.
struct WeimerCoeffs {
  int maxk_scha = 0, maxm_scha = 0, maxl_pot = 0, maxm_pot = 0;
  std::array<double, kWeiNa> bndya{};
  std::array<double, kWeiNex> ex_bndy{}, ex_epot{}, ex_bpot{};
  std::vector<double> th0s;  // (n3_scha)
  // allnkm(i1,i2,i3) 1-based: flat[(i3-1)*n2*n1 + (i2-1)*n1 + (i1-1)]
  std::vector<double> allnkm;
  std::array<int, kWeiCsize> ab{}, ls{}, ms{};
  // epot_schfits(i,j) 1-based (i=1..n_schfits, j=1..csize): flat[(j-1)*n_schfits+(i-1)]
  std::vector<double> epot_schfits, bpot_schfits;

  double Allnkm(int i1, int i2, int i3) const {
    return allnkm[static_cast<std::size_t>(i3 - 1) * kWeiN2Scha * kWeiN1Scha +
                  static_cast<std::size_t>(i2 - 1) * kWeiN1Scha + (i1 - 1)];
  }
  double EpotFit(int i, int j) const {
    return epot_schfits[static_cast<std::size_t>(j - 1) * kWeiNSchfits + (i - 1)];
  }
  double BpotFit(int i, int j) const {
    return bpot_schfits[static_cast<std::size_t>(j - 1) * kWeiNSchfits + (i - 1)];
  }
};

// Load wei05sc.nc. Returns an error string on failure.
[[nodiscard]] std::expected<WeimerCoeffs, std::string> LoadWeimerCoeffs(
    const std::string& ncfile);

// Model quantity: electric potential (epot) or field-aligned current magnetic potential (bpot).
enum class WeimerQuantity { kEpot, kBpot };

// Weimer 2005 high-latitude electric/magnetic potential model (wei05sc.F computational core).
// Matches Fortran module state: SetModel internally calls SetBoundary for bndyfitr, then
// computes esphc/bsphc; scplm's associated Legendre table is cached keyed by th0=bndyfitr.
class WeimerModel {
 public:
  explicit WeimerModel(WeimerCoeffs coeffs);

  // Date/UT -> dipole tilt angle (degrees). Corresponds to get_tilt.
  static double DipoleTiltDeg(int iyr, int imo, int ida, double ut_hr);
  // Day of year -> month/day. Corresponds to cvt2md.
  static void Cvt2md(int iyear, int nda, int* mon, int* day);

  // Given IMF clock angle (deg, from north toward +Y), |B| (nT), tilt (deg), solar wind speed
  // (km/s), and density (cm^-3), assemble SCHA coefficients (corresponds to setmodel + setboundary).
  void SetModel(double angle_deg, double bt, double tilt_deg, double swvel,
                double swden, WeimerQuantity q);

  // Potential (kV) or field-aligned current factor (uA/m^2) at a point. lat/mlt units: deg/hours.
  // Returns 0 (fill) outside the low-latitude boundary.
  double EpotValue(double lat_deg, double mlt) const;
  double MpFac(double lat_deg, double mlt) const;

  double bndyfitr() const { return bndyfitr_; }

 private:
  void SetBoundary(double angle_deg, double bt, double tilt_deg, double swvel,
                   double swden);
  // Associated Legendre table cache (rebuilt when th0=bndyfitr changes).
  void EnsureTable() const;
  double Scplm(int index0, double colat, double* nlm_out) const;
  void CheckInputs(double lat_deg, double mlt, bool* inside, double* phir,
                   double* colat) const;
  void DoRotation(double lat_deg, double lon_deg, double* latout,
                  double* lonout) const;
  double NkmLookup(int k, int m, double th0) const;

  WeimerCoeffs c_;
  double rad2deg_ = 0, deg2rad_ = 0;
  double bndyfitr_ = 0;
  std::array<double, kWeiCsize> esphc_{}, bsphc_{};
  std::array<double, 9> tmat_{};  // 3x3 row-major

  // scplm cache (mutable: lazily rebuilt on th0 changes; independent of epot/bpot, reusable across calls).
  mutable double prev_th0_ = -1e30;
  mutable int tablesize_ = 0;
  mutable std::vector<double> colattable_, plmtable_;  // plmtable[j*maxtable+i]
  mutable std::array<double, kWeiCsize> nlms_{};
};

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_WEIMER_H_
