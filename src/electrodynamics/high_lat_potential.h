#ifndef TIEGCM_ELECTRODYNAMICS_HIGH_LAT_POTENTIAL_H_
#define TIEGCM_ELECTRODYNAMICS_HIGH_LAT_POTENTIAL_H_

#include <array>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "mag_grid.h"
#include "weimer.h"

namespace tiegcm {

// Inputs for empirical high-latitude potential models. Date is used by Weimer
// to compute dipole tilt; IMF/solar wind determine Weimer SCHA coefficients;
// ctpoten is the cross-polar-cap potential input for Heelis (Weimer overwrites
// the output ctpoten with its derived value). Corresponds to aurora_cons in
// aurora.F and weimer05 arguments in wei05sc.F.
struct HighLatInput {
  int iyear = 0;       // 4-digit year
  int iday = 0;        // day of year
  double ut_hr = 0;    // universal time (hours)
  double by_imf = 0;   // IMF By (nT)
  double bz_imf = 0;   // IMF Bz (nT)
  double swvel = 0;    // solar wind speed (km/s)
  double swden = 0;    // solar wind density (cm^-3)
  double ctpoten = 0;  // Heelis cross-polar-cap potential (kV)
  double power = 0;    // hemispheric power (GW), used by wei05loc for auroral oval radius
};

// Output: high-latitude potential phihm on the magnetic grid ((nmlon+1)*nmlat
// column-major, in V; index (i,j) is at (j-1)*(nmlon+1)+(i-1); last col =
// first col, periodic in longitude) and cross-polar-cap potential ctpoten (kV).
struct HighLatOutput {
  std::vector<double> phihm;
  double ctpoten = 0;
  // wei05loc (wei05sc.F:1415). Index 0 = southern hemisphere, 1 = northern
  // hemisphere; angles in radians. Heelis does not populate these:
  // has_weimer_oval is false, and the caller keeps using aurora_cons.
  bool has_weimer_oval = false;
  std::array<double, 2> theta0{};
  std::array<double, 2> offc{};
  std::array<double, 2> dskofc{};
  std::array<double, 2> offa{};
  std::array<double, 2> dskofa{};
  std::array<double, 2> phid{};
  std::array<double, 2> phin{};
  std::array<double, 2> rrad{};
};

// Abstract interface for high-latitude potential models: unified entry point
// for the heelis.F / wei05sc.F paths, selected by potential_model. Both will
// ultimately be pure C++ implementations.
class HighLatPotential {
 public:
  virtual ~HighLatPotential() = default;
  // sunlon_rad: solar dipole longitude (radians), i.e., Fortran's sunlons(1).
  virtual HighLatOutput Compute(const MagneticGrid& grid, double sunlon_rad,
                                const HighLatInput& in) = 0;
};

// Heelis model: AuroraConsHeelis(ctpoten, byimf) -> HeelisPotential.
// ctpoten passes through verbatim (Heelis does not derive a cross-polar potential).
class HeelisPotentialModel : public HighLatPotential {
 public:
  HighLatOutput Compute(const MagneticGrid& grid, double sunlon_rad,
                        const HighLatInput& in) override;
};

// Weimer 2005 model: mirrors weimer05 orchestration in wei05sc.F -- calls
// SetModel(epot) + pointwise EpotValue separately for SH/NH, converts kV->V,
// fills periodic end column, and sets weictpoten/ctpoten from each hemisphere's
// phihm extrema (including 0 reference).
class WeimerPotentialModel : public HighLatPotential {
 public:
  explicit WeimerPotentialModel(WeimerCoeffs coeffs);
  HighLatOutput Compute(const MagneticGrid& grid, double sunlon_rad,
                        const HighLatInput& in) override;

 private:
  WeimerModel model_;
};

// Potential switch from advance.F. WEIMER / WEIMER05 invoke weimer05. WEIMER01
// has no corresponding subroutine in source and falls into the else branch,
// zeroing phihm; its first six characters are still WEIMER, so power, Kp, and
// IMF checks follow WEIMER05. Empty name defaults to HEELIS.
struct PotentialModelKind {
  bool heelis = false;
  bool weimer05 = false;
  bool weimer01 = false;
  bool none = false;
  // When amienh/amiesh is present, input renames it to AMIE. The potential
  // itself is overwritten with tiepot after getamie; this flag only marks the
  // name as valid, not that phihm has already been replaced by AMIE.
  bool amie = false;

  [[nodiscard]] bool WeimerPrefix() const { return weimer05 || weimer01; }
  [[nodiscard]] bool ZeroPotential() const { return none || weimer01; }
  [[nodiscard]] bool Known() const {
    return heelis || weimer05 || weimer01 || none || amie;
  }
};

[[nodiscard]] PotentialModelKind ClassifyPotentialModel(std::string_view name);

// Construct by potential_model name ("HEELIS" / "WEIMER", case-insensitive).
// WEIMER requires the coefficient file wei05sc_ncfile; returns error string on
// read failure.
[[nodiscard]] std::expected<std::unique_ptr<HighLatPotential>, std::string>
MakeHighLatPotential(const std::string& potential_model,
                     const std::string& wei05sc_ncfile);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_HIGH_LAT_POTENTIAL_H_
