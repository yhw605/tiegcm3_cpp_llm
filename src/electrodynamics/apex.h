#ifndef TIEGCM_ELECTRODYNAMICS_APEX_H_
#define TIEGCM_ELECTRODYNAMICS_APEX_H_

#include <array>
#include <cmath>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include "igrf.h"

namespace tiegcm {

// Modified-apex and magnetic field quantities at one geographic point (subset of apex_mall output).
// Magnetic field in nT, angles in deg, consistent with Fortran getapex.F/apxparm.
struct ApexPoint {
  double bmag = 0;              // Magnetic field magnitude (nT)
  std::array<double, 3> b{};    // (east, north, up) nT
  double si = 0;                // sin(dip angle)
  double sim = 0;               // sin(I_m)
  double alon = 0;              // Apex longitude = quasi-dipole longitude (deg)
  double xlatm = 0;             // Modified apex latitude (deg)
  double xlatqd = 0;            // Quasi-dipole latitude (deg)
  double d = 0;                 // Richmond's D
  double be3 = 0;               // B_e3 = bmag/D (nT)
  double f = 0;                 // Quasi-dipole F
  std::array<double, 3> d1{}, d2{}, e1{}, e2{};  // Basis vector components
  std::array<double, 2> f1{}, f2{};              // (east, north) basis vectors
};

// Geomagnetic north dipole pole: colat is geocentric colatitude (deg),
// elon is east longitude (deg), vp is dipole potential amplitude (T*m).
struct DipolePole {
  double colat = 0;
  double elon = 0;
  double vp = 0;
};

// Solar position (corresponds to sunloc_apex in magfield.F). Angles in deg.
struct SunLocation {
  double subsol_lat_deg = 0;  // Subsolar geographic latitude
  double subsol_lon_deg = 0;  // Subsolar geographic longitude (-180..180)
  double dipole_lon_deg = 0;  // Solar geomagnetic dipole longitude (-180..180)
};

// Result of quasi-dipole -> geodetic inverse transform. Angles in deg; ier == 0 on success.
struct GeoPoint {
  double gdlat_deg = 0;
  double gdlon_deg = 0;
  int ier = 0;
};

// Apex backend interface. In the final stage the Fortran backend is replaced by C++
// while keeping callers unchanged.
class ApexBackend {
 public:
  virtual ~ApexBackend() = default;

  // Initialize magnetic field coefficients and interpolation arrays for date (year + fraction)
  // and geographic grid. gplat/gplon in deg, gpalt in km. Returns ier (0 on success).
  virtual int Setup(double date, std::span<const double> gplat_deg,
                    std::span<const double> gplon_deg,
                    std::span<const double> gpalt_km) = 0;

  // Single-point modified-apex quantities. glat/glon in deg, alt/hr in km. Writes status to ier if non-null.
  virtual ApexPoint Mall(double glat_deg, double glon_deg, double alt_km,
                         double hr_km, int* ier) = 0;

  // Geomagnetic north dipole pole for the given date.
  virtual DipolePole Pole(double date) = 0;

  // Given UT (year, day, seconds of day), compute subsolar point and solar geomagnetic dipole longitude.
  virtual SunLocation Sunloc(int year, int day, double secs) = 0;

  // Quasi-dipole (qdlat,qdlon) -> geodetic (gdlat,gdlon), inverse of apex_mall.
  // Requires Setup first (depends on interpolation arrays built by apex_mka). alt in km.
  virtual GeoPoint Q2g(double qdlat_deg, double qdlon_deg, double alt_km) = 0;
};

// Transitional backend: calls bind(C) wrappers in cpp/fortran/apex_bind.F90.
// Magnetic coefficients default to the repo-pinned official IGRF file (DefaultIgrfCoeffsPath()),
// computed by C++ into gb/gv and injected into the apex module; UseApexBuiltinTable() reverts
// to the hardcoded table in apex.F90 (for bit-for-bit Fortran comparisons and legacy runs).
class ApexFortranBackend final : public ApexBackend {
 public:
  // Use specified coefficient table: Setup(date) computes gb/gv for date and passes them to
  // the Fortran module; all subsequent cofrm calls (including apex_mall/apex_q2g) use those
  // coefficients rather than apex.F90's hardcoded table or its 1900..2035 range limit.
  // Pole/Sunloc reuse the coefficients from the most recent Setup—original Fortran reruns cofrm
  // with the current date inside each sunloc, whose intra-day drift is far smaller than IGRF's 5-year interpolation accuracy.
  void UseIgrfTable(IgrfTable table);
  // Equivalent to IgrfTable::Load(file) + UseIgrfTable; returns generation name on success (for run logs).
  // Used by magnetic.igrf_coeffs; defaults to DefaultIgrfCoeffsPath() when unset.
  [[nodiscard]] std::expected<std::string, std::string> UseIgrfFile(
      const std::filesystem::path& file);
  // Switch to the hardcoded coefficient table in apex.F90 (original Fortran behavior).
  void UseApexBuiltinTable();

  // Diagnostic note from the latest Setup/injection: out-of-range extrapolation notice, or why date is outside coverage.
  [[nodiscard]] const std::string& note() const { return note_; }

  int Setup(double date, std::span<const double> gplat_deg,
            std::span<const double> gplon_deg,
            std::span<const double> gpalt_km) override;
  ApexPoint Mall(double glat_deg, double glon_deg, double alt_km, double hr_km,
                 int* ier) override;
  DipolePole Pole(double date) override;
  SunLocation Sunloc(int year, int day, double secs) override;
  GeoPoint Q2g(double qdlat_deg, double qdlon_deg, double alt_km) override;

 private:
  bool use_apex_builtin_ = false;
  std::optional<IgrfTable> igrf_;
  std::string note_;
};

// Production backend: pure C++ implementation (apex_math.cc), links no Fortran.
// Only supports IgrfTable coefficients (explicit file or repo-pinned default);
// UseApexBuiltinTable() is kept for interface symmetry, after which Setup fails and explains
// in note() (the hardcoded table lives on the Fortran side and porting it is out of scope for P0—production
// and acceptance both use coefficient files).
// Pole reuses the Setup-date dipole (matching the Fortran backend's "cofrm ignores date after
// injection"; intra-day drift is negligible vs. IGRF interpolation precision). Sunloc is excluded:
// it computes the dipole on the fly from sunloc_apex's UT formula (see apex.cc), decoupled from geometry cache.
class ApexCppBackend final : public ApexBackend {
 public:
  ApexCppBackend();
  ~ApexCppBackend();
  void UseIgrfTable(IgrfTable table);
  [[nodiscard]] std::expected<std::string, std::string> UseIgrfFile(
      const std::filesystem::path& file);
  void UseApexBuiltinTable();

  [[nodiscard]] const std::string& note() const;

  int Setup(double date, std::span<const double> gplat_deg,
            std::span<const double> gplon_deg,
            std::span<const double> gpalt_km) override;
  ApexPoint Mall(double glat_deg, double glon_deg, double alt_km, double hr_km,
                 int* ier) override;
  DipolePole Pole(double date) override;
  SunLocation Sunloc(int year, int day, double secs) override;
  GeoPoint Q2g(double qdlat_deg, double qdlon_deg, double alt_km) override;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_APEX_H_
