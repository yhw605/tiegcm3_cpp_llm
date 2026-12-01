// Test-only: ApexFortranBackend (transitional backend calling bind(C)).
// Linked only into test binaries for differential checks; the production library
// tiegcm_electrodynamics does not include it and links no Fortran (see electrodynamics/CMakeLists).
#include "apex.h"

extern "C" {

void tiegcm_apex_mka(double date, double* gplat, double* gplon, double* gpalt,
                     int nlat, int nlon, int nalt, int* ier);

void tiegcm_apex_mall(double glat, double glon, double alt, double hr,
                      double* bmag, double* b, double* si, double* sim,
                      double* alon, double* xlatm, double* xlatqd, double* dd,
                      double* be3, double* ff, double* d1, double* d2,
                      double* e1, double* e2, double* f1, double* f2, int* ier);

void tiegcm_apex_q2g(double qdlat, double qdlon, double alt, double* gdlat,
                     double* gdlon, int* ier);

void tiegcm_apex_dypol(double date, double* colat, double* elon, double* vp);

void tiegcm_apex_sunloc(int iyr, int iday, double secs, double* sbsllat,
                        double* sbsllon, double* xmlon);

// Inject / reset gb/gv (length ncoef), corresponding to apex_set_cofrm in apex.F90.
void tiegcm_apex_set_cofrm(const double* gb, const double* gv, int ncoef);
void tiegcm_apex_builtin_cofrm();
}

namespace tiegcm {

void ApexFortranBackend::UseIgrfTable(IgrfTable table) {
  use_apex_builtin_ = false;
  igrf_ = std::move(table);
  note_.clear();
}

std::expected<std::string, std::string> ApexFortranBackend::UseIgrfFile(
    const std::filesystem::path& file) {
  auto table = IgrfTable::Load(file);
  if (!table) {
    return std::unexpected(table.error());
  }
  const std::string generation = table->generation();
  UseIgrfTable(std::move(*table));
  return generation;
}

void ApexFortranBackend::UseApexBuiltinTable() {
  use_apex_builtin_ = true;
  note_.clear();
}

int ApexFortranBackend::Setup(double date, std::span<const double> gplat_deg,
                              std::span<const double> gplon_deg,
                              std::span<const double> gpalt_km) {
  int ier = 0;
  if (use_apex_builtin_) {
    tiegcm_apex_builtin_cofrm();
  } else {
    if (!igrf_) {
      // Use the repo-pinned generation if not explicitly configured; failure to load the pinned file is a hard error.
      auto pinned = IgrfTable::Load(DefaultIgrfCoeffsPath());
      if (!pinned) {
        note_ = pinned.error();
        return -1;
      }
      igrf_ = std::move(*pinned);
    }
    auto coefficients = ApexCoefficients(*igrf_, date);
    if (!coefficients) {
      note_ = coefficients.error();
      return -1;
    }
    note_ = std::move(coefficients->note);
    tiegcm_apex_set_cofrm(coefficients->gb.data(), coefficients->gv.data(),
                          kApexCoefSize);
  }
  // apex_mka declares dummy arguments as intent(inout) but only reads them, so const_cast is safe.
  tiegcm_apex_mka(date, const_cast<double*>(gplat_deg.data()),
                  const_cast<double*>(gplon_deg.data()),
                  const_cast<double*>(gpalt_km.data()),
                  static_cast<int>(gplat_deg.size()),
                  static_cast<int>(gplon_deg.size()),
                  static_cast<int>(gpalt_km.size()), &ier);
  return ier;
}

ApexPoint ApexFortranBackend::Mall(double glat_deg, double glon_deg,
                                   double alt_km, double hr_km, int* ier) {
  ApexPoint p;
  int local_ier = 0;
  tiegcm_apex_mall(glat_deg, glon_deg, alt_km, hr_km, &p.bmag, p.b.data(),
                   &p.si, &p.sim, &p.alon, &p.xlatm, &p.xlatqd, &p.d, &p.be3,
                   &p.f, p.d1.data(), p.d2.data(), p.e1.data(), p.e2.data(),
                   p.f1.data(), p.f2.data(), &local_ier);
  if (ier != nullptr) {
    *ier = local_ier;
  }
  return p;
}

GeoPoint ApexFortranBackend::Q2g(double qdlat_deg, double qdlon_deg,
                                 double alt_km) {
  GeoPoint g;
  tiegcm_apex_q2g(qdlat_deg, qdlon_deg, alt_km, &g.gdlat_deg, &g.gdlon_deg,
                  &g.ier);
  return g;
}

DipolePole ApexFortranBackend::Pole(double date) {
  DipolePole pole;
  tiegcm_apex_dypol(date, &pole.colat, &pole.elon, &pole.vp);
  return pole;
}

SunLocation ApexFortranBackend::Sunloc(int year, int day, double secs) {
  SunLocation sun;
  tiegcm_apex_sunloc(year, day, secs, &sun.subsol_lat_deg, &sun.subsol_lon_deg,
                     &sun.dipole_lon_deg);
  return sun;
}

}  // namespace tiegcm
