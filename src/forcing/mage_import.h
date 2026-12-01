#ifndef TIEGCM_FORCING_MAGE_IMPORT_H_
#define TIEGCM_FORCING_MAGE_IMPORT_H_

#include <expected>
#include <span>
#include <string>
#include <vector>

namespace tiegcm {

// Post-receive stage of import_mage (mage_coupling.F:145-181) plus
// periodic boundaries and auroral colatitudes from process_import (190-312).
//
// gvar is Fortran gvar2d(nlatp2, nlonp1, 2), latitude fastest:
//   ((v-1)*nlonp1 + (i-1))*nlatp2 + (j-1), v=1 energy, v=2 flux.
// avar is avar2d(nmlat, nmlonp1, 2), magnetic latitude fastest:
//   ((v-1)*nmlonp1 + (i-1))*nmlat + (j-1), v=1 potential (kV), v=2 number flux.
// Unit conversions are applied internally: energy * 0.5 (mean -> characteristic energy),
// potential * 1e3 (kV -> V); flux is unconverted.
//
// geng/gflx are (nlonp4 x nlat), [(j-1)*nlonp4 + (i-1)], with i including halo columns.
// apotm/aflxm are (nmlonp1 x nmlat), [(j-1)*nmlonp1 + (i-1)].
// aurllb_n/s are in degrees. The number-flux threshold is 1e7 (not 1e6 as commented in Fortran).
struct MageImport {
  std::vector<double> geng;
  std::vector<double> gflx;
  std::vector<double> apotm;
  std::vector<double> aflxm;
  double aurllb_n = 0;
  double aurllb_s = 0;
};

[[nodiscard]] std::expected<MageImport, std::string> ImportMage(
    int nlon, int nlat, int nmlon, int nmlat, std::span<const double> gvar,
    std::span<const double> avar, std::span<const double> gmlat_deg);

// Single-frame coupling snapshot: gvar(mix, lonp1, latp2) and avar(mix, mlonp1, mlat),
// with mix=2 and last dimension fastest, matching the buffers above. Returns an error
// if the file is missing or dimension lengths do not match.
[[nodiscard]] std::expected<MageImport, std::string> LoadMageSnapshot(
    const std::string& path, int nlon, int nlat, int nmlon, int nmlat,
    std::span<const double> gmlat_deg);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_MAGE_IMPORT_H_
