#ifndef TIEGCM_FORCING_LOWER_BOUNDARY_H_
#define TIEGCM_FORCING_LOWER_BOUNDARY_H_

#include <cmath>
#include <expected>
#include <string>
#include <vector>

#include "gswm.h"

namespace tiegcm {

// Lower-boundary background from cons.F: tbound = 181 K, u = v = 0,
// zbound = 136.291/sqrt(2)*1e5 cm. The 1-day case does not enable background
// fields, SABER, TIDI, or CTMT; tuvz_lbc adds the four GSWM perturbations onto
// this background. Hough modes are not used when GSWM files are present.

inline constexpr double kLowerBoundaryTemperature = 181.0;

[[nodiscard]] inline double LowerBoundaryGeopotential() {
  return 136.291 / std::sqrt(2.0) * 1.0e5;
}

// Lower boundaries of T/U/V/Z on the model grid, in K, cm/s, cm. Indexing matches GswmModelField.
struct LowerBoundary {
  int nlonp4 = 0;
  int nlat = 0;
  std::vector<double> tn, un, vn, z;
};

// Background plus each tide. Returns only the background when `tides` is empty.
[[nodiscard]] std::expected<LowerBoundary, std::string> AssembleLowerBoundary(
    int nlonp4, int nlat, const std::vector<GswmModelField>& tides);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_LOWER_BOUNDARY_H_
