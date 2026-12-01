#include "comp_ar.h"

#include <cmath>

#include "interp.h"

namespace tiegcm {

std::vector<double> ArgonGlcmProfile(const Grid& grid) {
  // Table from comp_ar.F:111-119: 29 interface heights at 0.5 km steps and their
  // corresponding Ar mixing ratios. In Fortran both are default real (float32),
  // but these values (zibot+k*0.5 and the tabulated mixing ratios) are identical
  // in float32 and double; differences come only from interpolation arithmetic.
  static constexpr double kArGlbm5[] = {
      1.164e-02, 1.074e-02, 9.443e-03, 7.905e-03, 6.342e-03, 4.927e-03,
      3.737e-03, 2.776e-03, 2.017e-03, 1.430e-03, 9.855e-04, 6.575e-04,
      4.229e-04, 2.613e-04, 1.548e-04, 8.797e-05, 4.806e-05, 2.535e-05,
      1.298e-05, 6.488e-06, 3.184e-06, 1.541e-06, 7.381e-07, 3.511e-07,
      1.662e-07, 7.840e-08, 3.689e-08, 1.733e-08, 7.436e-09};

  std::vector<double> zpint(static_cast<std::size_t>(grid.Nlevp1()));
  for (int k = 1; k <= grid.Nlevp1(); ++k) {
    zpint[static_cast<std::size_t>(k - 1)] = grid.Zpint(k);
  }
  std::vector<double> zpint_5(29);
  std::vector<double> table(std::begin(kArGlbm5), std::end(kArGlbm5));
  for (int k = 1; k <= 29; ++k) {
    zpint_5[static_cast<std::size_t>(k - 1)] =
        grid.Zpint(1) + (k - 1) * 0.5;
  }
  for (double& value : table) {
    value = std::log(value);
  }
  std::vector<double> ar_glbm = Interp1d(zpint, zpint_5, table);
  for (double& value : ar_glbm) {
    value = std::exp(value);
  }
  return ar_glbm;
}

void CompAR(const std::vector<double>& ar_glbm, int lon0, int lon1, int lat,
            MinorSpeciesData* data) {
  const double c = -std::sqrt(ar_glbm[0] * ar_glbm[1]);
  for (int i = lon0; i <= lon1; ++i) {
    data->lbc(1, i, lat) = 0.0;
    data->lbc(2, i, lat) = 1.0;
    data->lbc(3, i, lat) = c;
    data->ubc(i, lat) = 0.0;
    for (int k = 1; k <= static_cast<int>(ar_glbm.size()); ++k) {
      data->prod(k, i, lat) = 0.0;
      data->loss(k, i, lat) = 0.0;
    }
  }
}

}  // namespace tiegcm
