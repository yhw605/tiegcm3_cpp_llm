#ifndef TIEGCM_DYNAMICS_LSQDSQ_H_
#define TIEGCM_DYNAMICS_LSQDSQ_H_

#include <cmath>

#include "constants.h"

namespace tiegcm {

// lsqdsq.F. north/here/south are indexed with (k, i), where i includes lon0-1 and lon1+1.
// fout is column-major in (k, i), with i from lon0 to lon1 and lev1-lev0+1 levels.
template <class Sample>
void LsqDsq(const DerivedConstants& constants, int lat, int lon0, int lon1,
            int lev0, int lev1, const Sample& north, const Sample& here,
            const Sample& south, double* fout) {
  const int nlev = lev1 - lev0 + 1;
  const double flenl =
      constants.Re() * std::abs(constants.Cs(lat)) * constants.Dlamda();
  const double flenp = constants.Re() * constants.Dphi();
  const double cos_lat = constants.Cs(lat);
  const double con1 =
      (flenl * flenl) / ((constants.Re() * cos_lat * constants.Dlamda()) *
                         (constants.Re() * cos_lat * constants.Dlamda()));
  const double con2 =
      (flenp * flenp) / ((constants.Re() * constants.Dphi()) *
                         (constants.Re() * constants.Dphi()) * cos_lat);
  for (int i = lon0; i <= lon1; ++i) {
    for (int k = lev0; k <= lev1; ++k) {
      const int slot = (k - lev0) + nlev * (i - lon0);
      double value =
          (here(k, i) * (-2.0) + here(k, i + 1) + here(k, i - 1)) * con1;
      const double dpsip = (north(k, i) - here(k, i)) *
                           (0.5 * (constants.Cs(lat + 1) + cos_lat));
      const double dpsim = (here(k, i) - south(k, i)) *
                           (0.5 * (cos_lat + constants.Cs(lat - 1)));
      value += (dpsip - dpsim) * con2;
      fout[slot] = value;
    }
  }
}

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_LSQDSQ_H_
