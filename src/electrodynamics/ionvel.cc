#include "ionvel.h"

#include <cmath>

namespace tiegcm {

IonVelResult IonvelColumn(const IonVelInput& in) {
  const int nlev = in.nlev, nlon = in.nlon;
  IonVelResult r;
  r.nlev = nlev;
  r.nlon = nlon;
  const std::size_t n = static_cast<std::size_t>(nlev) * nlon;
  for (auto* v : {&r.ui, &r.vi, &r.wi, &r.Etot}) v->assign(n, 0.0);
  if (nlev < 3 || nlon < 1) return r;

  std::vector<double> eex(n), eey(n), eez(n);

  for (int i = 0; i < nlon; ++i) {
    const double j11 = in.rjac11[i], j21 = in.rjac21[i];
    const double j12 = in.rjac12[i], j22 = in.rjac22[i];
    // Rotate ex, ey to geographic directions and divide by geocentric radius.
    for (int k = 0; k < nlev; ++k) {
      const std::size_t c = static_cast<std::size_t>(k) * nlon + i;
      const double rz = in.re + in.z[c];
      eex[c] = (j11 * in.ex[c] + j21 * in.ey[c]) / rz;
      eey[c] = (j12 * in.ex[c] + j22 * in.ey[c]) / rz;
    }
    // eez via centered finite difference of ez with respect to z; linear extrapolation at boundaries.
    for (int k = 1; k <= nlev - 2; ++k) {
      const std::size_t c = static_cast<std::size_t>(k) * nlon + i;
      const std::size_t up = static_cast<std::size_t>(k + 1) * nlon + i;
      const std::size_t dn = static_cast<std::size_t>(k - 1) * nlon + i;
      // On the first step z(itc) is still initialized to 0; if ez is also 0
      // this becomes 0/0. Drift under zero electric field must be 0 so NaN is
      // not fed into oplus.
      eez[c] = in.ez[c] == 0.0 ? 0.0 : in.ez[c] / (in.z[up] - in.z[dn]);
    }
    eez[static_cast<std::size_t>(0) * nlon + i] =
        2.0 * eez[static_cast<std::size_t>(1) * nlon + i] -
        eez[static_cast<std::size_t>(2) * nlon + i];
    eez[static_cast<std::size_t>(nlev - 1) * nlon + i] =
        2.0 * eez[static_cast<std::size_t>(nlev - 2) * nlon + i] -
        eez[static_cast<std::size_t>(nlev - 3) * nlon + i];

    const double xb = in.xb[i], yb = in.yb[i], zb = in.zb[i];
    const double inv_b2 = 1.0e6 / (in.bmod[i] * in.bmod[i]);
    for (int k = 0; k < nlev; ++k) {
      const std::size_t c = static_cast<std::size_t>(k) * nlon + i;
      // ExB/B^2 (m/s), then *100 to convert to cm/s.
      double ui_m = -(eey[c] * zb + eez[c] * xb) * inv_b2;
      double vi_m = (eez[c] * yb + eex[c] * zb) * inv_b2;
      const double wi_m = (eex[c] * xb - eey[c] * yb) * inv_b2;
      // MAGE modification (ionvel.F:104-110): clamp ui/vi to ±2000 m/s when coupled with GAMERA.
      if (in.gamera_clamp) {
        if (ui_m > 2000.0) ui_m = 2000.0;
        if (ui_m < -2000.0) ui_m = -2000.0;
        if (vi_m > 2000.0) vi_m = 2000.0;
        if (vi_m < -2000.0) vi_m = -2000.0;
      }
      r.ui[c] = ui_m * 100.0;
      r.vi[c] = vi_m * 100.0;
      r.wi[c] = wi_m * 100.0;
      r.Etot[c] =
          std::sqrt(eex[c] * eex[c] + eey[c] * eey[c] + eez[c] * eez[c]) *
          1.0e2;
    }
  }
  return r;
}

}  // namespace tiegcm
