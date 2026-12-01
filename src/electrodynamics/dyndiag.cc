#include "dyndiag.h"

#include <cmath>

namespace tiegcm {

void DyndiagLatitude(const State& state, int itp, int itc,
                     const DyndiagMagColumn& mag, int lev0, int lev1,
                     int lon0, int lon1, int lat, const Field<3>& qji_tn,
                     DyndiagSecOutputs* out) {
  for (int i = lon0; i <= lon1; ++i) {
    const std::size_t c = static_cast<std::size_t>(i - lon0);
    const double sndip = std::sin(mag.dipmag[c]);
    const double sndip2 = sndip * sndip;
    // Parenthesize tm1/2/3 as in Fortran: square sndip first, then multiply by
    // sn2dec (dyndiag.F:118-120).
    const double tm1 =
        mag.sn2dec[c] + (1.0 - mag.sn2dec[c]) * sndip2;
    const double tm2 =
        (1.0 - mag.sn2dec[c]) + mag.sn2dec[c] * sndip2;
    const double tm3 =
        (mag.sndec[c] * mag.csdec[c]) * (1.0 - sndip2);
    const double bmod = mag.bmod[c];
    const double bmod2 = bmod * bmod;
    // Column-integral accumulators (2D sigp/sigh/qwind/... in dyndiag.F, stored
    // into the top level).
    double sigp = 0.0;
    double sigh = 0.0;
    double qwind = 0.0;
    double qamie = 0.0;
    double wtot = 0.0;
    double work = 0.0;
    double fwindu = 0.0;
    double fwindv = 0.0;
    double famieu = 0.0;
    double famiev = 0.0;
    for (int k = lev0; k <= lev1 - 1; ++k) {
      const double sigma1 = state.ped(k, i, lat);
      const double sigma2 = state.hall(k, i, lat);
      const double un = state.un(k, i, lat, itp);
      const double vn = state.vn(k, i, lat, itp);
      const double ui = state.ui(k, i, lat);
      const double vi = state.vi(k, i, lat);
      const double dz = state.z(k + 1, i, lat, itc) - state.z(k, i, lat, itc);
      // Copy full column of ped/hall/qjoule (dyndiag.F:91-95).
      if (out->ped_sec != nullptr) (*out->ped_sec)(k, i, lat) = sigma1;
      if (out->hall_sec != nullptr) (*out->hall_sec)(k, i, lat) = sigma2;
      if (out->qjoule_sec != nullptr) {
        (*out->qjoule_sec)(k, i, lat) = qji_tn(k, i, lat);
      }
      sigp = sigp + dz * sigma1 * 1.0e-2;
      sigh = sigh + dz * sigma2 * 1.0e-2;
      // Magnetic equator guard (dyndiag.F:155): points failing the check write
      // 0 to 3D fields and do not accumulate into column integrals.
      double qwind0 = 0.0;
      double qamie0 = 0.0;
      double wtot0 = 0.0;
      double work0 = 0.0;
      double fwindu0 = 0.0;
      double fwindv0 = 0.0;
      double famieu0 = 0.0;
      double famiev0 = 0.0;
      if (std::fabs(sndip) > 0.1) {
        // qwind0 (left-associated to match Fortran's chained subtractions).
        const double wind_terms =
            ((tm2 * (un * un) + tm1 * (vn * vn)) -
             ((2.0 * tm3 * un) * vn)) -
            (2.0 * (un * ui + vn * vi));
        qwind0 = (sigma1 * bmod2) * wind_terms;
        // qamie0, then *b^2/sndip^2.
        const double amie_terms =
            (tm1 * (ui * ui) + tm2 * (vi * vi)) + ((2.0 * tm3 * ui) * vi);
        qamie0 = ((sigma1 * amie_terms) * bmod2) / (sndip * sndip);
        // wtot0 = qamie0 + s1*b^2*(-(un*ui+vn*vi)) + s2*b^2*(...)/sndip.
        const double wtot_e =
            -((sigma1 * bmod2) * (un * ui + vn * vi));
        const double wtot_b =
            (((tm3 * (un * ui - vn * vi) - tm1 * (vn * ui)) +
              tm2 * (un * vi)) *
             (sigma2 * bmod2)) /
            sndip;
        wtot0 = (qamie0 + wtot_e) + wtot_b;
        work0 = (wtot0 - qwind0) - qamie0;
        qwind = qwind + (dz * qwind0) * 1.0e-11;
        qamie = qamie + (dz * qamie0) * 1.0e-11;
        wtot = wtot + (dz * wtot0) * 1.0e-11;
        work = work + (dz * work0) * 1.0e-11;
        // Horizontal currents (dyndiag.F:200-227, left-associated verbatim).
        fwindu0 = (((-tm1 * vn) * sigma1 + (tm3 * un) * sigma1)) +
                  (sndip * un) * sigma2;
        fwindv0 = (((tm2 * un) * sigma1 + (sndip * vn) * sigma2)) -
                  (tm3 * vn) * sigma1;
        fwindu0 = (fwindu0 * bmod) * 1.0e-8 / sndip;
        fwindv0 = (fwindv0 * bmod) * 1.0e-8 / sndip;
        famieu0 = (((-tm1 * sigma2) * ui + (sndip * sigma1) * vi)) -
                  (tm3 * sigma2) * vi;
        famiev0 = (((-tm2 * sigma2) * vi - (sndip * sigma1) * ui)) -
                  (tm3 * sigma2) * ui;
        famieu0 = ((famieu0 * bmod) * 1.0e-8) / (sndip * sndip);
        famiev0 = ((famiev0 * bmod) * 1.0e-8) / (sndip * sndip);
        fwindu = fwindu + dz * fwindu0;
        fwindv = fwindv + dz * fwindv0;
        famieu = famieu + dz * famieu0;
        famiev = famiev + dz * famiev0;
      }
      if (out->qwind_sec != nullptr) {
        (*out->qwind_sec)(k, i, lat) = qwind0 * 1.0e-9;
      }
      if (out->qamie_sec != nullptr) {
        (*out->qamie_sec)(k, i, lat) = qamie0 * 1.0e-9;
      }
      if (out->work_sec != nullptr) {
        (*out->work_sec)(k, i, lat) = work0 * 1.0e-9;
      }
      if (out->wtot_sec != nullptr) {
        (*out->wtot_sec)(k, i, lat) = wtot0 * 1.0e-9;
      }
      if (out->fwindu_sec != nullptr) {
        (*out->fwindu_sec)(k, i, lat) = fwindu0;
      }
      if (out->fwindv_sec != nullptr) {
        (*out->fwindv_sec)(k, i, lat) = fwindv0;
      }
      if (out->famieu_sec != nullptr) {
        (*out->famieu_sec)(k, i, lat) = famieu0;
      }
      if (out->famiev_sec != nullptr) {
        (*out->famiev_sec)(k, i, lat) = famiev0;
      }
    }
    // Top level stores column integrals (dyndiag.F:228-235; Fortran leaves qjoule
    // top level unassigned, so keep it 0).
    if (out->ped_sec != nullptr) (*out->ped_sec)(lev1, i, lat) = sigp;
    if (out->hall_sec != nullptr) (*out->hall_sec)(lev1, i, lat) = sigh;
    if (out->qwind_sec != nullptr) (*out->qwind_sec)(lev1, i, lat) = qwind;
    if (out->qamie_sec != nullptr) (*out->qamie_sec)(lev1, i, lat) = qamie;
    if (out->work_sec != nullptr) (*out->work_sec)(lev1, i, lat) = work;
    if (out->wtot_sec != nullptr) (*out->wtot_sec)(lev1, i, lat) = wtot;
    if (out->fwindu_sec != nullptr) {
      (*out->fwindu_sec)(lev1, i, lat) = fwindu;
    }
    if (out->fwindv_sec != nullptr) {
      (*out->fwindv_sec)(lev1, i, lat) = fwindv;
    }
    if (out->famieu_sec != nullptr) {
      (*out->famieu_sec)(lev1, i, lat) = famieu;
    }
    if (out->famiev_sec != nullptr) {
      (*out->famiev_sec)(lev1, i, lat) = famiev;
    }
  }
}

}  // namespace tiegcm
