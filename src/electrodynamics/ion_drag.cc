#include "ion_drag.h"

#include <cmath>
#include <cstddef>
#include <vector>

#include "conductivity.h"
#include "vmath.h"

namespace tiegcm {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRtd = 180.0 / kPi;
constexpr double kQe = 1.602e-19;
constexpr double kMe = kQe / 1.7588028e7 / 10.0;
constexpr double kMp = kQe / 9.6489e3 / 10.0;
constexpr double kAvo = 6.023e23;
constexpr double kBoltz = 1.38e-16;

constexpr double kRmassO2 = 32.0, kRmassO1 = 16.0, kRmassHe = 4.0,
                 kRmassN2 = 28.0, kRmassNo = 30.0, kRmassN4s = 14.0;
constexpr double kRinvO2 = 1.0 / kRmassO2, kRinvO1 = 1.0 / kRmassO1,
                 kRinvHe = 1.0 / kRmassHe, kRinvN2 = 1.0 / kRmassN2,
                 kRinvNo = 1.0 / kRmassNo, kRinvN4s = 1.0 / kRmassN4s;

constexpr double kNuOpO2 = 6.64e-10, kNuNpO2 = 7.25e-10, kNuN2pO2 = 4.49e-10,
                 kNuNopO2 = 4.27e-10, kNuO2pO = 2.31e-10, kNuNpO = 4.42e-10,
                 kNuN2pO = 2.58e-10, kNuNopO = 2.44e-10, kNuO2pHe = 0.70e-10,
                 kNuOpHe = 1.32e-10, kNuNpHe = 1.49e-10, kNuN2pHe = 0.79e-10,
                 kNuNopHe = 0.74e-10, kNuO2pN2 = 4.13e-10, kNuOpN2 = 6.82e-10,
                 kNuNpN2 = 7.47e-10, kNuNopN2 = 4.34e-10;

}  // namespace

void ComputeIonDrag(const Grid& grid, const State& input, const int time_level,
                    const int lon0, const int lon1, const int lat0,
                    const int lat1, const MagFieldDerived& magnetic,
                    const double colfac, State* state) {
  const int nlev = grid.Nlevp1();
  if (nlev < 3 || lon1 < lon0 || lat1 < lat0) {
    return;
  }
  const int nh = nlev - 1;
  const double dipmin = DipminFromNlat(magnetic.nlat);

  static thread_local std::vector<double> tr_buf, logtr_buf, lam1t_buf,
      lam2t_buf;
  tr_buf.resize(static_cast<std::size_t>(nh));
  logtr_buf.resize(static_cast<std::size_t>(nh));
  lam1t_buf.resize(static_cast<std::size_t>(nh));
  lam2t_buf.resize(static_cast<std::size_t>(nh));
  double* __restrict__ p_tr = tr_buf.data();
  double* __restrict__ p_logtr = logtr_buf.data();
  double* __restrict__ p_lam1t = lam1t_buf.data();
  double* __restrict__ p_lam2t = lam2t_buf.data();

  // Compute conductivity, ion drag, and high-latitude Joule/turbulent heating
  // directly along contiguous columns (ColumnK), avoiding 14 transposed field
  // inputs, 26 per-latitude heap allocations, and 10 transposed write-backs;
  // log10 uses AVX2 Log10_4.
  for (int j = lat0; j <= lat1; ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      const std::size_t mx = magnetic.Idx(InteriorLon(i, magnetic.nlon), j);
      const double b = magnetic.bmod2[mx];
      const double dm = magnetic.dipmag[mx];
      const double dip =
          (std::fabs(dm) >= dipmin) ? dm : std::copysign(dipmin, dm);
      const double sindip = std::sin(dip);
      const double cosdip = std::cos(dip);
      const double snd = magnetic.sndec[mx];
      const double csd = magnetic.csdec[mx];
      const double sn2 = magnetic.sn2dec[mx];
      const double rot_xx = csd * csd + sindip * sindip * sn2;
      const double rot_yy = sn2 + sindip * sindip * csd * csd;
      const double rot_xy = cosdip * cosdip * snd * csd;
      const bool highlat = std::fabs(magnetic.rlatm[mx]) * kRtd > 50.0;

      const double om_op = kQe * b * kRinvO1 / (kMp * 10.0);
      const double om_o2p = kQe * b * kRinvO2 / (kMp * 10.0);
      const double om_np = kQe * b * kRinvN4s / (kMp * 10.0);
      const double om_n2p = kQe * b * kRinvN2 / (kMp * 10.0);
      const double om_nop = kQe * b * kRinvNo / (kMp * 10.0);
      const double om_e = kQe * b / (kMe * 10.0);
      const double pref = kQe * 1.0e10 / b;
      const double bt = b * 1.0e-4;
      const double bfac_base = bt * bt * kAvo / 1.0e3;

      const double* __restrict__ p_tn =
          input.tn.ColumnK(1, nlev, i, j, time_level).data();
      const double* __restrict__ p_xn =
          input.xnmbar.ColumnK(1, nlev, i, j, time_level).data();
      const double* __restrict__ p_o2 =
          input.o2.ColumnK(1, nlev, i, j, time_level).data();
      const double* __restrict__ p_o1 =
          input.o1.ColumnK(1, nlev, i, j, time_level).data();
      const double* __restrict__ p_he =
          input.he.ColumnK(1, nlev, i, j, time_level).data();
      const double* __restrict__ p_n2 = input.n2.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_ti =
          input.ti.ColumnK(1, nlev, i, j, time_level).data();
      const double* __restrict__ p_te =
          input.te.ColumnK(1, nlev, i, j, time_level).data();
      const double* __restrict__ p_o2p =
          input.o2p.ColumnK(1, nlev, i, j, time_level).data();
      const double* __restrict__ p_op =
          input.op.ColumnK(1, nlev, i, j, time_level).data();
      const double* __restrict__ p_np =
          input.nplus.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_n2p =
          input.n2p.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_nop =
          input.nop.ColumnK(1, nlev, i, j).data();
      const double* __restrict__ p_etot =
          input.etot.ColumnK(1, nlev, i, j).data();

      double* __restrict__ d_ped = state->ped.ColumnK(1, nlev, i, j).data();
      double* __restrict__ d_hall = state->hall.ColumnK(1, nlev, i, j).data();
      double* __restrict__ d_q1 = state->q1.ColumnK(1, nlev, i, j).data();
      double* __restrict__ d_q2 = state->q2.ColumnK(1, nlev, i, j).data();
      double* __restrict__ d_lam1 = state->lam1.ColumnK(1, nlev, i, j).data();
      double* __restrict__ d_lam2 = state->lam2.ColumnK(1, nlev, i, j).data();
      double* __restrict__ d_lxx = state->lxx.ColumnK(1, nlev, i, j).data();
      double* __restrict__ d_lyy = state->lyy.ColumnK(1, nlev, i, j).data();
      double* __restrict__ d_lxy = state->lxy.ColumnK(1, nlev, i, j).data();
      double* __restrict__ d_lyx = state->lyx.ColumnK(1, nlev, i, j).data();

#pragma GCC ivdep
      for (int k = 0; k < nh; ++k) {
        p_tr[k] = 0.5 * (p_ti[k] + p_tn[k]);
      }
      int kv = 0;
      for (; kv + 4 <= nh; kv += 4) {
        Log10_4(p_tr + kv, p_logtr + kv);
      }
      for (; kv < nh; ++kv) {
        p_logtr[kv] = std::log10(p_tr[kv]);
      }

#pragma GCC ivdep
      for (int k = 0; k < nh; ++k) {
        const double tr = p_tr[k];
        const double sqrtr = std::sqrt(tr);
        const double logtr = p_logtr[k];
        const double b_o2 = 1.0 - 0.073 * logtr;
        const double b_op = 1.0 - 0.064 * logtr;
        const double b_n2 = 1.0 - 0.069 * logtr;
        const double nu_o2p_o2 = 2.59e-11 * sqrtr * b_o2 * b_o2;
        const double nu_op_o = 3.67e-11 * sqrtr * b_op * b_op * colfac;
        const double nu_n2p_n2 = 5.14e-11 * sqrtr * b_n2 * b_n2;

        const double xn = p_xn[k];
        const double o2_cm3 = p_o2[k] * xn * kRinvO2;
        const double o1_cm3 = p_o1[k] * xn * kRinvO1;
        const double he_cm3 = p_he[k] * xn * kRinvHe;
        const double n2_cm3 = p_n2[k] * xn * kRinvN2;

        const double nu_o2p = nu_o2p_o2 * o2_cm3 + kNuO2pO * o1_cm3 +
                              kNuO2pHe * he_cm3 + kNuO2pN2 * n2_cm3;
        const double nu_op = kNuOpO2 * o2_cm3 + nu_op_o * o1_cm3 +
                             kNuOpHe * he_cm3 + kNuOpN2 * n2_cm3;
        const double nu_np = kNuNpO2 * o2_cm3 + kNuNpO * o1_cm3 +
                             kNuNpHe * he_cm3 + kNuNpN2 * n2_cm3;
        const double nu_n2p = kNuN2pO2 * o2_cm3 + kNuN2pO * o1_cm3 +
                              kNuN2pHe * he_cm3 + nu_n2p_n2 * n2_cm3;
        const double nu_nop = kNuNopO2 * o2_cm3 + kNuNopO * o1_cm3 +
                              kNuNopHe * he_cm3 + kNuNopN2 * n2_cm3;

        const double te = p_te[k];
        const double sqrt_te = std::sqrt(te);
        const double nue =
            4.0 * (1.82e-10 * o2_cm3 * (sqrt_te + 3.60e-2 * te) +
                   8.90e-11 * o1_cm3 * sqrt_te * (1.0 + 5.70e-4 * te) +
                   4.60e-10 * he_cm3 * sqrt_te +
                   2.33e-11 * n2_cm3 * te * (1.0 - 1.21e-4 * te));

        const double op = p_op[k], o2p = p_o2p[k], nplus = p_np[k],
                     n2p = p_n2p[k], nop = p_nop[k];
        const double ne = op + o2p + nplus + n2p + nop;

        const double d_e = om_e * om_e + nue * nue;
        const double d_op = om_op * om_op + nu_op * nu_op;
        const double d_o2p = om_o2p * om_o2p + nu_o2p * nu_o2p;
        const double d_np = om_np * om_np + nu_np * nu_np;
        const double d_n2p = om_n2p * om_n2p + nu_n2p * nu_n2p;
        const double d_nop = om_nop * om_nop + nu_nop * nu_nop;

        const double sp =
            pref *
            (ne * om_e * nue / d_e + op * om_op * nu_op / d_op +
             o2p * om_o2p * nu_o2p / d_o2p + nplus * om_np * nu_np / d_np +
             n2p * om_n2p * nu_n2p / d_n2p + nop * om_nop * nu_nop / d_nop);
        double sh =
            pref *
            (ne * om_e * om_e / d_e - op * om_op * om_op / d_op -
             o2p * om_o2p * om_o2p / d_o2p - nplus * om_np * om_np / d_np -
             n2p * om_n2p * om_n2p / d_n2p - nop * om_nop * om_nop / d_nop);
        if (sh < 1.0e-20) sh = 1.0e-20;

        const double bfac = bfac_base / xn;
        p_lam1t[k] = sp * bfac;
        p_lam2t[k] = sh * bfac;
        d_ped[k] = sp;
        d_hall[k] = sh;

        double q1_v = 0.0, q2_v = 0.0;
        if (highlat) {
          const double inv_ne = 1.0 / ne;
          const double ki =
              inv_ne * (op * om_op / nu_op + o2p * om_o2p / nu_o2p +
                        nplus * om_np / nu_np + n2p * om_n2p / nu_n2p +
                        nop * om_nop / nu_nop);
          if (ki < 1.0) {
            const double nu_i = op * nu_op + o2p * nu_o2p + nplus * nu_np +
                                n2p * nu_n2p + nop * nu_nop;
            const double ke = om_e / nue;
            const double mi =
                inv_ne * (op * kRmassO1 + o2p * kRmassO2 + nplus * kRmassN4s +
                          n2p * kRmassN2 + nop * kRmassNo);
            const double Etot = p_etot[k];
            const double ki2 = ki * ki;
            const double E2 = 1.0e-2 *
                              std::sqrt(kBoltz * (te + p_ti[k]) * (1.0 + ki2) /
                                        (kMp * mi * (1.0 - ki2))) *
                              bt;
            const double E1 = E2 * (1.0 + 1.0 / (ke * ki));
            if (E1 < Etot) {
              q1_v = kMe * ne * 1.0e3 * nue * (Etot / bt) * (Etot / bt);
              q2_v = kMp * mi * 1.0e3 * nu_i * ((Etot - E1) / bt) *
                     ((Etot - E1) / bt) * (Etot / E2 - 1.0) * ki2 / (1.0 + ki2);
            }
          }
        }
        d_q1[k] = q1_v;
        d_q2[k] = q2_v;
      }

#pragma GCC ivdep
      for (int k = 0; k <= nh - 2; ++k) {
        d_lam1[k + 1] = std::sqrt(p_lam1t[k] * p_lam1t[k + 1]);
        d_lam2[k + 1] = std::sqrt(p_lam2t[k] * p_lam2t[k + 1]);
      }
      d_lam1[0] = std::sqrt(p_lam1t[0] * p_lam1t[0] * p_lam1t[0] / p_lam1t[1]);
      d_lam2[0] = std::sqrt(p_lam2t[0] * p_lam2t[0] * p_lam2t[0] / p_lam2t[1]);
      d_lam1[nlev - 1] = std::sqrt(p_lam1t[nh - 1] * p_lam1t[nh - 1] *
                                   p_lam1t[nh - 1] / p_lam1t[nh - 2]);
      d_lam2[nlev - 1] = std::sqrt(p_lam2t[nh - 1] * p_lam2t[nh - 1] *
                                   p_lam2t[nh - 1] / p_lam2t[nh - 2]);

#pragma GCC ivdep
      for (int k = 0; k < nlev; ++k) {
        const double l1 = d_lam1[k];
        const double l2 = d_lam2[k];
        d_lxx[k] = l1 * rot_xx;
        d_lyy[k] = l1 * rot_yy;
        d_lyx[k] = l2 * sindip + l1 * rot_xy;
        d_lxy[k] = l2 * sindip - l1 * rot_xy;
      }
    }
  }
}

}  // namespace tiegcm
