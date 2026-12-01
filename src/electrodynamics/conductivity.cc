#include "conductivity.h"

#include <algorithm>
#include <cmath>

namespace tiegcm {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRtd = 180.0 / kPi;

// Local constants from lamdas.F.
constexpr double kQe = 1.602e-19;
constexpr double kMe = kQe / 1.7588028e7 / 10.0;
constexpr double kMp = kQe / 9.6489e3 / 10.0;
constexpr double kAvo = 6.023e23;
constexpr double kBoltz = 1.38e-16;

// Molar masses (g/mol) and their reciprocals.
constexpr double kRmassO2 = 32.0, kRmassO1 = 16.0, kRmassHe = 4.0,
                 kRmassN2 = 28.0, kRmassNo = 30.0, kRmassN4s = 14.0;
constexpr double kRinvO2 = 1.0 / kRmassO2, kRinvO1 = 1.0 / kRmassO1,
                 kRinvHe = 1.0 / kRmassHe, kRinvN2 = 1.0 / kRmassN2,
                 kRinvNo = 1.0 / kRmassNo, kRinvN4s = 1.0 / kRmassN4s;

// Non-resonant ion-neutral momentum-transfer collision frequency coefficients [cm^3/s].
constexpr double kNuOpO2 = 6.64e-10, kNuNpO2 = 7.25e-10, kNuN2pO2 = 4.49e-10,
                 kNuNopO2 = 4.27e-10, kNuO2pO = 2.31e-10, kNuNpO = 4.42e-10,
                 kNuN2pO = 2.58e-10, kNuNopO = 2.44e-10, kNuO2pHe = 0.70e-10,
                 kNuOpHe = 1.32e-10, kNuNpHe = 1.49e-10, kNuN2pHe = 0.79e-10,
                 kNuNopHe = 0.74e-10, kNuO2pN2 = 4.13e-10, kNuOpN2 = 6.82e-10,
                 kNuNpN2 = 7.47e-10, kNuNopN2 = 4.34e-10;

}  // namespace

ConductivityResult LamdasColumn(const ConductivityInput& in) {
  const int nlev = in.nlev, nlon = in.nlon;
  ConductivityResult r;
  r.nlev = nlev;
  r.nlon = nlon;
  const std::size_t nf = static_cast<std::size_t>(nlev) * nlon;
  for (auto* v : {&r.lxx, &r.lyy, &r.lxy, &r.lyx, &r.lamda1, &r.lamda2, &r.ped,
                  &r.hall, &r.Q1, &r.Q2})
    v->assign(nf, 0.0);
  if (nlev < 3 || nlon < 1) return r;

  // Gyrofrequencies and rotation factors per column.
  std::vector<double> om_op(nlon), om_o2p(nlon), om_np(nlon), om_n2p(nlon),
      om_nop(nlon), om_e(nlon), rot_xx(nlon), rot_yy(nlon), rot_xy(nlon),
      sindip(nlon), cosdip(nlon);
  for (int i = 0; i < nlon; ++i) {
    const double b = in.bmod2[i];
    om_op[i] = kQe * b * kRinvO1 / (kMp * 10.0);
    om_o2p[i] = kQe * b * kRinvO2 / (kMp * 10.0);
    om_np[i] = kQe * b * kRinvN4s / (kMp * 10.0);
    om_n2p[i] = kQe * b * kRinvN2 / (kMp * 10.0);
    om_nop[i] = kQe * b * kRinvNo / (kMp * 10.0);
    om_e[i] = kQe * b / (kMe * 10.0);
    const double dm = in.dipmag[i];
    const double dip =
        (std::fabs(dm) >= in.dipmin) ? dm : std::copysign(in.dipmin, dm);
    sindip[i] = std::sin(dip);
    cosdip[i] = std::cos(dip);
    const double snd = in.sndec[i], csd = in.csdec[i], sn2 = in.sn2dec[i];
    rot_xx[i] = csd * csd + sindip[i] * sindip[i] * sn2;
    rot_yy[i] = sn2 + sindip[i] * sindip[i] * csd * csd;
    rot_xy[i] = cosdip[i] * cosdip[i] * snd * csd;
  }

  // Half-level work arrays.
  const int nh = nlev - 1;
  const std::size_t nhn = static_cast<std::size_t>(nh) * nlon;
  std::vector<double> sig_ped(nhn), sig_hall(nhn), lam1t(nhn), lam2t(nhn),
      ne(nhn), nu_e(nhn), nu_op(nhn), nu_o2p(nhn), nu_np(nhn), nu_n2p(nhn),
      nu_nop(nhn), nu_i(nhn), ke(nhn), ki(nhn), mi(nhn);

  for (int i = 0; i < nlon; ++i) {
    const double b = in.bmod2[i];
    for (int k = 0; k < nh; ++k) {
      const std::size_t c = static_cast<std::size_t>(k) * nlon + i;  // full idx
      const std::size_t h = static_cast<std::size_t>(k) * nlon + i;  // half idx
      const double tn = in.tn[c], ti = in.ti[c], te = in.te[c];
      const double tr = 0.5 * (ti + tn);
      const double sqrtr = std::sqrt(tr);
      const double logtr = std::log10(tr);
      const double b_o2 = 1.0 - 0.073 * logtr;
      const double b_op = 1.0 - 0.064 * logtr;
      const double b_n2 = 1.0 - 0.069 * logtr;
      const double nu_o2p_o2 = 2.59e-11 * sqrtr * b_o2 * b_o2;
      const double nu_op_o = 3.67e-11 * sqrtr * b_op * b_op * in.colfac;
      const double nu_n2p_n2 = 5.14e-11 * sqrtr * b_n2 * b_n2;

      const double xn = in.xnmbar[c];
      const double o2_cm3 = in.o2[c] * xn * kRinvO2;
      const double o1_cm3 = in.o1[c] * xn * kRinvO1;
      const double he_cm3 = in.he[c] * xn * kRinvHe;
      const double n2_cm3 = in.n2[c] * xn * kRinvN2;

      nu_o2p[h] = nu_o2p_o2 * o2_cm3 + kNuO2pO * o1_cm3 + kNuO2pHe * he_cm3 +
                  kNuO2pN2 * n2_cm3;
      nu_op[h] = kNuOpO2 * o2_cm3 + nu_op_o * o1_cm3 + kNuOpHe * he_cm3 +
                 kNuOpN2 * n2_cm3;
      nu_np[h] = kNuNpO2 * o2_cm3 + kNuNpO * o1_cm3 + kNuNpHe * he_cm3 +
                 kNuNpN2 * n2_cm3;
      nu_n2p[h] = kNuN2pO2 * o2_cm3 + kNuN2pO * o1_cm3 + kNuN2pHe * he_cm3 +
                  nu_n2p_n2 * n2_cm3;
      nu_nop[h] = kNuNopO2 * o2_cm3 + kNuNopO * o1_cm3 + kNuNopHe * he_cm3 +
                  kNuNopN2 * n2_cm3;

      const double sqrt_te = std::sqrt(te);
      double nue = 1.82e-10 * o2_cm3 * (sqrt_te + 3.60e-2 * te) +
                   8.90e-11 * o1_cm3 * sqrt_te * (1.0 + 5.70e-4 * te) +
                   4.60e-10 * he_cm3 * sqrt_te +
                   2.33e-11 * n2_cm3 * te * (1.0 - 1.21e-4 * te);
      nue *= 4.0;  // Richmond: multiply effective electron collision frequency by 4
      nu_e[h] = nue;

      const double op = in.op[c], o2p = in.o2p[c], nplus = in.nplus[c],
                   n2p = in.n2p[c], nop = in.nop[c];
      ne[h] = op + o2p + nplus + n2p + nop;

      const double pref = kQe * 1.0e10 / b;
      sig_ped[h] =
          pref * (ne[h] * om_e[i] * nue / (om_e[i] * om_e[i] + nue * nue) +
                  op * om_op[i] * nu_op[h] /
                      (om_op[i] * om_op[i] + nu_op[h] * nu_op[h]) +
                  o2p * om_o2p[i] * nu_o2p[h] /
                      (om_o2p[i] * om_o2p[i] + nu_o2p[h] * nu_o2p[h]) +
                  nplus * om_np[i] * nu_np[h] /
                      (om_np[i] * om_np[i] + nu_np[h] * nu_np[h]) +
                  n2p * om_n2p[i] * nu_n2p[h] /
                      (om_n2p[i] * om_n2p[i] + nu_n2p[h] * nu_n2p[h]) +
                  nop * om_nop[i] * nu_nop[h] /
                      (om_nop[i] * om_nop[i] + nu_nop[h] * nu_nop[h]));
      sig_hall[h] =
          pref * (ne[h] * om_e[i] * om_e[i] / (om_e[i] * om_e[i] + nue * nue) -
                  op * om_op[i] * om_op[i] /
                      (om_op[i] * om_op[i] + nu_op[h] * nu_op[h]) -
                  o2p * om_o2p[i] * om_o2p[i] /
                      (om_o2p[i] * om_o2p[i] + nu_o2p[h] * nu_o2p[h]) -
                  nplus * om_np[i] * om_np[i] /
                      (om_np[i] * om_np[i] + nu_np[h] * nu_np[h]) -
                  n2p * om_n2p[i] * om_n2p[i] /
                      (om_n2p[i] * om_n2p[i] + nu_n2p[h] * nu_n2p[h]) -
                  nop * om_nop[i] * om_nop[i] /
                      (om_nop[i] * om_nop[i] + nu_nop[h] * nu_nop[h]));
      if (sig_hall[h] < 1.0e-20) sig_hall[h] = 1.0e-20;

      const double bfac = (1.0e-4 * b) * (1.0e-4 * b) * kAvo / (1.0e3 * xn);
      lam1t[h] = sig_ped[h] * bfac;
      lam2t[h] = sig_hall[h] * bfac;

      r.ped[h] = sig_ped[h];
      r.hall[h] = sig_hall[h];
    }
  }

  // Interpolate lamda1/2 from half levels to full levels.
  for (int i = 0; i < nlon; ++i) {
    auto H = [&](int k) { return static_cast<std::size_t>(k) * nlon + i; };
    auto F = [&](int k) { return static_cast<std::size_t>(k) * nlon + i; };
    for (int k = 0; k <= nh - 2; ++k) {
      r.lamda1[F(k + 1)] = std::sqrt(lam1t[H(k)] * lam1t[H(k + 1)]);
      r.lamda2[F(k + 1)] = std::sqrt(lam2t[H(k)] * lam2t[H(k + 1)]);
    }
    r.lamda1[F(0)] =
        std::sqrt(lam1t[H(0)] * lam1t[H(0)] * lam1t[H(0)] / lam1t[H(1)]);
    r.lamda2[F(0)] =
        std::sqrt(lam2t[H(0)] * lam2t[H(0)] * lam2t[H(0)] / lam2t[H(1)]);
    r.lamda1[F(nlev - 1)] = std::sqrt(lam1t[H(nh - 1)] * lam1t[H(nh - 1)] *
                                      lam1t[H(nh - 1)] / lam1t[H(nh - 2)]);
    r.lamda2[F(nlev - 1)] = std::sqrt(lam2t[H(nh - 1)] * lam2t[H(nh - 1)] *
                                      lam2t[H(nh - 1)] / lam2t[H(nh - 2)]);

    // Rotate into geographic coordinates (full levels).
    for (int k = 0; k < nlev; ++k) {
      const std::size_t f = F(k);
      r.lxx[f] = r.lamda1[f] * rot_xx[i];
      r.lyy[f] = r.lamda1[f] * rot_yy[i];
      r.lyx[f] = r.lamda2[f] * sindip[i] + r.lamda1[f] * rot_xy[i];
      r.lxy[f] = r.lamda2[f] * sindip[i] - r.lamda1[f] * rot_xy[i];
    }
  }

  // Electrojet turbulent heating Q1/Q2 (half levels).
  for (int i = 0; i < nlon; ++i) {
    const double b = in.bmod2[i];
    const bool highlat = std::fabs(in.rlatm[i]) * kRtd > 50.0;
    for (int k = 0; k < nh; ++k) {
      const std::size_t c = static_cast<std::size_t>(k) * nlon + i;
      const std::size_t h = static_cast<std::size_t>(k) * nlon + i;
      nu_i[h] = in.op[c] * nu_op[h] + in.o2p[c] * nu_o2p[h] +
                in.nplus[c] * nu_np[h] + in.n2p[c] * nu_n2p[h] +
                in.nop[c] * nu_nop[h];
      ke[h] = om_e[i] / nu_e[h];
      ki[h] = (1.0 / ne[h]) * (in.op[c] * om_op[i] / nu_op[h] +
                               in.o2p[c] * om_o2p[i] / nu_o2p[h] +
                               in.nplus[c] * om_np[i] / nu_np[h] +
                               in.n2p[c] * om_n2p[i] / nu_n2p[h] +
                               in.nop[c] * om_nop[i] / nu_nop[h]);
      mi[h] = (1.0 / ne[h]) * (in.op[c] * kRmassO1 + in.o2p[c] * kRmassO2 +
                               in.nplus[c] * kRmassN4s + in.n2p[c] * kRmassN2 +
                               in.nop[c] * kRmassNo);
      if (!highlat || !(ki[h] < 1.0)) continue;
      const double te = in.te[c], ti = in.ti[c], Etot = in.Etot[c];
      const double E2 = 1.0e-2 *
                        std::sqrt(kBoltz * (te + ti) * (1.0 + ki[h] * ki[h]) /
                                  (kMp * mi[h] * (1.0 - ki[h] * ki[h]))) *
                        b * 1.0e-4;
      const double E1 = E2 * (1.0 + 1.0 / (ke[h] * ki[h]));
      if (!(E1 < Etot)) continue;
      const double bt = b * 1.0e-4;
      r.Q1[h] = kMe * ne[h] * 1.0e3 * nu_e[h] * (Etot / bt) * (Etot / bt);
      r.Q2[h] = kMp * mi[h] * 1.0e3 * nu_i[h] * ((Etot - E1) / bt) *
                ((Etot - E1) / bt) * (Etot / E2 - 1.0) * ki[h] * ki[h] /
                (1.0 + ki[h] * ki[h]);
    }
  }

  return r;
}

}  // namespace tiegcm
