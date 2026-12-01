#include "settei.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#include "qinite.h"       // SpeciesBoundaryMatrix
#include "tridiagonal.h"  // SolveTridiagonal
#include "vmath.h"

namespace tiegcm {
namespace {

// Local constants from settei.F:104-111.
constexpr double kFpolar = -3.0e9;  // Polar TE heat flux
constexpr double kDel = 1.0e-6;     // Threshold to avoid 0/0 when te ~ tn
constexpr double kAlam = 0.0069;    // L(E,O1D) correction factor for neutral heating
constexpr double kAd = 0.0091;
constexpr double kSd = 2.3e-11;
constexpr double kSpval = 1.0e36;  // spval from params.F:38

}  // namespace

void SolveElectronTemperature(const DerivedConstants& constants,
                              const State& input, int time_level,
                              int output_level, const OplusMagnetic& magnetic,
                              const ElectronTemperatureConfig& config, int lev0,
                              int lev1, int lon0, int lon1, int lat0, int lat1,
                              int lon_max, ThermalWorkspace* work,
                              State* state) {
  const int nlev = lev1 - lev0 + 1;
  const int n = nlev - 1;
  const int nlon = lon1 - lon0 + 1;
  const std::size_t count = static_cast<std::size_t>(nlev) * nlon;
  const double dz = constants.Dz();
  const double inv_dz2 = (2.0 / 7.0) / (dz * dz);
  const double evergs = constants.Evergs();
  const double avo = constants.Avo();
  const double inv_avo = 1.0 / avo;
  const double pi = DerivedConstants::Pi();
  const double rtd = DerivedConstants::Rtd();
  const double dipmin = constants.Dipmin();
  const double ri_o2 = constants.RmassInvO2();
  const double ri_o1 = constants.RmassInvO1();
  const double ri_he = constants.RmassInvHe();
  const double ri_n2 = constants.RmassInvN2();
  const double ri_n4s = constants.RmassInvN4s();
  const double ri_no = constants.RmassInvNo();
  const double rmass_o1 = constants.RmassO1();
  const SpeciesBoundary bnd = SpeciesBoundaryMatrix(dz);

  // settei.F:137-138.
  double f107te = config.f107;
  if (f107te > 235.0) {
    f107te = 235.0;
  }

  static thread_local std::vector<double> p, q, r, rhs, te_out, loss_ei,
      loss_in;
  for (auto* v : {&p, &q, &r, &rhs, &te_out, &loss_ei, &loss_in}) {
    v->resize(count);
  }
  static thread_local std::vector<double> c_te_int, c_tek0, c_qtot, c_root_ne,
      c_qeni, c_qe_arg, c_qe_log, c_qe_exp, c_e1_arg, c_e1_val, c_e2_arg,
      c_e2_val, c_te_pow;
  for (auto* v :
       {&c_te_int, &c_tek0, &c_qtot, &c_root_ne, &c_qeni, &c_qe_arg, &c_qe_log,
        &c_qe_exp, &c_e1_arg, &c_e1_val, &c_e2_arg, &c_e2_val, &c_te_pow}) {
    v->resize(static_cast<std::size_t>(nlev));
  }
  double* __restrict__ b_te_int = c_te_int.data();
  double* __restrict__ b_tek0 = c_tek0.data();
  double* __restrict__ b_qtot = c_qtot.data();
  double* __restrict__ b_rne = c_root_ne.data();
  double* __restrict__ b_qeni = c_qeni.data();
  double* __restrict__ b_qea = c_qe_arg.data();
  double* __restrict__ b_qel = c_qe_log.data();
  double* __restrict__ b_qee = c_qe_exp.data();
  double* __restrict__ b_e1a = c_e1_arg.data();
  double* __restrict__ b_e1v = c_e1_val.data();
  double* __restrict__ b_e2a = c_e2_arg.data();
  double* __restrict__ b_e2v = c_e2_val.data();
  double* __restrict__ b_tepow = c_te_pow.data();

  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      const std::size_t col_off = static_cast<std::size_t>(nlev) * (i - lon0);
      const double rlatm = magnetic.rlatm(i, lat);
      const double absrl = std::abs(rlatm);
      double a;
      if (absrl >= pi / 4.5) {
        a = 1.0;
      } else if (absrl <= pi / 18.0) {
        a = 0.0;
      } else {
        a = 0.5 * (1.0 + std::cos(absrl * 6.0 - pi * 4.0 / 3.0));
      }
      double fed = -9.0e7 * f107te * a;
      double fen = fed / 2.0;
      const double qteaur = work->qteaur(i, lat);
      if (qteaur != 0.0) {
        fed += qteaur;
        fen += qteaur;
      }
      const double chi = work->chi(i, lat);
      double fe = (chi - 0.5 * pi >= 0.0) ? fen : fed;
      if ((chi * rtd - 80.0) * (chi * rtd - 100.0) >= 0.0) {
        fe = fe * evergs;
      } else {
        fe = (0.5 * (fed + fen) +
              0.5 * (fed - fen) * std::cos(pi * (chi * rtd - 80.0) / 20.0)) *
             evergs;
      }
      if (absrl - pi / 3.0 >= 0.0) {
        fe = fe + kFpolar * evergs;
      }
      const double dipmag = magnetic.dipmag(i, lat);
      double sdm = (std::abs(dipmag) >= dipmin)
                       ? std::sin(dipmag) * std::sin(dipmag)
                       : std::sin(dipmin) * std::sin(dipmin);
      if (sdm < 0.10) {
        sdm = 0.10;
      }

      const double* __restrict__ p_te =
          input.te.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_ti =
          input.ti.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_tn =
          input.tn.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_o2 =
          input.o2.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_o1 =
          input.o1.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_he =
          input.he.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_n2 =
          input.n2.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_xni =
          input.xnmbari.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_xnm =
          input.xnmbar.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_ne =
          input.ne.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_scht =
          input.scht.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_schti =
          input.schti.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_op =
          input.op.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_o2p =
          input.o2p.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_np =
          input.nplus.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_n2p =
          input.n2p.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_nop =
          input.nop.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_qo2p =
          work->qo2p.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_qop =
          work->qop.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_qn2p =
          work->qn2p.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_qnop =
          work->qnop.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_qnp =
          work->qnp.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_qop2d =
          work->qop2d.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_qop2p =
          work->qop2p.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_q1 =
          config.et ? input.q1.ColumnK(lev0, lev1, i, lat).data() : nullptr;
      const double* __restrict__ p_q2 =
          config.et ? input.q2.ColumnK(lev0, lev1, i, lat).data() : nullptr;
      double* __restrict__ p_qtotal =
          work->qtotal.ColumnK(lev0, lev1, i, lat).data();

      double* __restrict__ col_p = p.data() + col_off;
      double* __restrict__ col_q = q.data() + col_off;
      double* __restrict__ col_r = r.data() + col_off;
      double* __restrict__ col_rhs = rhs.data() + col_off;
      double* __restrict__ col_lei = loss_ei.data() + col_off;
      double* __restrict__ col_lin = loss_in.data() + col_off;

      // 1) Interface interpolation + electron thermal conductivity tek0 (settei.F:214-285).
      const double tlbc_v = work->tlbc(i, lat);
      {
        const double o2_0 = p_o2[0];
        const double o1_0 = p_o1[0];
        const double he_0 = p_he[0];
        const double te0 = std::max(1.5 * p_te[0] - 0.5 * p_te[1], tlbc_v);
        b_te_int[0] = te0;
        const double o2i = 0.5 * (bnd.fb[0] + (bnd.b[0][0] + 1.0) * o2_0 +
                                  bnd.b[0][1] * o1_0 + bnd.b[0][2] * he_0);
        const double o1i =
            0.5 * (bnd.fb[1] + bnd.b[1][0] * o2_0 + (bnd.b[1][1] + 1.0) * o1_0 +
                   bnd.b[1][2] * he_0);
        const double hei =
            0.5 * (bnd.fb[2] + bnd.b[2][0] * o2_0 + bnd.b[2][1] * o1_0 +
                   (bnd.b[2][2] + 1.0) * he_0);
        const double n2i = std::max(1.0 - o2i - o1i - hei, 0.0);
        const double xni = p_xni[0];
        const double o2n0 = xni * o2i * ri_o2;
        const double o1n0 = xni * o1i * ri_o1;
        const double hen0 = xni * hei * ri_he;
        const double n2n0 = xni * n2i * ri_n2;
        const double rte0 = std::sqrt(te0);
        const double bracket = (2.20e-16 + 7.92e-18 * rte0) * o2n0 +
                               1.10e-16 * (1.0 + 5.7e-4 * te0) * o1n0 +
                               5.60e-16 * hen0 +
                               (2.82e-17 - 3.41e-21 * te0) * rte0 * n2n0;
        b_tek0[0] =
            7.5e5 / (1.0 + 3.22e4 * te0 * te0 / p_ne[0] * bracket) * evergs;
      }
#pragma GCC ivdep
      for (int k = 1; k < n; ++k) {
        const double tei = 0.5 * (p_te[k] + p_te[k - 1]);
        b_te_int[k] = tei;
        const double xni = p_xni[k];
        const double o2nk = xni * 0.5 * (p_o2[k] + p_o2[k - 1]) * ri_o2;
        const double o1nk = xni * 0.5 * (p_o1[k] + p_o1[k - 1]) * ri_o1;
        const double henk = xni * 0.5 * (p_he[k] + p_he[k - 1]) * ri_he;
        const double n2nk = xni * 0.5 * (p_n2[k] + p_n2[k - 1]) * ri_n2;
        const double rtek = std::sqrt(tei);
        const double bracket = (2.20e-16 + 7.92e-18 * rtek) * o2nk +
                               1.10e-16 * (1.0 + 5.7e-4 * tei) * o1nk +
                               5.60e-16 * henk +
                               (2.82e-17 - 3.41e-21 * tei) * rtek * n2nk;
        b_tek0[k] =
            7.5e5 / (1.0 + 3.22e4 * tei * tei / p_ne[k] * bracket) * evergs;
      }
      {
        const double tet = 1.5 * p_te[n - 1] - 0.5 * p_te[n - 2];
        b_te_int[n] = tet;
        const double xni = p_xni[n];
        const double o2nt = xni * 0.5 * (p_o2[n] + p_o2[n - 1]) * ri_o2;
        const double o1nt = xni * 0.5 * (p_o1[n] + p_o1[n - 1]) * ri_o1;
        const double hent = xni * 0.5 * (p_he[n] + p_he[n - 1]) * ri_he;
        const double n2nt = xni * 0.5 * (p_n2[n] + p_n2[n - 1]) * ri_n2;
        const double rtet = std::sqrt(tet);
        const double bracket = (2.20e-16 + 7.92e-18 * rtet) * o2nt +
                               1.10e-16 * (1.0 + 5.7e-4 * tet) * o1nt +
                               5.60e-16 * hent +
                               (2.82e-17 - 3.41e-21 * tet) * rtet * n2nt;
        b_tek0[n] =
            7.5e5 / (1.0 + 3.22e4 * tet * tet / p_ne[n] * bracket) * evergs;
      }

      // 2) Initial tridiagonal terms, total ionization rate qtot, root_ne, and batched transcendental inputs.
      const double pc_fac = sdm * inv_dz2;
#pragma GCC ivdep
      for (int k = 0; k <= n; ++k) {
        double sum = p_qo2p[k] + p_qop[k] + p_qn2p[k] + p_qnop[k] + p_qnp[k] +
                     p_qop2d[k] + p_qop2p[k];
        if (sum < 1.0e-20) sum = 1.0e-20;
        b_qtot[k] = sum;
      }
#pragma GCC ivdep
      for (int k = 0; k < n; ++k) {
        const double pc = pc_fac / p_scht[k];
        const double pk = pc * b_tek0[k] / p_schti[k];
        const double rk = pc * b_tek0[k + 1] / p_schti[k + 1];
        col_p[k] = pk;
        col_r[k] = rk;
        col_q[k] = -(pk + rk);
        col_rhs[k] = 0.0;
        b_qtot[k] = std::sqrt(b_qtot[k] * b_qtot[k + 1]);
        double prod = p_ne[k] * p_ne[k + 1];
        if (prod < 1.0e4) prod = 1.0e4;
        const double rne = std::sqrt(prod);
        b_rne[k] = rne;
        const double xnm = p_xnm[k];
        const double o2n = xnm * p_o2[k] * ri_o2;
        const double o1n = xnm * p_o1[k] * ri_o1;
        const double n2n = xnm * p_n2[k] * ri_n2;
        b_qea[k] = rne / (o2n + n2n +
                          (config.electron_heating == 6 ? o1n : 0.1 * o1n));
        const double te = p_te[k];
        const double tn = p_tn[k];
        b_e1a[k] = (te > 2000.0)
                       ? (-17620.0 / te)
                       : ((te >= 1000.0) ? (-4605.2 / te) : (-3352.6 / te));
        b_e2a[k] = (std::abs(te - tn) < kDel)
                       ? 0.0
                       : (-3200.0 * (te - tn) / (te * tn));
      }
      b_qtot[n] = 0.0;
      {
        const double tn35 = tlbc_v * tlbc_v * tlbc_v * std::sqrt(tlbc_v);
        col_q[0] -= col_p[0];
        col_rhs[0] -= 2.0 * col_p[0] * tn35;
        col_p[0] = 0.0;
        col_q[n - 1] += col_r[n - 1];
        col_rhs[n - 1] += col_r[n - 1] * dz * 3.5 * p_schti[n] * fe / b_tek0[n];
        col_r[n - 1] = 0.0;
      }

      // 3) AVX2 batched computation of log(b_qea), exp(poly), exp(b_e1a), exp(b_e2a).
      int kv = 0;
      for (; kv + 4 <= n; kv += 4) {
        Log4(b_qea + kv, b_qel + kv);
      }
      for (; kv < n; ++kv) {
        b_qel[kv] = std::log(b_qea[kv]);
      }
      if (config.electron_heating == 6) {
#pragma GCC ivdep
        for (int k = 0; k < n; ++k) {
          const double x = b_qel[k];
          b_qee[k] =
              (((((-1.249e-5 * x - 5.755e-4) * x - 9.346e-3) * x - 5.900e-2) *
                    x -
                4.392e-2) *
                   x +
               1.056) *
                  x +
              5.342;
        }
      } else {
#pragma GCC ivdep
        for (int k = 0; k < n; ++k) {
          const double x = b_qel[k];
          b_qee[k] = -(
              (((0.001996 * x + 0.08034) * x + 1.166) * x + 6.941) * x + 12.75);
        }
      }
      kv = 0;
      for (; kv + 4 <= n; kv += 4) {
        Exp4(b_qee + kv, b_qee + kv);
        Exp4(b_e1a + kv, b_e1v + kv);
        Exp4(b_e2a + kv, b_e2v + kv);
      }
      for (; kv < n; ++kv) {
        b_qee[kv] = std::exp(b_qee[kv]);
        b_e1v[kv] = std::exp(b_e1a[kv]);
        b_e2v[kv] = std::exp(b_e2a[kv]);
      }

      // 4) Fused DO 20 + DO 500 + DO 24 (whole-column L1 register calculation, zero 2D scratch arrays).
      const double c_ei_const = 3.2e-8 * 15.0 * evergs * rmass_o1;
      const double c_in_const = 1.0e-14 * evergs;
#pragma GCC ivdep
      for (int k = 0; k < n; ++k) {
        const double xnm = p_xnm[k];
        const double o2n = xnm * p_o2[k] * ri_o2;
        const double o1n = xnm * p_o1[k] * ri_o1;
        const double hen = xnm * p_he[k] * ri_he;
        const double n2n = xnm * p_n2[k] * ri_n2;

        double rhs_k = col_rhs[k] - b_qee[k] * b_qtot[k] * evergs;
        if (config.et) {
          rhs_k -= (p_q1[k] + p_q2[k]) * 10.0;
        }

        const double te = p_te[k];
        const double tn = p_tn[k];
        const double ti = p_ti[k];
        const double rte = std::sqrt(te);
        const double coll_en2v =
            (te > 2000.0)
                ? (2.53e-6 * rte * b_e1v[k])
                : ((te >= 1000.0) ? (2.0e-7 * b_e1v[k]) : (5.71e-8 * b_e1v[k]));
        const double loss_en2v_local = (std::abs(te - tn) < kDel)
                                           ? (3200.0 / (tn * tn))
                                           : ((1.0 - b_e2v[k]) / (te - tn));
        const double loss_en2v_k = 1.3e-4 * loss_en2v_local * coll_en2v;

        const double loss_eo2 = o2n * (1.21e-18 * (1.0 + 3.6e-2 * rte) * rte +
                                       6.9e-14 / rte + 3.125e-21 * te * te);
        const double loss_eo1 =
            o1n * (7.9e-19 * (1.0 + 5.7e-4 * te) * rte +
                   3.4e-12 * (1.0 - 7.0e-5 * te) / tn * (150.0 / te + 0.4));
        const double loss_ehe = hen * 2.46e-17 * rte;
        const double loss_en2 = n2n * (1.77e-19 * (1.0 - 1.21e-4 * te) * te +
                                       2.9e-14 / rte + loss_en2v_k);
        double loss_en_sum = loss_eo2 + loss_eo1 + loss_ehe + loss_en2;
        if (config.et && te > 500.0 && p_q2[k] > 0.0) {
          loss_en_sum *= std::exp(-7.54e-4 * (te - 500.0));
        }
        const double rne = b_rne[k];
        const double loss_en = loss_en_sum * rne * evergs;

        const double op = p_op[k];
        const double o2p = p_o2p[k];
        const double nplus = p_np[k];
        const double n2p = p_n2p[k];
        const double nop = p_nop[k];
        const double lei = c_ei_const * rne / (rte * te) *
                           (op * ri_o1 + o2p * ri_o2 + nplus * ri_n4s +
                            n2p * ri_n2 + nop * ri_no);
        col_lei[k] = lei;

        const double root_tn = std::sqrt(2.0 * tn);
        col_lin[k] =
            c_in_const *
            (op * (5.8 * o2n + 0.21 * o1n * root_tn + 2.8 * hen + 6.6 * n2n) +
             o2p *
                 (0.14 * o2n * root_tn + 4.36 * o1n + 1.63 * hen + 5.81 * n2n) +
             nplus * (5.84 * o2n + 5.84 * o1n + 3.05 * hen + 6.56 * n2n) +
             n2p *
                 (5.54 * o2n + 4.65 * o1n + 1.82 * hen + 0.27 * n2n * root_tn) +
             nop * (5.45 * o2n + 4.5 * o1n + 1.72 * hen + 5.92 * n2n));

        col_q[k] -= (loss_en + lei) / (te * te * rte);
        col_rhs[k] = rhs_k - loss_en * tn - lei * ti;

        const double qei = (te - ti >= 0.0) ? lei * (te - ti) : 0.0;
        b_qeni[k] = (loss_en * (te - tn) + qei) * avo / xnm;
      }

      // 5) DO 27: accumulate q_eni into qtotal and pre-fill te_out (to preserve periodic columns).
#pragma GCC ivdep
      for (int k = 0; k < n - 1; ++k) {
        p_qtotal[k + 1] += 0.5 * (b_qeni[k] + b_qeni[k + 1]);
      }
      p_qtotal[0] += 1.5 * b_qeni[0] - 0.5 * b_qeni[1];
      p_qtotal[n] += 1.5 * b_qeni[n - 1] - 0.5 * b_qeni[n - 2];

      std::memcpy(te_out.data() + col_off,
                  state->te.ColumnK(lev0, lev1, i, lat, output_level).data(),
                  static_cast<std::size_t>(n) * sizeof(double));
    }

    SolveTridiagonal(p, q, r, rhs, te_out, lev0, lev1, lev0, lev1 - 1, lon0,
                     lon1, lon_max);

    // 6) Te = Te^(2/7) batched AVX2 PowC4 + clamping + fused ion temperature Ti writeback.
    for (int i = lon0; i <= lon1; ++i) {
      const std::size_t col_off = static_cast<std::size_t>(nlev) * (i - lon0);
      const double* __restrict__ col_te_in = te_out.data() + col_off;
      const double* __restrict__ col_lei = loss_ei.data() + col_off;
      const double* __restrict__ col_lin = loss_in.data() + col_off;
      const double* __restrict__ p_tn =
          input.tn.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_xnm =
          input.xnmbar.ColumnK(lev0, lev1, i, lat, time_level).data();
      const double* __restrict__ p_qji =
          work->qji_ti.ColumnK(lev0, lev1, i, lat).data();
      double* __restrict__ d_te =
          state->te.ColumnK(lev0, lev1, i, lat, output_level).data();
      double* __restrict__ d_ti =
          state->ti.ColumnK(lev0, lev1, i, lat, output_level).data();

      int kv = 0;
      for (; kv + 4 <= n; kv += 4) {
        PowC4(col_te_in + kv, 2.0 / 7.0, b_tepow + kv);
      }
      for (; kv < n; ++kv) {
        b_tepow[kv] = std::pow(col_te_in[kv], 2.0 / 7.0);
      }
#pragma GCC ivdep
      for (int k = 0; k < n; ++k) {
        const double tn = p_tn[k];
        double te = b_tepow[k];
        if (te < tn) te = tn;
        if (te > config.te_cap) te = config.te_cap;
        d_te[k] = te;
        double ti = (p_qji[k] * (p_xnm[k] * inv_avo) + col_lei[k] * te +
                     col_lin[k] * tn) /
                    (col_lei[k] + col_lin[k]);
        if (ti < tn) ti = tn;
        if (ti > config.ti_cap) ti = config.ti_cap;
        d_ti[k] = ti;
      }
      d_te[n] = kSpval;
      d_ti[n] = kSpval;
    }
  }
}

}  // namespace tiegcm
