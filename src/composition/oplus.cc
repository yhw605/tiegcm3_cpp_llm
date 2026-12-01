#include "oplus.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <utility>

#include "chemrates.h"
#include "diag_halo.h"
#include "phase_timing.h"
#include "ringfilter.h"
#include "tridiagonal.h"
#include "vmath.h"

namespace tiegcm {

// `iterate` is the largest block on the dynamics side (0.416 s/step at np1
// across 10 substeps; ~0.18 s/step at np16). Split it so we can see whether
// the passes, four bdotdh calls, two halo exchanges, or tridiagonal solves dominate.
PhaseProbe g_iter_probe("iterate", {"pass1", "bdotdh", "scale", "halo", "diff",
                                    "explicit", "trsolv"});

namespace {

// Proton mass from oplus.F:22 (g).
constexpr double kMp = 1.6726e-24;

// O+ vertical flux from oplus.F:241-242: +2e8 dayside, -2e8 cm^-2 s^-1
// nightside. The source also has ppolar = 0. (oplus.F:243), making
// `opflux = opflux + ppolar` an identity operation, so it is omitted here;
// anyone changing it will see this comment first.
constexpr double kPhiDay = 2.0e8;
constexpr double kPhiNight = -2.0e8;

// Day/night solar zenith angle transition band from oplus.F:287-289 (deg).
constexpr double kChiNightDeg = 100.0;
constexpr double kChiDayDeg = 80.0;

// O+-neutral collision frequency coefficients from oplus.F:366-371
// (vni = 1e-10 * sum(coeff * n), with the O term also carrying
// sqrt(tr) * (1 - 0.064 * log10(tr))^2 and colfac).
constexpr double kVniScale = 1.0e-10;
constexpr double kVniO2 = 6.64;
constexpr double kVniHe = 1.32;
constexpr double kVniN2 = 6.82;
constexpr double kVniO1 = 0.367;
constexpr double kVniO1Log = 0.064;

// Fa = 353*k_B*diffj*sin(I)/(367*m_p*xnmbar) from oplus.F:1153-1154.
constexpr double kFaNumerator = 353.0;
constexpr double kFaDenominator = 367.0;

// In Fortran oplus, lev0/lev1 are always 1, nlevp1 (dynamics.F:351), and all six
// subroutines traverse the entire vertical column, so they are not passed as args.
int LevLast(const Grid& grid) { return grid.Nlevp1(); }

// Top-level linear extrapolation matching the `2*f(lev1-1)-f(lev1-2)` pattern
// at oplus.F:413/355-356/528-539/928; factored into a function so all 17
// extrapolations read as the same operation.
[[nodiscard]] double Extrapolate(double above, double two_above) {
  return 2.0 * above - two_above;
}

Field<3> Volume(const Grid& grid, int lon0, int lon1, int lat0, int lat1) {
  return Field<3>({1, lon0 - 2, lat0 - 2}, {LevLast(grid), lon1 + 2, lat1 + 2});
}

Field<3> Box(const Grid& grid, int lon0, int lon1, int lat0, int lat1) {
  return Field<3>({1, lon0, lat0}, {LevLast(grid), lon1, lat1});
}

}  // namespace

OplusScratch::OplusScratch(const Grid& grid, int lon0_in, int lon1_in,
                           int lat0_in, int lat1_in)
    : nlevp1(grid.Nlevp1()),
      lon0(lon0_in),
      lon1(lon1_in),
      lat0(lat0_in),
      lat1(lat1_in),
      dvb(lon0_in, lon1_in, lat0_in, lat1_in),
      ubcrhs(lon0_in, lon1_in, lat0_in, lat1_in),
      lbcrhs(lon0_in, lon1_in, lat0_in, lat1_in),
      opflux(lon0_in, lon1_in, lat0_in, lat1_in),
      tp(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      dj(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      bdotu(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      op_prod(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      op_loss(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      p_coeff(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      djbz(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      o2_cm3(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      o1_cm3(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      n2_cm3(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      n2d_cm3(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      bdotdh_djbz(Box(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      op_sub(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      optm1_sub(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      opout_sub(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      optm1out_sub(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      optm1_smooth(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      dtpopdz(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      diffj(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      diffexp(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      vdotn_h(Volume(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      tri_inv_w1(Box(grid, lon0_in, lon1_in, lat0_in, lat1_in)),
      tri_w2(Box(grid, lon0_in, lon1_in, lat0_in, lat1_in)) {}

void OplusScratch::EnsureIterFields() {
  if (iter_ready) return;
  auto make_vol = [&]() {
    return Field<3>({1, lon0 - 2, lat0 - 2}, {nlevp1, lon1 + 2, lat1 + 2});
  };
  tpop = make_vol();
  bvel = make_vol();
  bdotdh_opj = make_vol();
  iter_ready = true;
}

void OplusScratch::EnsureDiag() {
  EnsureIterFields();
  if (diag_ready) return;
  auto make_vol = [&]() {
    return Field<3>({1, lon0 - 2, lat0 - 2}, {nlevp1, lon1 + 2, lat1 + 2});
  };
  auto make_box = [&]() {
    return Field<3>({1, lon0, lat0}, {nlevp1, lon1, lat1});
  };
  diffp = make_vol();
  diffq = make_vol();
  diffr = make_vol();
  driftp = make_vol();
  driftq = make_vol();
  driftr = make_vol();
  windp = make_vol();
  windq = make_vol();
  windr = make_vol();
  q_coeff = make_vol();
  r_coeff = make_vol();
  tr = make_vol();
  vni = make_vol();
  he_cm3 = make_vol();
  hdz = make_box();
  hdzi = make_box();
  tp1 = make_box();
  djint = make_box();
  tphdz1 = make_box();
  tphdz0 = make_box();
  bdotdh_djbz2 = make_box();
  divbz = make_box();
  hdzmbz = make_box();
  hdzpbz = make_box();
  djint_tphdz0 = make_box();
  djint_tphdz1 = make_box();
  djint_tphdz0_1 = make_box();
  djint_tphdz1_1 = make_box();
  bdotu_m1 = make_box();
  bdotu_p1 = make_box();
  wii = make_box();
  optm1_smooth1 = make_vol();
  opb = make_vol();
  bdotdh_bvel = make_vol();
  bdotdh_op = make_box();
  bdotdh_diff = make_box();
  explicit_rhs = make_box();
  diag_ready = true;
}

OplusMagnetic::OplusMagnetic(const Grid& grid)
    : bx(1, grid.Nlonp4(), -1, grid.Nlat() + 2),
      by(1, grid.Nlonp4(), -1, grid.Nlat() + 2),
      bz(1, grid.Nlonp4(), -1, grid.Nlat() + 2),
      bmod2(1, grid.Nlonp4(), -1, grid.Nlat() + 2),
      rlatm(1, grid.Nlonp4(), 1, grid.Nlat()),
      rlonm(1, grid.Nlonp4(), 1, grid.Nlat()),
      dipmag(1, grid.Nlonp4(), 1, grid.Nlat()),
      sndec(1, grid.Nlonp4(), 1, grid.Nlat()),
      csdec(1, grid.Nlonp4(), 1, grid.Nlat()) {}

void Bdotdh(const OplusEnvironment& env, const OplusMagnetic& magnetic,
            const Field<3>& phij, Field<3>* ans, double scale) {
  const int lev1 = LevLast(env.grid);
  const int lon0 = env.domain.Lon0(), lon1 = env.domain.Lon1();
  const int lat0 = env.domain.Lat0(), lat1 = env.domain.Lat1();
  const double dlamda = env.constants.Dlamda();
  const double dphi = env.constants.Dphi();
  const double re = env.constants.Re();
  // Both longitude and latitude halos of phij must be populated (per comment at
  // oplus.F:1087-1089: boundary columns i+/-1 must be filled before calling).
  // Output interior bounds are guaranteed by `ans`'s own shape.
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      const double cs_lat = env.constants.Cs(lat);
      const double bx = magnetic.bx(i, lat);
      const double by = magnetic.by(i, lat);
      // Contiguous k-columns: address computed once, unit stride visible at -O3.
      // Formula matches element-wise form verbatim. The five columns belong to
      // two separate Fields with independent storage, so __restrict__ tells the
      // compiler that writing `out` cannot alias `phij_*` (guaranteed by
      // independent Field storage).
      const std::span<const double> phij_p = phij.ColumnK(1, lev1, i + 1, lat);
      const std::span<const double> phij_m = phij.ColumnK(1, lev1, i - 1, lat);
      const std::span<const double> phij_n = phij.ColumnK(1, lev1, i, lat + 1);
      const std::span<const double> phij_s = phij.ColumnK(1, lev1, i, lat - 1);
      const std::span<double> out = ans->ColumnK(1, lev1, i, lat);
      const double* __restrict__ pp = phij_p.data();
      const double* __restrict__ pm = phij_m.data();
      const double* __restrict__ pn = phij_n.data();
      const double* __restrict__ ps = phij_s.data();
      double* __restrict__ o = out.data();
#pragma GCC ivdep
      for (int k = 1; k <= lev1; ++k) {
        const std::size_t c = static_cast<std::size_t>(k - 1);
        const double dphidx = (pp[c] - pm[c]) / (2.0 * dlamda);
        const double dphidy = (pn[c] - ps[c]) / (2.0 * dphi);
        o[c] = scale * (bx * dphidx / cs_lat + by * dphidy) / re;
      }
    }
  }
}

namespace {

void PrepOplusCore(const OplusEnvironment& env, const OplusMagnetic& magnetic,
                   const ThermalWorkspace& work, OplusScratch* s, State* state,
                   bool keep_diag);

}  // namespace

void PrepOplus(const OplusEnvironment& env, const OplusMagnetic& magnetic,
               const ThermalWorkspace& work, OplusScratch* s, State* state) {
  s->EnsureDiag();
  PrepOplusCore(env, magnetic, work, s, state, true);
}

namespace {

void PrepOplusCore(const OplusEnvironment& env, const OplusMagnetic& magnetic,
                   const ThermalWorkspace& work, OplusScratch* s, State* state,
                   bool keep_diag) {
  const DerivedConstants& c = env.constants;
  const Grid& grid = env.grid;
  const int lev1 = LevLast(grid);
  const int lon0 = env.domain.Lon0(), lon1 = env.domain.Lon1();
  const int lat0 = env.domain.Lat0(), lat1 = env.domain.Lat1();
  const int nlonp4 = grid.Nlonp4();
  const int itp = state->itp;
  const double dz = c.Dz(), re = c.Re(), dlamda = c.Dlamda(), dphi = c.Dphi();
  const double pi = c.Pi(), dtr = c.Dtr();

  // ---- O+ vertical flux (oplus.F:277-301, originally sub opflux) ----
  // Magnetic latitude sets amplitude `a` (1 for |rlatm|>=pi/4.5, 0 for
  // <=pi/18, cosine ramp in between); solar zenith angle sets sign and
  // magnitude `phi`. `chi` is the module quantity left in workspace by Chapman
  // (chapman.F:71).
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      const double abs_rlatm = std::abs(magnetic.rlatm(i, lat));
      double a = 0.0;
      if (abs_rlatm >= pi / 4.5) {
        a = 1.0;
      } else if (abs_rlatm > pi / 18.0) {
        a = 0.5 * (1.0 - std::cos(abs_rlatm * 6.0 - pi / 3.0));
      }
      const double chi = work.chi(i, lat);
      double phi = 0.0;
      if (chi >= kChiNightDeg * dtr) {
        phi = kPhiNight;
      } else if (chi <= kChiDayDeg * dtr) {
        phi = kPhiDay;
      } else {
        phi = 0.5 * (kPhiDay + kPhiNight +
                     (kPhiDay - kPhiNight) * std::cos(chi * 9.0));
      }
      s->opflux(i, lat) = phi * a;
    }
  }

  // ---- divB (oplus.F:307-329) ----
  int lonbeg = lon0, lonend = lon1;
  if (lon0 == 1) {
    lonbeg = 3;
  }
  if (lon1 == nlonp4) {
    lonend = nlonp4 - 2;
  }
  s->dvb.Fill(0.0);
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lonbeg; i <= lonend; ++i) {
      const double dbxdx =
          (magnetic.bx(i + 1, lat) - magnetic.bx(i - 1, lat)) / (2.0 * dlamda);
      const double dbycdy = (c.Cs(lat + 1) * magnetic.by(i, lat + 1) -
                             c.Cs(lat - 1) * magnetic.by(i, lat - 1)) /
                            (2.0 * dphi);
      s->dvb(i, lat) =
          (dbxdx + dbycdy) / (re * c.Cs(lat)) + 2.0 * magnetic.bz(i, lat) / re;
    }
  }
  PeriodicLons2d(grid, env.domain, env.ntask_lon, lat0, lat1, &s->dvb);

  // ---- Plasma temperature, reduced temperature, number densities, collision frequencies, and ambipolar diffusion (oplus.F:336-402) ----
  const double rmassinv_o2 = c.RmassInvO2();
  const double rmassinv_o1 = c.RmassInvO1();
  const double rmassinv_he = c.RmassInvHe();
  const double rmassinv_n2 = c.RmassInvN2();
  const double rmassinv_n2d = c.RmassInvN2d();
  const double rmass_op = c.RmassOp();
  const double colfac = env.ionosphere.colfac;
  static thread_local std::vector<double> tr_buf, tr_log10;
  tr_buf.resize(static_cast<size_t>(lev1));
  tr_log10.resize(static_cast<size_t>(lev1));
  const double dj_const = c.Boltz() / (kMp * rmass_op);
  for (int lat = lat0 - 1; lat <= lat1 + 1; ++lat) {
    const bool in_lat = (lat >= lat0 && lat <= lat1);
    for (int i = lon0 - 1; i <= lon1 + 1; ++i) {
      const double* __restrict__ p_te =
          state->te.ColumnK(1, lev1, i, lat, itp).data();
      const double* __restrict__ p_ti =
          state->ti.ColumnK(1, lev1, i, lat, itp).data();
      const double* __restrict__ p_tn =
          state->tn.ColumnK(1, lev1, i, lat, itp).data();
      double* __restrict__ p_tp = s->tp.ColumnK(1, lev1, i, lat).data();
#pragma GCC ivdep
      for (int k = 0; k < lev1 - 1; ++k) {
        p_tp[k] = 0.5 * (p_te[k] + p_ti[k]);
      }
      if (!keep_diag) {
        const double* __restrict__ p_sc =
            state->scht.ColumnK(1, lev1, i, lat, itp).data();
        double* __restrict__ p_isc = s->dtpopdz.ColumnK(1, lev1, i, lat).data();
#pragma GCC ivdep
        for (int k = 0; k < lev1; ++k) {
          p_isc[k] = 1.0 / p_sc[k];
        }
      }
      p_tp[lev1 - 1] = Extrapolate(p_tp[lev1 - 2], p_tp[lev1 - 3]);
      if (grid.Zpint(lev1) > 7.5) {
        const double tmin_top = std::max(100.0, p_tn[lev1 - 2]);
        if (p_tp[lev1 - 1] < tmin_top) p_tp[lev1 - 1] = tmin_top;
      } else {
        if (p_tp[lev1 - 1] < 1.0) p_tp[lev1 - 1] = 1.0;
      }
      if (!in_lat || i < lon0 || i > lon1) {
        continue;
      }
      const double* __restrict__ p_xn =
          state->xnmbar.ColumnK(1, lev1, i, lat, itp).data();
      const double* __restrict__ p_o2 =
          state->o2.ColumnK(1, lev1, i, lat, itp).data();
      const double* __restrict__ p_o1 =
          state->o1.ColumnK(1, lev1, i, lat, itp).data();
      const double* __restrict__ p_he =
          state->he.ColumnK(1, lev1, i, lat, itp).data();
      const double* __restrict__ p_n2 =
          state->n2.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_n2d =
          state->n2d.ColumnK(1, lev1, i, lat, itp).data();
      double* __restrict__ p_tr =
          keep_diag ? s->tr.ColumnK(1, lev1, i, lat).data() : tr_buf.data();
      double* __restrict__ p_o2c = s->o2_cm3.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ p_o1c = s->o1_cm3.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ p_n2c = s->n2_cm3.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ p_n2dc = s->n2d_cm3.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ p_dj = s->dj.ColumnK(1, lev1, i, lat).data();

#pragma GCC ivdep
      for (int k = 0; k < lev1 - 1; ++k) {
        p_tr[k] = 0.5 * (p_tn[k] + p_ti[k]);
      }
      p_tr[lev1 - 1] = Extrapolate(p_tr[lev1 - 2], p_tr[lev1 - 3]);
      if (grid.Zpint(lev1) > 7.5) {
        const double tmin_top = std::max(100.0, p_tn[lev1 - 2]);
        if (p_tr[lev1 - 1] < tmin_top) p_tr[lev1 - 1] = tmin_top;
      } else {
        if (p_tr[lev1 - 1] < 1.0) p_tr[lev1 - 1] = 1.0;
      }
      int kl = 0;
      for (; kl + 4 <= lev1; kl += 4) {
        Log10_4(p_tr + kl, tr_log10.data() + kl);
      }
      for (; kl < lev1; ++kl) {
        tr_log10[static_cast<size_t>(kl)] = std::log10(p_tr[kl]);
      }
      const double* __restrict__ p_log = tr_log10.data();
      if (keep_diag) {
        double* __restrict__ p_hec = s->he_cm3.ColumnK(1, lev1, i, lat).data();
        double* __restrict__ p_vni = s->vni.ColumnK(1, lev1, i, lat).data();
#pragma GCC ivdep
        for (int k = 0; k < lev1; ++k) {
          const double xnmbar = p_xn[k];
          const double o2c = xnmbar * p_o2[k] * rmassinv_o2;
          const double o1c = xnmbar * p_o1[k] * rmassinv_o1;
          const double hec = xnmbar * p_he[k] * rmassinv_he;
          const double n2c = xnmbar * p_n2[k] * rmassinv_n2;
          const double n2dc = xnmbar * p_n2d[k] * rmassinv_n2d;
          p_o2c[k] = o2c;
          p_o1c[k] = o1c;
          p_hec[k] = hec;
          p_n2c[k] = n2c;
          p_n2dc[k] = n2dc;
          const double tr = p_tr[k];
          const double o1_branch = 1.0 - kVniO1Log * p_log[k];
          const double o1_term =
              kVniO1 * o1c * std::sqrt(tr) * o1_branch * o1_branch * colfac;
          const double vni = kVniScale * (kVniO2 * o2c + kVniHe * hec +
                                          kVniN2 * n2c + o1_term);
          p_vni[k] = vni;
          p_dj[k] = dj_const / vni;
        }
      } else {
#pragma GCC ivdep
        for (int k = 0; k < lev1; ++k) {
          const double xnmbar = p_xn[k];
          const double o2c = xnmbar * p_o2[k] * rmassinv_o2;
          const double o1c = xnmbar * p_o1[k] * rmassinv_o1;
          const double hec = xnmbar * p_he[k] * rmassinv_he;
          const double n2c = xnmbar * p_n2[k] * rmassinv_n2;
          const double n2dc = xnmbar * p_n2d[k] * rmassinv_n2d;
          p_o2c[k] = o2c;
          p_o1c[k] = o1c;
          p_n2c[k] = n2c;
          p_n2dc[k] = n2dc;
          const double tr = p_tr[k];
          const double o1_branch = 1.0 - kVniO1Log * p_log[k];
          const double o1_term =
              kVniO1 * o1c * std::sqrt(tr) * o1_branch * o1_branch * colfac;
          const double vni = kVniScale * (kVniO2 * o2c + kVniHe * hec +
                                          kVniN2 * n2c + o1_term);
          p_dj[k] = dj_const / vni;
        }
      }
    }
  }

  const IonosphereSpec& spec = env.ionosphere;
  if (grid.Zpint(lev1) > 7.5 && spec.opdiffcap == 0.0) {
    const double dj_auto_cap = 1.3e9 * (dlamda / (2.5 * dtr)) * (dz / 0.25);
    for (int lat = lat0; lat <= lat1; ++lat) {
      for (int i = lon0; i <= lon1; ++i) {
        double* __restrict__ p_dj = s->dj.ColumnK(1, lev1, i, lat).data();
        for (int k = 0; k < lev1; ++k) {
          if (p_dj[k] > dj_auto_cap) {
            p_dj[k] = dj_auto_cap;
          }
        }
      }
    }
  }

  if (spec.opdiffcap != 0.0 && spec.opdiffrate != 0.0 &&
      spec.opdifflev.has_value()) {
    for (int lat = lat0; lat <= lat1; ++lat) {
      for (int i = lon0; i <= lon1; ++i) {
        for (int k = 1; k <= lev1; ++k) {
          const double djmin =
              spec.opdiffcap /
              (1.0 +
               std::exp(spec.opdiffrate * (grid.Zpmid(k) - *spec.opdifflev)));
          if (s->dj(k, i, lat) > djmin) {
            s->dj(k, i, lat) = djmin;
          }
        }
      }
    }
  }

  // ---- B.U and D*Bz (oplus.F:404-419), plus two halo columns (421-441) ----
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      const double bx = magnetic.bx(i, lat);
      const double by = magnetic.by(i, lat);
      const double bz = magnetic.bz(i, lat);
      const double* __restrict__ p_un =
          state->un.ColumnK(1, lev1, i, lat, itp).data();
      const double* __restrict__ p_vn =
          state->vn.ColumnK(1, lev1, i, lat, itp).data();
      const double* __restrict__ p_scht =
          state->scht.ColumnK(1, lev1, i, lat, itp).data();
      const double* __restrict__ p_om =
          state->omega.ColumnK(1, lev1, i, lat, itp).data();
      const double* __restrict__ p_dj = s->dj.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ p_bu = s->bdotu.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ p_db = s->djbz.ColumnK(1, lev1, i, lat).data();
#pragma GCC ivdep
      for (int k = 0; k < lev1 - 1; ++k) {
        p_bu[k] = bx * p_un[k] + by * p_vn[k] +
                  p_scht[k] * bz * 0.5 * (p_om[k] + p_om[k + 1]);
      }
      p_bu[lev1 - 1] = Extrapolate(p_bu[lev1 - 2], p_bu[lev1 - 3]);
#pragma GCC ivdep
      for (int k = 0; k < lev1; ++k) {
        p_db[k] = p_dj[k] * bz;
      }
    }
  }
  ExchangePoleAndHalo3d(grid, env.domain, env.ntask_lon, env.ntask_lat,
                        {&s->bdotu, &s->djbz});

  Bdotdh(env, magnetic, s->djbz, &s->bdotdh_djbz, 1.0);

  // ---- Per-column coefficients, sources/sinks, and boundary conditions (oplus.F:445-635) ----
  // When keep_diag=false (main AdvanceOplus path), the 15 intermediate columns
  // stay in L1 local buffers, diff/drift/wind fuse directly into
  // p_coeff/q_coeff/r_coeff, and tridiagonal factorization runs in-place on the
  // same column, avoiding 25 3D-field DRAM round-trips and a separate
  // FactorTridiagonalOplus pass.
  const double gmr = c.Grav() * rmass_op / (2.0 * c.Gask());
  const double dt_coef = c.Dtx2inv() * env.nstep_sub;
  const int k2 = lev1 - 1;
  static thread_local std::vector<double> col_scratch;
  col_scratch.resize(static_cast<std::size_t>(lev1) * 17);
  double* const b_hdz = col_scratch.data() + 0 * lev1;
  double* const b_tp1 = col_scratch.data() + 1 * lev1;
  double* const b_m1 = col_scratch.data() + 2 * lev1;
  double* const b_p1 = col_scratch.data() + 3 * lev1;
  double* const b_hdzi = col_scratch.data() + 4 * lev1;
  double* const b_djint = col_scratch.data() + 5 * lev1;
  double* const b_wii = col_scratch.data() + 6 * lev1;
  double* const b_tphdz1 = col_scratch.data() + 7 * lev1;
  double* const b_tphdz0 = col_scratch.data() + 8 * lev1;
  double* const b_hdzmbz = col_scratch.data() + 9 * lev1;
  double* const b_hdzpbz = col_scratch.data() + 10 * lev1;
  double* const b_dj0 = col_scratch.data() + 11 * lev1;
  double* const b_dj1 = col_scratch.data() + 12 * lev1;
  double* const b_dj0_1 = col_scratch.data() + 13 * lev1;
  double* const b_dj1_1 = col_scratch.data() + 14 * lev1;
  double* const b_q = col_scratch.data() + 15 * lev1;
  double* const b_r = col_scratch.data() + 16 * lev1;

  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      const double bz = magnetic.bz(i, lat);
      const double dvb = s->dvb(i, lat);
      const double* __restrict__ p_scht =
          state->scht.ColumnK(1, lev1, i, lat, itp).data();
      const double* __restrict__ p_tp = s->tp.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_bdotu =
          s->bdotu.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_dj = s->dj.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_wi =
          state->wi.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_bdotdh =
          s->bdotdh_djbz.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_djbz =
          s->djbz.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_ne =
          state->ne.ColumnK(1, lev1, i, lat, itp).data();
      const double* __restrict__ p_rk19 =
          work.rk19.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_rk20 =
          work.rk20.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_rk25 =
          work.rk25.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_rk1 =
          work.rk1.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_rk2 =
          work.rk2.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_qop2p =
          work.qop2p.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_qop2d =
          work.qop2d.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_qop =
          work.qop.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_n2 =
          s->n2_cm3.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_o1 =
          s->o1_cm3.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_o2 =
          s->o2_cm3.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_n2d =
          s->n2d_cm3.ColumnK(1, lev1, i, lat).data();

      double* __restrict__ p_hdz =
          keep_diag ? s->hdz.ColumnK(1, lev1, i, lat).data() : b_hdz;
      double* __restrict__ p_tp1 =
          keep_diag ? s->tp1.ColumnK(1, lev1, i, lat).data() : b_tp1;
      double* __restrict__ p_m1 =
          keep_diag ? s->bdotu_m1.ColumnK(1, lev1, i, lat).data() : b_m1;
      double* __restrict__ p_p1 =
          keep_diag ? s->bdotu_p1.ColumnK(1, lev1, i, lat).data() : b_p1;
      double* __restrict__ p_hdzi =
          keep_diag ? s->hdzi.ColumnK(1, lev1, i, lat).data() : b_hdzi;
      double* __restrict__ p_djint =
          keep_diag ? s->djint.ColumnK(1, lev1, i, lat).data() : b_djint;
      double* __restrict__ p_wii =
          keep_diag ? s->wii.ColumnK(1, lev1, i, lat).data() : b_wii;
      double* __restrict__ p_tphdz1 =
          keep_diag ? s->tphdz1.ColumnK(1, lev1, i, lat).data() : b_tphdz1;
      double* __restrict__ p_tphdz0 =
          keep_diag ? s->tphdz0.ColumnK(1, lev1, i, lat).data() : b_tphdz0;
      double* __restrict__ p_hdzmbz =
          keep_diag ? s->hdzmbz.ColumnK(1, lev1, i, lat).data() : b_hdzmbz;
      double* __restrict__ p_hdzpbz =
          keep_diag ? s->hdzpbz.ColumnK(1, lev1, i, lat).data() : b_hdzpbz;
      double* __restrict__ p_dj0 =
          keep_diag ? s->djint_tphdz0.ColumnK(1, lev1, i, lat).data() : b_dj0;
      double* __restrict__ p_dj1 =
          keep_diag ? s->djint_tphdz1.ColumnK(1, lev1, i, lat).data() : b_dj1;
      double* __restrict__ p_dj0_1 =
          keep_diag ? s->djint_tphdz0_1.ColumnK(1, lev1, i, lat).data()
                    : b_dj0_1;
      double* __restrict__ p_dj1_1 =
          keep_diag ? s->djint_tphdz1_1.ColumnK(1, lev1, i, lat).data()
                    : b_dj1_1;
      double* __restrict__ p_xiop2p =
          state->xiop2p.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ p_xiop2d =
          state->xiop2d.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ p_prod = s->op_prod.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ p_loss = s->op_loss.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ p_p = s->p_coeff.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ p_q =
          keep_diag ? s->q_coeff.ColumnK(1, lev1, i, lat).data() : b_q;
      double* __restrict__ p_r =
          keep_diag ? s->r_coeff.ColumnK(1, lev1, i, lat).data() : b_r;

#pragma GCC ivdep
      for (int k = 0; k < lev1; ++k) {
        p_hdz[k] = 1.0 / (p_scht[k] * dz);
      }
#pragma GCC ivdep
      for (int k = 1; k <= lev1 - 1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - 1);
        p_tp1[n + 1] = p_tp[n];
        p_m1[n + 1] = p_bdotu[n];
        p_p1[n] = p_bdotu[n + 1];
        p_hdzi[n + 1] = 0.5 * (p_hdz[n] + p_hdz[n + 1]);
        p_djint[n + 1] = 0.5 * (p_dj[n] + p_dj[n + 1]);
        p_wii[n] = 0.5 * (p_wi[n] + p_wi[n + 1]);
      }
      p_tp1[0] = 2.0 * p_tp[0] - p_tp[1];
      p_m1[0] = 2.0 * p_bdotu[0] - p_bdotu[1];
      p_p1[lev1 - 1] = Extrapolate(p_bdotu[lev1 - 1], p_bdotu[lev1 - 2]);
      p_hdzi[0] = 1.5 * p_hdz[0] - 0.5 * p_hdz[1];
      p_djint[0] = 1.5 * p_dj[0] - 0.5 * p_dj[1];
      p_wii[lev1 - 1] = 1.5 * p_wi[lev1 - 1] - 0.5 * p_wi[lev1 - 2];

#pragma GCC ivdep
      for (int k = 1; k <= lev1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - 1);
        const double t1 = 2.0 * p_tp[n] * p_hdzi[n] + gmr;
        const double t0 = 2.0 * p_tp1[n] * p_hdzi[n] - gmr;
        const double djbz2 = p_bdotdh[n] / p_djbz[n];
        const double divbz = (dvb + djbz2) / bz;
        p_tphdz1[n] = t1;
        p_tphdz0[n] = t0;
        p_hdzmbz[n] = (p_hdz[n] - 0.5 * divbz) * bz * bz;
        p_hdzpbz[n] = (p_hdz[n] + 0.5 * divbz) * bz * bz;
        p_dj0[n] = p_djint[n] * t0;
        p_dj1[n] = p_djint[n] * t1;
      }

#pragma GCC ivdep
      for (int k = 1; k <= lev1 - 1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - 1);
        p_dj0_1[n] = p_dj0[n + 1];
        p_dj1_1[n] = p_dj1[n + 1];
        const double ne = p_ne[n];
        const double rk19 = p_rk19[n];
        const double rk20 = p_rk20[n];
        const double rk25 = p_rk25[n];
        const double n2 = p_n2[n];
        const double o1 = p_o1[n];
        const double o2 = p_o2[n];
        const double xiop2p = 0.5 * (p_qop2p[n] + p_qop2p[n + 1]) /
                              ((kRk16 + kRk17) * n2 + kRk18 * o1 +
                               (rk19 + rk20) * ne + kRk21 + kRk22);
        p_xiop2p[n] = xiop2p;
        const double xiop2d =
            (0.5 * (p_qop2d[n] + p_qop2d[n + 1]) + rk20 * xiop2p * ne +
             kRk22 * xiop2p) /
            (kRk23 * n2 + kRk24 * o1 + rk25 * ne + kRk26 * o2 + kRk27);
        p_xiop2d[n] = xiop2d;
        p_prod[n] = 0.5 * (p_qop[n] + p_qop[n + 1]) + kRk18 * xiop2p * o1 +
                    rk19 * xiop2p * ne + kRk21 * xiop2p + kRk24 * xiop2d * o1 +
                    rk25 * xiop2d * ne + kRk27 * xiop2d;
        p_loss[n] = p_rk1[n] * o2 + p_rk2[n] * n2 + kRk10 * p_n2d[n];
      }
      p_dj0_1[lev1 - 1] = 2.0 * p_dj0[lev1 - 1] - p_dj0[lev1 - 2];
      p_dj1_1[lev1 - 1] = 2.0 * p_dj1[lev1 - 1] - p_dj1[lev1 - 2];
      p_xiop2p[lev1 - 1] = Extrapolate(p_xiop2p[lev1 - 2], p_xiop2p[lev1 - 3]);
      p_xiop2d[lev1 - 1] = Extrapolate(p_xiop2d[lev1 - 2], p_xiop2d[lev1 - 3]);
      p_prod[lev1 - 1] = Extrapolate(p_prod[lev1 - 2], p_prod[lev1 - 3]);
      p_loss[lev1 - 1] = Extrapolate(p_loss[lev1 - 2], p_loss[lev1 - 3]);

      if (keep_diag) {
        double* __restrict__ p_diffp = s->diffp.ColumnK(1, lev1, i, lat).data();
        double* __restrict__ p_diffq = s->diffq.ColumnK(1, lev1, i, lat).data();
        double* __restrict__ p_diffr = s->diffr.ColumnK(1, lev1, i, lat).data();
        double* __restrict__ p_driftp =
            s->driftp.ColumnK(1, lev1, i, lat).data();
        double* __restrict__ p_driftq =
            s->driftq.ColumnK(1, lev1, i, lat).data();
        double* __restrict__ p_driftr =
            s->driftr.ColumnK(1, lev1, i, lat).data();
        double* __restrict__ p_windp = s->windp.ColumnK(1, lev1, i, lat).data();
        double* __restrict__ p_windq = s->windq.ColumnK(1, lev1, i, lat).data();
        double* __restrict__ p_windr = s->windr.ColumnK(1, lev1, i, lat).data();
#pragma GCC ivdep
        for (int k = 1; k <= lev1; ++k) {
          const std::size_t n = static_cast<std::size_t>(k - 1);
          const double dp = p_hdzmbz[n] * p_dj0[n];
          const double dq =
              -(p_hdzpbz[n] * p_dj0_1[n] + p_hdzmbz[n] * p_dj1[n]);
          const double dr = p_hdzpbz[n] * p_dj1_1[n];
          const double drp = p_wii[n] * 0.5 * p_hdz[n];
          const double drq = -p_wii[n] * 6.0 / re;
          const double drr = -p_wii[n] * 0.5 * p_hdz[n];
          const double wp = bz * p_m1[n] * 0.5 * p_hdz[n];
          const double wq = -p_bdotu[n] * dvb;
          const double wr = -bz * p_p1[n] * 0.5 * p_hdz[n];
          p_diffp[n] = dp;
          p_diffq[n] = dq;
          p_diffr[n] = dr;
          p_driftp[n] = drp;
          p_driftq[n] = drq;
          p_driftr[n] = drr;
          p_windp[n] = wp;
          p_windq[n] = wq;
          p_windr[n] = wr;
          p_p[n] = dp + drp + wp;
          p_q[n] = dq + drq + wq - dt_coef - p_loss[n];
          p_r[n] = dr + drr + wr;
        }
      } else {
#pragma GCC ivdep
        for (int k = 1; k <= lev1; ++k) {
          const std::size_t n = static_cast<std::size_t>(k - 1);
          const double dp = p_hdzmbz[n] * p_dj0[n];
          const double dq =
              -(p_hdzpbz[n] * p_dj0_1[n] + p_hdzmbz[n] * p_dj1[n]);
          const double dr = p_hdzpbz[n] * p_dj1_1[n];
          const double drp = p_wii[n] * 0.5 * p_hdz[n];
          const double drq = -p_wii[n] * 6.0 / re;
          const double drr = -p_wii[n] * 0.5 * p_hdz[n];
          const double wp = bz * p_m1[n] * 0.5 * p_hdz[n];
          const double wq = -p_bdotu[n] * dvb;
          const double wr = -bz * p_p1[n] * 0.5 * p_hdz[n];
          p_p[n] = dp + drp + wp;
          p_q[n] = dq + drq + wq - dt_coef - p_loss[n];
          p_r[n] = dr + drr + wr;
        }
      }

      const double ubcb = bz * bz * p_dj0[lev1 - 1];
      const double ubca = bz * bz * p_dj1[lev1 - 1];
      p_q[lev1 - 2] += ubcb / ubca * p_r[lev1 - 2];
      s->ubcrhs(i, lat) = -s->opflux(i, lat) * p_r[lev1 - 2] / ubca;
      p_r[lev1 - 2] = 0.0;

      p_q[0] -= p_p[0];
      s->lbcrhs(i, lat) =
          2.0 * p_p[0] * p_qop[0] / (1.5 * p_loss[0] - 0.5 * p_loss[1]);
      p_p[0] = 0.0;

      if (!keep_diag) {
        // Pre-store horizontal ExB coefficients u_fac/v_fac shared across 10
        // substeps (reusing unused diffexp/vdotn_h).
        const double bmod2 = magnetic.bmod2(i, lat);
        const double wfac = bmod2 * bmod2 / (2.0 * re);
        const double u_scale = wfac / (c.Cs(lat) * dlamda);
        const double v_scale = wfac / dphi;
        const double* __restrict__ p_ui =
            state->ui.ColumnK(1, lev1, i, lat).data();
        const double* __restrict__ p_vi =
            state->vi.ColumnK(1, lev1, i, lat).data();
        double* __restrict__ p_uf = s->diffexp.ColumnK(1, lev1, i, lat).data();
        double* __restrict__ p_vf = s->vdotn_h.ColumnK(1, lev1, i, lat).data();
#pragma GCC ivdep
        for (int k = 0; k < lev1 - 1; ++k) {
          p_uf[k] = u_scale * 0.5 * (p_ui[k] + p_ui[k + 1]);
          p_vf[k] = v_scale * 0.5 * (p_vi[k] + p_vi[k + 1]);
        }
        p_uf[lev1 - 1] =
            u_scale * (1.5 * p_ui[lev1 - 1] - 0.5 * p_ui[lev1 - 2]);
        p_vf[lev1 - 1] =
            v_scale * (1.5 * p_vi[lev1 - 1] - 0.5 * p_vi[lev1 - 2]);
      }

      if (!keep_diag && i >= lonbeg && i <= lonend) {
        double* __restrict__ inv_w1 =
            s->tri_inv_w1.ColumnK(1, lev1, i, lat).data();
        double* __restrict__ w2 = s->tri_w2.ColumnK(1, lev1, i, lat).data();
        double w1_prev = p_q[0];
        double inv_prev = 1.0 / w1_prev;
        inv_w1[0] = inv_prev;
        for (int k = 2; k <= k2; ++k) {
          const std::size_t prev = static_cast<std::size_t>(k - 2);
          const std::size_t cur = static_cast<std::size_t>(k - 1);
          const double w2_prev = p_r[prev] * inv_prev;
          w2[prev] = w2_prev;
          w1_prev = p_q[cur] - p_p[cur] * w2_prev;
          inv_prev = 1.0 / w1_prev;
          inv_w1[cur] = inv_prev;
        }
      }
    }
  }
}

}  // namespace

void SmoothOplus(const OplusEnvironment& env, OplusScratch* s) {
  const int lev1 = LevLast(env.grid);
  const int lon0 = env.domain.Lon0(), lon1 = env.domain.Lon1();
  const int lat0 = env.domain.Lat0(), lat1 = env.domain.Lat1();
  // Damping coefficient is shapiro/nstep_sub (oplus.F:675/689); for each
  // latitude row, compute latitude differences into an L1 row buffer (~18 KB)
  // followed immediately by longitude differences, eliminating the 3D
  // optm1_smooth1 DRAM round-trip.
  const double coef = env.constants.Shapiro() / env.nstep_sub;
  const int i_first = lon0 - 2;
  const int n_cols = (lon1 + 2) - i_first + 1;
  static thread_local std::vector<double> row_buf;
  row_buf.resize(static_cast<std::size_t>(n_cols) * lev1);
  double* __restrict__ rb = row_buf.data();

  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = i_first; i <= lon1 + 2; ++i) {
      const double* __restrict__ p0 =
          s->optm1_sub.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p1 =
          s->optm1_sub.ColumnK(1, lev1, i, lat + 1).data();
      const double* __restrict__ p2 =
          s->optm1_sub.ColumnK(1, lev1, i, lat + 2).data();
      const double* __restrict__ m1 =
          s->optm1_sub.ColumnK(1, lev1, i, lat - 1).data();
      const double* __restrict__ m2 =
          s->optm1_sub.ColumnK(1, lev1, i, lat - 2).data();
      double* __restrict__ pd =
          rb + static_cast<std::size_t>(i - i_first) * lev1;
#pragma GCC ivdep
      for (int k = 0; k < lev1; ++k) {
        pd[k] = p0[k] -
                coef * (p2[k] + m2[k] - 4.0 * (p1[k] + m1[k]) + 6.0 * p0[k]);
      }
    }
    for (int i = lon0; i <= lon1; ++i) {
      const std::size_t c = static_cast<std::size_t>(i - i_first);
      const double* __restrict__ p0 = rb + c * lev1;
      const double* __restrict__ p1 = rb + (c + 1) * lev1;
      const double* __restrict__ p2 = rb + (c + 2) * lev1;
      const double* __restrict__ m1 = rb + (c - 1) * lev1;
      const double* __restrict__ m2 = rb + (c - 2) * lev1;
      double* __restrict__ pd = s->optm1_smooth.ColumnK(1, lev1, i, lat).data();
#pragma GCC ivdep
      for (int k = 0; k < lev1; ++k) {
        pd[k] = p0[k] -
                coef * (p2[k] + m2[k] - 4.0 * (p1[k] + m1[k]) + 6.0 * p0[k]);
      }
    }
  }
}

namespace {

void SolveTridiagonalPreFactored(const OplusScratch& s, int lev1, int lon0,
                                 int lon1, int lon_max, int lat,
                                 Field<3>* out) {
  const int lon_begin = (lon0 == 1) ? 3 : lon0;
  const int lon_end = (lon1 == lon_max) ? lon1 - 2 : lon1;
  const int k2 = lev1 - 1;
  const int ncols = lon_end - lon_begin + 1;
  const int blocked_end = lon_begin + (ncols / 4) * 4;

  for (int ib = lon_begin; ib < blocked_end; ib += 4) {
    const double* __restrict__ a0 = s.p_coeff.ColumnK(1, lev1, ib, lat).data();
    const double* __restrict__ a1 =
        s.p_coeff.ColumnK(1, lev1, ib + 1, lat).data();
    const double* __restrict__ a2 =
        s.p_coeff.ColumnK(1, lev1, ib + 2, lat).data();
    const double* __restrict__ a3 =
        s.p_coeff.ColumnK(1, lev1, ib + 3, lat).data();
    const double* __restrict__ f0 =
        s.explicit_rhs.ColumnK(1, lev1, ib, lat).data();
    const double* __restrict__ f1 =
        s.explicit_rhs.ColumnK(1, lev1, ib + 1, lat).data();
    const double* __restrict__ f2 =
        s.explicit_rhs.ColumnK(1, lev1, ib + 2, lat).data();
    const double* __restrict__ f3 =
        s.explicit_rhs.ColumnK(1, lev1, ib + 3, lat).data();
    const double* __restrict__ iw0 =
        s.tri_inv_w1.ColumnK(1, lev1, ib, lat).data();
    const double* __restrict__ iw1 =
        s.tri_inv_w1.ColumnK(1, lev1, ib + 1, lat).data();
    const double* __restrict__ iw2 =
        s.tri_inv_w1.ColumnK(1, lev1, ib + 2, lat).data();
    const double* __restrict__ iw3 =
        s.tri_inv_w1.ColumnK(1, lev1, ib + 3, lat).data();
    const double* __restrict__ c0 = s.tri_w2.ColumnK(1, lev1, ib, lat).data();
    const double* __restrict__ c1 =
        s.tri_w2.ColumnK(1, lev1, ib + 1, lat).data();
    const double* __restrict__ c2 =
        s.tri_w2.ColumnK(1, lev1, ib + 2, lat).data();
    const double* __restrict__ c3 =
        s.tri_w2.ColumnK(1, lev1, ib + 3, lat).data();
    double* __restrict__ x0 = out->ColumnK(1, lev1, ib, lat).data();
    double* __restrict__ x1 = out->ColumnK(1, lev1, ib + 1, lat).data();
    double* __restrict__ x2 = out->ColumnK(1, lev1, ib + 2, lat).data();
    double* __restrict__ x3 = out->ColumnK(1, lev1, ib + 3, lat).data();

    double p0 = f0[0] * iw0[0];
    double p1 = f1[0] * iw1[0];
    double p2 = f2[0] * iw2[0];
    double p3 = f3[0] * iw3[0];
    x0[0] = p0;
    x1[0] = p1;
    x2[0] = p2;
    x3[0] = p3;
    for (int k = 2; k <= k2; ++k) {
      const std::size_t cur = static_cast<std::size_t>(k - 1);
      p0 = (f0[cur] - a0[cur] * p0) * iw0[cur];
      p1 = (f1[cur] - a1[cur] * p1) * iw1[cur];
      p2 = (f2[cur] - a2[cur] * p2) * iw2[cur];
      p3 = (f3[cur] - a3[cur] * p3) * iw3[cur];
      x0[cur] = p0;
      x1[cur] = p1;
      x2[cur] = p2;
      x3[cur] = p3;
    }
    for (int k = k2 - 1; k >= 1; --k) {
      const std::size_t cur = static_cast<std::size_t>(k - 1);
      p0 = x0[cur] - c0[cur] * p0;
      p1 = x1[cur] - c1[cur] * p1;
      p2 = x2[cur] - c2[cur] * p2;
      p3 = x3[cur] - c3[cur] * p3;
      x0[cur] = p0;
      x1[cur] = p1;
      x2[cur] = p2;
      x3[cur] = p3;
    }
    x0[k2] = Extrapolate(x0[k2 - 1], x0[k2 - 2]);
    x1[k2] = Extrapolate(x1[k2 - 1], x1[k2 - 2]);
    x2[k2] = Extrapolate(x2[k2 - 1], x2[k2 - 2]);
    x3[k2] = Extrapolate(x3[k2 - 1], x3[k2 - 2]);
  }
  for (int i = blocked_end; i <= lon_end; ++i) {
    const double* __restrict__ a = s.p_coeff.ColumnK(1, lev1, i, lat).data();
    const double* __restrict__ f =
        s.explicit_rhs.ColumnK(1, lev1, i, lat).data();
    const double* __restrict__ iw =
        s.tri_inv_w1.ColumnK(1, lev1, i, lat).data();
    const double* __restrict__ c = s.tri_w2.ColumnK(1, lev1, i, lat).data();
    double* __restrict__ x = out->ColumnK(1, lev1, i, lat).data();
    double p = f[0] * iw[0];
    x[0] = p;
    for (int k = 2; k <= k2; ++k) {
      const std::size_t cur = static_cast<std::size_t>(k - 1);
      p = (f[cur] - a[cur] * p) * iw[cur];
      x[cur] = p;
    }
    for (int k = k2 - 1; k >= 1; --k) {
      const std::size_t cur = static_cast<std::size_t>(k - 1);
      p = x[cur] - c[cur] * p;
      x[cur] = p;
    }
    x[k2] = Extrapolate(x[k2 - 1], x[k2 - 2]);
  }
}

void IterateOplusCore(const OplusEnvironment& env,
                      const OplusMagnetic& magnetic, const State& state,
                      OplusScratch* s, bool use_prefactored,
                      State* calc_terms_state, bool smooth_on_fly = false) {
  g_iter_probe.Restart();
  const DerivedConstants& c = env.constants;
  const Grid& grid = env.grid;
  const int lev1 = LevLast(grid);
  const int lon0 = env.domain.Lon0(), lon1 = env.domain.Lon1();
  const int lat0 = env.domain.Lat0(), lat1 = env.domain.Lat1();
  const int nlonp4 = grid.Nlonp4();
  const int itp = state.itp;
  const double dz = c.Dz(), re = c.Re(), dlamda = c.Dlamda(), dphi = c.Dphi();
  const double mgr = c.RmassOp() * c.Grav() / c.Gask();
  const double inv_2dz = 1.0 / (2.0 * dz);
  const double inv_dz = 1.0 / dz;
  const double inv_2dlam_re = 1.0 / (2.0 * dlamda);
  const double inv_2dphi_re = 1.0 / (2.0 * dphi);
  const double inv_re = 1.0 / re;
  const double dt_coef = c.Dtx2inv() * env.nstep_sub;
  const double odz = 1.0 / dz;
  const double hdz = 1.0 / (2.0 * dz);
  const int lon_begin = (lon0 == 1) ? 3 : lon0;
  const int lon_end = (lon1 == nlonp4) ? lon1 - 2 : lon1;
  const int k2 = lev1 - 1;
  const bool local_opb = use_prefactored && state.itp_halos_valid;

  static thread_local std::vector<double> rhs_blk;
  rhs_blk.resize(static_cast<std::size_t>(lev1) * 4);

  // Single-row fusion: compute explicit rhs for 4-column blocks along the
  // current latitude row into an L1 stack buffer and immediately solve the
  // pre-factored tridiagonal system, completely skipping DRAM reads/writes for
  // the 3D fields `opb` and `explicit_rhs` (shared by np=1 and np>1).
  const auto solve_explicit_row_fast = [&](int lat, const double* opj_s_row,
                                           const double* opj_c_row,
                                           const double* opj_n_row,
                                           std::size_t opj_cs,
                                           const double* bv_s_row,
                                           const double* bv_c_row,
                                           const double* bv_n_row,
                                           std::size_t bv_cs,
                                           const double* djf_s_row,
                                           const double* djf_c_row,
                                           const double* djf_n_row,
                                           std::size_t djf_cs, int col_base,
                                           const double* sm_row) {
    const double cs_lat = c.Cs(lat);
    const double inv_cs_re = inv_re / cs_lat;
    const std::size_t op_cs = s->op_sub.Extent()[0];
    const std::size_t op_rs = op_cs * s->op_sub.Extent()[1];
    const auto fill_col_rhs = [&](int i, double* __restrict__ rhs_p) {
      const double bx_fac = magnetic.bx(i, lat) * inv_2dlam_re * inv_cs_re;
      const double by_fac = magnetic.by(i, lat) * inv_2dphi_re * inv_re;
      const double bz = magnetic.bz(i, lat);
      const double dvb = s->dvb(i, lat);
      const double bm_e = magnetic.bmod2(i + 1, lat);
      const double bm_w = magnetic.bmod2(i - 1, lat);
      const double bm_n = magnetic.bmod2(i, lat + 1);
      const double bm_s = magnetic.bmod2(i, lat - 1);
      const double ib4_e = 1.0 / (bm_e * bm_e);
      const double ib4_w = 1.0 / (bm_w * bm_w);
      const double ib4_n = 1.0 / (bm_n * bm_n);
      const double ib4_s = 1.0 / (bm_s * bm_s);

      const double* __restrict__ ui_p =
          s->diffexp.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ vi_p =
          s->vdotn_h.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ scht_p =
          s->dtpopdz.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ dj_p = s->dj.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ prod_p =
          s->op_prod.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ sm_p =
          (sm_row != nullptr)
              ? (sm_row + static_cast<std::size_t>(i - 1) * lev1)
              : s->optm1_smooth.ColumnK(1, lev1, i, lat).data();

      const std::size_t co = static_cast<std::size_t>(i - col_base);
      const double* __restrict__ opj_p = opj_c_row + co * opj_cs;
      const double* __restrict__ opj_e = opj_p + opj_cs;
      const double* __restrict__ opj_w = opj_p - opj_cs;
      const double* __restrict__ opj_n = opj_n_row + co * opj_cs;
      const double* __restrict__ opj_s = opj_s_row + co * opj_cs;

      const double* __restrict__ bvc_p = bv_c_row + co * bv_cs;
      const double* __restrict__ bve_p = bvc_p + bv_cs;
      const double* __restrict__ bvw_p = bvc_p - bv_cs;
      const double* __restrict__ bvn_p = bv_n_row + co * bv_cs;
      const double* __restrict__ bvs_p = bv_s_row + co * bv_cs;

      const double* __restrict__ djc_p = djf_c_row + co * djf_cs;
      const double* __restrict__ dje_p = djc_p + djf_cs;
      const double* __restrict__ djw_p = djc_p - djf_cs;
      const double* __restrict__ djn_p = djf_n_row + co * djf_cs;
      const double* __restrict__ djs_p = djf_s_row + co * djf_cs;

      const double* __restrict__ opc_p =
          s->op_sub.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ ope_p = opc_p + op_cs;
      const double* __restrict__ opw_p = opc_p - op_cs;
      const double* __restrict__ opn_p = opc_p + op_rs;
      const double* __restrict__ ops_p = opc_p - op_rs;

      const double ubc = s->ubcrhs(i, lat);
      const double lbc = s->lbcrhs(i, lat);

      auto eval_fast = [&](std::size_t n, double dbdotdh_opjdz) __attribute__((
                           always_inline)) {
        const double bdzdvb_op =
            bz * dbdotdh_opjdz * scht_p[n] + dvb * opj_p[n];
        const double bdotdh_diff =
            bx_fac * (opj_e[n] - opj_w[n]) + by_fac * (opj_n[n] - opj_s[n]);
        const double bdotdh_bvel =
            bx_fac * (bve_p[n] - bvw_p[n]) + by_fac * (bvn_p[n] - bvs_p[n]);
        const double bdotdh_op =
            dj_p[n] * bz *
            (bx_fac * (dje_p[n] - djw_p[n]) + by_fac * (djn_p[n] - djs_p[n]));
        const double diffexp = bdzdvb_op + bdotdh_diff + bdotdh_op;
        const double vh = ui_p[n] * (ope_p[n] * ib4_e - opw_p[n] * ib4_w) +
                          vi_p[n] * (opn_p[n] * ib4_n - ops_p[n] * ib4_s);
        return vh + bdotdh_bvel - diffexp - prod_p[n] - sm_p[n] * dt_coef;
      };
      rhs_p[0] = eval_fast(0, (opj_p[1] - opj_p[0]) * odz) - lbc -
                 (lev1 == 2 ? ubc : 0.0);
#pragma GCC ivdep
      for (int k = 2; k <= lev1 - 2; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - 1);
        rhs_p[n] = eval_fast(n, (opj_p[n + 1] - opj_p[n - 1]) * hdz);
      }
      if (lev1 > 2) {
        const std::size_t n = static_cast<std::size_t>(lev1 - 2);
        rhs_p[n] = eval_fast(n, (opj_p[n + 1] - opj_p[n - 1]) * hdz) - ubc;
      }
    };

    double* __restrict__ f0 = rhs_blk.data() + 0 * lev1;
    double* __restrict__ f1 = rhs_blk.data() + 1 * lev1;
    double* __restrict__ f2 = rhs_blk.data() + 2 * lev1;
    double* __restrict__ f3 = rhs_blk.data() + 3 * lev1;
    int i = lon_begin;
    for (; i + 3 <= lon_end; i += 4) {
      fill_col_rhs(i + 0, f0);
      fill_col_rhs(i + 1, f1);
      fill_col_rhs(i + 2, f2);
      fill_col_rhs(i + 3, f3);

      const double* __restrict__ a0 =
          s->p_coeff.ColumnK(1, lev1, i + 0, lat).data();
      const double* __restrict__ a1 =
          s->p_coeff.ColumnK(1, lev1, i + 1, lat).data();
      const double* __restrict__ a2 =
          s->p_coeff.ColumnK(1, lev1, i + 2, lat).data();
      const double* __restrict__ a3 =
          s->p_coeff.ColumnK(1, lev1, i + 3, lat).data();
      const double* __restrict__ iw0 =
          s->tri_inv_w1.ColumnK(1, lev1, i + 0, lat).data();
      const double* __restrict__ iw1 =
          s->tri_inv_w1.ColumnK(1, lev1, i + 1, lat).data();
      const double* __restrict__ iw2 =
          s->tri_inv_w1.ColumnK(1, lev1, i + 2, lat).data();
      const double* __restrict__ iw3 =
          s->tri_inv_w1.ColumnK(1, lev1, i + 3, lat).data();
      const double* __restrict__ c0 =
          s->tri_w2.ColumnK(1, lev1, i + 0, lat).data();
      const double* __restrict__ c1 =
          s->tri_w2.ColumnK(1, lev1, i + 1, lat).data();
      const double* __restrict__ c2 =
          s->tri_w2.ColumnK(1, lev1, i + 2, lat).data();
      const double* __restrict__ c3 =
          s->tri_w2.ColumnK(1, lev1, i + 3, lat).data();
      double* __restrict__ x0 =
          s->opout_sub.ColumnK(1, lev1, i + 0, lat).data();
      double* __restrict__ x1 =
          s->opout_sub.ColumnK(1, lev1, i + 1, lat).data();
      double* __restrict__ x2 =
          s->opout_sub.ColumnK(1, lev1, i + 2, lat).data();
      double* __restrict__ x3 =
          s->opout_sub.ColumnK(1, lev1, i + 3, lat).data();

      double p0 = f0[0] * iw0[0];
      double p1 = f1[0] * iw1[0];
      double p2 = f2[0] * iw2[0];
      double p3 = f3[0] * iw3[0];
      x0[0] = p0;
      x1[0] = p1;
      x2[0] = p2;
      x3[0] = p3;
      for (int k = 2; k <= k2; ++k) {
        const std::size_t cur = static_cast<std::size_t>(k - 1);
        p0 = (f0[cur] - a0[cur] * p0) * iw0[cur];
        p1 = (f1[cur] - a1[cur] * p1) * iw1[cur];
        p2 = (f2[cur] - a2[cur] * p2) * iw2[cur];
        p3 = (f3[cur] - a3[cur] * p3) * iw3[cur];
        x0[cur] = p0;
        x1[cur] = p1;
        x2[cur] = p2;
        x3[cur] = p3;
      }
      for (int k = k2 - 1; k >= 1; --k) {
        const std::size_t cur = static_cast<std::size_t>(k - 1);
        p0 = x0[cur] - c0[cur] * p0;
        p1 = x1[cur] - c1[cur] * p1;
        p2 = x2[cur] - c2[cur] * p2;
        p3 = x3[cur] - c3[cur] * p3;
        x0[cur] = p0;
        x1[cur] = p1;
        x2[cur] = p2;
        x3[cur] = p3;
      }
      x0[k2] = Extrapolate(x0[k2 - 1], x0[k2 - 2]);
      x1[k2] = Extrapolate(x1[k2 - 1], x1[k2 - 2]);
      x2[k2] = Extrapolate(x2[k2 - 1], x2[k2 - 2]);
      x3[k2] = Extrapolate(x3[k2 - 1], x3[k2 - 2]);
    }
    for (; i <= lon_end; ++i) {
      fill_col_rhs(i, f0);
      const double* __restrict__ a = s->p_coeff.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ iw =
          s->tri_inv_w1.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ cc = s->tri_w2.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ x = s->opout_sub.ColumnK(1, lev1, i, lat).data();
      double p = f0[0] * iw[0];
      x[0] = p;
      for (int k = 2; k <= k2; ++k) {
        const std::size_t cur = static_cast<std::size_t>(k - 1);
        p = (f0[cur] - a[cur] * p) * iw[cur];
        x[cur] = p;
      }
      for (int k = k2 - 1; k >= 1; --k) {
        const std::size_t cur = static_cast<std::size_t>(k - 1);
        p = x[cur] - cc[cur] * p;
        x[cur] = p;
      }
      x[k2] = Extrapolate(x[k2 - 1], x[k2 - 2]);
    }
  };

  // ---- np=1 sliding-window fused fast path: 4-row L2-resident ring buffer (~1.1 MB) ----
  // Completes pass1 + bdotdh + explicit + 4-col tridiagonal + periodic column
  // copy (+ final-substep CalcTerms) in one sweep, eliminating per-substep DRAM
  // round-trips for 6 3D fields (tpop/bvel/diffj/bdotdh_opj/opb/explicit_rhs).
  const int nlat = grid.Nlat();
  if (local_opb && env.ntask_lon == 1 && env.ntask_lat == 1 && lat0 == 1 &&
      lat1 == nlat && nlat >= 4 && lon0 == 1 && lon1 == nlonp4) {
    const std::size_t ncols_h = static_cast<std::size_t>(nlonp4 + 2);
    const std::size_t row_sz = ncols_h * static_cast<std::size_t>(lev1);
    static thread_local std::vector<double> tpop_ring, bvel_ring, diffj_ring,
        opj_ring, opj_npole, tmp_tp0, tmp_tp1, tmp_tp2, tmp_opj_n;
    tpop_ring.resize(4 * row_sz);
    bvel_ring.resize(4 * row_sz);
    diffj_ring.resize(4 * row_sz);
    opj_ring.resize(4 * row_sz);
    opj_npole.resize(row_sz);
    tmp_tp0.resize(row_sz);
    tmp_tp1.resize(row_sz);
    tmp_tp2.resize(row_sz);
    tmp_opj_n.resize(row_sz);

    const double c_end = 2.0 * inv_dz;
    const double c_mid = 2.0 * inv_2dz;
    const auto compute_tpop_only = [&](int r, double* __restrict__ tp_row) {
      for (int i = 0; i <= nlonp4 + 1; ++i) {
        const double* __restrict__ tp_p = s->tp.ColumnK(1, lev1, i, r).data();
        const double* __restrict__ ops_p =
            s->op_sub.ColumnK(1, lev1, i, r).data();
        double* __restrict__ out_p =
            tp_row + static_cast<std::size_t>(i) * lev1;
#pragma GCC ivdep
        for (int k = 0; k < lev1; ++k) {
          out_p[k] = tp_p[k] * ops_p[k];
        }
      }
    };
    const auto compute_pass1_row = [&](int r, double* __restrict__ tp_row,
                                       double* __restrict__ bv_row,
                                       double* __restrict__ dj_row) {
      for (int i = 0; i <= nlonp4 + 1; ++i) {
        const double* __restrict__ tp_p = s->tp.ColumnK(1, lev1, i, r).data();
        const double* __restrict__ ops_p =
            s->op_sub.ColumnK(1, lev1, i, r).data();
        const double* __restrict__ bdotu_p =
            s->bdotu.ColumnK(1, lev1, i, r).data();
        const double* __restrict__ scht_p =
            s->dtpopdz.ColumnK(1, lev1, i, r).data();
        double* __restrict__ tpop_p =
            tp_row + static_cast<std::size_t>(i) * lev1;
        double* __restrict__ bvel_p =
            bv_row + static_cast<std::size_t>(i) * lev1;
        double* __restrict__ djf_p =
            dj_row + static_cast<std::size_t>(i) * lev1;
#pragma GCC ivdep
        for (int k = 0; k < lev1; ++k) {
          tpop_p[k] = tp_p[k] * ops_p[k];
          bvel_p[k] = bdotu_p[k] * ops_p[k];
        }
        djf_p[0] = c_end * (tpop_p[1] - tpop_p[0]) * scht_p[0] + mgr * ops_p[0];
#pragma GCC ivdep
        for (int k = 1; k < lev1 - 1; ++k) {
          djf_p[k] = c_mid * (tpop_p[k + 1] - tpop_p[k - 1]) * scht_p[k] +
                     mgr * ops_p[k];
        }
        djf_p[lev1 - 1] =
            c_end * (tpop_p[lev1 - 1] - tpop_p[lev1 - 2]) * scht_p[lev1 - 1] +
            mgr * ops_p[lev1 - 1];
      }
    };
    const auto compute_bdotdh_row = [&](int r, const double* tp_s,
                                        const double* tp_c, const double* tp_n,
                                        double* __restrict__ opj_row) {
      const double inv_cs_re = inv_re / c.Cs(r);
      for (int i = 1; i <= nlonp4; ++i) {
        const double bx_fac =
            2.0 * magnetic.bx(i, r) * inv_2dlam_re * inv_cs_re;
        const double by_fac = 2.0 * magnetic.by(i, r) * inv_2dphi_re * inv_re;
        const std::size_t off = static_cast<std::size_t>(i) * lev1;
        const double* __restrict__ tp_e = tp_c + off + lev1;
        const double* __restrict__ tp_w = tp_c + off - lev1;
        const double* __restrict__ pn = tp_n + off;
        const double* __restrict__ ps = tp_s + off;
        const double* __restrict__ dj_p = s->dj.ColumnK(1, lev1, i, r).data();
        double* __restrict__ opj_p = opj_row + off;
#pragma GCC ivdep
        for (int k = 0; k < lev1; ++k) {
          opj_p[k] = (bx_fac * (tp_e[k] - tp_w[k]) + by_fac * (pn[k] - ps[k])) *
                     dj_p[k];
        }
      }
    };
    const std::size_t col_bytes =
        static_cast<std::size_t>(lev1) * sizeof(double);
    const auto fill_pole_row = [&](const double* src_row, double* dst_row) {
      for (int i = 1; i <= nlonp4; ++i) {
        const PolarSource ps = PolarSourceOf(i, nlonp4, 1);
        std::memcpy(dst_row + static_cast<std::size_t>(i) * lev1,
                    src_row + static_cast<std::size_t>(ps.lon) * lev1,
                    col_bytes);
      }
    };

    // Prefill north-pole halo row (j = nlat + 1 <- antipodal point of j = nlat).
    compute_tpop_only(nlat - 1, tmp_tp0.data());
    compute_tpop_only(nlat, tmp_tp1.data());
    compute_tpop_only(nlat + 1, tmp_tp2.data());
    compute_bdotdh_row(nlat, tmp_tp0.data(), tmp_tp1.data(), tmp_tp2.data(),
                       tmp_opj_n.data());
    fill_pole_row(tmp_opj_n.data(), opj_npole.data());

    // Prime main 4-row ring: r = 0, 1, 2 -> bdotdh(1) -> south-pole halo row opj_ring[0].
    auto tp_slot = [&](int r) {
      return tpop_ring.data() + static_cast<std::size_t>(r & 3) * row_sz;
    };
    auto bv_slot = [&](int r) {
      return bvel_ring.data() + static_cast<std::size_t>(r & 3) * row_sz;
    };
    auto dj_slot = [&](int r) {
      return diffj_ring.data() + static_cast<std::size_t>(r & 3) * row_sz;
    };
    auto opj_slot = [&](int r) {
      return opj_ring.data() + static_cast<std::size_t>(r & 3) * row_sz;
    };
    compute_pass1_row(0, tp_slot(0), bv_slot(0), dj_slot(0));
    compute_pass1_row(1, tp_slot(1), bv_slot(1), dj_slot(1));
    compute_pass1_row(2, tp_slot(2), bv_slot(2), dj_slot(2));
    compute_bdotdh_row(1, tp_slot(0), tp_slot(1), tp_slot(2), opj_slot(1));
    fill_pole_row(opj_slot(1), opj_slot(0));

    g_iter_probe.Mark(0);
    g_iter_probe.Mark(1);
    g_iter_probe.Mark(2);
    g_iter_probe.Mark(3);
    g_iter_probe.Mark(4);

    const int nlon = grid.Nlon();
    const double boltz = c.Boltz();
    const double smooth_coef = c.Shapiro() / env.nstep_sub;
    static thread_local std::vector<double> sm_lat_buf, sm_out_buf;
    if (smooth_on_fly) {
      sm_lat_buf.resize(static_cast<std::size_t>(nlonp4 + 4) * lev1);
      sm_out_buf.resize(static_cast<std::size_t>(nlonp4) * lev1);
    }
    for (int lat = 1; lat <= nlat; ++lat) {
      if (lat < nlat) {
        compute_pass1_row(lat + 2, tp_slot(lat + 2), bv_slot(lat + 2),
                          dj_slot(lat + 2));
        compute_bdotdh_row(lat + 1, tp_slot(lat), tp_slot(lat + 1),
                           tp_slot(lat + 2), opj_slot(lat + 1));
      }
      const double* sm_row_ptr = nullptr;
      if (smooth_on_fly) {
        double* __restrict__ rb = sm_lat_buf.data();
        double* __restrict__ sm_o = sm_out_buf.data();
        for (int i = lon_begin - 2; i <= lon_end + 2; ++i) {
          const double* __restrict__ p0 =
              s->optm1_sub.ColumnK(1, lev1, i, lat).data();
          const double* __restrict__ p1 =
              s->optm1_sub.ColumnK(1, lev1, i, lat + 1).data();
          const double* __restrict__ p2 =
              s->optm1_sub.ColumnK(1, lev1, i, lat + 2).data();
          const double* __restrict__ m1 =
              s->optm1_sub.ColumnK(1, lev1, i, lat - 1).data();
          const double* __restrict__ m2 =
              s->optm1_sub.ColumnK(1, lev1, i, lat - 2).data();
          double* __restrict__ pd =
              rb + static_cast<std::size_t>(i - (lon_begin - 2)) * lev1;
#pragma GCC ivdep
          for (int k = 0; k < lev1; ++k) {
            pd[k] = p0[k] - smooth_coef * (p2[k] + m2[k] -
                                           4.0 * (p1[k] + m1[k]) + 6.0 * p0[k]);
          }
        }
        for (int i = lon_begin; i <= lon_end; ++i) {
          const std::size_t ci = static_cast<std::size_t>(i - (lon_begin - 2));
          const double* __restrict__ p0 = rb + ci * lev1;
          const double* __restrict__ p1 = rb + (ci + 1) * lev1;
          const double* __restrict__ p2 = rb + (ci + 2) * lev1;
          const double* __restrict__ m1 = rb + (ci - 1) * lev1;
          const double* __restrict__ m2 = rb + (ci - 2) * lev1;
          double* __restrict__ pd =
              sm_o + static_cast<std::size_t>(i - 1) * lev1;
#pragma GCC ivdep
          for (int k = 0; k < lev1; ++k) {
            pd[k] = p0[k] - smooth_coef * (p2[k] + m2[k] -
                                           4.0 * (p1[k] + m1[k]) + 6.0 * p0[k]);
          }
        }
        sm_row_ptr = sm_o;
      }
      const double* opj_s = opj_slot(lat - 1);
      const double* opj_c = opj_slot(lat);
      const double* opj_n =
          (lat == nlat) ? opj_npole.data() : opj_slot(lat + 1);
      solve_explicit_row_fast(lat, opj_s, opj_c, opj_n, lev1, bv_slot(lat - 1),
                              bv_slot(lat), bv_slot(lat + 1), lev1,
                              dj_slot(lat - 1), dj_slot(lat), dj_slot(lat + 1),
                              lev1, 0, sm_row_ptr);
      // Copy periodic columns directly on the just-written L1 row.
      std::memcpy(s->opout_sub.ColumnK(1, lev1, 1, lat).data(),
                  s->opout_sub.ColumnK(1, lev1, nlon + 1, lat).data(),
                  col_bytes);
      std::memcpy(s->opout_sub.ColumnK(1, lev1, 2, lat).data(),
                  s->opout_sub.ColumnK(1, lev1, nlon + 2, lat).data(),
                  col_bytes);
      std::memcpy(s->opout_sub.ColumnK(1, lev1, nlon + 3, lat).data(),
                  s->opout_sub.ColumnK(1, lev1, 3, lat).data(), col_bytes);
      std::memcpy(s->opout_sub.ColumnK(1, lev1, nlon + 4, lat).data(),
                  s->opout_sub.ColumnK(1, lev1, 4, lat).data(), col_bytes);

      if (calc_terms_state != nullptr) {
        const double* dj_row = dj_slot(lat);
        for (int i = 1; i <= nlonp4; ++i) {
          const double sin_dip = std::sin(magnetic.dipmag(i, lat));
          const double cos_dip = std::cos(magnetic.dipmag(i, lat));
          const double sndec = magnetic.sndec(i, lat);
          const double csdec = magnetic.csdec(i, lat);
          const double fe_fac =
              (kFaNumerator * boltz * sin_dip * cos_dip * sndec) /
              (kFaDenominator * kMp);
          const double fn_fac =
              (kFaNumerator * boltz * sin_dip * cos_dip * csdec) /
              (kFaDenominator * kMp);
          const double* __restrict__ p_dj =
              dj_row + static_cast<std::size_t>(i) * lev1;
          const double* __restrict__ p_xn =
              calc_terms_state->xnmbar.ColumnK(1, lev1, i, lat, itp).data();
          double* __restrict__ p_fe =
              calc_terms_state->fe.ColumnK(1, lev1, i, lat).data();
          double* __restrict__ p_fn =
              calc_terms_state->fn.ColumnK(1, lev1, i, lat).data();
#pragma GCC ivdep
          for (int k = 0; k < lev1; ++k) {
            const double ratio = p_dj[k] / p_xn[k];
            p_fe[k] = ratio * fe_fac;
            p_fn[k] = ratio * fn_fac;
          }
        }
      }
    }
    g_iter_probe.Mark(5);
    g_iter_probe.Mark(6);
    g_iter_probe.Finish();
    return;
  }

  // ---- Multi-rank (np>1) or diagnostic path ----
  s->EnsureIterFields();
  if (!local_opb) {
    s->EnsureDiag();
  }
  for (int lat = lat0 - 1; lat <= lat1 + 1; ++lat) {
    for (int i = lon0 - 1; i <= lon1 + 1; ++i) {
      const double* __restrict__ tp_p = s->tp.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ ops_p =
          s->op_sub.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ bdotu_p =
          s->bdotu.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ scht_p =
          use_prefactored ? s->dtpopdz.ColumnK(1, lev1, i, lat).data()
                          : state.scht.ColumnK(1, lev1, i, lat, itp).data();
      double* __restrict__ tpop_p = s->tpop.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ bvel_p = s->bvel.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ djf_p = s->diffj.ColumnK(1, lev1, i, lat).data();
#pragma GCC ivdep
      for (int k = 0; k < lev1; ++k) {
        tpop_p[k] = tp_p[k] * ops_p[k];
        bvel_p[k] = bdotu_p[k] * ops_p[k];
      }
      if (use_prefactored) {
        const double c_end = 2.0 * inv_dz;
        const double c_mid = 2.0 * inv_2dz;
        djf_p[0] = c_end * (tpop_p[1] - tpop_p[0]) * scht_p[0] + mgr * ops_p[0];
#pragma GCC ivdep
        for (int k = 1; k < lev1 - 1; ++k) {
          djf_p[k] = c_mid * (tpop_p[k + 1] - tpop_p[k - 1]) * scht_p[k] +
                     mgr * ops_p[k];
        }
        djf_p[lev1 - 1] =
            c_end * (tpop_p[lev1 - 1] - tpop_p[lev1 - 2]) * scht_p[lev1 - 1] +
            mgr * ops_p[lev1 - 1];
      } else {
        djf_p[0] = 2.0 * ((tpop_p[1] - tpop_p[0]) * inv_dz) / scht_p[0] +
                   mgr * ops_p[0];
#pragma GCC ivdep
        for (int k = 1; k < lev1 - 1; ++k) {
          djf_p[k] =
              2.0 * ((tpop_p[k + 1] - tpop_p[k - 1]) * inv_2dz) / scht_p[k] +
              mgr * ops_p[k];
        }
        djf_p[lev1 - 1] = 2.0 *
                              ((tpop_p[lev1 - 1] - tpop_p[lev1 - 2]) * inv_dz) /
                              scht_p[lev1 - 1] +
                          mgr * ops_p[lev1 - 1];
      }
    }
  }

  g_iter_probe.Mark(0);
  const std::size_t tpop_cs = s->tpop.Extent()[0];
  const std::size_t tpop_rs = tpop_cs * s->tpop.Extent()[1];
  for (int lat = lat0; lat <= lat1; ++lat) {
    const double inv_cs_re = inv_re / c.Cs(lat);
    for (int i = lon0; i <= lon1; ++i) {
      const double bx_fac =
          2.0 * magnetic.bx(i, lat) * inv_2dlam_re * inv_cs_re;
      const double by_fac = 2.0 * magnetic.by(i, lat) * inv_2dphi_re * inv_re;
      const double* __restrict__ tp_c = s->tpop.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ tp_e = tp_c + tpop_cs;
      const double* __restrict__ tp_w = tp_c - tpop_cs;
      const double* __restrict__ tp_n = tp_c + tpop_rs;
      const double* __restrict__ tp_s = tp_c - tpop_rs;
      const double* __restrict__ dj_p = s->dj.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ opj_p =
          s->bdotdh_opj.ColumnK(1, lev1, i, lat).data();
      if (local_opb) {
#pragma GCC ivdep
        for (int k = 0; k < lev1; ++k) {
          const double bd =
              bx_fac * (tp_e[k] - tp_w[k]) + by_fac * (tp_n[k] - tp_s[k]);
          opj_p[k] = bd * dj_p[k];
        }
      } else {
        const double bmod2 = magnetic.bmod2(i, lat);
        const double inv_bmod4 = 1.0 / (bmod2 * bmod2);
        const double* __restrict__ ops_p =
            s->op_sub.ColumnK(1, lev1, i, lat).data();
        double* __restrict__ opb_p = s->opb.ColumnK(1, lev1, i, lat).data();
#pragma GCC ivdep
        for (int k = 0; k < lev1; ++k) {
          const double bd =
              bx_fac * (tp_e[k] - tp_w[k]) + by_fac * (tp_n[k] - tp_s[k]);
          opj_p[k] = bd * dj_p[k];
          opb_p[k] = ops_p[k] * inv_bmod4;
        }
      }
    }
  }
  g_iter_probe.Mark(1);
  g_iter_probe.Mark(2);

  if (local_opb) {
    ExchangeCrossHaloWidth1_3d(grid, env.domain, env.ntask_lon, env.ntask_lat,
                               &s->bdotdh_opj);
  } else {
    ExchangePoleHalos3d(grid, env.domain, env.ntask_lon, env.ntask_lat,
                        {&s->bdotdh_opj, &s->opb});
    ExchangeHalo3d(grid, env.domain, env.ntask_lon, env.ntask_lat,
                   {&s->bdotdh_opj, &s->opb});
  }
  g_iter_probe.Mark(3);
  g_iter_probe.Mark(4);

  const std::size_t opj_cs = s->bdotdh_opj.Extent()[0];
  const std::size_t bvel_cs = s->bvel.Extent()[0];
  const std::size_t diffj_cs = s->diffj.Extent()[0];
  if (local_opb) {
    for (int lat = lat0; lat <= lat1; ++lat) {
      solve_explicit_row_fast(
          lat, s->bdotdh_opj.ColumnK(1, lev1, lon0, lat - 1).data(),
          s->bdotdh_opj.ColumnK(1, lev1, lon0, lat).data(),
          s->bdotdh_opj.ColumnK(1, lev1, lon0, lat + 1).data(), opj_cs,
          s->bvel.ColumnK(1, lev1, lon0, lat - 1).data(),
          s->bvel.ColumnK(1, lev1, lon0, lat).data(),
          s->bvel.ColumnK(1, lev1, lon0, lat + 1).data(), bvel_cs,
          s->diffj.ColumnK(1, lev1, lon0, lat - 1).data(),
          s->diffj.ColumnK(1, lev1, lon0, lat).data(),
          s->diffj.ColumnK(1, lev1, lon0, lat + 1).data(), diffj_cs, lon0,
          nullptr);
    }
    if (calc_terms_state != nullptr) {
      CalcTerms(env, magnetic, s, calc_terms_state);
    }
    g_iter_probe.Mark(5);
    PeriodicLons3d(grid, env.domain, env.ntask_lon, 1, lev1, lat0, lat1,
                   &s->opout_sub);
    g_iter_probe.Mark(6);
    g_iter_probe.Finish();
    return;
  }

  const std::size_t opj_rs = opj_cs * s->bdotdh_opj.Extent()[1];
  const std::size_t opb_cs = s->opb.Extent()[0];
  const std::size_t opb_rs = opb_cs * s->opb.Extent()[1];
  const std::size_t bvel_rs = bvel_cs * s->bvel.Extent()[1];
  const std::size_t diffj_rs = diffj_cs * s->diffj.Extent()[1];
  for (int lat = lat0; lat <= lat1; ++lat) {
    const double cs_lat = c.Cs(lat);
    const double inv_cs_re = inv_re / cs_lat;
    const double idx = 1.0 / (cs_lat * dlamda);
    const double idz = 1.0 / dphi;
    for (int i = lon0; i <= lon1; ++i) {
      const double bx_fac = magnetic.bx(i, lat) * inv_2dlam_re * inv_cs_re;
      const double by_fac = magnetic.by(i, lat) * inv_2dphi_re * inv_re;
      const double bz = magnetic.bz(i, lat);
      const double bmod2 = magnetic.bmod2(i, lat);
      const double wfac = bmod2 * bmod2 * (0.5 * inv_re);
      const double dvb = s->dvb(i, lat);

      const double* __restrict__ ui_p =
          use_prefactored ? s->diffexp.ColumnK(1, lev1, i, lat).data()
                          : state.ui.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ vi_p =
          use_prefactored ? s->vdotn_h.ColumnK(1, lev1, i, lat).data()
                          : state.vi.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ scht_p =
          use_prefactored ? s->dtpopdz.ColumnK(1, lev1, i, lat).data()
                          : state.scht.ColumnK(1, lev1, i, lat, itp).data();
      const double* __restrict__ opj_p =
          s->bdotdh_opj.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ opj_e = opj_p + opj_cs;
      const double* __restrict__ opj_w = opj_p - opj_cs;
      const double* __restrict__ opj_n = opj_p + opj_rs;
      const double* __restrict__ opj_s = opj_p - opj_rs;
      const double* __restrict__ dj_p = s->dj.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ obc_p = s->opb.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ obe_p = obc_p + opb_cs;
      const double* __restrict__ obw_p = obc_p - opb_cs;
      const double* __restrict__ obn_p = obc_p + opb_rs;
      const double* __restrict__ obs_p = obc_p - opb_rs;
      const double* __restrict__ bvc_p =
          s->bvel.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ bve_p = bvc_p + bvel_cs;
      const double* __restrict__ bvw_p = bvc_p - bvel_cs;
      const double* __restrict__ bvn_p = bvc_p + bvel_rs;
      const double* __restrict__ bvs_p = bvc_p - bvel_rs;
      const double* __restrict__ djc_p =
          s->diffj.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ dje_p = djc_p + diffj_cs;
      const double* __restrict__ djw_p = djc_p - diffj_cs;
      const double* __restrict__ djn_p = djc_p + diffj_rs;
      const double* __restrict__ djs_p = djc_p - diffj_rs;
      const double* __restrict__ prod_p =
          s->op_prod.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ sm_p =
          s->optm1_smooth.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ rhs_p =
          s->explicit_rhs.ColumnK(1, lev1, i, lat).data();

      const double ubc = s->ubcrhs(i, lat);
      const double lbc = s->lbcrhs(i, lat);

      if (use_prefactored) {
        auto eval_fast =
            [&](std::size_t n,
                double dbdotdh_opjdz) __attribute__((always_inline)) {
              const double bdzdvb_op =
                  bz * dbdotdh_opjdz * scht_p[n] + dvb * opj_p[n];
              const double bdotdh_diff = bx_fac * (opj_e[n] - opj_w[n]) +
                                         by_fac * (opj_n[n] - opj_s[n]);
              const double bdotdh_bvel = bx_fac * (bve_p[n] - bvw_p[n]) +
                                         by_fac * (bvn_p[n] - bvs_p[n]);
              const double bdotdh_op = dj_p[n] * bz *
                                       (bx_fac * (dje_p[n] - djw_p[n]) +
                                        by_fac * (djn_p[n] - djs_p[n]));
              const double diffexp = bdzdvb_op + bdotdh_diff + bdotdh_op;
              const double vh = ui_p[n] * (obe_p[n] - obw_p[n]) +
                                vi_p[n] * (obn_p[n] - obs_p[n]);
              return vh + bdotdh_bvel - diffexp - prod_p[n] - sm_p[n] * dt_coef;
            };
        rhs_p[0] = eval_fast(0, (opj_p[1] - opj_p[0]) * odz) - lbc -
                   (lev1 == 2 ? ubc : 0.0);
#pragma GCC ivdep
        for (int k = 2; k <= lev1 - 2; ++k) {
          const std::size_t n = static_cast<std::size_t>(k - 1);
          rhs_p[n] = eval_fast(n, (opj_p[n + 1] - opj_p[n - 1]) * hdz);
        }
        if (lev1 > 2) {
          const std::size_t n = static_cast<std::size_t>(lev1 - 2);
          rhs_p[n] = eval_fast(n, (opj_p[n + 1] - opj_p[n - 1]) * hdz) - ubc;
        }
      } else {
        auto eval_k = [&](std::size_t n, double uii, double vii,
                          double dbdotdh_opjdz) __attribute__((always_inline)) {
          const double bdzdvb_op =
              bz * dbdotdh_opjdz / scht_p[n] + dvb * opj_p[n];
          const double bdotdh_diff =
              bx_fac * (opj_e[n] - opj_w[n]) + by_fac * (opj_n[n] - opj_s[n]);
          const double bdotdh_bvel =
              bx_fac * (bve_p[n] - bvw_p[n]) + by_fac * (bvn_p[n] - bvs_p[n]);
          const double bdotdh_op =
              dj_p[n] * bz *
              (bx_fac * (dje_p[n] - djw_p[n]) + by_fac * (djn_p[n] - djs_p[n]));
          const double diffexp = bdzdvb_op + bdotdh_diff + bdotdh_op;
          const double vh = wfac * (uii * idx * (obe_p[n] - obw_p[n]) +
                                    vii * idz * (obn_p[n] - obs_p[n]));
          return vh + bdotdh_bvel - diffexp - prod_p[n] - sm_p[n] * dt_coef;
        };

        {
          const double uii = 0.5 * (ui_p[0] + ui_p[1]);
          const double vii = 0.5 * (vi_p[0] + vi_p[1]);
          const double dbdotdh_opjdz = (opj_p[1] - opj_p[0]) * odz;
          rhs_p[0] = eval_k(0, uii, vii, dbdotdh_opjdz) - lbc -
                     (lev1 == 2 ? ubc : 0.0);
        }
#pragma GCC ivdep
        for (int k = 2; k <= lev1 - 2; ++k) {
          const std::size_t n = static_cast<std::size_t>(k - 1);
          const double uii = 0.5 * (ui_p[n] + ui_p[n + 1]);
          const double vii = 0.5 * (vi_p[n] + vi_p[n + 1]);
          const double dbdotdh_opjdz = (opj_p[n + 1] - opj_p[n - 1]) * hdz;
          rhs_p[n] = eval_k(n, uii, vii, dbdotdh_opjdz);
        }
        if (lev1 > 2) {
          const std::size_t n = static_cast<std::size_t>(lev1 - 2);
          const double uii = 0.5 * (ui_p[n] + ui_p[n + 1]);
          const double vii = 0.5 * (vi_p[n] + vi_p[n + 1]);
          const double dbdotdh_opjdz = (opj_p[n + 1] - opj_p[n - 1]) * hdz;
          rhs_p[n] = eval_k(n, uii, vii, dbdotdh_opjdz) - ubc;
        }
        if (lev1 > 1) {
          const std::size_t n = static_cast<std::size_t>(lev1 - 1);
          const double uii = 1.5 * ui_p[n] - 0.5 * ui_p[n - 1];
          const double vii = 1.5 * vi_p[n] - 0.5 * vi_p[n - 1];
          const double dbdotdh_opjdz = (opj_p[n] - opj_p[n - 1]) * odz;
          rhs_p[n] = eval_k(n, uii, vii, dbdotdh_opjdz);
        }
      }
    }
    if (use_prefactored) {
      SolveTridiagonalPreFactored(*s, lev1, lon0, lon1, nlonp4, lat,
                                  &s->opout_sub);
    }
  }

  g_iter_probe.Mark(5);
  if (!use_prefactored) {
    for (int lat = lat0; lat <= lat1; ++lat) {
      SolveTridiagonal(s->p_coeff.LongitudeSlice(lon0, lon1, lat),
                       s->q_coeff.LongitudeSlice(lon0, lon1, lat),
                       s->r_coeff.LongitudeSlice(lon0, lon1, lat),
                       s->explicit_rhs.LongitudeSlice(lon0, lon1, lat),
                       s->opout_sub.LongitudeSlice(lon0, lon1, lat), 1, lev1, 1,
                       lev1 - 1, lon0, lon1, nlonp4);
      for (int i = lon0; i <= lon1; ++i) {
        s->opout_sub(lev1, i, lat) = Extrapolate(
            s->opout_sub(lev1 - 1, i, lat), s->opout_sub(lev1 - 2, i, lat));
      }
    }
  }
  if (calc_terms_state != nullptr) {
    CalcTerms(env, magnetic, s, calc_terms_state);
  }
  PeriodicLons3d(grid, env.domain, env.ntask_lon, 1, lev1, lat0, lat1,
                 &s->opout_sub);
  g_iter_probe.Mark(6);
  g_iter_probe.Finish();
}

}  // namespace

void IterateOplus(const OplusEnvironment& env, const OplusMagnetic& magnetic,
                  const State& state, OplusScratch* s) {
  s->EnsureDiag();
  IterateOplusCore(env, magnetic, state, s, false, nullptr);
}

void CalcTerms(const OplusEnvironment& env, const OplusMagnetic& magnetic,
               OplusScratch* s, State* state) {
  const int lev1 = LevLast(env.grid);
  const int lon0 = env.domain.Lon0(), lon1 = env.domain.Lon1();
  const int lat0 = env.domain.Lat0(), lat1 = env.domain.Lat1();
  const int itp = state->itp;
  const double boltz = env.constants.Boltz();
  // Fe/Fn = Fa * cos(I) * (sndec|csdec), where Fa is O+ partial pressure
  // gradient (oplus.F:1151-1156). The seven quantities wd/fa/dopdt/op_loss_out/
  // diffsum/driftsum/windsum in the same section only feed addfld diagnostic
  // breakdowns (PARVEL/PARDRAG_U/PARDRAG_V/DOPDT/OP_PROD/OP_LOSS/OP_DIFF/
  // OP_DRIFT/OP_WIND); secondary-history support comes in WP6, so skip for now.
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      const double sin_dip = std::sin(magnetic.dipmag(i, lat));
      const double cos_dip = std::cos(magnetic.dipmag(i, lat));
      const double sndec = magnetic.sndec(i, lat);
      const double csdec = magnetic.csdec(i, lat);
      const double fe_fac = (kFaNumerator * boltz * sin_dip * cos_dip * sndec) /
                            (kFaDenominator * kMp);
      const double fn_fac = (kFaNumerator * boltz * sin_dip * cos_dip * csdec) /
                            (kFaDenominator * kMp);
      const double* __restrict__ p_dj =
          s->diffj.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ p_xn =
          state->xnmbar.ColumnK(1, lev1, i, lat, itp).data();
      double* __restrict__ p_fe = state->fe.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ p_fn = state->fn.ColumnK(1, lev1, i, lat).data();
#pragma GCC ivdep
      for (int k = 0; k < lev1; ++k) {
        const double ratio = p_dj[k] / p_xn[k];
        p_fe[k] = ratio * fe_fac;
        p_fn[k] = ratio * fn_fac;
      }
    }
  }
}

void PostOplus(const OplusEnvironment& env, const OplusMagnetic& magnetic,
               OplusScratch* s) {
  const Grid& grid = env.grid;
  const int lev1 = LevLast(grid);
  const int lon0 = env.domain.Lon0(), lon1 = env.domain.Lon1();
  const int lat0 = env.domain.Lat0(), lat1 = env.domain.Lat1();
  const IonosphereSpec& spec = env.ionosphere;
  // "Smooth floor" is Gaussian in latitude x logistic in height
  // (oplus.F:1012-1037, changed from two Gaussians in 2024/08). Skip the whole
  // block if any of the four keys is missing -- non-negative clamping and time
  // smoothing still run as usual.
  if (spec.opfloor != 0.0 && spec.oprate != 0.0 && spec.oplev.has_value() &&
      spec.oplatwidth != 0.0) {
    const double rtd = env.constants.Rtd();
    const double inv_width = rtd / spec.oplatwidth;
    static thread_local std::vector<double> z_fac;
    z_fac.resize(static_cast<std::size_t>(lev1));
    for (int k = 1; k <= lev1; ++k) {
      z_fac[static_cast<std::size_t>(k - 1)] =
          spec.opfloor /
          (1.0 + std::exp(-spec.oprate * (grid.Zpmid(k) - *spec.oplev)));
    }
    const double* __restrict__ pz = z_fac.data();
    for (int lat = lat0; lat <= lat1; ++lat) {
      for (int i = lon0; i <= lon1; ++i) {
        const double lat_factor = magnetic.rlatm(i, lat) * inv_width;
        const double lat_exp = std::exp(-(lat_factor * lat_factor));
        double* __restrict__ out_p =
            s->opout_sub.ColumnK(1, lev1, i, lat).data();
#pragma GCC ivdep
        for (int k = 0; k < lev1; ++k) {
          const double opmin = lat_exp * pz[k];
          if (out_p[k] < opmin) {
            out_p[k] = opmin;
          }
        }
      }
    }
  }
  const double dts = env.constants.Dtsmooth();
  const double dtsd2 = env.constants.DtsmoothDiv2();
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      const double* __restrict__ op_p =
          s->op_sub.ColumnK(1, lev1, i, lat).data();
      const double* __restrict__ om_p =
          s->optm1_sub.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ out_p = s->opout_sub.ColumnK(1, lev1, i, lat).data();
      double* __restrict__ om_out_p =
          s->optm1out_sub.ColumnK(1, lev1, i, lat).data();
#pragma GCC ivdep
      for (int k = 1; k <= lev1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - 1);
        if (out_p[n] < 0.0) {
          out_p[n] = 0.0;
        }
        om_out_p[n] = dts * op_p[n] + dtsd2 * (om_p[n] + out_p[n]);
      }
    }
  }
}

// Phase timing for AdvanceOplus (TIEGCM_PHASE_TIMING=1). oplus is the largest
// dynamics block in [dyn] at np16, consisting internally of "one prep + ten
// substeps (smooth, tridiagonal solve, ring filter, post, two halo exchanges,
// one bulk copyback)" -- splitting it reveals which substep step dominates.
PhaseProbe g_oplus_probe("oplus", {"prep", "entry", "smooth", "iterate",
                                   "filter", "post", "halo", "copyback"});

void AdvanceOplus(const OplusEnvironment& env, const OplusMagnetic& magnetic,
                  const GlobalRingFilter& op_filter,
                  const ThermalWorkspace& work, OplusScratch* s, State* state) {
  const Grid& grid = env.grid;
  const int lev1 = LevLast(grid);
  const int lon0 = env.domain.Lon0(), lon1 = env.domain.Lon1();
  const int lat0 = env.domain.Lat0(), lat1 = env.domain.Lat1();
  const int nlonp4 = grid.Nlonp4();

  g_oplus_probe.Restart();
  PrepOplusCore(env, magnetic, work, s, state, false);
  g_oplus_probe.Mark(0);

  // Entry copy including halos (oplus.F:90-97): contiguous ColumnK copy.
  const std::size_t col_bytes = static_cast<std::size_t>(lev1) * sizeof(double);
  for (int lat = lat0 - 2; lat <= lat1 + 2; ++lat) {
    for (int i = lon0 - 2; i <= lon1 + 2; ++i) {
      std::memcpy(s->op_sub.ColumnK(1, lev1, i, lat).data(),
                  state->op.ColumnK(1, lev1, i, lat, state->itp).data(),
                  col_bytes);
      std::memcpy(s->optm1_sub.ColumnK(1, lev1, i, lat).data(),
                  state->op_nm.ColumnK(1, lev1, i, lat, state->itp).data(),
                  col_bytes);
    }
  }

  g_oplus_probe.Mark(1);
  const bool fused_serial = state->itp_halos_valid && env.ntask_lon == 1 &&
                            env.ntask_lat == 1 && lat0 == 1 &&
                            lat1 == grid.Nlat() && grid.Nlat() >= 4 &&
                            lon0 == 1 && lon1 == nlonp4;
  for (int istep = 1; istep <= env.nstep_sub; ++istep) {
    if (!fused_serial) {
      SmoothOplus(env, s);
    }
    g_oplus_probe.Mark(2);
    IterateOplusCore(env, magnetic, *state, s, true,
                     (istep == env.nstep_sub) ? state : nullptr, fused_serial);
    // filter_op (oplus.F:117-118 and 1207-1292): order 3, name='OPLUS' selects
    // ringfilter's piecewise-quadratic branch. Operates only on lon0:lon1 x
    // lat0:lat1, leaving halos untouched.
    g_oplus_probe.Mark(3);
    FilterUpdated(nlonp4, &s->opout_sub, 1, lev1, lon0, lon1, lat0, lat1,
                  op_filter, 3, RingFilterKind::kOplus);
    g_oplus_probe.Mark(4);
    PostOplus(env, magnetic, s);
    g_oplus_probe.Mark(5);
    // Polar-row and zonal-merge sync + meridional exchange (oplus.F:128-147).
    ExchangePoleAndHalo3d(grid, env.domain, env.ntask_lon, env.ntask_lat,
                          {&s->opout_sub, &s->optm1out_sub});
    g_oplus_probe.Mark(6);
    if (istep < env.nstep_sub) {
      std::swap(s->op_sub, s->opout_sub);
      std::swap(s->optm1_sub, s->optm1out_sub);
    }
  }

  g_oplus_probe.Mark(7);
  for (int lat = lat0 - 2; lat <= lat1 + 2; ++lat) {
    for (int i = lon0 - 2; i <= lon1 + 2; ++i) {
      std::memcpy(state->op.ColumnK(1, lev1, i, lat, state->itc).data(),
                  s->opout_sub.ColumnK(1, lev1, i, lat).data(), col_bytes);
      std::memcpy(state->op_nm.ColumnK(1, lev1, i, lat, state->itc).data(),
                  s->optm1out_sub.ColumnK(1, lev1, i, lat).data(), col_bytes);
    }
  }
  g_oplus_probe.Finish();
}

}  // namespace tiegcm
