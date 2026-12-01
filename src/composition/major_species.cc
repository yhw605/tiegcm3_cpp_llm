#include "major_species.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

#include "advec.h"
#include "inverse.h"
#include "mutual_diffusion.h"
#include "smooth.h"
#include "vmath.h"

namespace tiegcm {
namespace {

// small from comp.F:95. Note that minor.F:82 uses 1e-12—the two files hardcode
// floors differing by three orders of magnitude; do not "unify" them.
constexpr double kSmall = 1.0e-9;
// Thermal diffusion coefficient from comp.F:90 (for the helium row only).
constexpr double kThdiffalpha = -0.38;

// Fortran io2/io1/ihe = 1/2/3 (comp.F:51).
constexpr int kO2 = 1;
constexpr int kO1 = 2;
constexpr int kHe = 3;

// Sub-phase timing for comp. Matches the [dyn] probes in dynamics_step: reads
// the clock only when TIEGCM_PHASE_TIMING=1 and prints two per-call-average lines
// per rank on process exit (one physics step = one call). When off, each boundary
// reduces to a predictable branch without reading the clock or writing stderr—kept
// because comp's internal profile (3x3 inversion, block-tridiagonal sweep, strided
// gama) is only visible when broken into segments.
struct CompProbe {
  ~CompProbe() {
    if (calls == 0 || !on) {
      return;
    }
    std::fprintf(
        stderr,
        "[comp avg] setup %.4f advect %.4f dfactor %.4f diff_fac %.4f "
        "init %.4f height %.4f back %.4f heclamp %.4f filters %.4f (n=%d)\n",
        setup / calls, advect / calls, dfactor / calls, diff_fac / calls,
        init / calls, height / calls, back / calls, heclamp / calls,
        filters / calls, calls);
    std::fprintf(stderr,
                 "[comp height] ep %.4f eddy %.4f asm %.4f fk %.4f bnd %.4f "
                 "blk %.4f qk %.4f inv %.4f wkv %.4f (n=%d)\n",
                 seg[0] / calls, seg[1] / calls, seg[3] / calls, seg[4] / calls,
                 seg[5] / calls, seg[6] / calls, seg[7] / calls, seg[8] / calls,
                 seg[9] / calls, calls);
  }
  const bool on = [] {
    const char* e = std::getenv("TIEGCM_PHASE_TIMING");
    return e != nullptr && e[0] == '1';
  }();
  double setup = 0, advect = 0, dfactor = 0, diff_fac = 0, init = 0, height = 0,
         back = 0, heclamp = 0, filters = 0;
  // Segments of the main height loop: 0=ep/alpha_at, 1=eddy & common terms,
  // 3=block assembly pk/qk/rk, 4=fk, 5=two boundaries, 6=block copy (keep_blocks),
  // 7=qk-=pk*gama, 8=wkm1 inversion, 9=wkv1/gama/zz. Slot 2 is unused (the old
  // mol segment was folded into 3).
  double seg[10] = {};
  int calls = 0;
} g_comp_probe;

using CompClock = std::chrono::steady_clock;

void CompRestart(CompClock::time_point* mark) {
  if (g_comp_probe.on) {
    *mark = CompClock::now();
  }
}
void CompMark(double* acc, CompClock::time_point* mark) {
  if (!g_comp_probe.on) {
    return;
  }
  *acc += std::chrono::duration<double>(CompClock::now() - *mark).count();
  *mark = CompClock::now();
}

}  // namespace

// Column kernel for enforce_n2 (comp.F:990-1015): above the first ktop where
// n2<0.01, extrapolate in place via exp(n2top+dn2dz*(z-zmtop))/xnmbar*rmass^{-1}.
// n2 is the clamped column; xnmbar/zpmid use the same 0-based index (k-lev0) as n2;
// dz is log-pressure spacing. If ktop==lev0, Fortran would read lev0-1 (out of bounds);
// treated as not triggered here (physically N2~0.8 at the lower boundary cannot trigger).
void EnforceN2Column(std::span<double> n2, std::span<const double> xnmbar,
                     std::span<const double> zpmid, double dz, double rinv,
                     int lev0, int lev1) {
  const int n = lev1 - lev0 + 1;
  if (static_cast<int>(n2.size()) < n || static_cast<int>(xnmbar.size()) < n ||
      static_cast<int>(zpmid.size()) < n) {
    return;
  }
  int ktop = lev1 + 1;
  for (int k = lev0; k <= lev1; ++k) {
    if (n2[static_cast<std::size_t>(k - lev0)] < 0.01) {
      ktop = k;
      break;
    }
  }
  if (ktop >= lev1 || ktop <= lev0) {
    return;
  }
  const std::size_t top = static_cast<std::size_t>(ktop - lev0);
  const double n2top = std::log(n2[top] * xnmbar[top] * rinv);
  const double n2top1 = std::log(n2[top - 1] * xnmbar[top - 1] * rinv);
  const double dn2dz = (n2top - n2top1) / dz;
  const double zmtop = zpmid[top];
  for (int k = ktop + 1; k <= lev1; ++k) {
    const std::size_t c = static_cast<std::size_t>(k - lev0);
    n2[c] = std::exp(n2top + dn2dz * (zpmid[c] - zmtop)) / xnmbar[c] / rinv;
  }
}

MajorSpeciesScratch::MajorSpeciesScratch(const Grid& grid, const int lon0,
                                         const int lon1, const int lat0,
                                         const int lat1)
    : o2_upd({1, lon0, lat0}, {grid.Nlevp1(), lon1, lat1}),
      o1_upd({1, lon0, lat0}, {grid.Nlevp1(), lon1, lat1}),
      he_upd({1, lon0, lat0}, {grid.Nlevp1(), lon1, lat1}),
      block_p({1, lon0, 1, 1}, {grid.Nlevp1(), lon1, 3, 3}),
      block_q({1, lon0, 1, 1}, {grid.Nlevp1(), lon1, 3, 3}),
      block_r({1, lon0, 1, 1}, {grid.Nlevp1(), lon1, 3, 3}),
      block_f({1, lon0, 1}, {grid.Nlevp1(), lon1, 3}),
      gama({lon0, 1, 1, 1}, {lon1, grid.Nlevp1(), 3, 3}),
      zz({lon0, 1, 1}, {lon1, grid.Nlevp1(), 3}),
      upd({lon0, 1, 1}, {lon1, grid.Nlevp1(), 3}),
      diff_fac({1, lon0, 1}, {grid.Nlevp1(), lon1, 3}),
      eddyp({1, lon0, 1}, {grid.Nlevp1(), lon1, 1}),
      eddyq({1, lon0, 1}, {grid.Nlevp1(), lon1, 1}),
      eddyr({1, lon0, 1}, {grid.Nlevp1(), lon1, 1}),
      ak({lon0, 1, 1, 1}, {lon1, 3, 3, 2}),
      ep({lon0, 1, 1}, {lon1, 3, 2}),
      pk({lon0, 1, 1}, {lon1, 3, 3}),
      qk({lon0, 1, 1}, {lon1, 3, 3}),
      rk({lon0, 1, 1}, {lon1, 3, 3}),
      wkm1({lon0, 1, 1}, {lon1, 3, 3}),
      fk({lon0, 1, 1}, {lon1, 3, 1}),
      wkv1({lon0, 1, 1}, {lon1, 3, 1}),
      ps0({lon0, 1, 1}, {lon1, 3, 1}),
      flx_he_field(lon0, lon1, lat0, lat1),
      flx_arg(lon0, lon1, lat0, lat1) {
  const int nlev = grid.Nlevp1();
  const int nlon = lon1 - lon0 + 1;
  const std::size_t nl = static_cast<std::size_t>(nlon);
  const std::size_t cnt = static_cast<std::size_t>(nlev) * nl;
  wks1.resize(nl);
  wks3.resize(nl);
  wks4.resize(nl);
  embar0.resize(nl);
  dfactor.resize(nl);
  flx00.resize(nl);
  alpha22.resize(nl);
  alpha23.resize(nl);
  alpha32.resize(nl);
  alpha33.resize(nl);
  wsp_a.resize(nl);
  wsr_a.resize(nl);
  wsq_a.resize(nl);
  epm.resize(3 * nl);
  epp.resize(3 * nl);
  flx_he.assign(nl, 0.0);
  o2_advec.resize(cnt);
  o1_advec.resize(cnt);
  he_advec.resize(cnt);
  o2nm_smooth.resize(cnt);
  o1nm_smooth.resize(cnt);
  henm_smooth.resize(cnt);
  fscol.resize(nl);
  g_ek.resize(nl);
  g_ek1.resize(nl);
  g_tn0.resize(nl);
  g_tn1.resize(nl);
  g_o20.resize(nl);
  g_o21.resize(nl);
  g_o10.resize(nl);
  g_o11.resize(nl);
  g_he0.resize(nl);
  g_he1.resize(nl);
  n2col.resize(static_cast<std::size_t>(nlev));
  xncol.resize(static_cast<std::size_t>(nlev));
  zpcol.resize(static_cast<std::size_t>(nlev));
  for (int k = 1; k <= nlev; ++k) {
    zpcol[static_cast<std::size_t>(k - 1)] = grid.Zpmid(k);
  }
}

void AdvanceMajorSpecies(const MajorSpeciesEnvironment& env,
                         const MajorChemistry& fs, MajorSpeciesScratch* scratch,
                         const ThermalWorkspace& work, State* state) {
  const DerivedConstants& constants = *env.constants;
  const Grid& grid = *env.grid;
  const Domain& domain = *env.domain;
  const int lev0 = 1;
  const int lev1 = grid.Nlevp1();
  const int lon0 = domain.Lon0();
  const int lon1 = domain.Lon1();
  const int lat0 = domain.Lat0();
  const int lat1 = domain.Lat1();
  const int lon_max = grid.Nlonp4();
  const int itp = state->itp;
  const int itc = state->itc;
  const int nlev = lev1 - lev0 + 1;
  const int nlon = lon1 - lon0 + 1;
  const int count = nlev * nlon;
  const double dz = constants.Dz();

  // comp.F:347-350. RHS fk is finalized only over this longitude slice (the loop
  // at lines 550-557 below); periodic columns retain the partial -fs value, while
  // time smoothing and clamping run over the full lon0:lon1 range.
  int lonbeg = lon0;
  int lonend = lon1;
  if (lon0 == 1) lonbeg = 3;
  if (lon1 == lon_max) lonend = lon1 - 2;

  CompClock::time_point tmark;
  CompRestart(&tmark);
  // ---- Reuse scratch work arrays (zero per-step allocations) ----
  Field<3>& diff_fac = scratch->diff_fac;
  std::vector<double>& flx_he = scratch->flx_he;
  std::fill(flx_he.begin(), flx_he.end(), 0.0);
  Surface& flx_he_field = scratch->flx_he_field;
  if (env.calc_helium && env.helium_laplacian) {
    Surface& flx_arg = scratch->flx_arg;
    const double flxwks = -constants.P0() * constants.Expz(lev1 - 1) *
                          constants.Expzmid() *
                          std::sqrt(0.5 * std::pow(constants.Gask(), 3.0) *
                                    std::pow(constants.RmassInvHe(), 5.0) /
                                    DerivedConstants::Pi()) /
                          std::pow(constants.Re() * constants.Grav(), 2.0);
    for (int lat = lat0; lat <= lat1; ++lat) {
      for (int i = lon0; i <= lon1; ++i) {
        const double tn = state->tn(lev1 - 1, i, lat, itp);
        const double he_sum =
            state->he(lev1, i, lat, itp) + state->he(lev1 - 1, i, lat, itp);
        const double mbar_sum =
            state->mbar(lev1, i, lat, itp) + state->mbar(lev1 - 1, i, lat, itp);
        flx_arg(i, lat) = flxwks * (1.0 + tn / 3330.0) * mbar_sum *
                          std::pow(tn, 1.5) * he_sum;
      }
    }
    env.helium_laplacian(flx_arg, &flx_he_field);
  }
  std::vector<double>& o2_advec = scratch->o2_advec;
  std::vector<double>& o1_advec = scratch->o1_advec;
  std::vector<double>& he_advec = scratch->he_advec;
  std::vector<double>& o2nm_smooth = scratch->o2nm_smooth;
  std::vector<double>& o1nm_smooth = scratch->o1nm_smooth;
  std::vector<double>& henm_smooth = scratch->henm_smooth;
  (void)count;

  // 4-column batched block-tridiagonal local workspace (~22 KB total, resident in L1 cache):
  // gama_loc(kk, r, c, b) of size nlev*36, zz_loc(kk, r, b) of size nlev*12.
  static thread_local std::vector<double> gama_loc;
  static thread_local std::vector<double> zz_loc;
  gama_loc.resize(static_cast<std::size_t>(nlev) * 36);
  zz_loc.resize(static_cast<std::size_t>(nlev) * 12);
  double* __restrict__ p_gama = gama_loc.data();
  double* __restrict__ p_zz = zz_loc.data();

  const double rdz = 1.0 / dz;
  const double dtx2inv = constants.Dtx2inv();
  const double rO2c = constants.RmassO2();
  const double rO1c = constants.RmassO1();
  const double rHec = constants.RmassHe();
  const double riO2 = constants.RmassInvO2();
  const double riO1 = constants.RmassInvO1();
  const double riHe = constants.RmassInvHe();
  const double riN2 = constants.RmassInvN2();
  const double expzmid_inv = constants.ExpzmidInv();
  const double expzmid = constants.Expzmid();
  const double inv_tau = 1.0 / kTau;
  const double flx00_const = riN2 * constants.P0() / (kTau * constants.Grav());

  CompMark(&g_comp_probe.setup, &tmark);
  for (int lat = lat0; lat <= lat1; ++lat) {
    CompRestart(&tmark);
    if (env.calc_helium) {
      for (int i = lon0; i <= lon1; ++i) {
        flx_he[static_cast<std::size_t>(i - lon0)] = flx_he_field(i, lat);
      }
    }
    // ---- Advection and 4th-order smoothing of n-1 level (comp.F:135-144) ----
    // Fortran precomputes all three for every latitude into global-shaped arrays
    // **before** the main latitude loop, but both advec and smooth read only the
    // current latitude band (±2 halo) and write only this latitude, and the main
    // loop reads back at the same lat => moving them inside the loop is bitwise
    // identical and eliminates six global-shaped buffers.
    HorizontalAdvection(constants, *state, state->o2, itp, lev0, lev1, lon0,
                        lon1, lon_max, lat, o2_advec.data());
    HorizontalAdvection(constants, *state, state->o1, itp, lev0, lev1, lon0,
                        lon1, lon_max, lat, o1_advec.data());
    HorizontalAdvection(constants, *state, state->he, itp, lev0, lev1, lon0,
                        lon1, lon_max, lat, he_advec.data());
    ShapiroSmooth(constants, state->o2_nm, itp, lev0, lev1, lon0, lon1, lat,
                  lat, lon_max, o2nm_smooth.data());
    ShapiroSmooth(constants, state->o1_nm, itp, lev0, lev1, lon0, lon1, lat,
                  lat, lon_max, o1nm_smooth.data());
    ShapiroSmooth(constants, state->he_nm, itp, lev0, lev1, lon0, lon1, lat,
                  lat, lon_max, henm_smooth.data());

    CompMark(&g_comp_probe.advect, &tmark);
    CompRestart(&tmark);
    // ---- dfactor (comp.F:158-160): constant across a latitude, hoisted to scalar ----
    const double rlat = grid.Glat(lat) * constants.Dtr();
    const double df_lat =
        (std::abs(rlat) - constants.Pi() / 4.5 >= 0.0)
            ? (constants.Hor() + 1.0)
            : (constants.Hor() +
               0.5 * (1.0 + std::sin(constants.Pi() *
                                     (std::abs(rlat) - constants.Pi() / 9.0) /
                                     (constants.Pi() / 4.5))));

    CompMark(&g_comp_probe.dfactor, &tmark);
    CompRestart(&tmark);
    // ---- diff_fac: mutual-diffusion correction for He and O2/O/N2 at 3 interfaces (comp.F:167-181) ----
    for (int i = lon0; i <= lon1; ++i) {
      const double* __restrict__ p_tn =
          state->tn.ColumnK(lev0, lev1, i, lat, itp).data();
      const double tlbc_i = (*env.tlbc)(i, lat);
      double* __restrict__ df1 = diff_fac.ColumnK(lev0, lev1, i, 1).data();
      double* __restrict__ df2 = diff_fac.ColumnK(lev0, lev1, i, 2).data();
      double* __restrict__ df3 = diff_fac.ColumnK(lev0, lev1, i, 3).data();
      const double c0 = 1.75 - kSs[0];
      const double c1 = 1.75 - kSs[1];
      const double c2 = 1.75 - kSs[2];
      int k = 0;
      for (; k + 4 <= nlev; k += 4) {
        double x[4];
        for (int t = 0; t < 4; ++t) {
          const int kk = k + t;
          const double ti =
              (kk == 0) ? tlbc_i
                        : ((kk == nlev - 1) ? p_tn[kk - 1]
                                            : 0.5 * (p_tn[kk - 1] + p_tn[kk]));
          x[t] = ti / kT00;
        }
        PowC4Triple(x, c0, c1, c2, df1 + k, df2 + k, df3 + k);
      }
      for (; k < nlev; ++k) {
        const double ti =
            (k == 0) ? tlbc_i
                     : ((k == nlev - 1) ? p_tn[k - 1]
                                        : 0.5 * (p_tn[k - 1] + p_tn[k]));
        const double xr = ti / kT00;
        df1[k] = std::pow(xr, c0);
        df2[k] = std::pow(xr, c1);
        df3[k] = std::pow(xr, c2);
      }
    }

    CompMark(&g_comp_probe.diff_fac, &tmark);
    CompRestart(&tmark);

    // ---- 4-column batched vertical block-tridiagonal solve (init + height + back fused) ----
    // Columns i have no lateral coupling, and state/diff_fac/fs/advec/smooth/hd/upd
    // all have k as the unit-stride innermost axis. Batching 4 columns at a time keeps
    // ep/ak/pk/qk/rk/fk/wkm1/gama/zz pinned in ~22 KB of L1 cache with 4-way AVX2
    // vectorization, eliminating cross-longitude gathers and L1 thrashing.
    for (int i0 = lon0; i0 <= lon1; i0 += 4) {
      const int nb = std::min(4, lon1 - i0 + 1);
      int ii[4];
      bool in_interior[4];
      double flx_he_b[4];
      const double* mbar_p[4];
      const double* tn_p[4];
      const double* o2_p[4];
      const double* o1_p[4];
      const double* he_p[4];
      const double* om_p[4];
      const double* df1_p[4];
      const double* df2_p[4];
      const double* df3_p[4];
      const double* hd2_p[4];
      const double* hd1_p[4];
      const double* hdh_p[4];
      const double* adv2_p[4];
      const double* adv1_p[4];
      const double* advh_p[4];
      const double* sm2_p[4];
      const double* sm1_p[4];
      const double* smh_p[4];
      const double* fs_p[3][4][4];
      double* upd2_p[4];
      double* upd1_p[4];
      double* updh_p[4];
      for (int b = 0; b < 4; ++b) {
        const int i = std::min(i0 + b, lon1);
        ii[b] = i;
        in_interior[b] = (i >= lonbeg && i <= lonend);
        const std::size_t x = static_cast<std::size_t>(i - lon0);
        flx_he_b[b] = flx_he[x];
        mbar_p[b] = state->mbar.ColumnK(lev0, lev1, i, lat, itp).data();
        tn_p[b] = state->tn.ColumnK(lev0, lev1, i, lat, itp).data();
        o2_p[b] = state->o2.ColumnK(lev0, lev1, i, lat, itp).data();
        o1_p[b] = state->o1.ColumnK(lev0, lev1, i, lat, itp).data();
        he_p[b] = state->he.ColumnK(lev0, lev1, i, lat, itp).data();
        om_p[b] = state->omega.ColumnK(lev0, lev1, i, lat, itp).data();
        df1_p[b] = diff_fac.ColumnK(lev0, lev1, i, 1).data();
        df2_p[b] = diff_fac.ColumnK(lev0, lev1, i, 2).data();
        df3_p[b] = diff_fac.ColumnK(lev0, lev1, i, 3).data();
        hd2_p[b] = work.hdo2.ColumnK(lev0, lev1, i, lat).data();
        hd1_p[b] = work.hdo1.ColumnK(lev0, lev1, i, lat).data();
        hdh_p[b] = work.hdhe.ColumnK(lev0, lev1, i, lat).data();
        const std::size_t col_off = static_cast<std::size_t>(nlev) * x;
        adv2_p[b] = o2_advec.data() + col_off;
        adv1_p[b] = o1_advec.data() + col_off;
        advh_p[b] = he_advec.data() + col_off;
        sm2_p[b] = o2nm_smooth.data() + col_off;
        sm1_p[b] = o1nm_smooth.data() + col_off;
        smh_p[b] = henm_smooth.data() + col_off;
        for (int isp = 0; isp < 3; ++isp) {
          for (int m = 0; m < 4; ++m) {
            fs_p[isp][m][b] = &fs.at(isp + 1, lev0, i, m, lat);
          }
        }
        upd2_p[b] = scratch->o2_upd.ColumnK(lev0, lev1, i, lat).data();
        upd1_p[b] = scratch->o1_upd.ColumnK(lev0, lev1, i, lat).data();
        updh_p[b] = scratch->he_upd.ColumnK(lev0, lev1, i, lat).data();
      }

      // ---- Lower-boundary seeding (k = 1/2 level: ep_prev, ak_prev, w4_prev, gama[0], zz[0]) ----
      double ep_prev[3][4];
      double ak_prev[3][3][4];
      double w4_prev[4];
      for (int b = 0; b < 4; ++b) {
        const int i = ii[b];
        const double o2_0 = o2_p[b][0];
        const double o1_0 = o1_p[b][0];
        const double he_0 = he_p[b][0];
        const double ps0_2 = env.boundary.b[0][0] * o2_0 +
                             env.boundary.b[0][1] * o1_0 +
                             env.boundary.b[0][2] * he_0 + env.boundary.fb[0];
        const double ps0_1 = env.boundary.b[1][0] * o2_0 +
                             env.boundary.b[1][1] * o1_0 +
                             env.boundary.b[1][2] * he_0 + env.boundary.fb[1];
        const double ps0_h = env.boundary.b[2][0] * o2_0 +
                             env.boundary.b[2][1] * o1_0 +
                             env.boundary.b[2][2] * he_0 + env.boundary.fb[2];
        const double e0 = mbar_p[b][0];
        const double emb0 = 1.0 / (ps0_2 * riO2 + ps0_1 * riO1 + ps0_h * riHe +
                                   (1.0 - ps0_2 - ps0_1 - ps0_h) * riN2);
        w4_prev[b] = (e0 - emb0) / (dz * (emb0 + e0));
        const double grad = (e0 - emb0) * rdz;
        const double denom = 2.0 / (emb0 + e0);
        const double tlbc_i = (*env.tlbc)(i, lat);
        ep_prev[0][b] = 1.0 - denom * (rO2c + grad);
        ep_prev[1][b] = 1.0 - denom * (rO1c + grad);
        ep_prev[2][b] =
            1.0 - denom * (rHec + grad) -
            kThdiffalpha * (tn_p[b][0] - tlbc_i) * 2.0 / (dz * tlbc_i);

        const double p2 = 0.5 * (ps0_2 + o2_0);
        const double p1 = 0.5 * (ps0_1 + o1_0);
        const double ph = 0.5 * (ps0_h + he_0);
        const double d1 = df1_p[b][0];
        const double d2 = df2_p[b][0];
        const double d3 = df3_p[b][0];
        const double a00 = -(kPhi[0][3] + (kPhi[0][1] - kPhi[0][3]) * p1 +
                             (d1 * kPhi[0][2] - kPhi[0][3]) * ph);
        const double a11 = -(kPhi[1][3] + (kPhi[1][0] - kPhi[1][3]) * p2 +
                             (d2 * kPhi[1][2] - kPhi[1][3]) * ph);
        const double a22 =
            -(d3 * kPhi[2][3] + (d1 * kPhi[2][0] - d3 * kPhi[2][3]) * p2 +
              (d2 * kPhi[2][1] - d3 * kPhi[2][3]) * p1);
        const double a01 = (kPhi[0][1] - kPhi[0][3]) * p2;
        const double a02 = (d1 * kPhi[0][2] - kPhi[0][3]) * p2;
        const double a10 = (kPhi[1][0] - kPhi[1][3]) * p1;
        const double a12 = (d2 * kPhi[1][2] - kPhi[1][3]) * p1;
        const double a20 = (d1 * kPhi[2][0] - d3 * kPhi[2][3]) * ph;
        const double a21 = (d2 * kPhi[2][1] - d3 * kPhi[2][3]) * ph;
        const double det = a00 * a11 * a22 - a00 * a12 * a21 - a01 * a10 * a22 +
                           a01 * a12 * a20 + a02 * a10 * a21 - a02 * a11 * a20;
        const double w1 = 0.5 * (emb0 + e0) * riN2 *
                          std::sqrt(std::sqrt(kT00 / tlbc_i)) * inv_tau;
        const double scale = w1 / det;
        ak_prev[0][0][b] = (a11 * a22 - a12 * a21) * scale;
        ak_prev[1][0][b] = -(a10 * a22 - a12 * a20) * scale;
        ak_prev[2][0][b] = (a10 * a21 - a11 * a20) * scale;
        ak_prev[0][1][b] = -(a01 * a22 - a02 * a21) * scale;
        ak_prev[1][1][b] = (a00 * a22 - a02 * a20) * scale;
        ak_prev[2][1][b] = -(a00 * a21 - a01 * a20) * scale;
        ak_prev[0][2][b] = (a01 * a12 - a02 * a11) * scale;
        ak_prev[1][2][b] = -(a00 * a12 - a02 * a10) * scale;
        ak_prev[2][2][b] = (a00 * a11 - a01 * a10) * scale;
      }
      std::fill_n(p_gama, 36, 0.0);
      std::fill_n(p_zz, 12, 0.0);

      double alpha22_b[4] = {}, alpha23_b[4] = {}, alpha32_b[4] = {},
             alpha33_b[4] = {}, flx00_b[4] = {};

      // ---- Main height sweep (forward elimination) ----
      for (int kk = 0; kk < nlev - 1; ++kk) {
        const int k = lev0 + kk;
        const bool top = (kk == nlev - 2);
        const double expzk = constants.Expz(k);
        const double difk_k = constants.Difk(k, env.day);
        const double difk_k1 = constants.Difk(k + 1, env.day);
        const double edp_c = expzmid_inv * difk_k;
        const double edr_c = expzmid * difk_k1;

        double ep_curr[3][4];
        double ak_curr[3][3][4];
        double wsp[4], wsr[4], wsq[4];
#pragma GCC ivdep
        for (int b = 0; b < 4; ++b) {
          const double ek = mbar_p[b][kk];
          const double ek1 = mbar_p[b][kk + 1];
          const double denom = 2.0 / (ek + ek1);
          const double grad = (ek1 - ek) * rdz;
          ep_curr[0][b] = 1.0 - denom * (rO2c + grad);
          ep_curr[1][b] = 1.0 - denom * (rO1c + grad);
          double eph = 1.0 - denom * (rHec + grad);
          const double tn0 = tn_p[b][kk];
          const double tn1 = tn_p[b][kk + 1];
          if (!top) {
            eph -= kThdiffalpha * (tn1 - tn0) / (dz * 0.5 * (tn0 + tn1));
          }
          ep_curr[2][b] = eph;

          const double p2 = 0.5 * (o2_p[b][kk] + o2_p[b][kk + 1]);
          const double p1 = 0.5 * (o1_p[b][kk] + o1_p[b][kk + 1]);
          const double ph = 0.5 * (he_p[b][kk] + he_p[b][kk + 1]);
          const double d1 = df1_p[b][kk + 1];
          const double d2 = df2_p[b][kk + 1];
          const double d3 = df3_p[b][kk + 1];
          const double a00 = -(kPhi[0][3] + (kPhi[0][1] - kPhi[0][3]) * p1 +
                               (d1 * kPhi[0][2] - kPhi[0][3]) * ph);
          const double a11 = -(kPhi[1][3] + (kPhi[1][0] - kPhi[1][3]) * p2 +
                               (d2 * kPhi[1][2] - kPhi[1][3]) * ph);
          const double a22 =
              -(d3 * kPhi[2][3] + (d1 * kPhi[2][0] - d3 * kPhi[2][3]) * p2 +
                (d2 * kPhi[2][1] - d3 * kPhi[2][3]) * p1);
          const double a01 = (kPhi[0][1] - kPhi[0][3]) * p2;
          const double a02 = (d1 * kPhi[0][2] - kPhi[0][3]) * p2;
          const double a10 = (kPhi[1][0] - kPhi[1][3]) * p1;
          const double a12 = (d2 * kPhi[1][2] - kPhi[1][3]) * p1;
          const double a20 = (d1 * kPhi[2][0] - d3 * kPhi[2][3]) * ph;
          const double a21 = (d2 * kPhi[2][1] - d3 * kPhi[2][3]) * ph;
          const double det = a00 * a11 * a22 - a00 * a12 * a21 -
                             a01 * a10 * a22 + a01 * a12 * a20 +
                             a02 * a10 * a21 - a02 * a11 * a20;
          const double ti = top ? tn0 : 0.5 * (tn0 + tn1);
          const double q = kT00 / ti;
          const double w1 =
              0.5 * (ek + ek1) * riN2 * std::sqrt(std::sqrt(q)) * inv_tau;
          const double scale = w1 / det;
          ak_curr[0][0][b] = (a11 * a22 - a12 * a21) * scale;
          ak_curr[1][0][b] = -(a10 * a22 - a12 * a20) * scale;
          ak_curr[2][0][b] = (a10 * a21 - a11 * a20) * scale;
          ak_curr[0][1][b] = -(a01 * a22 - a02 * a21) * scale;
          ak_curr[1][1][b] = (a00 * a22 - a02 * a20) * scale;
          ak_curr[2][1][b] = -(a00 * a21 - a01 * a20) * scale;
          ak_curr[0][2][b] = (a01 * a12 - a02 * a11) * scale;
          ak_curr[1][2][b] = -(a00 * a12 - a02 * a10) * scale;
          ak_curr[2][2][b] = (a00 * a11 - a01 * a10) * scale;

          const double w3 = w4_prev[b];
          const double w4 = (ek1 - ek) / (dz * (ek + ek1));
          w4_prev[b] = w4;
          const double ep_v = edp_c * (rdz - w3);
          const double er_v = edr_c * (rdz + w4);
          const double eq_v = edp_c * (rdz + w3) + edr_c * (rdz - w4);
          const double wi = 0.5 * (om_p[b][kk] + om_p[b][kk + 1]);
          wsp[b] = ep_v * df_lat + 0.5 * wi;
          wsr[b] = er_v * df_lat - 0.5 * wi;
          wsq[b] = eq_v * df_lat * rdz + dtx2inv;

          if (top) {
            alpha22_b[b] = a11;
            alpha33_b[b] = a22;
            alpha23_b[b] = a12;
            alpha32_b[b] = a21;
            flx00_b[b] = 0.5 * (ek + ek1) * flx00_const *
                         std::sqrt(std::sqrt(kT00 / tn0));
          }
        }

        double pk_l[3][3][4], qk_l[3][3][4], rk_l[3][3][4], fk_l[3][4];
        for (int m = 0; m < 3; ++m) {
          for (int isp = 0; isp < 3; ++isp) {
            const double delta = (isp == m) ? 1.0 : 0.0;
#pragma GCC ivdep
            for (int b = 0; b < 4; ++b) {
              const double akm = ak_prev[isp][m][b];
              const double akp = ak_curr[isp][m][b];
              const double ekm = ep_prev[m][b];
              const double ekp = ep_curr[m][b];
              const double molp = akm * (rdz + ekm * 0.5);
              const double molr = akp * (rdz - ekp * 0.5);
              const double molq =
                  akm * (rdz - ekm * 0.5) + akp * (rdz + ekp * 0.5);
              const double fs_v = fs_p[isp][m + 1][b][kk];
              pk_l[isp][m][b] = molp * rdz - expzk * wsp[b] * delta * rdz;
              rk_l[isp][m][b] = molr * rdz - expzk * wsr[b] * delta * rdz;
              qk_l[isp][m][b] = -molq * rdz + expzk * (wsq[b] * delta - fs_v);
            }
          }
        }

#pragma GCC ivdep
        for (int b = 0; b < 4; ++b) {
          double v2 = adv2_p[b][kk] - fs_p[0][0][b][kk];
          double v1 = adv1_p[b][kk] - fs_p[1][0][b][kk];
          double vh = advh_p[b][kk] - fs_p[2][0][b][kk];
          if (in_interior[b]) {
            v2 = expzk * (sm2_p[b][kk] * dtx2inv - v2 + hd2_p[b][kk]);
            v1 = expzk * (sm1_p[b][kk] * dtx2inv - v1 + hd1_p[b][kk]);
            vh = expzk * (smh_p[b][kk] * dtx2inv - vh + hdh_p[b][kk]);
          }
          fk_l[0][b] = v2;
          fk_l[1][b] = v1;
          fk_l[2][b] = vh;
        }

        if (kk == 0) {
          for (int m = 0; m < 3; ++m) {
            for (int l = 0; l < 3; ++l) {
              const double b_lm = env.boundary.b[l][m];
#pragma GCC ivdep
              for (int b = 0; b < 4; ++b) {
                qk_l[0][m][b] += pk_l[0][l][b] * b_lm;
                qk_l[1][m][b] += pk_l[1][l][b] * b_lm;
                qk_l[2][m][b] += pk_l[2][l][b] * b_lm;
              }
            }
          }
          for (int m = 0; m < 3; ++m) {
            const double fb_m = env.boundary.fb[m];
#pragma GCC ivdep
            for (int b = 0; b < 4; ++b) {
              fk_l[0][b] -= pk_l[0][m][b] * fb_m;
              fk_l[1][b] -= pk_l[1][m][b] * fb_m;
              fk_l[2][b] -= pk_l[2][m][b] * fb_m;
              pk_l[0][m][b] = 0.0;
              pk_l[1][m][b] = 0.0;
              pk_l[2][m][b] = 0.0;
            }
          }
        } else if (top) {
          for (int m = 0; m < 3; ++m) {
#pragma GCC ivdep
            for (int b = 0; b < 4; ++b) {
              const double ratio = (1.0 + 0.5 * ep_curr[m][b] * dz) /
                                   (1.0 - 0.5 * ep_curr[m][b] * dz);
              qk_l[0][m][b] += ratio * rk_l[0][m][b];
              qk_l[1][m][b] += ratio * rk_l[1][m][b];
              qk_l[2][m][b] += ratio * rk_l[2][m][b];
            }
          }
          for (int b = 0; b < 4; ++b) {
            const double fhe = flx_he_b[b];
            const double c_o1 = (alpha23_b[b] - alpha22_b[b]) * fhe /
                                (flx00_b[b] * (rdz - 0.5 * ep_curr[1][b]));
            const double c_he = (alpha33_b[b] - alpha32_b[b]) * fhe /
                                (flx00_b[b] * (rdz - 0.5 * ep_curr[2][b]));
            for (int isp = 0; isp < 3; ++isp) {
              fk_l[isp][b] = fk_l[isp][b] - rk_l[isp][1][b] * c_o1 -
                             rk_l[isp][2][b] * c_he;
            }
            for (int isp = 0; isp < 3; ++isp) {
              for (int m = 0; m < 3; ++m) {
                rk_l[isp][m][b] = 0.0;
              }
            }
          }
        }

        if (scratch->keep_blocks) {
          for (int m = 0; m < 3; ++m) {
            for (int isp = 0; isp < 3; ++isp) {
              for (int b = 0; b < nb; ++b) {
                scratch->block_p(k, ii[b], isp + 1, m + 1) = pk_l[isp][m][b];
                scratch->block_q(k, ii[b], isp + 1, m + 1) = qk_l[isp][m][b];
                scratch->block_r(k, ii[b], isp + 1, m + 1) = rk_l[isp][m][b];
              }
            }
          }
          for (int isp = 0; isp < 3; ++isp) {
            for (int b = 0; b < nb; ++b) {
              scratch->block_f(k, ii[b], isp + 1) = fk_l[isp][b];
            }
          }
        }

        // QK = QK - PK * GAMA(kk)
        const double* __restrict__ gp =
            p_gama + static_cast<std::size_t>(kk) * 36;
        for (int m = 0; m < 3; ++m) {
          for (int l = 0; l < 3; ++l) {
            const double* __restrict__ g_lm = gp + (l * 3 + m) * 4;
#pragma GCC ivdep
            for (int b = 0; b < 4; ++b) {
              const double gv = g_lm[b];
              qk_l[0][m][b] -= pk_l[0][l][b] * gv;
              qk_l[1][m][b] -= pk_l[1][l][b] * gv;
              qk_l[2][m][b] -= pk_l[2][l][b] * gv;
            }
          }
        }

        // WKM1 = INV(QK)
        double wkm[3][3][4];
#pragma GCC ivdep
        for (int b = 0; b < 4; ++b) {
          const double a00 = qk_l[0][0][b], a10 = qk_l[1][0][b],
                       a20 = qk_l[2][0][b];
          const double a01 = qk_l[0][1][b], a11 = qk_l[1][1][b],
                       a21 = qk_l[2][1][b];
          const double a02 = qk_l[0][2][b], a12 = qk_l[1][2][b],
                       a22 = qk_l[2][2][b];
          const double inv_det =
              1.0 / (a00 * a11 * a22 - a00 * a12 * a21 - a01 * a10 * a22 +
                     a01 * a12 * a20 + a02 * a10 * a21 - a02 * a11 * a20);
          wkm[0][0][b] = (a11 * a22 - a12 * a21) * inv_det;
          wkm[1][0][b] = -(a10 * a22 - a12 * a20) * inv_det;
          wkm[2][0][b] = (a10 * a21 - a11 * a20) * inv_det;
          wkm[0][1][b] = -(a01 * a22 - a02 * a21) * inv_det;
          wkm[1][1][b] = (a00 * a22 - a02 * a20) * inv_det;
          wkm[2][1][b] = -(a00 * a21 - a01 * a20) * inv_det;
          wkm[0][2][b] = (a01 * a12 - a02 * a11) * inv_det;
          wkm[1][2][b] = -(a00 * a12 - a02 * a10) * inv_det;
          wkm[2][2][b] = (a00 * a11 - a01 * a10) * inv_det;
        }

        // WKV1 = FK - PK * Z(kk), GAMA(kk+1) = WKM1 * RK, Z(kk+1) = WKM1 * WKV1
        const double* __restrict__ zp =
            p_zz + static_cast<std::size_t>(kk) * 12;
        double wv[3][4];
#pragma GCC ivdep
        for (int b = 0; b < 4; ++b) {
          const double z0 = zp[b], z1 = zp[4 + b], z2 = zp[8 + b];
          wv[0][b] = fk_l[0][b] - pk_l[0][0][b] * z0 - pk_l[0][1][b] * z1 -
                     pk_l[0][2][b] * z2;
          wv[1][b] = fk_l[1][b] - pk_l[1][0][b] * z0 - pk_l[1][1][b] * z1 -
                     pk_l[1][2][b] * z2;
          wv[2][b] = fk_l[2][b] - pk_l[2][0][b] * z0 - pk_l[2][1][b] * z1 -
                     pk_l[2][2][b] * z2;
        }

        double* __restrict__ gn =
            p_gama + static_cast<std::size_t>(kk + 1) * 36;
        for (int m = 0; m < 3; ++m) {
          double* __restrict__ g0 = gn + (0 * 3 + m) * 4;
          double* __restrict__ g1 = gn + (1 * 3 + m) * 4;
          double* __restrict__ g2 = gn + (2 * 3 + m) * 4;
#pragma GCC ivdep
          for (int b = 0; b < 4; ++b) {
            const double r0 = rk_l[0][m][b], r1 = rk_l[1][m][b],
                         r2 = rk_l[2][m][b];
            g0[b] = wkm[0][0][b] * r0 + wkm[0][1][b] * r1 + wkm[0][2][b] * r2;
            g1[b] = wkm[1][0][b] * r0 + wkm[1][1][b] * r1 + wkm[1][2][b] * r2;
            g2[b] = wkm[2][0][b] * r0 + wkm[2][1][b] * r1 + wkm[2][2][b] * r2;
          }
        }

        double* __restrict__ zn = p_zz + static_cast<std::size_t>(kk + 1) * 12;
#pragma GCC ivdep
        for (int b = 0; b < 4; ++b) {
          const double v0 = wv[0][b], v1 = wv[1][b], v2 = wv[2][b];
          zn[b] = wkm[0][0][b] * v0 + wkm[0][1][b] * v1 + wkm[0][2][b] * v2;
          zn[4 + b] = wkm[1][0][b] * v0 + wkm[1][1][b] * v1 + wkm[1][2][b] * v2;
          zn[8 + b] = wkm[2][0][b] * v0 + wkm[2][1][b] * v1 + wkm[2][2][b] * v2;
        }

        for (int m = 0; m < 3; ++m) {
          for (int b = 0; b < 4; ++b) {
            ep_prev[m][b] = ep_curr[m][b];
          }
          for (int isp = 0; isp < 3; ++isp) {
            for (int b = 0; b < 4; ++b) {
              ak_prev[isp][m][b] = ak_curr[isp][m][b];
            }
          }
        }
      }

      // ---- Immediate back-substitution (gama_loc/zz_loc still hot in L1) ----
      double u_next[3][4] = {};
      double u_top_m1[3][4] = {};
      for (int kk = nlev - 2; kk >= 0; --kk) {
        const double* __restrict__ gn =
            p_gama + static_cast<std::size_t>(kk + 1) * 36;
        const double* __restrict__ zn =
            p_zz + static_cast<std::size_t>(kk + 1) * 12;
        double u_cur[3][4];
#pragma GCC ivdep
        for (int b = 0; b < 4; ++b) {
          const double u0 = u_next[0][b], u1 = u_next[1][b], u2 = u_next[2][b];
          u_cur[0][b] = zn[b] - gn[b] * u0 - gn[4 + b] * u1 - gn[8 + b] * u2;
          u_cur[1][b] =
              zn[4 + b] - gn[12 + b] * u0 - gn[16 + b] * u1 - gn[20 + b] * u2;
          u_cur[2][b] =
              zn[8 + b] - gn[24 + b] * u0 - gn[28 + b] * u1 - gn[32 + b] * u2;
        }
        for (int b = 0; b < nb; ++b) {
          upd2_p[b][kk] = u_cur[0][b];
          upd1_p[b][kk] = u_cur[1][b];
          updh_p[b][kk] = u_cur[2][b];
        }
        if (kk == nlev - 2) {
          for (int isp = 0; isp < 3; ++isp) {
            for (int b = 0; b < 4; ++b) {
              u_top_m1[isp][b] = u_cur[isp][b];
            }
          }
        }
        for (int isp = 0; isp < 3; ++isp) {
          for (int b = 0; b < 4; ++b) {
            u_next[isp][b] = u_cur[isp][b];
          }
        }
      }
      // Upper-boundary closure (ep_prev holds the last layer kk = nlev - 2 kp values).
      for (int b = 0; b < nb; ++b) {
        const double r0 =
            (1.0 + 0.5 * ep_prev[0][b] * dz) / (1.0 - 0.5 * ep_prev[0][b] * dz);
        const double r1 =
            (1.0 + 0.5 * ep_prev[1][b] * dz) / (1.0 - 0.5 * ep_prev[1][b] * dz);
        const double r2 =
            (1.0 + 0.5 * ep_prev[2][b] * dz) / (1.0 - 0.5 * ep_prev[2][b] * dz);
        upd2_p[b][nlev - 1] = r0 * u_top_m1[0][b];
        upd1_p[b][nlev - 1] = r1 * u_top_m1[1][b] +
                              (alpha23_b[b] - alpha22_b[b]) * flx_he_b[b] /
                                  (flx00_b[b] * (rdz - 0.5 * ep_prev[1][b]));
        updh_p[b][nlev - 1] = r2 * u_top_m1[2][b] +
                              (alpha33_b[b] - alpha32_b[b]) * flx_he_b[b] /
                                  (flx00_b[b] * (rdz - 0.5 * ep_prev[2][b]));
      }
    }
    CompMark(&g_comp_probe.height, &tmark);
  }

  CompRestart(&tmark);
  // ---- Clamp helium back to background at end of step (comp.F:923-926) ----
  // Only when calc_helium=0. In Fortran these two statements are whole-array
  // assignments, writing halos and the top level together. When enabled, he_upd
  // holds the solved field and goes on to filtering and time smoothing.
  if (!env.calc_helium) {
    for (int j = lat0 - 2; j <= lat1 + 2; ++j) {
      for (int i = lon0 - 2; i <= lon1 + 2; ++i) {
        for (int k = lev0; k <= lev1; ++k) {
          state->he(k, i, j, itc) = kPshelb;
          state->he_nm(k, i, j, itc) = kPshelb;
        }
      }
    }
    scratch->he_upd.Fill(kPshelb);
  }

  CompMark(&g_comp_probe.heclamp, &tmark);
  // ---- Filtering (three filter_o2o calls at comp.F:928-933) ----
  // ringfilter takes order 1 here (comp.F:1132), not 3 as in dt/duv/minor.
  FilterUpdated(lon_max, &scratch->o2_upd, lev0, lev1, lon0, lon1, lat0, lat1,
                env.filter, 1, RingFilterKind::kLinear);
  FilterUpdated(lon_max, &scratch->o1_upd, lev0, lev1, lon0, lon1, lat0, lat1,
                env.filter, 1, RingFilterKind::kLinear);
  FilterUpdated(lon_max, &scratch->he_upd, lev0, lev1, lon0, lon1, lat0, lat1,
                env.filter, 1, RingFilterKind::kLinear);
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      std::memcpy(state->o2.ColumnK(lev0, lev1, i, lat, itc).data(),
                  scratch->o2_upd.ColumnK(lev0, lev1, i, lat).data(),
                  static_cast<std::size_t>(nlev) * sizeof(double));
      std::memcpy(state->o1.ColumnK(lev0, lev1, i, lat, itc).data(),
                  scratch->o1_upd.ColumnK(lev0, lev1, i, lat).data(),
                  static_cast<std::size_t>(nlev) * sizeof(double));
      std::memcpy(state->he.ColumnK(lev0, lev1, i, lat, itc).data(),
                  scratch->he_upd.ColumnK(lev0, lev1, i, lat).data(),
                  static_cast<std::size_t>(nlev) * sizeof(double));
    }
  }

  // Copy the three filtered upd fields back into the state arrays, then run
  // time smoothing (comp.F:936-959) and positivity/normalization (967-1047)
  // in Fortran order.
  std::vector<double>& n2col = scratch->n2col;
  std::vector<double>& xncol = scratch->xncol;
  const std::vector<double>& zpcol = scratch->zpcol;
  const double dts = constants.Dtsmooth();
  const double dtsd2 = constants.DtsmoothDiv2();
  const double rinv_n2 = constants.RmassInvN2();
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      double* __restrict__ p_o2 =
          state->o2.ColumnK(lev0, lev1, i, lat, itc).data();
      double* __restrict__ p_o1 =
          state->o1.ColumnK(lev0, lev1, i, lat, itc).data();
      double* __restrict__ p_he =
          state->he.ColumnK(lev0, lev1, i, lat, itc).data();
      double* __restrict__ p_o2nm =
          state->o2_nm.ColumnK(lev0, lev1, i, lat, itc).data();
      double* __restrict__ p_o1nm =
          state->o1_nm.ColumnK(lev0, lev1, i, lat, itc).data();
      double* __restrict__ p_henm =
          state->he_nm.ColumnK(lev0, lev1, i, lat, itc).data();
      const double* __restrict__ p_o2_p =
          state->o2.ColumnK(lev0, lev1, i, lat, itp).data();
      const double* __restrict__ p_o1_p =
          state->o1.ColumnK(lev0, lev1, i, lat, itp).data();
      const double* __restrict__ p_he_p =
          state->he.ColumnK(lev0, lev1, i, lat, itp).data();
      const double* __restrict__ p_o2nm_p =
          state->o2_nm.ColumnK(lev0, lev1, i, lat, itp).data();
      const double* __restrict__ p_o1nm_p =
          state->o1_nm.ColumnK(lev0, lev1, i, lat, itp).data();
      const double* __restrict__ p_henm_p =
          state->he_nm.ColumnK(lev0, lev1, i, lat, itp).data();
      double* __restrict__ p_n2 = n2col.data();
#pragma GCC ivdep
      for (int k = lev0; k <= lev1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - lev0);
        double o2 = p_o2[n];
        double o1 = p_o1[n];
        double he = p_he[n];
        double o2nm = dtsd2 * (p_o2nm_p[n] + o2) + dts * p_o2_p[n];
        double o1nm = dtsd2 * (p_o1nm_p[n] + o1) + dts * p_o1_p[n];
        double henm = dtsd2 * (p_henm_p[n] + he) + dts * p_he_p[n];
        if (o2 < kSmall) o2 = kSmall;
        if (o1 < kSmall) o1 = kSmall;
        if (he < kSmall) he = kSmall;
        if (o2nm < kSmall) o2nm = kSmall;
        if (o1nm < kSmall) o1nm = kSmall;
        if (henm < kSmall) henm = kSmall;
        p_o2[n] = o2;
        p_o1[n] = o1;
        p_he[n] = he;
        p_o2nm[n] = o2nm;
        p_o1nm[n] = o1nm;
        p_henm[n] = henm;
        double n2 = 1.0 - o2 - o1 - he;
        if (n2 < kSmall) n2 = kSmall;
        p_n2[n] = n2;
      }
      if (env.enforce_n2) {
        std::memcpy(xncol.data(),
                    state->xnmbar.ColumnK(lev0, lev1, i, lat, itp).data(),
                    static_cast<std::size_t>(nlev) * sizeof(double));
        EnforceN2Column(n2col, xncol, zpcol, dz, rinv_n2, lev0, lev1);
      }
#pragma GCC ivdep
      for (int k = lev0; k <= lev1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - lev0);
        const double o2 = p_o2[n];
        const double o1 = p_o1[n];
        const double he = p_he[n];
        const double n2 = p_n2[n];
        const double o2nm = p_o2nm[n];
        const double o1nm = p_o1nm[n];
        const double henm = p_henm[n];
        double n2nm = 1.0 - o2nm - o1nm - henm;
        if (n2nm < kSmall) n2nm = kSmall;

        const double normalize = o2 + o1 + he + n2;
        p_o2[n] = o2 / normalize;
        p_o1[n] = o1 / normalize;
        p_he[n] = he / normalize;
        const double normalize_nm = o2nm + o1nm + henm + n2nm;
        p_o2nm[n] = o2nm / normalize_nm;
        p_o1nm[n] = o1nm / normalize_nm;
        p_henm[n] = henm / normalize_nm;
      }
    }
  }
  CompMark(&g_comp_probe.filters, &tmark);
  ++g_comp_probe.calls;
}

}  // namespace tiegcm
