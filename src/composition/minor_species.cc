#include "minor_species.h"

#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include "advec.h"
#include "diag_halo.h"
#include "inverse.h"
#include "mutual_diffusion.h"
#include "tridiagonal.h"
#include "vmath.h"

namespace tiegcm {
namespace {

// `small` from minor.F:82 — positivity floor for species density. Note that
// this differs from 1e-9 in comp.F:95 (here 1e-12); each file keeps its own.
constexpr double kSmall = 1.0e-12;

// kPhi/kSs/kTau/kT00 live in mutual_diffusion.h: minor and comp share the same constants.

Field<3> HaloVolume(const Grid& grid, int lon0, int lon1, int lat0, int lat1) {
  return Field<3>({1, lon0 - 2, lat0 - 2}, {grid.Nlevp1(), lon1 + 2, lat1 + 2});
}

// Fortran allocates <sp>_prod/_loss and ftm1_smooth/fcomp_out without halos
// (comp_n2d.F:54-57, minor.F:103-104); match that layout here.
Field<3> SubVolume(const Grid& grid, int lon0, int lon1, int lat0, int lat1) {
  return Field<3>({1, lon0, lat0}, {grid.Nlevp1(), lon1, lat1});
}

}  // namespace

MinorSpeciesData::MinorSpeciesData(const Grid& grid, int lon0, int lon1,
                                   int lat0, int lat1)
    : prod(SubVolume(grid, lon0, lon1, lat0, lat1)),
      loss(SubVolume(grid, lon0, lon1, lat0, lat1)),
      lbc({1, lon0, lat0}, {3, lon1, lat1}),
      ubc(lon0, lon1, lat0, lat1) {}

MinorScratch::MinorScratch(const Grid& grid, int lon0, int lon1, int lat0,
                           int lat1)
    : ftm1_jdif(HaloVolume(grid, lon0, lon1, lat0, lat1)),
      ftm1_smooth(SubVolume(grid, lon0, lon1, lat0, lat1)),
      f_out(SubVolume(grid, lon0, lon1, lat0, lat1)),
      f_tm1_out(SubVolume(grid, lon0, lon1, lat0, lat1)) {}

void AdvanceMinor(const MinorEnvironment& env, const MinorSpecies& species,
                  const MinorSpeciesData& data, MinorScratch* scratch,
                  Field<4>* fcomp, Field<4>* fcomp_nm, State* state) {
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

  // Column range for trsolv (minor.F:146-149): skip first and last two global columns.
  int lonbeg = lon0;
  int lonend = lon1;
  if (lon0 == 1) lonbeg = 3;
  if (lon1 == lon_max) lonend = lon1 - 2;

  auto S = [nlev, lev0, lon0](int k, int i) {
    return static_cast<std::size_t>(k - lev0) +
           static_cast<std::size_t>(nlev) * (i - lon0);
  };

  // salfax(n) = phix(n) - phix(4) (minor.F:138-140).
  const std::array<double, 3> salfax = {species.phix[0] - species.phix[3],
                                        species.phix[1] - species.phix[3],
                                        species.phix[2] - species.phix[3]};
  const Eigen::Vector3d salfax_vec(salfax[0], salfax[1], salfax[2]);

  Field<3>& jdif = scratch->ftm1_jdif;
  Field<3>& smooth = scratch->ftm1_smooth;
  Field<3>& fout = scratch->f_out;
  Field<3>& ftm1_out = scratch->f_tm1_out;

  const bool serial_lon = (env.ntask_lon == 1 && lon0 == 1 && lon1 == lon_max);
  const double shapiro = constants.Shapiro();
  if (!serial_lon) {
    // ---- First latitude pass: 4th-order difference at level n-1 (minor.F:152-174) ----
    for (int lat = lat0; lat <= lat1; ++lat) {
      for (int i = lon0; i <= lon1; ++i) {
        const double* __restrict__ p0 =
            (*fcomp_nm).ColumnK(lev0, lev1, i, lat, itp).data();
        const double* __restrict__ p1 =
            (*fcomp_nm).ColumnK(lev0, lev1, i, lat + 1, itp).data();
        const double* __restrict__ p2 =
            (*fcomp_nm).ColumnK(lev0, lev1, i, lat + 2, itp).data();
        const double* __restrict__ m1 =
            (*fcomp_nm).ColumnK(lev0, lev1, i, lat - 1, itp).data();
        const double* __restrict__ m2 =
            (*fcomp_nm).ColumnK(lev0, lev1, i, lat - 2, itp).data();
        double* __restrict__ pd = jdif.ColumnK(lev0, lev1, i, lat).data();
#pragma GCC ivdep
        for (int k = lev0; k <= lev1; ++k) {
          const std::size_t n = static_cast<std::size_t>(k - lev0);
          pd[n] = p0[n] - shapiro * (p2[n] + m2[n] - 4.0 * (p1[n] + m1[n]) +
                                     6.0 * p0[n]);
        }
      }
    }

    PeriodicLons3d(grid, domain, env.ntask_lon, lev0, lev1, lat0, lat1, &jdif);
    // Zonal 4th-order difference only reads i±1/i±2 at the same lat, saving 4 ExchangeLats/step.
    ExchangeLonsOnly3d(grid, domain, env.ntask_lon, env.ntask_lat, {&jdif});
  }

  // Locals for the second latitude pass, shaped as Fortran (lev0:lev1, lon0:lon1).
  static thread_local std::vector<double> hadvec, do2dz, do1dz, dhedz, pso2,
      pso1, pshe, dmdz, xmbar_kh, xmbar_k, tni, s0prod, ex, ax, thdiff, p_coef,
      q_coef, r_coef, f_rhs, eddyp, eddyq, eddyr, jdif_row, smooth_row;
  static thread_local std::vector<double> bo2, bo1, bhe, xmbari, dfactor;
  const std::size_t cnt = static_cast<std::size_t>(count);
  for (auto* v :
       {&hadvec, &do2dz, &do1dz,    &dhedz,   &pso2,     &pso1,
        &pshe,   &dmdz,  &xmbar_kh, &xmbar_k, &tni,      &s0prod,
        &ex,     &ax,    &thdiff,   &p_coef,  &q_coef,   &r_coef,
        &f_rhs,  &eddyp, &eddyq,    &eddyr,   &jdif_row, &smooth_row}) {
    v->resize(cnt);
  }
  const std::size_t nl = static_cast<std::size_t>(nlon);
  for (auto* v : {&bo2, &bo1, &bhe, &xmbari, &dfactor}) {
    v->resize(nl);
  }

  const int nlat_local = lat1 - lat0 + 1;
  const bool use_cache = scratch->use_step_cache;
  const bool read_cache = use_cache && scratch->step_cache_ready;
  const bool write_cache = use_cache && !scratch->step_cache_ready;
  if (write_cache) {
    const std::size_t total_c = static_cast<std::size_t>(nlat_local) * cnt;
    const std::size_t total_df = static_cast<std::size_t>(nlat_local) * nl;
    scratch->cache_nlat = nlat_local;
    scratch->cache_count = count;
    scratch->cache_nlon = nlon;
    for (auto* v :
         {&scratch->c_pso2, &scratch->c_pso1, &scratch->c_pshe,
          &scratch->c_dmdz_raw, &scratch->c_xmbar_k, &scratch->c_w0,
          &scratch->c_w1, &scratch->c_w2, &scratch->c_ax_base, &scratch->c_tni,
          &scratch->c_eddyp, &scratch->c_eddyq, &scratch->c_eddyr}) {
      v->resize(total_c);
    }
    scratch->c_dfactor.resize(total_df);
  }

  const std::size_t col_bytes = static_cast<std::size_t>(nlev) * sizeof(double);
  for (int lat = lat0; lat <= lat1; ++lat) {
    const std::size_t lat_off = static_cast<std::size_t>(lat - lat0) * cnt;
    const std::size_t lat_df_off = static_cast<std::size_t>(lat - lat0) * nl;

    // Same 4th-order difference along longitude (minor.F:189-194), k up to lev1-1.
    // Under serial_lon, compute row-by-row in 67 KB L1 row buffers (jdif_row ->
    // smooth_row), avoiding round-trips through two 5 MB 3D fields.
    if (serial_lon) {
      double* __restrict__ jr = jdif_row.data();
      double* __restrict__ sr = smooth_row.data();
      const int nlon_int = grid.Nlon();
      for (int i = 3; i <= lon_max - 2; ++i) {
        const double* __restrict__ p0 =
            (*fcomp_nm).ColumnK(lev0, lev1, i, lat, itp).data();
        const double* __restrict__ p1 =
            (*fcomp_nm).ColumnK(lev0, lev1, i, lat + 1, itp).data();
        const double* __restrict__ p2 =
            (*fcomp_nm).ColumnK(lev0, lev1, i, lat + 2, itp).data();
        const double* __restrict__ m1 =
            (*fcomp_nm).ColumnK(lev0, lev1, i, lat - 1, itp).data();
        const double* __restrict__ m2 =
            (*fcomp_nm).ColumnK(lev0, lev1, i, lat - 2, itp).data();
        double* __restrict__ pd = jr + static_cast<std::size_t>(i - 1) * nlev;
#pragma GCC ivdep
        for (int k = 0; k < nlev - 1; ++k) {
          pd[k] = p0[k] - shapiro * (p2[k] + m2[k] - 4.0 * (p1[k] + m1[k]) +
                                     6.0 * p0[k]);
        }
      }
      std::memcpy(jr + static_cast<std::size_t>(0) * nlev,
                  jr + static_cast<std::size_t>(nlon_int) * nlev, col_bytes);
      std::memcpy(jr + static_cast<std::size_t>(1) * nlev,
                  jr + static_cast<std::size_t>(nlon_int + 1) * nlev,
                  col_bytes);
      std::memcpy(jr + static_cast<std::size_t>(nlon_int + 2) * nlev,
                  jr + static_cast<std::size_t>(2) * nlev, col_bytes);
      std::memcpy(jr + static_cast<std::size_t>(nlon_int + 3) * nlev,
                  jr + static_cast<std::size_t>(3) * nlev, col_bytes);
      for (int i = lonbeg; i <= lonend; ++i) {
        const std::size_t c = static_cast<std::size_t>(i - 1) * nlev;
        const double* __restrict__ p0 = jr + c;
        const double* __restrict__ p1 = jr + c + nlev;
        const double* __restrict__ p2 = jr + c + 2 * nlev;
        const double* __restrict__ m1 = jr + c - nlev;
        const double* __restrict__ m2 = jr + c - 2 * nlev;
        double* __restrict__ pd = sr + c;
#pragma GCC ivdep
        for (int k = 0; k < nlev - 1; ++k) {
          pd[k] = p0[k] - shapiro * (p2[k] + m2[k] - 4.0 * (p1[k] + m1[k]) +
                                     6.0 * p0[k]);
        }
      }
      std::fill_n(sr, 2 * nlev, 0.0);
      std::fill_n(sr + static_cast<std::size_t>(lon_max - 2) * nlev, 2 * nlev,
                  0.0);
    } else {
      for (int i = lonbeg; i <= lonend; ++i) {
        const double* __restrict__ p0 = jdif.ColumnK(lev0, lev1, i, lat).data();
        const double* __restrict__ p1 =
            jdif.ColumnK(lev0, lev1, i + 1, lat).data();
        const double* __restrict__ p2 =
            jdif.ColumnK(lev0, lev1, i + 2, lat).data();
        const double* __restrict__ m1 =
            jdif.ColumnK(lev0, lev1, i - 1, lat).data();
        const double* __restrict__ m2 =
            jdif.ColumnK(lev0, lev1, i - 2, lat).data();
        double* __restrict__ pd = smooth.ColumnK(lev0, lev1, i, lat).data();
#pragma GCC ivdep
        for (int k = lev0; k <= lev1 - 1; ++k) {
          const std::size_t n = static_cast<std::size_t>(k - lev0);
          pd[n] = p0[n] - shapiro * (p2[n] + m2[n] - 4.0 * (p1[n] + m1[n]) +
                                     6.0 * p0[n]);
        }
      }
      if (lon0 == 1) {
        for (int k = lev0; k <= lev1; ++k) {
          smooth(k, 1, lat) = 0.0;
          smooth(k, 2, lat) = 0.0;
        }
      }
      if (lon1 == lon_max) {
        for (int k = lev0; k <= lev1; ++k) {
          smooth(k, lon_max - 1, lat) = 0.0;
          smooth(k, lon_max, lat) = 0.0;
        }
      }
    }

    HorizontalAdvection(constants, *state, *fcomp, itp, lev0, lev1, lon0, lon1,
                        lon_max, lat, hadvec.data());

    // s0prod = sprod*rmx/xnmbar (minor.F:309-313), up to lev1-1 only.
    for (int i = lon0; i <= lon1; ++i) {
      const double* __restrict__ p_prod =
          data.prod.ColumnK(lev0, lev1, i, lat).data();
      const double* __restrict__ p_xnm =
          state->xnmbar.ColumnK(lev0, lev1, i, lat, itp).data();
      double* __restrict__ p_s0 = &s0prod[S(lev0, i)];
#pragma GCC ivdep
      for (int k = lev0; k <= lev1 - 1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - lev0);
        p_s0[n] = p_prod[n] * species.rmx / p_xnm[n];
      }
    }

    const double inv_dz = 1.0 / dz;
    const double dtx2inv = constants.Dtx2inv();
    const double inv_tau_n2 = 1.0 / (kTau * constants.RmassN2());

    if (read_cache) {
      const double* __restrict__ cp2 = scratch->c_pso2.data() + lat_off;
      const double* __restrict__ cp1 = scratch->c_pso1.data() + lat_off;
      const double* __restrict__ cph = scratch->c_pshe.data() + lat_off;
      const double* __restrict__ cdmr = scratch->c_dmdz_raw.data() + lat_off;
      const double* __restrict__ cmk = scratch->c_xmbar_k.data() + lat_off;
      const double* __restrict__ cw0 = scratch->c_w0.data() + lat_off;
      const double* __restrict__ cw1 = scratch->c_w1.data() + lat_off;
      const double* __restrict__ cw2 = scratch->c_w2.data() + lat_off;
      const double* __restrict__ caxb = scratch->c_ax_base.data() + lat_off;
      const double* __restrict__ ctni = scratch->c_tni.data() + lat_off;
      const double* __restrict__ cedp = scratch->c_eddyp.data() + lat_off;
      const double* __restrict__ cedq = scratch->c_eddyq.data() + lat_off;
      const double* __restrict__ cedr = scratch->c_eddyr.data() + lat_off;
      const double* __restrict__ cdf = scratch->c_dfactor.data() + lat_df_off;
      const double phix4 = species.phix[3];
      const double sf0 = salfax[0], sf1 = salfax[1], sf2 = salfax[2];
      const double rmx = species.rmx;
      const double alfax = species.alfax;

      for (int i = lon0; i <= lon1; ++i) {
        const std::size_t col_off = static_cast<std::size_t>(nlev) * (i - lon0);
#pragma GCC ivdep
        for (int k = lev0; k <= lev1; ++k) {
          const std::size_t s = col_off + static_cast<std::size_t>(k - lev0);
          ex[s] = 1.0 - (rmx + cdmr[s]) / cmk[s] + sf0 * cw0[s] + sf1 * cw1[s] +
                  sf2 * cw2[s];
          ax[s] =
              caxb[s] / (phix4 + sf0 * cp2[s] + sf1 * cp1[s] + sf2 * cph[s]);
        }
        const double* __restrict__ p_th = ex.data();
        if (alfax != 0.0) {
#pragma GCC ivdep
          for (int k = lev0 + 1; k <= lev1 - 1; ++k) {
            const std::size_t s = col_off + static_cast<std::size_t>(k - lev0);
            thdiff[s] = ex[s] - alfax * (ctni[s + 1] - ctni[s - 1]) /
                                    (2.0 * dz * ctni[s]);
          }
          thdiff[col_off] =
              ex[col_off] - alfax * (ctni[col_off + 1] - ctni[col_off]) /
                                (dz * ctni[col_off]);
          const std::size_t top_s =
              col_off + static_cast<std::size_t>(nlev - 1);
          thdiff[top_s] = ex[top_s] - alfax * (ctni[top_s] - ctni[top_s - 1]) /
                                          (dz * ctni[top_s]);
          p_th = thdiff.data();
        }
        const int index = i - lon0;
        const double df_i = cdf[index];
        const double* __restrict__ p_omega =
            state->omega.ColumnK(lev0, lev1, i, lat, itc).data();
        const double* __restrict__ p_loss =
            data.loss.ColumnK(lev0, lev1, i, lat).data();
        const double* __restrict__ p_sm =
            serial_lon ? (smooth_row.data() + col_off)
                       : smooth.ColumnK(lev0, lev1, i, lat).data();
#pragma GCC ivdep
        for (int k = lev0; k <= lev1 - 1; ++k) {
          const std::size_t n = static_cast<std::size_t>(k - lev0);
          const std::size_t s = col_off + n;
          const double mp = ax[s] * (inv_dz + 0.5 * p_th[s]);
          const double mr = ax[s + 1] * (inv_dz - 0.5 * p_th[s + 1]);
          const double mq = ax[s] * (inv_dz - 0.5 * p_th[s]) +
                            ax[s + 1] * (inv_dz + 0.5 * p_th[s + 1]);
          const double wi = 0.5 * (p_omega[n] + p_omega[n + 1]);
          const double expz_k = constants.Expz(k);
          p_coef[s] =
              mp * inv_dz - expz_k * (cedp[s] * df_i + 0.5 * wi) * inv_dz;
          r_coef[s] =
              mr * inv_dz - expz_k * (cedr[s] * df_i - 0.5 * wi) * inv_dz;
          q_coef[s] = -mq * inv_dz +
                      expz_k * (cedq[s] * df_i * inv_dz + dtx2inv - p_loss[n]);
          f_rhs[s] = expz_k * (p_sm[n] * dtx2inv - hadvec[s] + s0prod[s]);
        }
        const double a = data.lbc(1, i, lat);
        const double b = data.lbc(2, i, lat);
        const double c = data.lbc(3, i, lat);
        const double denom = a - 0.5 * b * dz;
        q_coef[col_off] += p_coef[col_off] * (a + 0.5 * b * dz) / denom;
        f_rhs[col_off] -= p_coef[col_off] * c * dz / denom;
        p_coef[col_off] = 0.0;

        const std::size_t top_s = col_off + static_cast<std::size_t>(nlev - 1);
        p_coef[top_s] = 1.0 + 0.5 * dz * p_th[top_s];
        q_coef[top_s] = p_coef[top_s] - 2.0;
        r_coef[top_s] = 0.0;
        f_rhs[top_s] = -constants.Grav() * rmx * data.ubc(i, lat) * dz /
                       (constants.P0() * ax[top_s] * constants.Avo());
      }
    } else {
      for (int index = 0; index < nlon; ++index) {
        const int i = lon0 + index;
        const double o2_0 = state->o2(lev0, i, lat, itp);
        const double o1_0 = state->o1(lev0, i, lat, itp);
        const double he_0 = state->he(lev0, i, lat, itp);
        bo2[index] = env.boundary.b[0][0] * o2_0 + env.boundary.b[0][1] * o1_0 +
                     env.boundary.b[0][2] * he_0 + env.boundary.fb[0];
        bo1[index] = env.boundary.b[1][0] * o2_0 + env.boundary.b[1][1] * o1_0 +
                     env.boundary.b[1][2] * he_0 + env.boundary.fb[1];
        bhe[index] = env.boundary.b[2][0] * o2_0 + env.boundary.b[2][1] * o1_0 +
                     env.boundary.b[2][2] * he_0 + env.boundary.fb[2];
        xmbari[index] = 1.0 / (bo2[index] * constants.RmassInvO2() +
                               bo1[index] * constants.RmassInvO1() +
                               bhe[index] * constants.RmassInvHe() +
                               (1.0 - bo2[index] - bo1[index] - bhe[index]) *
                                   constants.RmassInvN2());
      }

      for (int i = lon0; i <= lon1; ++i) {
        std::memcpy(&xmbar_kh[S(lev0, i)],
                    state->mbar.ColumnK(lev0, lev1, i, lat, itp).data(),
                    static_cast<std::size_t>(nlev) * sizeof(double));
        std::memcpy(&xmbar_k[S(lev0, i)],
                    state->barm.ColumnK(lev0, lev1, i, lat, itp).data(),
                    static_cast<std::size_t>(nlev) * sizeof(double));
      }

      for (int i = lon0; i <= lon1; ++i) {
        const int index = i - lon0;
        dmdz[S(lev0, i)] = (xmbar_kh[S(lev0, i)] - xmbari[index]) / dz;
        pso1[S(lev0, i)] = 0.5 * (bo1[index] + state->o1(lev0, i, lat, itp));
        pso2[S(lev0, i)] = 0.5 * (bo2[index] + state->o2(lev0, i, lat, itp));
        pshe[S(lev0, i)] = 0.5 * (bhe[index] + state->he(lev0, i, lat, itp));
        do1dz[S(lev0, i)] = (state->o1(lev0, i, lat, itp) - bo1[index]) / dz;
        do2dz[S(lev0, i)] = (state->o2(lev0, i, lat, itp) - bo2[index]) / dz;
        dhedz[S(lev0, i)] = (state->he(lev0, i, lat, itp) - bhe[index]) / dz;
      }
      for (int i = lon0; i <= lon1; ++i) {
        const double* __restrict__ p_o1 =
            state->o1.ColumnK(lev0, lev1, i, lat, itp).data();
        const double* __restrict__ p_o2 =
            state->o2.ColumnK(lev0, lev1, i, lat, itp).data();
        const double* __restrict__ p_he =
            state->he.ColumnK(lev0, lev1, i, lat, itp).data();
        const double* __restrict__ p_mkh = &xmbar_kh[S(lev0, i)];
        double* __restrict__ p_dmdz = &dmdz[S(lev0, i)];
        double* __restrict__ p_pso1 = &pso1[S(lev0, i)];
        double* __restrict__ p_pso2 = &pso2[S(lev0, i)];
        double* __restrict__ p_pshe = &pshe[S(lev0, i)];
        double* __restrict__ p_do1 = &do1dz[S(lev0, i)];
        double* __restrict__ p_do2 = &do2dz[S(lev0, i)];
        double* __restrict__ p_dhe = &dhedz[S(lev0, i)];
#pragma GCC ivdep
        for (int k = lev0 + 1; k <= lev1; ++k) {
          const std::size_t n = static_cast<std::size_t>(k - lev0);
          p_dmdz[n] = (p_mkh[n] - p_mkh[n - 1]) * inv_dz;
          p_pso1[n] = 0.5 * (p_o1[n] + p_o1[n - 1]);
          p_pso2[n] = 0.5 * (p_o2[n] + p_o2[n - 1]);
          p_pshe[n] = 0.5 * (p_he[n] + p_he[n - 1]);
          p_do1[n] = (p_o1[n] - p_o1[n - 1]) * inv_dz;
          p_do2[n] = (p_o2[n] - p_o2[n - 1]) * inv_dz;
          p_dhe[n] = (p_he[n] - p_he[n - 1]) * inv_dz;
        }
      }

      for (int i = lon0; i <= lon1; ++i) {
        const double* __restrict__ p_tn =
            state->tn.ColumnK(lev0, lev1, i, lat, itp).data();
        double* __restrict__ p_tni = &tni[S(lev0, i)];
        p_tni[0] = (*env.tlbc)(i, lat);
        p_tni[nlev - 1] = p_tn[nlev - 2];
#pragma GCC ivdep
        for (int k = lev0 + 1; k <= lev1 - 1; ++k) {
          const std::size_t n = static_cast<std::size_t>(k - lev0);
          p_tni[n] = 0.5 * (p_tn[n] + p_tn[n - 1]);
        }
      }

      static thread_local std::vector<double> df0, df1, df2, axpow;
      df0.resize(static_cast<std::size_t>(nlev));
      df1.resize(static_cast<std::size_t>(nlev));
      df2.resize(static_cast<std::size_t>(nlev));
      axpow.resize(static_cast<std::size_t>(nlev));
      const double rO2c = constants.RmassO2();
      const double rO1c = constants.RmassO1();
      const double rHec = constants.RmassHe();
      const double rmx = species.rmx;
      const double phix4 = species.phix[3];
      const double sf0 = salfax[0], sf1 = salfax[1], sf2 = salfax[2];
      for (int i = lon0; i <= lon1; ++i) {
        const std::size_t col_off = static_cast<std::size_t>(nlev) * (i - lon0);
        const double* __restrict__ p_tni = &tni[col_off];
        int k_v = 0;
        for (; k_v + 4 <= nlev; k_v += 4) {
          double x_tni[4];
          for (int m = 0; m < 4; ++m) {
            x_tni[m] = p_tni[k_v + m] / kT00;
            axpow[k_v + m] = std::sqrt(std::sqrt(kT00 / p_tni[k_v + m]));
          }
          PowC4Triple(x_tni, 1.75 - kSs[0], 1.75 - kSs[1], 1.75 - kSs[2],
                      &df0[k_v], &df1[k_v], &df2[k_v]);
        }
        for (; k_v < nlev; ++k_v) {
          df0[k_v] = std::pow(p_tni[k_v] / kT00, 1.75 - kSs[0]);
          df1[k_v] = std::pow(p_tni[k_v] / kT00, 1.75 - kSs[1]);
          df2[k_v] = std::pow(p_tni[k_v] / kT00, 1.75 - kSs[2]);
          axpow[k_v] = std::pow(kT00 / p_tni[k_v], 0.25);
        }
        const double* __restrict__ p_df0 = df0.data();
        const double* __restrict__ p_df1 = df1.data();
        const double* __restrict__ p_df2 = df2.data();
        const double* __restrict__ p_axp = axpow.data();
        const double* __restrict__ p_pso2 = &pso2[col_off];
        const double* __restrict__ p_pso1 = &pso1[col_off];
        const double* __restrict__ p_pshe = &pshe[col_off];
        const double* __restrict__ p_do2 = &do2dz[col_off];
        const double* __restrict__ p_do1 = &do1dz[col_off];
        const double* __restrict__ p_dhe = &dhedz[col_off];
        const double* __restrict__ p_mk = &xmbar_k[col_off];
        double* __restrict__ p_dm = &dmdz[col_off];
        double* __restrict__ p_ex = &ex[col_off];
        double* __restrict__ p_ax = &ax[col_off];
        double* __restrict__ cw0 =
            write_cache ? (scratch->c_w0.data() + lat_off + col_off) : nullptr;
        double* __restrict__ cw1 =
            write_cache ? (scratch->c_w1.data() + lat_off + col_off) : nullptr;
        double* __restrict__ cw2 =
            write_cache ? (scratch->c_w2.data() + lat_off + col_off) : nullptr;
        double* __restrict__ cdmr =
            write_cache ? (scratch->c_dmdz_raw.data() + lat_off + col_off)
                        : nullptr;
        double* __restrict__ caxb =
            write_cache ? (scratch->c_ax_base.data() + lat_off + col_off)
                        : nullptr;
#pragma GCC ivdep
        for (int kv = 0; kv < nlev; ++kv) {
          const double d0 = p_df0[kv];
          const double d1 = p_df1[kv];
          const double d2 = p_df2[kv];
          const double p2 = p_pso2[kv];
          const double p1 = p_pso1[kv];
          const double ph = p_pshe[kv];
          const double dm = p_dm[kv];
          const double mk = p_mk[kv];

          const double a00 = -(kPhi[0][3] + (kPhi[0][1] - kPhi[0][3]) * p1 +
                               (d0 * kPhi[0][2] - kPhi[0][3]) * ph);
          const double a11 = -(kPhi[1][3] + (kPhi[1][0] - kPhi[1][3]) * p2 +
                               (d1 * kPhi[1][2] - kPhi[1][3]) * ph);
          const double a22 =
              -(d2 * kPhi[2][3] + (d0 * kPhi[2][0] - d2 * kPhi[2][3]) * p2 +
                (d1 * kPhi[2][1] - d2 * kPhi[2][3]) * p1);
          const double a01 = (kPhi[0][1] - kPhi[0][3]) * p2;
          const double a02 = (d0 * kPhi[0][2] - kPhi[0][3]) * p2;
          const double a10 = (kPhi[1][0] - kPhi[1][3]) * p1;
          const double a12 = (d1 * kPhi[1][2] - kPhi[1][3]) * p1;
          const double a20 = (d0 * kPhi[2][0] - d2 * kPhi[2][3]) * ph;
          const double a21 = (d1 * kPhi[2][1] - d2 * kPhi[2][3]) * ph;

          const double det = a00 * (a11 * a22 - a12 * a21) -
                             a01 * (a10 * a22 - a12 * a20) +
                             a02 * (a10 * a21 - a11 * a20);
          const double inv_det = 1.0 / det;
          const double c0 = p_do2[kv] - (1.0 - (rO2c + dm) / mk) * p2;
          const double c1 = p_do1[kv] - (1.0 - (rO1c + dm) / mk) * p1;
          const double c2 = p_dhe[kv] - (1.0 - (rHec + dm) / mk) * ph;

          const double inv00 = (a11 * a22 - a12 * a21) * inv_det;
          const double inv01 = (a02 * a21 - a01 * a22) * inv_det;
          const double inv02 = (a01 * a12 - a02 * a11) * inv_det;
          const double inv10 = (a12 * a20 - a10 * a22) * inv_det;
          const double inv11 = (a00 * a22 - a02 * a20) * inv_det;
          const double inv12 = (a02 * a10 - a00 * a12) * inv_det;
          const double inv20 = (a10 * a21 - a11 * a20) * inv_det;
          const double inv21 = (a01 * a20 - a00 * a21) * inv_det;
          const double inv22 = (a00 * a11 - a01 * a10) * inv_det;

          const double w0 = inv00 * c0 + inv01 * c1 + inv02 * c2;
          const double w1 = inv10 * c0 + inv11 * c1 + inv12 * c2;
          const double w2 = inv20 * c0 + inv21 * c1 + inv22 * c2;

          p_ex[kv] = 1.0 - (rmx + dm) / mk + sf0 * w0 + sf1 * w1 + sf2 * w2;
          const double ax_base = -mk * inv_tau_n2 * p_axp[kv];
          p_ax[kv] = ax_base / (phix4 + sf0 * p2 + sf1 * p1 + sf2 * ph);
          if (write_cache) {
            cdmr[kv] = dm;
            cw0[kv] = w0;
            cw1[kv] = w1;
            cw2[kv] = w2;
            caxb[kv] = ax_base;
          }
          p_dm[kv] = dm / mk;
        }
      }

      for (int i = lon0; i <= lon1; ++i) {
        const std::size_t col_off = static_cast<std::size_t>(nlev) * (i - lon0);
        if (species.alfax == 0.0) {
          std::memcpy(&thdiff[col_off], &ex[col_off],
                      static_cast<std::size_t>(nlev) * sizeof(double));
        } else {
#pragma GCC ivdep
          for (int k = lev0 + 1; k <= lev1 - 1; ++k) {
            const std::size_t s = col_off + static_cast<std::size_t>(k - lev0);
            thdiff[s] = ex[s] - species.alfax * (tni[s + 1] - tni[s - 1]) /
                                    (2.0 * dz * tni[s]);
          }
          thdiff[col_off] =
              ex[col_off] - species.alfax * (tni[col_off + 1] - tni[col_off]) /
                                (dz * tni[col_off]);
          const std::size_t top_s =
              col_off + static_cast<std::size_t>(nlev - 1);
          thdiff[top_s] = ex[top_s] - species.alfax *
                                          (tni[top_s] - tni[top_s - 1]) /
                                          (dz * tni[top_s]);
        }
      }

      const double rlat = grid.Glat(lat) * constants.Dtr();
      const double df_val =
          (std::abs(rlat) - constants.Pi() / 4.5 >= 0.0)
              ? (constants.Hor() + 1.0)
              : (constants.Hor() +
                 0.5 * (1.0 + std::sin(constants.Pi() *
                                       (std::abs(rlat) - constants.Pi() / 9.0) /
                                       (constants.Pi() / 4.5))));
      for (int index = 0; index < nlon; ++index) {
        dfactor[index] = df_val;
      }

      const double expzmid_inv = constants.ExpzmidInv();
      const double expzmid = constants.Expzmid();
      for (int i = lon0; i <= lon1; ++i) {
        const int index = i - lon0;
        const std::size_t col_off = static_cast<std::size_t>(nlev) * index;
        const double df_i = dfactor[index];
        const double* __restrict__ p_omega =
            state->omega.ColumnK(lev0, lev1, i, lat, itc).data();
        const double* __restrict__ p_loss =
            data.loss.ColumnK(lev0, lev1, i, lat).data();
        const double* __restrict__ p_sm =
            serial_lon ? (smooth_row.data() + col_off)
                       : smooth.ColumnK(lev0, lev1, i, lat).data();
#pragma GCC ivdep
        for (int k = lev0; k <= lev1 - 1; ++k) {
          const std::size_t n = static_cast<std::size_t>(k - lev0);
          const std::size_t s = col_off + n;
          const double mp = ax[s] * (inv_dz + 0.5 * thdiff[s]);
          const double mr = ax[s + 1] * (inv_dz - 0.5 * thdiff[s + 1]);
          const double mq = ax[s] * (inv_dz - 0.5 * thdiff[s]) +
                            ax[s + 1] * (inv_dz + 0.5 * thdiff[s + 1]);
          const double difk_k = constants.Dift(k, env.day);
          const double difk_k1 = constants.Dift(k + 1, env.day);
          const double ep_s = expzmid_inv * difk_k * (inv_dz - 0.5 * dmdz[s]);
          const double er_s = expzmid * difk_k1 * (inv_dz + 0.5 * dmdz[s + 1]);
          const double eq_s = expzmid_inv * difk_k * (inv_dz + 0.5 * dmdz[s]) +
                              expzmid * difk_k1 * (inv_dz - 0.5 * dmdz[s + 1]);
          eddyp[s] = ep_s;
          eddyr[s] = er_s;
          eddyq[s] = eq_s;

          const double wi = 0.5 * (p_omega[n] + p_omega[n + 1]);
          const double expz_k = constants.Expz(k);
          p_coef[s] = mp * inv_dz - expz_k * (ep_s * df_i + 0.5 * wi) * inv_dz;
          r_coef[s] = mr * inv_dz - expz_k * (er_s * df_i - 0.5 * wi) * inv_dz;
          q_coef[s] = -mq * inv_dz +
                      expz_k * (eq_s * df_i * inv_dz + dtx2inv - p_loss[n]);
          f_rhs[s] = expz_k * (p_sm[n] * dtx2inv - hadvec[s] + s0prod[s]);
        }

        const double a = data.lbc(1, i, lat);
        const double b = data.lbc(2, i, lat);
        const double c = data.lbc(3, i, lat);
        const double denom = a - 0.5 * b * dz;
        q_coef[col_off] += p_coef[col_off] * (a + 0.5 * b * dz) / denom;
        f_rhs[col_off] -= p_coef[col_off] * c * dz / denom;
        p_coef[col_off] = 0.0;

        const std::size_t top_s = col_off + static_cast<std::size_t>(nlev - 1);
        p_coef[top_s] = 1.0 + 0.5 * dz * thdiff[top_s];
        q_coef[top_s] = p_coef[top_s] - 2.0;
        r_coef[top_s] = 0.0;
        f_rhs[top_s] = -constants.Grav() * species.rmx * data.ubc(i, lat) * dz /
                       (constants.P0() * ax[top_s] * constants.Avo());
      }

      if (write_cache) {
        std::memcpy(scratch->c_pso2.data() + lat_off, pso2.data(),
                    cnt * sizeof(double));
        std::memcpy(scratch->c_pso1.data() + lat_off, pso1.data(),
                    cnt * sizeof(double));
        std::memcpy(scratch->c_pshe.data() + lat_off, pshe.data(),
                    cnt * sizeof(double));
        std::memcpy(scratch->c_xmbar_k.data() + lat_off, xmbar_k.data(),
                    cnt * sizeof(double));
        std::memcpy(scratch->c_tni.data() + lat_off, tni.data(),
                    cnt * sizeof(double));
        std::memcpy(scratch->c_eddyp.data() + lat_off, eddyp.data(),
                    cnt * sizeof(double));
        std::memcpy(scratch->c_eddyq.data() + lat_off, eddyq.data(),
                    cnt * sizeof(double));
        std::memcpy(scratch->c_eddyr.data() + lat_off, eddyr.data(),
                    cnt * sizeof(double));
        std::memcpy(scratch->c_dfactor.data() + lat_df_off, dfactor.data(),
                    nl * sizeof(double));
      }
    }

    const std::span<double> x = fout.LongitudeSlice(lon0, lon1, lat);
    SolveTridiagonal(
        std::span<const double>(p_coef), std::span<const double>(q_coef),
        std::span<const double>(r_coef), std::span<const double>(f_rhs), x,
        lev0, lev1, lev0, lev1, lon0, lon1, lon_max);
  }
  if (write_cache) {
    scratch->step_cache_ready = true;
  }

  FilterUpdated(lon_max, &fout, lev0, lev1, lon0, lon1, lat0, lat1, env.filter,
                3, RingFilterKind::kLinear);

  // ---- Pass 3/4: time smoothing + periodic lons + floor clamp back to State (minor.F:550-613) ----
  const double dts = constants.Dtsmooth();
  const double dtsd2 = constants.DtsmoothDiv2();
  if (serial_lon) {
    const int nlon_int = grid.Nlon();
    for (int lat = lat0; lat <= lat1; ++lat) {
      for (int i = lonbeg; i <= lonend; ++i) {
        const double* __restrict__ pc =
            (*fcomp).ColumnK(lev0, lev1, i, lat, itp).data();
        const double* __restrict__ pcnm =
            (*fcomp_nm).ColumnK(lev0, lev1, i, lat, itp).data();
        const double* __restrict__ pfo =
            fout.ColumnK(lev0, lev1, i, lat).data();
        double* __restrict__ pdst =
            (*fcomp).ColumnK(lev0, lev1, i, lat, itc).data();
        double* __restrict__ pdst_nm =
            (*fcomp_nm).ColumnK(lev0, lev1, i, lat, itc).data();
#pragma GCC ivdep
        for (int k = 0; k < nlev; ++k) {
          const double fo = pfo[k];
          const double tm1 = dts * pc[k] + dtsd2 * (pcnm[k] + fo);
          pdst[k] = fo < kSmall ? kSmall : fo;
          pdst_nm[k] = tm1 < kSmall ? kSmall : tm1;
        }
      }
      for (Field<4>* fld : {fcomp, fcomp_nm}) {
        std::memcpy(fld->ColumnK(lev0, lev1, 1, lat, itc).data(),
                    fld->ColumnK(lev0, lev1, nlon_int + 1, lat, itc).data(),
                    col_bytes);
        std::memcpy(fld->ColumnK(lev0, lev1, 2, lat, itc).data(),
                    fld->ColumnK(lev0, lev1, nlon_int + 2, lat, itc).data(),
                    col_bytes);
        std::memcpy(fld->ColumnK(lev0, lev1, nlon_int + 3, lat, itc).data(),
                    fld->ColumnK(lev0, lev1, 3, lat, itc).data(), col_bytes);
        std::memcpy(fld->ColumnK(lev0, lev1, nlon_int + 4, lat, itc).data(),
                    fld->ColumnK(lev0, lev1, 4, lat, itc).data(), col_bytes);
      }
    }
    return;
  }
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lonbeg; i <= lonend; ++i) {
      const double* __restrict__ pc =
          (*fcomp).ColumnK(lev0, lev1, i, lat, itp).data();
      const double* __restrict__ pcnm =
          (*fcomp_nm).ColumnK(lev0, lev1, i, lat, itp).data();
      const double* __restrict__ pfo = fout.ColumnK(lev0, lev1, i, lat).data();
      double* __restrict__ ptm1 = ftm1_out.ColumnK(lev0, lev1, i, lat).data();
#pragma GCC ivdep
      for (int k = lev0; k <= lev1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - lev0);
        ptm1[n] = dts * pc[n] + dtsd2 * (pcnm[n] + pfo[n]);
      }
    }
  }

  PeriodicLons3dBatch(grid, domain, env.ntask_lon, lev0, lev1, lat0, lat1,
                      {&fout, &ftm1_out});

  // ---- Pass 4: floor clamp and write back to State (minor.F:580-613) ----
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      double* __restrict__ pfo = fout.ColumnK(lev0, lev1, i, lat).data();
      double* __restrict__ ptm1 = ftm1_out.ColumnK(lev0, lev1, i, lat).data();
      double* __restrict__ pdst =
          (*fcomp).ColumnK(lev0, lev1, i, lat, itc).data();
      double* __restrict__ pdst_nm =
          (*fcomp_nm).ColumnK(lev0, lev1, i, lat, itc).data();
#pragma GCC ivdep
      for (int k = lev0; k <= lev1; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - lev0);
        const double v1 = pfo[n] < kSmall ? kSmall : pfo[n];
        const double v2 = ptm1[n] < kSmall ? kSmall : ptm1[n];
        pfo[n] = v1;
        ptm1[n] = v2;
        pdst[n] = v1;
        pdst_nm[n] = v2;
      }
    }
  }
}

}  // namespace tiegcm
