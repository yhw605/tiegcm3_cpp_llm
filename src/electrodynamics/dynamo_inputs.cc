#include "dynamo_inputs.h"

#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "dynamo_pthreed.h"
#include "esmf_regrid.h"
#include "local_comm.h"
#include "phase_timing.h"
#include "regrid.h"

namespace tiegcm {

// Phase timing for PrepareDynamoInputs (TIEGCM_PHASE_TIMING=1). `Mark(slot)`
// records elapsed time since the previous anchor, so in code order each slot
// corresponds to the section **above** it: regrid3d is full-domain regridding of
// the 7 3D fields (computed only on owners); exchange is the Alltoallv sending
// only the rows each receiver needs -- which is why work is split across ranks.
// exchange is subdivided into three slots (x_pack, x_mpi including waiting for
// owners, x_scatter zero-filling full-domain arrays and unpacking), because once
// bytes sent ceased to be the bottleneck, only these three slots pinpoint which
// part to optimize (doc 20 §6.61).
PhaseProbe g_prep_probe("prep", {"extrap", "adotv", "regrid3d", "regrid2d",
                                 "zmag", "move", "exchange", "meq", "x_pack",
                                 "x_mpi", "x_scatter"});

namespace {

constexpr double kH0Cm = 9.0e6;
constexpr double kH0Km = 90.0;
constexpr double kCmToKm = 1.0e-5;
constexpr double kReKm = 6371.22;
constexpr double kR0Km = kReKm + kH0Km;
constexpr double kRl1 = 5.0e5;
constexpr double kRl2 = 3.0e5;

std::size_t GeoAt(int nlon, int nlev, int i, int j, int k) {
  return (static_cast<std::size_t>(j - 1) * nlon + (i - 1)) * nlev + (k - 1);
}

std::size_t DvecAt(int nlon, int i, int j, int comp, int which) {
  return (static_cast<std::size_t>(j - 1) * nlon + (i - 1)) * 6 +
         (which - 1) * 3 + (comp - 1);
}

std::size_t HorAt(int nlon, int i, int j) {
  return static_cast<std::size_t>(j - 1) * nlon + (i - 1);
}

// Intra-node shared window (10 segments: ped hall z un vn wn je1 je2 adotv1 adotv2).
// Each rank writes its own block's model levels into the first 6 segments, and
// the two current roots write je into the next 2 segments; two Win_sync+Barrier
// calls separate "per-latitude-ring extrapolation / adotv" from "band regridding".
// Latitude rings are disjoint so extrapolation is race-free; regridding reads
// the already-published full domain. Eliminates full-field gathers and prevents
// one owner from carrying the whole globe (that wait was prep's x_mpi).
MPI_Win g_shared_win = MPI_WIN_NULL;

void SharedPublish() {
  if (g_shared_win == MPI_WIN_NULL) {
    return;
  }
  MPI_Win_sync(g_shared_win);
  MPI_Barrier(ModelComm());
  MPI_Win_sync(g_shared_win);
}

bool SharedBase(std::size_t n_one, double** ten) {
  int size = 1;
  int rank = 0;
  MPI_Comm_size(ModelComm(), &size);
  MPI_Comm_rank(ModelComm(), &rank);
  static int shared_ok = -1;
  if (shared_ok < 0) {
    MPI_Comm sh = MPI_COMM_NULL;
    MPI_Comm_split_type(ModelComm(), MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &sh);
    int ns = 0;
    MPI_Comm_size(sh, &ns);
    MPI_Comm_free(&sh);
    shared_ok = ns == size ? 1 : 0;
  }
  if (shared_ok == 0) {
    return false;
  }
  static std::size_t have = 0;
  static int cached_size = -1;
  const std::size_t need = n_one * 10;
  if (have != need || cached_size != size) {
    if (g_shared_win != MPI_WIN_NULL) {
      MPI_Win_unlock_all(g_shared_win);
      MPI_Win_free(&g_shared_win);
      g_shared_win = MPI_WIN_NULL;
    }
    MPI_Aint bytes =
        rank == 0 ? static_cast<MPI_Aint>(need * sizeof(double)) : 0;
    double* local = nullptr;
    const int rc = MPI_Win_allocate_shared(
        bytes, static_cast<int>(sizeof(double)), MPI_INFO_NULL, ModelComm(),
        &local, &g_shared_win);
    if (rc != MPI_SUCCESS) {
      shared_ok = 0;
      return false;
    }
    MPI_Aint sz = 0;
    int disp = 0;
    void* q = nullptr;
    MPI_Win_shared_query(g_shared_win, 0, &sz, &disp, &q);
    local = static_cast<double*>(q);
    MPI_Win_lock_all(0, g_shared_win);
    have = need;
    cached_size = size;
    // Window is allocated once. Subsequent writes overwrite only this rank's latitude rings; je extrapolated levels stay at their initial 0.
    (void)local;
  }
  MPI_Aint sz = 0;
  int disp = 0;
  void* q = nullptr;
  MPI_Win_shared_query(g_shared_win, 0, &sz, &disp, &q);
  auto* base = static_cast<double*>(q);
  for (int i = 0; i < 10; ++i) {
    ten[i] = base + static_cast<std::size_t>(i) * n_one;
  }
  return true;
}

std::expected<void, std::string> PrepareSharedImplInto(
    const DynamoGeoColumns& geo, const DynamoRegrid& routes,
    const RegridMap& map, double* const* f, int mpi_size, int mpi_rank,
    DynamoPrepared* out) {
  const int nlon = geo.nlon;
  const int nlat = geo.nlat;
  const int nlev = geo.nlevp1;
  const int extra = geo.nmlev_diff;
  const int nmlev = nlev + extra;
  const int nmlat = static_cast<int>(geo.ylatm.size());
  const int n_dst = routes.nmlonp1 * routes.nmlat;
  const int nmlonp1 = n_dst / nmlat;
  const int nmlon = nmlonp1 - 1;
  const int jeq = (nmlat + 1) / 2;
  const std::size_t row_mag =
      static_cast<std::size_t>(nmlonp1) * static_cast<std::size_t>(nmlev);
  const std::size_t row_nm =
      static_cast<std::size_t>(nlon) * static_cast<std::size_t>(nmlev);
  const std::size_t n_nm = static_cast<std::size_t>(nlat) * row_nm;
  if (map.dst_nlon != nmlonp1 || extra < 0 || nlev < 2) {
    return std::unexpected("PrepareDynamoInputsShared: 地图或层数不符");
  }

  g_prep_probe.Restart();
  if (mpi_size > 1) {
    SharedPublish();
  }
  g_prep_probe.Mark(9);

  double* ped = f[0];
  double* hall = f[1];
  double* z = f[2];
  double* un = f[3];
  double* vn = f[4];
  double* wn = f[5];
  const double* je1 = f[6];
  const double* je2 = f[7];
  double* adotv1 = f[8];
  double* adotv2 = f[9];
  static std::vector<double> je_zero;
  if (!geo.current_pg) {
    if (je_zero.size() != n_nm) {
      je_zero.assign(n_nm, 0.0);
    }
    je1 = je_zero.data();
    je2 = je_zero.data();
  }

  const int chunk = (nlat + mpi_size - 1) / mpi_size;
  const int j_lo = mpi_rank * chunk;
  const int j_hi = std::min(nlat, j_lo + chunk);
  for (int j0 = j_lo; j0 < j_hi; ++j0) {
    const int j = j0 + 1;
    for (int i = 1; i <= nlon; ++i) {
      const std::size_t bot = GeoAt(nlon, nmlev, i, j, extra + 1);
      const double z1 = z[bot];
      const double ped1 = ped[bot];
      const double hall1 = hall[bot];
      const double u1 = un[bot];
      const double v1 = vn[bot];
      const double w1 = wn[bot];
      const double z_ref = z[bot] + z[GeoAt(nlon, nmlev, i, j, extra + 2)];
      for (int p = extra; p >= 1; --p) {
        const std::size_t at = GeoAt(nlon, nmlev, i, j, p);
        z[at] = kH0Cm + (p - 1) * (z1 - kH0Cm) / extra;
        const std::size_t up = GeoAt(nlon, nmlev, i, j, p + 1);
        ped[at] = ped1 * std::exp((z[at] + z[up] - z_ref) / (2.0 * kRl1));
        hall[at] = hall1 * std::exp((z[at] + z[up] - z_ref) / (2.0 * kRl2));
        un[at] = u1;
        vn[at] = v1;
        wn[at] = w1;
      }
    }
  }
  g_prep_probe.Mark(0);

  for (int j0 = j_lo; j0 < j_hi; ++j0) {
    std::fill_n(adotv1 + static_cast<std::size_t>(j0) * row_nm, row_nm, 0.0);
    std::fill_n(adotv2 + static_cast<std::size_t>(j0) * row_nm, row_nm, 0.0);
  }
  constexpr double kR0Cm = 6.37122e8 + kH0Cm;
  for (int j0 = j_lo; j0 < j_hi; ++j0) {
    const int j = j0 + 1;
    for (int i = 1; i <= nlon; ++i) {
      const std::size_t h = HorAt(nlon, i, j);
      const double s_a = std::sin(geo.alatm[h]);
      const double clm2 = 1.0 - s_a * s_a;
      const double d11 = geo.dvec[DvecAt(nlon, i, j, 1, 1)];
      const double d21 = geo.dvec[DvecAt(nlon, i, j, 2, 1)];
      const double d31 = geo.dvec[DvecAt(nlon, i, j, 3, 1)];
      const double d12 = geo.dvec[DvecAt(nlon, i, j, 1, 2)];
      const double d22 = geo.dvec[DvecAt(nlon, i, j, 2, 2)];
      const double d32 = geo.dvec[DvecAt(nlon, i, j, 3, 2)];
      const double* __restrict__ zp = z + GeoAt(nlon, nmlev, i, j, 1);
      const double* __restrict__ up = un + GeoAt(nlon, nmlev, i, j, 1);
      const double* __restrict__ vp = vn + GeoAt(nlon, nmlev, i, j, 1);
      const double* __restrict__ wp = wn + GeoAt(nlon, nmlev, i, j, 1);
      double* __restrict__ a1p = adotv1 + GeoAt(nlon, nmlev, i, j, 1);
      double* __restrict__ a2p = adotv2 + GeoAt(nlon, nmlev, i, j, 1);
      const double four_m_3clm2 = 4.0 - 3.0 * clm2;
#pragma GCC ivdep
      for (int p = 0; p < nmlev - 1; ++p) {
        const double half = 0.5 * (zp[p] + zp[p + 1]);
        const double r0or = kR0Cm / (kR0Cm + half - kH0Cm);
        const double rat1 = 1.0e-2 * (r0or * std::sqrt(r0or));
        const double u_v = up[p];
        const double v_v = vp[p];
        const double w_v = wp[p];
        a1p[p] = rat1 * (d11 * u_v + d21 * v_v + d31 * w_v);
        const double rat2 =
            rat1 * std::sqrt(four_m_3clm2 / (4.0 - 3.0 * r0or * clm2));
        a2p[p] = rat2 * (d12 * u_v + d22 * v_v + d32 * w_v);
      }
    }
  }
  g_prep_probe.Mark(1);
  if (mpi_size > 1) {
    SharedPublish();
  }
  g_prep_probe.Mark(10);

  const DynamoMagBand my_band = DynamoMagBandFor(mpi_size, mpi_rank, nmlat);
  const bool band_ok = my_band.j_last >= my_band.j_first && my_band.j_last > 0;
  const bool my_eq_out = !(my_band.j_first <= jeq && jeq <= my_band.j_last);
  MagWindow window;
  window.j_first = my_band.j_first;
  window.j_band = band_ok ? my_band.j_last - my_band.j_first + 1 : 0;
  window.eq_slot = my_eq_out ? window.j_band : -1;
  const std::size_t win_size =
      static_cast<std::size_t>(window.rows()) * row_mag;

  DynamoIntegralInput& in = out->integrals;
  in.nmlat = nmlat;
  in.nmlon = nmlon;
  in.nmlev = nmlev;
  in.r0 = kR0Km;
  in.re = kReKm;
  in.current_pg = geo.current_pg;
  in.ylatm.assign(geo.ylatm.begin(), geo.ylatm.end());
  in.rcos0s.assign(geo.rcos0s.begin(), geo.rcos0s.end());
  in.dt1dts.assign(geo.dt1dts.begin(), geo.dt1dts.end());
  in.mag_window = window;

  std::vector<double>* dst_vecs[7] = {
      &in.ped_mag,   &in.hal_mag,   &in.adotv1_mag,   &in.adotv2_mag,
      &in.je1pg_mag, &in.je2pg_mag, &out->zpot_raw_km};
  const double* fields[7] = {ped, hall, adotv1, adotv2, je1, je2, z};
  double* dst_ptrs[7];
  double* eq_ptrs[7];
  const std::size_t eq_off =
      my_eq_out ? static_cast<std::size_t>(window.eq_slot) * row_mag : 0;
  for (int fld = 0; fld < 7; ++fld) {
    dst_vecs[fld]->resize(win_size);
    dst_ptrs[fld] = dst_vecs[fld]->data();
    eq_ptrs[fld] = dst_ptrs[fld] + eq_off;
  }
  if (band_ok) {
    ApplyRegridRectBatch(map, nlon, nmlev, 0, nmlev, 1, nmlonp1,
                         my_band.j_first, my_band.j_last, 7, fields, dst_ptrs);
  }
  if (my_eq_out) {
    ApplyRegridRectBatch(map, nlon, nmlev, 0, nmlev, 1, nmlonp1, jeq, jeq, 7,
                         fields, eq_ptrs);
  }
  g_prep_probe.Mark(2);

  const std::size_t nhor = static_cast<std::size_t>(nlon) * nlat;
  struct Mag2dCache {
    const void* routes_ptr = nullptr;
    const double* be3_ptr = nullptr;
    int nlon = 0, nlat = 0, n_dst = 0;
    std::vector<double> sini, adota1, adota2, a1dta2, be3;
  };
  static thread_local Mag2dCache mag2d_cache;
  if (mag2d_cache.routes_ptr != routes.routes.get() ||
      mag2d_cache.be3_ptr != geo.be3arr.data() || mag2d_cache.nlon != nlon ||
      mag2d_cache.nlat != nlat || mag2d_cache.n_dst != n_dst) {
    std::vector<double> sini(nhor), adota1(nhor), adota2(nhor), a1dta2(nhor),
        be3(nhor);
    for (int j = 1; j <= nlat; ++j) {
      for (int i = 1; i <= nlon; ++i) {
        const std::size_t h = HorAt(nlon, i, j);
        be3[h] = 1.0e-9 * geo.be3arr[h];
        sini[h] = geo.zb[h] / geo.bmod[h];
        const double d11 = geo.dvec[DvecAt(nlon, i, j, 1, 1)];
        const double d21 = geo.dvec[DvecAt(nlon, i, j, 2, 1)];
        const double d31 = geo.dvec[DvecAt(nlon, i, j, 3, 1)];
        const double d12 = geo.dvec[DvecAt(nlon, i, j, 1, 2)];
        const double d22 = geo.dvec[DvecAt(nlon, i, j, 2, 2)];
        const double d32 = geo.dvec[DvecAt(nlon, i, j, 3, 2)];
        const double dee = geo.dddarr[h];
        adota1[h] = (d11 * d11 + d21 * d21 + d31 * d31) / dee;
        adota2[h] = (d12 * d12 + d22 * d22 + d32 * d32) / dee;
        a1dta2[h] = (d11 * d12 + d21 * d22 + d31 * d32) / dee;
      }
    }
    auto to_mag_2d = [&](const std::vector<double>& flat) {
      std::vector<double> dst(static_cast<std::size_t>(n_dst));
      EsmfGeoToMag2d(*routes.routes, flat, dst);
      return dst;
    };
    mag2d_cache.sini = to_mag_2d(sini);
    mag2d_cache.adota1 = to_mag_2d(adota1);
    mag2d_cache.adota2 = to_mag_2d(adota2);
    mag2d_cache.a1dta2 = to_mag_2d(a1dta2);
    mag2d_cache.be3 = to_mag_2d(be3);
    mag2d_cache.routes_ptr = routes.routes.get();
    mag2d_cache.be3_ptr = geo.be3arr.data();
    mag2d_cache.nlon = nlon;
    mag2d_cache.nlat = nlat;
    mag2d_cache.n_dst = n_dst;
  }

  g_prep_probe.Mark(6);
  g_prep_probe.Mark(5);
  in.sini_mag = mag2d_cache.sini;
  in.adota1_mag = mag2d_cache.adota1;
  in.adota2_mag = mag2d_cache.adota2;
  in.a1dta2_mag = mag2d_cache.a1dta2;
  in.be3_mag = mag2d_cache.be3;
  g_prep_probe.Mark(3);

  in.zpot_mag.resize(win_size);
  double* __restrict__ p_raw = out->zpot_raw_km.data();
  double* __restrict__ p_zmag = in.zpot_mag.data();
#pragma GCC ivdep
  for (std::size_t m = 0; m < win_size; ++m) {
    const double km = p_raw[m] * kCmToKm;
    p_raw[m] = km;
    p_zmag[m] = km > kH0Km ? km : kH0Km;
  }
  g_prep_probe.Mark(4);
  const std::size_t neq = static_cast<std::size_t>(nmlonp1) * nmlev;
  in.ped_meq.resize(neq);
  in.hal_meq.resize(neq);
  in.adotv1_meq.resize(neq);
  in.adotv2_meq.resize(neq);
  in.je1pg_meq.resize(neq);
  in.je2pg_meq.resize(neq);
  const std::size_t eq_row =
      static_cast<std::size_t>(window.slot(jeq, jeq)) * nmlonp1;
  std::memcpy(in.ped_meq.data(), in.ped_mag.data() + eq_row * nmlev,
              neq * sizeof(double));
  std::memcpy(in.hal_meq.data(), in.hal_mag.data() + eq_row * nmlev,
              neq * sizeof(double));
  std::memcpy(in.adotv1_meq.data(), in.adotv1_mag.data() + eq_row * nmlev,
              neq * sizeof(double));
  std::memcpy(in.adotv2_meq.data(), in.adotv2_mag.data() + eq_row * nmlev,
              neq * sizeof(double));
  std::memcpy(in.je1pg_meq.data(), in.je1pg_mag.data() + eq_row * nmlev,
              neq * sizeof(double));
  std::memcpy(in.je2pg_meq.data(), in.je2pg_mag.data() + eq_row * nmlev,
              neq * sizeof(double));
  g_prep_probe.Mark(7);
  g_prep_probe.Finish();
  return {};
}

}  // namespace

bool DynamoSharedBase(std::size_t n_one, double** ten) {
  return SharedBase(n_one, ten);
}

std::expected<void, std::string> PrepareDynamoInputsSharedInto(
    const DynamoGeoColumns& geo, const DynamoRegrid& routes,
    double* const* fields, DynamoPrepared* out) {
  if (out == nullptr) {
    return std::unexpected("PrepareDynamoInputsSharedInto: out 为空");
  }
  if (routes.routes == nullptr || fields == nullptr) {
    return std::unexpected("PrepareDynamoInputsShared: 没有路由");
  }
  const RegridMap* own = EsmfOwnGeoToMag(*routes.routes);
  if (own == nullptr) {
    return std::unexpected("PrepareDynamoInputsShared: 没有自有地图");
  }
  int mpi_size = 1;
  int mpi_rank = 0;
  LocalComm(&mpi_size, &mpi_rank);
  return PrepareSharedImplInto(geo, routes, *own, fields, mpi_size, mpi_rank,
                               out);
}

std::expected<DynamoPrepared, std::string> PrepareDynamoInputsShared(
    const DynamoGeoColumns& geo, const DynamoRegrid& routes,
    double* const* fields) {
  DynamoPrepared out;
  if (auto ok = PrepareDynamoInputsSharedInto(geo, routes, fields, &out); !ok) {
    return std::unexpected(ok.error());
  }
  return out;
}

DynamoGeoNeeds DynamoGeoNeedsSchedule(const int size) {
  const auto owner = [size](const int f) { return size <= 1 ? 0 : f % size; };
  auto dedupe = [](std::vector<int> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
  };
  DynamoGeoNeeds n;
  n.z_roots = dedupe({owner(0), owner(1), owner(2), owner(3), owner(6)});
  n.vel_roots = dedupe({owner(2), owner(3)});
  n.ped_roots = dedupe({owner(0)});
  n.hall_roots = dedupe({owner(1)});
  n.je1_roots = dedupe({owner(4)});
  n.je2_roots = dedupe({owner(5)});
  return n;
}

std::expected<DynamoPrepared, std::string> PrepareDynamoInputs(
    const DynamoGeoColumns& geo, const DynamoRegrid& routes) {
  const int nlon = geo.nlon;
  const int nlat = geo.nlat;
  const int nlev = geo.nlevp1;
  const int extra = geo.nmlev_diff;
  const int nmlev = nlev + extra;
  const int n_dst = routes.nmlonp1 * routes.nmlat;
  if (nlon < 2 || nlat < 2 || nlev < 2 || extra < 0 ||
      routes.routes == nullptr || routes.nlon != nlon || routes.nlat != nlat ||
      routes.nmlev != nmlev) {
    return std::unexpected("PrepareDynamoInputs: 网格尺寸不符");
  }
  const int nmlat = static_cast<int>(geo.ylatm.size());
  const int nmlonp1 = n_dst / nmlat;
  if (nmlat < 3 || nmlonp1 < 2 || nmlonp1 * nmlat != n_dst ||
      geo.rcos0s.size() != geo.ylatm.size() ||
      geo.dt1dts.size() != geo.ylatm.size()) {
    return std::unexpected("PrepareDynamoInputs: 磁网格纬圈尺寸不符");
  }
  const int nmlon = nmlonp1 - 1;

  const std::size_t ngeo =
      static_cast<std::size_t>(nlon) * nlat * static_cast<std::size_t>(nmlev);
  // The 7 dynamic 3D fields are distributed across ranks for regridding (below),
  // so each rank only prepares source arrays for **its own** fields: one full-globe
  // field is 5.2 MB, so building all 10 would write 52 MB/step, whereas at np16
  // each rank uses ~1 field on average. Dependencies: ped/hall/adotv need z
  // (extrapolation scale height and scaling come from z), adotv also needs
  // un/vn/wn, and je1/je2 need only themselves.
  int mpi_size = 1;
  int mpi_rank = 0;
  LocalComm(&mpi_size, &mpi_rank);
  // Which source arrays to build is governed by the shared schedule (also used by driver gather; see dynamo_inputs.h).
  const auto owns = [&](const int f) {
    return mpi_size == 1 || f % mpi_size == mpi_rank;
  };
  const DynamoGeoNeeds needs = DynamoGeoNeedsSchedule(mpi_size);
  const bool need_z = DynamoGeoNeeds::Contains(needs.z_roots, mpi_rank);
  const bool need_ped = DynamoGeoNeeds::Contains(needs.ped_roots, mpi_rank);
  const bool need_hall = DynamoGeoNeeds::Contains(needs.hall_roots, mpi_rank);
  const bool need_vel = DynamoGeoNeeds::Contains(needs.vel_roots, mpi_rank);
  const bool need_je1 =
      geo.current_pg && DynamoGeoNeeds::Contains(needs.je1_roots, mpi_rank);
  const bool need_je2 =
      geo.current_pg && DynamoGeoNeeds::Contains(needs.je2_roots, mpi_rank);
  std::vector<double> un, vn, wn, z, ped, hall, je1, je2;
  un.resize(need_vel ? ngeo : 0);
  vn.resize(need_vel ? ngeo : 0);
  wn.resize(need_vel ? ngeo : 0);
  z.resize(need_z ? ngeo : 0);
  ped.resize(need_ped ? ngeo : 0);
  hall.resize(need_hall ? ngeo : 0);
  // je1/je2 are not written in the extrapolated range (p<=extra); those cells must stay 0 as originally constructed.
  je1.assign(need_je1 ? ngeo : 0, 0.0);
  je2.assign(need_je2 ? ngeo : 0, 0.0);
  g_prep_probe.Restart();

  for (int j = 1; j <= nlat; ++j) {
    for (int i = 1; i <= nlon; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        const int p = k + extra;
        const std::size_t src = GeoAt(nlon, nlev, i, j, k);
        const std::size_t dst = GeoAt(nlon, nmlev, i, j, p);
        if (need_vel) {
          un[dst] = geo.un[src];
          vn[dst] = geo.vn[src];
          wn[dst] = geo.wn[src];
        }
        if (need_z) {
          z[dst] = geo.z[src];
        }
        if (need_ped) {
          ped[dst] = geo.ped[src];
        }
        if (need_hall) {
          hall[dst] = geo.hall[src];
        }
        if (need_je1) {
          je1[dst] = geo.je1[src];
        }
        if (need_je2) {
          je2[dst] = geo.je2[src];
        }
      }
      // Extrapolation range: z uses self-consistent linear extrapolation in log-pressure
      // height, ped/hall scale exponentially with z, and velocities stay constant.
      // Unassigned fields are skipped completely; expressions are unchanged.
      const std::size_t bot = GeoAt(nlon, nmlev, i, j, extra + 1);
      const double z1 = need_z ? z[bot] : 0.0;
      const double ped1 = need_ped ? ped[bot] : 0.0;
      const double hall1 = need_hall ? hall[bot] : 0.0;
      const double u1 = need_vel ? un[bot] : 0.0;
      const double v1 = need_vel ? vn[bot] : 0.0;
      const double w1 = need_vel ? wn[bot] : 0.0;
      for (int p = extra; p >= 1; --p) {
        const std::size_t at = GeoAt(nlon, nmlev, i, j, p);
        if (need_z) {
          z[at] = kH0Cm + (p - 1) * (z1 - kH0Cm) / extra;
        }
        const std::size_t up = GeoAt(nlon, nmlev, i, j, p + 1);
        const double z_ref =
            need_z ? z[bot] + z[GeoAt(nlon, nmlev, i, j, extra + 2)] : 0.0;
        if (need_ped) {
          ped[at] = ped1 * std::exp((z[at] + z[up] - z_ref) / (2.0 * kRl1));
        }
        if (need_hall) {
          hall[at] = hall1 * std::exp((z[at] + z[up] - z_ref) / (2.0 * kRl2));
        }
        if (need_vel) {
          un[at] = u1;
          vn[at] = v1;
          wn[at] = w1;
        }
      }
    }
  }

  g_prep_probe.Mark(0);
  std::vector<double> adotv1, adotv2;
  adotv1.assign(owns(2) ? ngeo : 0, 0.0);
  adotv2.assign(owns(3) ? ngeo : 0, 0.0);
  const std::size_t nhor = static_cast<std::size_t>(nlon) * nlat;
  std::vector<double> sini(nhor), adota1(nhor), adota2(nhor), a1dta2(nhor),
      be3(nhor);
  constexpr double kR0Cm = 6.37122e8 + kH0Cm;
  for (int j = 1; j <= nlat; ++j) {
    for (int i = 1; i <= nlon; ++i) {
      const std::size_t h = HorAt(nlon, i, j);
      const double clm2 = 1.0 - std::pow(std::sin(geo.alatm[h]), 2.0);
      be3[h] = 1.0e-9 * geo.be3arr[h];
      sini[h] = geo.zb[h] / geo.bmod[h];
      const double d11 = geo.dvec[DvecAt(nlon, i, j, 1, 1)];
      const double d21 = geo.dvec[DvecAt(nlon, i, j, 2, 1)];
      const double d31 = geo.dvec[DvecAt(nlon, i, j, 3, 1)];
      const double d12 = geo.dvec[DvecAt(nlon, i, j, 1, 2)];
      const double d22 = geo.dvec[DvecAt(nlon, i, j, 2, 2)];
      const double d32 = geo.dvec[DvecAt(nlon, i, j, 3, 2)];
      const double dee = geo.dddarr[h];
      adota1[h] = (d11 * d11 + d21 * d21 + d31 * d31) / dee;
      adota2[h] = (d12 * d12 + d22 * d22 + d32 * d32) / dee;
      a1dta2[h] = (d11 * d12 + d21 * d22 + d31 * d32) / dee;
      // Each of the two adotv fields belongs to its own rank; skip if unassigned
      // (the 2D quantities above still run to feed the 5 static 2D regrids).
      for (int p = 1; need_vel && p <= nmlev - 1; ++p) {
        const double half = 0.5 * (z[GeoAt(nlon, nmlev, i, j, p)] +
                                   z[GeoAt(nlon, nmlev, i, j, p + 1)]);
        const double r0or = kR0Cm / (kR0Cm + half - kH0Cm);
        // Write `x**1.5` as `x*sqrt(x)`: same expression, just avoiding libm's generic pow.
        // At np16 this step (`adotv` 0.022-0.023 s/step, on just two owner ranks) cost more
        // than ESMF full-field regridding because 663k pow calls take ~30 ns each. Differs
        // by <=2 ULP, within doc 20 §6.81 tolerances (doc 20 §6.82).
        const double rat1 = 1.0e-2 * (r0or * std::sqrt(r0or));
        const std::size_t at = GeoAt(nlon, nmlev, i, j, p);
        if (owns(2)) {
          adotv1[at] = rat1 * (d11 * un[at] + d21 * vn[at] + d31 * wn[at]);
        }
        const double rat2 =
            rat1 * std::sqrt((4.0 - 3.0 * clm2) / (4.0 - 3.0 * r0or * clm2));
        if (owns(3)) {
          adotv2[at] = rat2 * (d12 * un[at] + d22 * vn[at] + d32 * wn[at]);
        }
      }
    }
  }

  g_prep_probe.Mark(1);
  auto to_mag_3d = [&](const std::vector<double>& src) {
    std::vector<double> dst(static_cast<std::size_t>(n_dst) * nmlev);
    EsmfGeoToMag(*routes.routes, nmlev, src, dst);
    return dst;
  };
  auto to_mag_2d = [&](const std::vector<double>& src) {
    std::vector<double> dst(n_dst);
    EsmfGeoToMag2d(*routes.routes, src, dst);
    return dst;
  };

  // Distribute the 7 time-varying 3D fields across ranks: field f is regridded by
  // rank f % size. Only rows the receiver actually reads are sent -- magnetic
  // latitude band `DynamoMagBandFor` (shared by field-line integration and pthreed;
  // see dynamo_pthreed.h) plus the equator row (`copy_eq` reads only it), packed
  // into a single Alltoallv. **Arrays themselves are window-allocated**: full-domain
  // buffers would memset/page-fault 27.8 MB per rank per step (0.02 s in x_scatter,
  // doc 20 §6.61), whereas a window at np16 has only 8 rows.
  const std::vector<const std::vector<double>*> sources = {
      &ped, &hall, &adotv1, &adotv2, &je1, &je2, &z};
  // One-shot comparison (TIEGCM_REGRID_CHECK=1): run the same fields through both
  // ESMF full-field route and our bilinear map and report max relative difference,
  // to verify whether per-destination-row regridding stays within tolerance.
  if (const char* chk = std::getenv("TIEGCM_REGRID_CHECK");
      chk && chk[0] == '1') {
    std::vector<double> slon(static_cast<std::size_t>(nlon) * nlat);
    std::vector<double> slat(slon.size());
    for (int j = 0; j < nlat; ++j) {
      for (int i = 0; i < nlon; ++i) {
        slon[static_cast<std::size_t>(j) * nlon + i] = routes.geo_lon_deg[i];
        slat[static_cast<std::size_t>(j) * nlon + i] = routes.geo_lat_deg[j];
      }
    }
    // Reference must be ESMF's apply, whereas own map is now default -- disable it here.
    const bool own_saved = EsmfSetUseOwn(*routes.routes, false);
    RegridMap own = BuildBilinearMap(nlon, nlat, slon, slat, routes.mag_lon_deg,
                                     routes.mag_lat_deg);
    // When TIEGCM_REGRID_EXTRACT=1, extract ESMF's 4 weights from the route into this map --
    // that is the map actually used on the `TIEGCM_OWN_REGRID` production path (doc 20 §6.96).
    if (const char* x = std::getenv("TIEGCM_REGRID_EXTRACT");
        x != nullptr && x[0] == '1') {
      std::fprintf(stderr, "[regridcheck] 反解出四权重的目的点 %d 个\n",
                   EsmfExtractOwnWeights(*routes.routes, &own));
    }
    // Shift scan: for CENTER-staggered fields ESMF performs bilinear interpolation on
    // **cell centers** (internally inflating coordinates into a corner grid and unfudging),
    // whereas `regrid.cc` treats given coordinates as **nodes** -- differing by half a cell.
    // If shifting destination points by +-half step collapses max relative error to roundoff,
    // that explains 98% of the discrepancy rather than a weight-formula bug (doc 20 §6.68).
    constexpr double kHalf = 1.25;  // half-step of 2.5 deg geographic grid
    const double shifts[5][2] = {{0.0, 0.0},
                                 {kHalf, kHalf},
                                 {-kHalf, -kHalf},
                                 {kHalf, -kHalf},
                                 {-kHalf, kHalf}};
    for (std::size_t f = 0; f < sources.size(); ++f) {
      const std::vector<double>& src = *sources[f];
      if (src.empty()) continue;
      std::vector<double> a(static_cast<std::size_t>(n_dst) * nmlev, 0.0);
      std::vector<double> b(a.size());
      EsmfGeoToMag(*routes.routes, nmlev, src, a);
      ApplyRegrid(own, nmlev, src, b);
      double md = 0.0, mr = 0.0, absmax = 0.0;
      // Also report where max relative error occurs, its geographic latitude, and the
      // source grid latitude span -- to check if errors cluster outside source coverage
      // (polar magnetic grid points fall outside the geographic source grid).
      double worst_lat = 0.0;
      std::size_t worst_i = 0, worst_j = 0;
      const std::size_t nlev_s = static_cast<std::size_t>(nmlev);
      // Classify whether differences occur only on cells ESMF never writes. Destination
      // fields are zeroed before apply (§6.71), so unwritten ESMF cells are 0.0 here;
      // separating those from true positioning differences clarifies what a custom engine must match.
      std::size_t n_esmf_zero = 0, n_both = 0, n_ours_zero = 0;
      double ours_only_max = 0.0, ours_zero_max = 0.0;
      double true_mr = 0.0;
      std::size_t n_in = 0, band_big[4] = {};
      double md_in = 0.0, mr_in = 0.0;
      // Break down error statistics by weight source (extracted from ESMF vs analytic):
      // extracted points should be at roundoff; remaining diffs belong to analytic fallbacks
      // and polar rings (doc 20 §6.97).
      std::size_t n_w = 0, n_fb = 0, n_pl = 0;
      double md_w = 0.0, md_fb = 0.0, md_pl = 0.0;
      std::size_t true_i = 0, true_j = 0, true_k = 0;
      for (std::size_t n = 0; n < a.size(); ++n) {
        const double d = std::fabs(a[n] - b[n]);
        {
          const std::size_t q = n / nlev_s;
          if (own.pole_row[q] >= 0) {
            ++n_pl;
            if (d > md_pl) md_pl = d;
          } else if (!own.esmf_w.empty() && std::isfinite(own.esmf_w[q][0])) {
            ++n_w;
            if (d > md_w) md_w = d;
          } else {
            ++n_fb;
            if (d > md_fb) md_fb = d;
          }
        }
        const double r = d / std::max(std::fabs(a[n]), 1e-300);
        if (d > md) md = d;
        if (r > mr) {
          mr = r;
          const std::size_t rest = n / nlev_s;
          worst_i = rest % static_cast<std::size_t>(nmlonp1) + 1;
          worst_j = rest / static_cast<std::size_t>(nmlonp1) + 1;
          worst_lat =
              routes.mag_lat_deg[(worst_j - 1) * nmlonp1 + (worst_i - 1)];
        }
        if (std::fabs(a[n]) > absmax) absmax = std::fabs(a[n]);
        if (a[n] == 0.0 && d > 0.0) {
          ++n_esmf_zero;
          if (std::fabs(b[n]) > ours_only_max) ours_only_max = std::fabs(b[n]);
        } else if (a[n] != 0.0 && b[n] == 0.0) {
          ++n_ours_zero;
          if (std::fabs(a[n]) > ours_zero_max) ours_zero_max = std::fabs(a[n]);
        } else if (d > 0.0) {
          ++n_both;
          const double mlat = routes.mag_lat_deg[n / nlev_s];
          const double aa = std::fabs(mlat);
          if (aa <= 60.0) {
            ++n_in;
            if (d > md_in) md_in = d;
            if (r > mr_in) mr_in = r;
          }
          if (d > 1e-12 * absmax) {
            const int band = aa <= 60.0   ? 0
                             : aa <= 80.0 ? 1
                             : aa <= 88.0 ? 2
                                          : 3;
            ++band_big[band];
          }
          if (r > true_mr) {
            true_mr = r;
            const std::size_t rest = n / nlev_s;
            true_i = rest % static_cast<std::size_t>(nmlonp1) + 1;
            true_j = rest / static_cast<std::size_t>(nmlonp1) + 1;
            true_k = n % nlev_s + 1;
          }
        }
      }
      std::fprintf(
          stderr,
          "[regridcheck] f=%zu 最大绝对差 %.3e 最大相对差 %.3e "
          "(峰值 %.3e) n=%zu | 最大差发生在磁 i=%zu j=%zu 其地理纬 %.2f，"
          "源地理纬区间 [%.2f, %.2f]\n",
          f, md, mr, absmax, a.size(), worst_i, worst_j, worst_lat,
          routes.geo_lat_deg.front(), routes.geo_lat_deg.back());
      std::fprintf(
          stderr,
          "[regridcheck]   分类：ESMF 未写(=0)而我方有值 %zu 格，最大 "
          "%.3e；我方写 0 而 ESMF 有值 %zu 格，最大 %.3e；"
          "两边都有值却不同 %zu 格，最大相对差 %.3e（磁 i=%zu j=%zu k=%zu）\n",
          n_esmf_zero, ours_only_max, n_ours_zero, ours_zero_max, n_both,
          true_mr, true_i, true_j, true_k);
      std::fprintf(
          stderr,
          "[regridcheck]   按权重来源分：反解 %zu 格最大绝对差 %.3e | 解析退回 "
          "%.3e（%zu 格）| 极点环 %.3e（%zu 格）\n",
          n_w, md_w, md_fb, n_fb, md_pl, n_pl);
      std::fprintf(
          stderr,
          "[regridcheck]   |磁地理纬|<=60 内点 %zu 格：最大绝对差 %.3e 最大"
          "相对差 %.3e | 差 > 1e-12×峰值 的格数按纬带（<=60 / <=80 / <=88 /"
          " >88）%zu %zu %zu %zu\n",
          n_in, md_in, mr_in, band_big[0], band_big[1], band_big[2],
          band_big[3]);
      // Shift scan: for CENTER-staggered source fields ESMF performs bilinear interpolation on
      // **cell centers** (inflating coordinates into a corner grid then unfudging), whereas
      // regrid.cc treats given coordinates as **nodes**, differing by half a cell. If shifting
      // +-half step collapses max relative error to roundoff, that accounts for the 98% gap
      // (open question in §6.68), and a custom engine needs "half-step + cell-center" placement.
      std::vector<double> shift_dst(a.size());
      for (const auto& sh : shifts) {
        std::vector<double> dlon(routes.mag_lon_deg.size());
        std::vector<double> dlat(routes.mag_lat_deg.size());
        for (std::size_t q = 0; q < dlon.size(); ++q) {
          dlon[q] = routes.mag_lon_deg[q] + sh[0];
          dlat[q] = routes.mag_lat_deg[q] + sh[1];
        }
        const RegridMap m =
            BuildBilinearMap(nlon, nlat, slon, slat, dlon, dlat);
        ApplyRegrid(m, nmlev, src, shift_dst);
        double smd = 0.0, smr = 0.0;
        for (std::size_t n = 0; n < a.size(); ++n) {
          const double d = std::fabs(a[n] - shift_dst[n]);
          if (d > smd) smd = d;
          const double r = d / std::max(std::fabs(a[n]), 1e-300);
          if (r > smr) smr = r;
        }
        std::fprintf(stderr,
                     "[regridcheck]   平移 dlon=%+.2f dlat=%+.2f：最大绝对差 "
                     "%.3e 最大相对差 %.3e\n",
                     sh[0], sh[1], smd, smr);
      }
      // Weight probe (run once on field 0): set a single source cell to 1 and all others
      // to 0, run one full-field ESMF apply, and read back the target point -- giving ESMF's
      // exact weights for that destination. Using mid-latitude magnetic point i=40, j=50,
      // scan its surrounding 8x8 source cells and print ESMF's support and weights alongside
      // `regrid.cc`'s (i0, j0, fx, fy) to pinpoint the positioning/weighting scheme.
      if (f == 0) {
        const int pd_i = 40, pd_j = 50;
        const std::size_t d = static_cast<std::size_t>(pd_j - 1) * nmlonp1 +
                              static_cast<std::size_t>(pd_i - 1);
        const double dx = routes.mag_lon_deg[d];
        const double dy = routes.mag_lat_deg[d];
        std::fprintf(stderr,
                     "[regridprobe] 目的点 磁 i=%d j=%d 地理 (%.4f, %.4f)；"
                     "我方地图 i0=%d j0=%d fx=%.6f fy=%.6f pole=%d\n",
                     pd_i, pd_j, dx, dy, own.i0[d] + 1, own.j0[d] + 1,
                     own.fx[d], own.fy[d], own.pole_row[d]);
        const std::size_t nsrc_cells =
            static_cast<std::size_t>(nlon) * nlat * nmlev;
        for (int jj = own.j0[d] - 2; jj <= own.j0[d] + 4; ++jj) {
          for (int ii = own.i0[d] - 2; ii <= own.i0[d] + 5; ++ii) {
            if (jj < 0 || jj >= nlat || ii < 0 || ii >= nlon) continue;
            std::vector<double> basis(nsrc_cells, 0.0);
            for (int k = 0; k < nmlev; ++k) {
              basis[(static_cast<std::size_t>(jj) * nlon + ii) *
                        static_cast<std::size_t>(nmlev) +
                    k] = 1.0;
            }
            std::vector<double> w(static_cast<std::size_t>(n_dst) * nmlev, 0.0);
            EsmfGeoToMag(*routes.routes, nmlev, basis, w);
            const double w0 = w[d * static_cast<std::size_t>(nmlev)];
            const double w1 = w[d * static_cast<std::size_t>(nmlev) +
                                static_cast<std::size_t>(nmlev - 1)];
            if (w0 != 0.0 || w1 != 0.0) {
              std::fprintf(
                  stderr,
                  "[regridprobe]   源单元 i=%d j=%d (lon %.2f lat %.2f) "
                  "权重 k=1 %.6f  k=%d %.6f\n",
                  ii + 1, jj + 1, slon[static_cast<std::size_t>(ii)],
                  slat[static_cast<std::size_t>(jj) * nlon], w0, nmlev, w1);
            }
          }
        }
        // Ramp field: src = source node row (or column) index. Because row index varies only
        // with j, the target value is exactly j0 + fy -> one apply yields ESMF's fy for **all**
        // 7760 destination points (and column index yields fx). Comparing against our (fx, fy)
        // and the "uniform in sin(lat)" hypothesis identifies the exact placement rule.
        std::vector<double> ramp_j(
            static_cast<std::size_t>(nlon) * nlat * nmlev, 0.0);
        std::vector<double> ramp_i(ramp_j.size(), 0.0);
        for (int jj = 0; jj < nlat; ++jj) {
          for (int ii = 0; ii < nlon; ++ii) {
            for (int k = 0; k < nmlev; ++k) {
              const std::size_t q = (static_cast<std::size_t>(jj) * nlon + ii) *
                                        static_cast<std::size_t>(nmlev) +
                                    static_cast<std::size_t>(k);
              ramp_j[q] = static_cast<double>(jj);
              ramp_i[q] = static_cast<double>(ii);
            }
          }
        }
        std::vector<double> vj(a.size()), vi(a.size());
        EsmfGeoToMag(*routes.routes, nmlev, ramp_j, vj);
        EsmfGeoToMag(*routes.routes, nmlev, ramp_i, vi);
        const int klat[6] = {0, 15, 30, 45, 60, 75};  // binned by |geographic lat|
        double dfx_max[6] = {}, dfy_max[6] = {}, dfsin_max[6] = {};
        double dfy_sum[6] = {}, dfy_sin_sum[6] = {};
        long dfy_cnt[6] = {};
        for (int q = 0; q < n_dst; ++q) {
          if (own.pole_row[q] >= 0) continue;
          const int j0 = own.j0[q], i0 = own.i0[q];
          const double my_lat = routes.mag_lat_deg[q];
          int band = 0;
          for (int b = 5; b >= 0; --b) {
            if (std::fabs(my_lat) >= klat[b]) {
              band = b;
              break;
            }
          }
          const double fy_es = vj[static_cast<std::size_t>(q) * nmlev] - j0;
          const double dfy = fy_es - own.fy[q];
          // Fraction at the same destination under "uniform in sin(lat)"
          const double la0 = slat[static_cast<std::size_t>(j0) * nlon];
          const double la1 =
              slat[static_cast<std::size_t>(std::min(j0 + 1, nlat - 1)) * nlon];
          const double fy_sin =
              (std::sin(my_lat * M_PI / 180.0) - std::sin(la0 * M_PI / 180.0)) /
              (std::sin(la1 * M_PI / 180.0) - std::sin(la0 * M_PI / 180.0));
          const double dfsin = fy_sin - own.fy[q];
          if (std::fabs(dfy) > dfy_max[band]) dfy_max[band] = std::fabs(dfy);
          if (std::fabs(dfsin) > dfsin_max[band])
            dfsin_max[band] = std::fabs(dfsin);
          dfy_sum[band] += dfy;
          dfy_sin_sum[band] += dfsin;
          ++dfy_cnt[band];
          if (i0 != nlon - 1) {  // skip seam column where source i1 wraps around
            const double fx_es = vi[static_cast<std::size_t>(q) * nmlev] - i0;
            if (std::fabs(fx_es - own.fx[q]) > dfx_max[band])
              dfx_max[band] = std::fabs(fx_es - own.fx[q]);
          }
        }
        std::fprintf(stderr,
                     "[regridprobe]   |fy| 差按纬度带（max/mean）与 sin 假设、"
                     "|fx| 差：\n");
        {
          // Polar-ring points (classified as "ring average" by our map): what effective
          // source row index does ESMF give? Equal to outermost node row => clamps or ring-averages;
          // larger => extrapolates along the last two node rows.
          double row_min = 1e30, row_max = -1e30;
          std::size_t n_pole = 0;
          for (int q = 0; q < n_dst; ++q) {
            if (own.pole_row[q] < 0) continue;
            ++n_pole;
            const double r = vj[static_cast<std::size_t>(q) * nmlev];
            if (r < row_min) row_min = r;
            if (r > row_max) row_max = r;
          }
          std::fprintf(
              stderr,
              "[regridprobe]   我方 pole_row 点 %zu 个：ESMF 的等效源行号 "
              "[%.6f, %.6f]，最外结点行号 %d\n",
              n_pole, row_min, row_max, nlat - 1);
          // Second criterion (via column-index ramp): ring average yields (nlon-1)/2 for any
          // destination point, whereas clamping lat to the outermost node row and interpolating
          // in longitude yields that point's own i0+fx. They differ only on this subset.
          const double dl = slon[1] - slon[0];
          for (int q = 0; q < n_dst; ++q) {
            if (own.pole_row[q] < 0) continue;
            double xx = routes.mag_lon_deg[q];
            while (xx < slon[0]) xx += 360.0;
            while (xx >= slon[0] + 360.0) xx -= 360.0;
            int ix = static_cast<int>(std::floor((xx - slon[0]) / dl));
            ix = std::clamp(ix, 0, nlon - 1);
            std::fprintf(stderr,
                         "[regridprobe]     极点 磁(%d,%d) 地理(%.4f,%.4f) 我方"
                         "环平均行=%d | ESMF 等效列 %.6f | 环平均 %.6f | "
                         "钳位+经插值 %.6f\n",
                         q % nmlonp1 + 1, q / nmlonp1 + 1,
                         routes.mag_lon_deg[q], routes.mag_lat_deg[q],
                         own.pole_row[q],
                         vi[static_cast<std::size_t>(q) * nmlev],
                         (nlon - 1) / 2.0, ix + (xx - slon[ix]) / dl);
          }
        }
        {
          // Points outside source latitude coverage (source nodes span +-88.75 deg; 6 polar
          // magnetic points fall outside): neither "ring average" nor "clamp + lon interp"
          // matches ESMF, so scan ESMF's stencil directly by setting one source cell to 1 and
          // the rest to 0 per apply. Only scans the 3 outermost north/south rows (864 applies ~ 5 s),
          // and only when TIEGCM_REGRID_STENCIL=1.
          const char* se = std::getenv("TIEGCM_REGRID_STENCIL");
          if (se != nullptr && se[0] == '1') {
            std::vector<int> fringe;
            const double ylo = slat[0];
            const double yhi = slat[static_cast<std::size_t>(nlat - 1) * nlon];
            for (int q = 0; q < n_dst; ++q) {
              const double y = routes.mag_lat_deg[q];
              if (y > yhi || y < ylo) fringe.push_back(q);
            }
            std::fprintf(stderr, "[regridstencil] 越界目的点 %zu 个\n",
                         fringe.size());
            const std::vector<int> rows = {0,        1,        2,
                                           nlat - 3, nlat - 2, nlat - 1};
            const std::size_t nsrc =
                static_cast<std::size_t>(nlon) * nlat * nmlev;
            std::vector<double> basis(nsrc, 0.0), w(a.size(), 0.0);
            std::vector<double> wsum(fringe.size(), 0.0);
            for (int jj : rows) {
              for (int ii = 0; ii < nlon; ++ii) {
                std::fill(basis.begin(), basis.end(), 0.0);
                for (int k = 0; k < nmlev; ++k) {
                  basis[(static_cast<std::size_t>(jj) * nlon + ii) *
                            static_cast<std::size_t>(nmlev) +
                        k] = 1.0;
                }
                std::fill(w.begin(), w.end(), 0.0);
                EsmfGeoToMag(*routes.routes, nmlev, basis, w);
                for (std::size_t p = 0; p < fringe.size(); ++p) {
                  const std::size_t q = static_cast<std::size_t>(fringe[p]);
                  const double v = w[q * nmlev];
                  const double v2 = w[q * nmlev + (nmlev - 1)];
                  wsum[p] += v;
                  if (v != 0.0 || v2 != 0.0) {
                    std::fprintf(
                        stderr,
                        "[regridstencil] 目的(磁 %d,%d) 地理(%.4f,"
                        "%.4f) <- 源(i=%d,j=%d) w_k1=%.6f w_k63=%.6f\n",
                        static_cast<int>(q) % nmlonp1 + 1,
                        static_cast<int>(q) / nmlonp1 + 1,
                        routes.mag_lon_deg[q], routes.mag_lat_deg[q], ii + 1,
                        jj + 1, v, v2);
                  }
                }
              }
            }
            for (std::size_t p = 0; p < fringe.size(); ++p) {
              const std::size_t q = static_cast<std::size_t>(fringe[p]);
              std::fprintf(stderr,
                           "[regridstencil]   目的(磁 %d,%d) 地理(%.4f,%.4f) "
                           "扫描到的权重和 = %.6f\n",
                           static_cast<int>(q) % nmlonp1 + 1,
                           static_cast<int>(q) / nmlonp1 + 1,
                           routes.mag_lon_deg[q], routes.mag_lat_deg[q],
                           wsum[p]);
            }
          }
        }
        for (int b = 0; b < 6; ++b) {
          if (!dfy_cnt[b]) continue;
          std::fprintf(stderr,
                       "[regridprobe]     |lat|>=%d: dfy max %.3e mean %.3e | "
                       "sin 假设 max %.3e mean %.3e | dfx max %.3e | n=%ld\n",
                       klat[b], dfy_max[b], dfy_sum[b] / dfy_cnt[b],
                       dfsin_max[b], dfy_sin_sum[b] / dfy_cnt[b], dfx_max[b],
                       dfy_cnt[b]);
        }
        {
          // Print the top 12 worst destination points with their coordinates and ESMF's implied
          // fractions -- most points are already at roundoff, so these few outliers determine
          // whether an engine swap clears the bar (seams, corners, or specific source cells).
          std::vector<double> perq(static_cast<std::size_t>(n_dst), 0.0);
          for (std::size_t n = 0; n < a.size(); ++n) {
            const double d = std::fabs(a[n] - b[n]);
            double& slot = perq[n / static_cast<std::size_t>(nmlev)];
            if (d > slot) slot = d;
          }
          for (int rank = 0; rank < 12; ++rank) {
            std::size_t best = 0;
            double bv = 0.0;
            for (int q = 0; q < n_dst; ++q) {
              if (perq[static_cast<std::size_t>(q)] > bv) {
                bv = perq[static_cast<std::size_t>(q)];
                best = static_cast<std::size_t>(q);
              }
            }
            if (!(bv > 0.0)) break;
            perq[best] = -1.0;  // mark this rank as consumed
            const int jj = static_cast<int>(best) / nmlonp1;
            const int ii = static_cast<int>(best) - jj * nmlonp1;
            const int j0 = own.j0[best], i0 = own.i0[best];
            const double fy_es = vj[best * nmlev] - j0;
            const double fx_es =
                (i0 != nlon - 1) ? (vi[best * nmlev] - i0) : std::nan("");
            std::fprintf(stderr,
                         "[regridtop] #%d 磁(%d,%d) 地理(%.4f,%.4f) 单格最大差 "
                         "%.3e | 我方 i0=%d j0=%d fx=%.6f fy=%.6f pole=%d "
                         "ring=%.6f | ESMF fx=%.6f fy=%.6f\n",
                         rank + 1, ii + 1, jj + 1, routes.mag_lon_deg[best],
                         routes.mag_lat_deg[best], bv, i0, j0, own.fx[best],
                         own.fy[best], own.pole_row[best], own.ring_w[best],
                         fx_es, fy_es);
          }
        }
        // Dump ESMF's (fx, fy) alongside ours to a sidecar file so offline fitting (spherical
        // bilinear inversion, area ratios, great-circle parameters, etc.) can test hypotheses
        // without rerunning the model. Written only when TIEGCM_REGRID_DUMP=<path> is set.
        const char* dump_path = std::getenv("TIEGCM_REGRID_DUMP");
        if (dump_path != nullptr) {
          std::FILE* fp = std::fopen(dump_path, "w");
          if (fp != nullptr) {
            std::fprintf(fp,
                         "# i j dst_lon dst_lat i0 j0 fx_our fy_our "
                         "fx_esmf fy_esmf pole_row\n");
            for (int q = 0; q < n_dst; ++q) {
              const int jj = q / nmlonp1;
              const int ii = q - jj * nmlonp1;
              const double fy_es =
                  vj[static_cast<std::size_t>(q) * nmlev] - own.j0[q];
              double fx_es = -1.0;
              if (own.i0[q] != nlon - 1) {
                fx_es = vi[static_cast<std::size_t>(q) * nmlev] - own.i0[q];
              }
              std::fprintf(fp,
                           "%d %d %.10f %.10f %d %d %.10f %.10f %.10f "
                           "%.10f %d\n",
                           ii + 1, jj + 1, routes.mag_lon_deg[q],
                           routes.mag_lat_deg[q], own.i0[q] + 1, own.j0[q] + 1,
                           own.fx[q], own.fy[q], fx_es, fy_es, own.pole_row[q]);
            }
            std::fclose(fp);
          }
        }
      }
    }
    EsmfSetUseOwn(*routes.routes, own_saved);
  }

  // Benchmark whether switching engines pays off: time 20 calls each of ESMF apply vs our
  // ApplyRegrid (map built once, matching the route handle) on the same geo->mag 3D field.
  // Runs only when TIEGCM_REGRID_BENCH=1 on np1 with the real grid.
  if (const char* b = std::getenv("TIEGCM_REGRID_BENCH"); b && b[0] == '1') {
    const std::vector<double>& src = *sources[0];
    std::vector<double> dst(static_cast<std::size_t>(n_dst) * nmlev, 0.0);
    std::vector<double> slon2(static_cast<std::size_t>(nlon) * nlat);
    std::vector<double> slat2(slon2.size());
    for (int j = 0; j < nlat; ++j) {
      for (int i = 0; i < nlon; ++i) {
        slon2[static_cast<std::size_t>(j) * nlon + i] = routes.geo_lon_deg[i];
        slat2[static_cast<std::size_t>(j) * nlon + i] = routes.geo_lat_deg[j];
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    const RegridMap m = BuildBilinearMap(
        nlon, nlat, slon2, slat2, routes.mag_lon_deg, routes.mag_lat_deg);
    const auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it)
      EsmfGeoToMag(*routes.routes, nmlev, src, dst);
    const auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) ApplyRegrid(m, nmlev, src, dst);
    const auto t3 = std::chrono::steady_clock::now();
    std::fprintf(
        stderr,
        "[regridbench] 建地图 %.1f ms | ESMF apply %.1f ms/次 | 自有 apply "
        "%.1f ms/次 | 尺寸 %d 点 × %d 层\n",
        std::chrono::duration<double, std::milli>(t1 - t0).count(),
        std::chrono::duration<double, std::milli>(t2 - t1).count() / 20.0,
        std::chrono::duration<double, std::milli>(t3 - t2).count() / 20.0,
        n_dst, nmlev);
  }

  const int nsrc = static_cast<int>(sources.size());
  const std::size_t src_size = static_cast<std::size_t>(n_dst) * nmlev;
  const std::size_t row = static_cast<std::size_t>(nmlonp1) * nmlev;
  const int jeq = (nmlat + 1) / 2;
  // Receiver row table: each rank's band (ascending) plus the equator row at the end if outside the band.
  std::vector<std::vector<int>> rows(mpi_size);
  for (int r = 0; r < mpi_size; ++r) {
    const DynamoMagBand b = DynamoMagBandFor(mpi_size, r, nmlat);
    for (int j = b.j_first; j <= b.j_last; ++j) rows[r].push_back(j);
    if (!(b.j_first <= jeq && jeq <= b.j_last)) rows[r].push_back(jeq);
  }
  const DynamoMagBand my_band = DynamoMagBandFor(mpi_size, mpi_rank, nmlat);
  const bool my_eq_out = !(my_band.j_first <= jeq && jeq <= my_band.j_last);
  MagWindow window;
  window.j_first = my_band.j_first;
  window.j_band = my_band.j_last >= my_band.j_first
                      ? my_band.j_last - my_band.j_first + 1
                      : 0;
  window.eq_slot = my_eq_out ? window.j_band : -1;
  const std::size_t win_size = static_cast<std::size_t>(window.rows()) * row;
  std::vector<std::vector<double>> mag(static_cast<std::size_t>(nsrc));
  {
    const auto owned = [&, nsrc](const int s) {
      int c = 0;
      for (int f = 0; f < nsrc; ++f) c += (f % mpi_size == s) ? 1 : 0;
      return c;
    };
    // No split at np1: the window is the full domain, so use our local regridded data directly.
    std::vector<double> local(static_cast<std::size_t>(owned(mpi_rank)) *
                              src_size);
    {
      std::size_t p = 0;
      for (int f = 0; f < nsrc; ++f) {
        if (f % mpi_size != mpi_rank) continue;
        const std::vector<double> dst = to_mag_3d(*sources[f]);
        std::copy(dst.begin(), dst.end(), local.begin() + p);
        p += dst.size();
      }
    }
    g_prep_probe.Mark(2);
    if (mpi_size > 1) {
      std::vector<int> snd_counts(mpi_size), snd_displs(mpi_size);
      std::vector<int> rcv_counts(mpi_size), rcv_displs(mpi_size);
      const int nf_me = owned(mpi_rank);
      int ts = 0, tr = 0;
      for (int r = 0; r < mpi_size; ++r) {
        snd_counts[r] = static_cast<int>(rows[r].size() * row *
                                         static_cast<std::size_t>(nf_me));
        snd_displs[r] = ts;
        ts += snd_counts[r];
      }
      for (int s = 0; s < mpi_size; ++s) {
        rcv_counts[s] = static_cast<int>(rows[mpi_rank].size() * row *
                                         static_cast<std::size_t>(owned(s)));
        rcv_displs[s] = tr;
        tr += rcv_counts[s];
      }
      // Segment order: receiver row list (ascending) innermost, owned field index (ascending) outermost.
      std::vector<double> sbuf(static_cast<std::size_t>(ts));
      for (int r = 0; r < mpi_size; ++r) {
        std::size_t at = static_cast<std::size_t>(snd_displs[r]);
        std::size_t p = 0;
        for (int f = 0; f < nsrc; ++f) {
          if (f % mpi_size != mpi_rank) continue;
          const double* field = local.data() + p;
          p += src_size;
          for (const int j : rows[r]) {
            std::copy_n(field + static_cast<std::size_t>(j - 1) * row, row,
                        sbuf.begin() + static_cast<std::ptrdiff_t>(at));
            at += row;
          }
        }
      }
      std::vector<double> rbuf(static_cast<std::size_t>(tr));
      g_prep_probe.Mark(8);
      MPI_Alltoallv(sbuf.data(), snd_counts.data(), snd_displs.data(),
                    MPI_DOUBLE, rbuf.data(), rcv_counts.data(),
                    rcv_displs.data(), MPI_DOUBLE, ModelComm());
      g_prep_probe.Mark(9);
      for (int s = 0; s < mpi_size; ++s) {
        std::size_t at = static_cast<std::size_t>(rcv_displs[s]);
        for (int f = 0; f < nsrc; ++f) {
          if (f % mpi_size != s) continue;
          mag[f].resize(win_size);
          double* dst = mag[f].data();
          for (const int j : rows[mpi_rank]) {
            const std::size_t slot =
                static_cast<std::size_t>(window.slot(j, jeq));
            std::copy_n(rbuf.begin() + static_cast<std::ptrdiff_t>(at), row,
                        dst + slot * row);
            at += row;
          }
        }
      }
      g_prep_probe.Mark(10);
    } else {
      for (int f = 0; f < nsrc; ++f) {
        const std::size_t at = static_cast<std::size_t>(f) * src_size;
        mag[f].assign(
            local.begin() + static_cast<std::ptrdiff_t>(at),
            local.begin() + static_cast<std::ptrdiff_t>(at + src_size));
      }
    }
  }
  g_prep_probe.Mark(6);

  DynamoPrepared out;
  DynamoIntegralInput& in = out.integrals;
  in.nmlat = nmlat;
  in.nmlon = nmlon;
  in.nmlev = nmlev;
  in.r0 = kR0Km;
  in.re = kReKm;
  in.current_pg = geo.current_pg;
  in.ylatm.assign(geo.ylatm.begin(), geo.ylatm.end());
  in.rcos0s.assign(geo.rcos0s.begin(), geo.rcos0s.end());
  in.dt1dts.assign(geo.dt1dts.begin(), geo.dt1dts.end());
  in.mag_window = window;
  in.ped_mag = std::move(mag[0]);
  in.hal_mag = std::move(mag[1]);
  in.adotv1_mag = std::move(mag[2]);
  in.adotv2_mag = std::move(mag[3]);
  in.je1pg_mag = std::move(mag[4]);
  in.je2pg_mag = std::move(mag[5]);
  g_prep_probe.Mark(5);
  in.sini_mag = to_mag_2d(sini);
  in.adota1_mag = to_mag_2d(adota1);
  in.adota2_mag = to_mag_2d(adota2);
  in.a1dta2_mag = to_mag_2d(a1dta2);
  in.be3_mag = to_mag_2d(be3);
  g_prep_probe.Mark(3);

  // zpot shares the same window as the 7 fields, so conversion is a single linear scan (only 8 window rows).
  out.zpot_raw_km.resize(win_size);
  in.zpot_mag.resize(win_size);
  std::vector<double> z_mag = std::move(mag[6]);
  for (std::size_t m = 0; m < win_size; ++m) {
    const double km = z_mag[m] * kCmToKm;
    out.zpot_raw_km[m] = km;
    in.zpot_mag[m] = std::max(km, kH0Km);
  }

  g_prep_probe.Mark(4);
  const std::size_t neq = static_cast<std::size_t>(nmlonp1) * nmlev;
  in.ped_meq.resize(neq);
  in.hal_meq.resize(neq);
  in.adotv1_meq.resize(neq);
  in.adotv2_meq.resize(neq);
  in.je1pg_meq.resize(neq);
  in.je2pg_meq.resize(neq);
  // Equator row offset within the window (last row if outside band; jeq-1 for full-domain identity).
  const std::size_t eq_row =
      static_cast<std::size_t>(window.slot(jeq, jeq)) * nmlonp1;
  auto copy_eq = [nmlonp1, nmlev, eq_row](const std::vector<double>& src,
                                          std::vector<double>* dst) {
    for (int i = 1; i <= nmlonp1; ++i) {
      for (int k = 1; k <= nmlev; ++k) {
        const std::size_t src_at = (eq_row + (i - 1)) * nmlev + (k - 1);
        const std::size_t dst_at =
            static_cast<std::size_t>(i - 1) * nmlev + (k - 1);
        (*dst)[dst_at] = src[src_at];
      }
    }
  };
  copy_eq(in.ped_mag, &in.ped_meq);
  copy_eq(in.hal_mag, &in.hal_meq);
  copy_eq(in.adotv1_mag, &in.adotv1_meq);
  copy_eq(in.adotv2_mag, &in.adotv2_meq);
  copy_eq(in.je1pg_mag, &in.je1pg_meq);
  copy_eq(in.je2pg_mag, &in.je2pg_meq);
  g_prep_probe.Mark(7);
  g_prep_probe.Finish();
  return out;
}

}  // namespace tiegcm
