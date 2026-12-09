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
      GeoToMag2d(*routes.routes, flat, dst);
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
  const RegridMap* own = OwnGeoToMag(*routes.routes);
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
    GeoToMag(*routes.routes, nmlev, src, dst);
    return dst;
  };
  auto to_mag_2d = [&](const std::vector<double>& src) {
    std::vector<double> dst(n_dst);
    GeoToMag2d(*routes.routes, src, dst);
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
    for (int it = 0; it < 20; ++it) ApplyRegrid(m, nmlev, src, dst);
    const auto t2 = std::chrono::steady_clock::now();
    std::fprintf(
        stderr,
        "[regridbench] 建地图 %.1f ms | 自有 apply %.1f ms/次 | "
        "尺寸 %d 点 × %d 层\n",
        std::chrono::duration<double, std::milli>(t1 - t0).count(),
        std::chrono::duration<double, std::milli>(t2 - t1).count() / 20.0,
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
