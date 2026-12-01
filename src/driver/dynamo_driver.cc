#include "dynamo_driver.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "apex.h"
#include "domain.h"
#include "dynamo.h"
#include "dynamo_inputs.h"
#include "esmf_regrid.h"
#include "global_gather.h"
#include "grid.h"
#include "heelis.h"
#include "local_comm.h"
#include "mag_geometry.h"
#include "mag_grid.h"
#include "magpres.h"
#include "phase_timing.h"
#include "surface.h"
#include "swdot.h"

namespace tiegcm {

// Phase timings for the dynamo chain (TIEGCM_PHASE_TIMING=1). The two probes
// are separate because they attach to different hooks in the same step:
// potential returns the electric field solved on the previous step, while dynamo
// performs this step's gather and solve. Counting calls separately keeps averages
// unbiased by call order.
PhaseProbe g_dynamo_probe("dynamo", {"wn", "gather", "basis", "pg", "prep",
                                     "pack", "solve", "tomodel"});
PhaseProbe g_efield_probe("efield", {"electric", "write"});
// Further split PressureCurrent: zero-init and copies (fill/extract) vs. pointwise kernel (block).
PhaseProbe g_pg_probe("pg", {"alloc", "fill", "geometry", "block", "gather",
                             "periodic", "extract"});

namespace {

constexpr double kDeg = 0.017453292519943295;

double ModelLonDeg(const Grid& grid, int i) {
  const int nlon = grid.Nlon();
  if (i <= 2) {
    return grid.Glon(nlon - 2 + i);
  }
  if (i >= nlon + 3) {
    return grid.Glon(i - nlon - 2);
  }
  return grid.Glon(i - 2);
}

std::size_t GeoAt(int nlon, int nlev, int i, int j, int k) {
  return (static_cast<std::size_t>(j - 1) * nlon + (i - 1)) * nlev + (k - 1);
}

std::vector<double> GatherState4d(const Grid& grid, const Domain& domain,
                                  const Field<4>& field, int level) {
  return GatherGlobal4d(
      grid, domain, grid.Nlevp1(), level,
      [&field](int k, int i, int j, int l) { return field(k, i, j, l); });
}

void CopyBasis(const MagneticGeometry& geom, std::vector<double>* dvec,
               std::vector<double>* dddarr, std::vector<double>* be3,
               std::vector<double>* alatm, std::vector<double>* zb,
               std::vector<double>* bmod) {
  const int nlon = geom.nlon;
  const int nlat = geom.nlat;
  const std::size_t nhor = static_cast<std::size_t>(nlon) * nlat;
  dvec->resize(nhor * 6);
  dddarr->resize(nhor);
  be3->resize(nhor);
  alatm->resize(nhor);
  zb->resize(nhor);
  bmod->resize(nhor);
  for (int j = 1; j <= nlat; ++j) {
    for (int i = 1; i <= nlon; ++i) {
      const std::size_t h = static_cast<std::size_t>(j - 1) * nlon + (i - 1);
      const double* src = &geom.dvec[geom.DvecIdx(i, j, 1, 1)];
      for (int c = 0; c < 6; ++c) {
        (*dvec)[h * 6 + c] = src[c];
      }
      (*dddarr)[h] = geom.dddarr[geom.Interior(i, j)];
      (*be3)[h] = geom.be3arr[geom.Interior(i, j)];
      (*alatm)[h] = geom.alatm[geom.Geo(i, j)];
      (*zb)[h] = geom.zb[geom.Geo(i, j)];
      (*bmod)[h] = geom.bmod[geom.Geo(i, j)];
    }
  }
}

// Destination grid is the global geographic grid: column d=1..nlonp4 <-> model
// column d (coord ModelLonDeg(grid,d)), row d=1..nlat <-> model row d. Writes
// only model columns/rows owned by this task (full domain when np=1).
void WriteModelLevels(const DynamoRegrid& maps, const Domain& domain,
                      const std::vector<double>& model, int time_level,
                      Field<4>* field) {
  const int nlev = maps.nlevp1;
  // poten is now a compact layout of this task's rectangle (same as full domain when np=1).
  const int ni = domain.Lon1() - domain.Lon0() + 1;
  for (int j = domain.Lat0(); j <= domain.Lat1(); ++j) {
    for (int i = domain.Lon0(); i <= domain.Lon1(); ++i) {
      const std::size_t base =
          (static_cast<std::size_t>(j - domain.Lat0()) * ni +
           (i - domain.Lon0())) *
          nlev;
      for (int k = 1; k <= nlev; ++k) {
        (*field)(k, i, j, time_level) = model[base + (k - 1)];
      }
    }
  }
}

void WriteElectric(const DynamoRegrid& maps, const Domain& domain,
                   const GeographicElectric& electric, State* state) {
  const int nlev = maps.nlevp1;
  // ex/ey/ez now use a compact layout of this task's rectangle (when np=1, the
  // rectangle is the entire destination grid, matching the original global layout).
  const int ni = domain.Lon1() - domain.Lon0() + 1;
  for (int j = domain.Lat0(); j <= domain.Lat1(); ++j) {
    for (int i = domain.Lon0(); i <= domain.Lon1(); ++i) {
      const std::size_t base =
          (static_cast<std::size_t>(j - domain.Lat0()) * ni +
           (i - domain.Lon0())) *
          nlev;
      for (int k = 1; k <= nlev; ++k) {
        const std::size_t at = base + (k - 1);
        state->ex(k, i, j) = electric.ex[at];
        state->ey(k, i, j) = electric.ey[at];
        state->ez(k, i, j) = electric.ez[at];
      }
    }
  }
}

// Compute pressure-gradient / gravity currents for this task's subdomain directly
// from State and MagneticGeometry, avoiding full-block memcpy of nine 3D plasma
// fields and deep copies of seven geometry vectors; per-column arithmetic order
// matches MagneticPressureGravityBlock verbatim.
void ComputePressureCurrentBlock(const MagneticGeometry& geom,
                                 const State& state, int nlon, int nlat,
                                 int nlevp1, int i_begin, int i_end,
                                 int lat_begin, int lat_end, double* dst_je1,
                                 double* dst_je2, int dst_i_lo, int dst_j_lo,
                                 int dst_iw, int dst_stride_k, int dst_offset_k,
                                 bool compact_nm_layout) {
  if (i_begin > i_end || lat_begin > lat_end || nlon < 2 || nlat < 1 ||
      nlevp1 < 3) {
    return;
  }
  constexpr double kMatm = 1.6605e-24;
  constexpr double kBoltz = 1.38e-16;
  constexpr double kGrav = 870.0;
  constexpr double kRe = 6.37122e8;
  constexpr double kH0 = 9.0e6;
  constexpr double kR0 = kRe + kH0;
  constexpr double kRmassO2 = 32.0;
  constexpr double kRmassO1 = 16.0;
  constexpr double kRmassN4s = 14.0;
  constexpr double kRmassN2 = 28.0;
  constexpr double kRmassNo = 30.0;

  const int itp = state.itp;
  const int nlonp1 = nlon + 1;
  const double pi = 4.0 * std::atan(1.0);
  const double dlatg = pi / nlat;
  const double dlong = 2.0 * pi / nlon;
  const double fac = 10.0 * kGrav * kMatm;
  auto geo_idx = [nlonp1](int i, int j) {
    return static_cast<std::size_t>(j) * nlonp1 + (i - 1);
  };
  auto dvec_idx = [nlonp1](int i, int j, int comp, int which) {
    return (static_cast<std::size_t>(j - 1) * nlonp1 + (i - 1)) * 6 +
           (which - 1) * 3 + (comp - 1);
  };
  auto int_idx = [nlonp1](int i, int j) {
    return static_cast<std::size_t>(j - 1) * nlonp1 + (i - 1);
  };

  for (int lat = lat_begin; lat <= lat_end; ++lat) {
    const double ylatg = -0.5 * (pi - dlatg) + (lat - 1) * dlatg;
    const double fac_horlon = 1.0 / (2.0 * dlong * std::cos(ylatg));
    const double fac_horlat = 2.0 * dlatg;
    for (int i = i_begin; i <= i_end; ++i) {
      const int geo = i - 2;
      const int di = (i <= nlon + 1) ? i : i - nlon;
      const std::size_t g_at = geo_idx(geo, lat);
      const double sinalat = std::sin(geom.alatm[g_at]);
      const double clm2 = 1.0 - sinalat * sinalat;
      const double xb = geom.xb[g_at];
      const double yb = geom.yb[g_at];
      const double zb = geom.zb[g_at];
      const double bmod = geom.bmod[g_at];
      const double d11 = geom.dvec[dvec_idx(di, lat, 1, 1)];
      const double d21 = geom.dvec[dvec_idx(di, lat, 2, 1)];
      const double d31 = geom.dvec[dvec_idx(di, lat, 3, 1)];
      const double d12 = geom.dvec[dvec_idx(di, lat, 1, 2)];
      const double d22 = geom.dvec[dvec_idx(di, lat, 2, 2)];
      const double d32 = geom.dvec[dvec_idx(di, lat, 3, 2)];
      const double dee = geom.dddarr[int_idx(di, lat)];

      const double* __restrict__ zp =
          state.z.ColumnK(1, nlevp1, i, lat, itp).data();
      const double* __restrict__ opp =
          state.op.ColumnK(1, nlevp1, i, lat, itp).data();
      const double* __restrict__ o2pp =
          state.o2p.ColumnK(1, nlevp1, i, lat, itp).data();
      const double* __restrict__ npp =
          state.nplus.ColumnK(1, nlevp1, i, lat).data();
      const double* __restrict__ n2pp =
          state.n2p.ColumnK(1, nlevp1, i, lat).data();
      const double* __restrict__ nopp =
          state.nop.ColumnK(1, nlevp1, i, lat).data();
      const double* __restrict__ tep =
          state.te.ColumnK(1, nlevp1, i, lat, itp).data();
      const double* __restrict__ tip =
          state.ti.ColumnK(1, nlevp1, i, lat, itp).data();
      const double* __restrict__ nep =
          state.ne.ColumnK(1, nlevp1, i, lat, itp).data();
      const double* __restrict__ neE =
          state.ne.ColumnK(1, nlevp1, i + 1, lat, itp).data();
      const double* __restrict__ teE =
          state.te.ColumnK(1, nlevp1, i + 1, lat, itp).data();
      const double* __restrict__ tiE =
          state.ti.ColumnK(1, nlevp1, i + 1, lat, itp).data();
      const double* __restrict__ neW =
          state.ne.ColumnK(1, nlevp1, i - 1, lat, itp).data();
      const double* __restrict__ teW =
          state.te.ColumnK(1, nlevp1, i - 1, lat, itp).data();
      const double* __restrict__ tiW =
          state.ti.ColumnK(1, nlevp1, i - 1, lat, itp).data();
      const double* __restrict__ neN =
          state.ne.ColumnK(1, nlevp1, i, lat + 1, itp).data();
      const double* __restrict__ teN =
          state.te.ColumnK(1, nlevp1, i, lat + 1, itp).data();
      const double* __restrict__ tiN =
          state.ti.ColumnK(1, nlevp1, i, lat + 1, itp).data();
      const double* __restrict__ neS =
          state.ne.ColumnK(1, nlevp1, i, lat - 1, itp).data();
      const double* __restrict__ teS =
          state.te.ColumnK(1, nlevp1, i, lat - 1, itp).data();
      const double* __restrict__ tiS =
          state.ti.ColumnK(1, nlevp1, i, lat - 1, itp).data();

      const std::size_t col_off =
          compact_nm_layout
              ? ((static_cast<std::size_t>(lat - 1) * nlon + (i - 3)) *
                     dst_stride_k +
                 dst_offset_k)
              : ((static_cast<std::size_t>(lat - dst_j_lo) * dst_iw +
                  (i - dst_i_lo)) *
                 nlevp1);
      double* __restrict__ je1p = dst_je1 + col_off;
      double* __restrict__ je2p = dst_je2 + col_off;

      const auto cell = [&](std::size_t n, double sumt, double sumtm,
                            double sumtp) __attribute__((always_inline)) {
        const double halfz = 0.5 * (zp[n] + zp[n + 1]);
        const double fac_hgt = (kRe + halfz) / (kRe + kH0);
        const double rho = opp[n] * kRmassO1 + o2pp[n] * kRmassO2 +
                           npp[n] * kRmassN4s + n2pp[n] * kRmassN2 +
                           nopp[n] * kRmassNo;
        const double jgrav = -rho * fac / (fac_hgt * fac_hgt);
        const double halfne = 0.5 * (nep[n] + nep[n + 1]);
        const double dz = zp[n + 1] - zp[n];
        const double gne = (nep[n] - nep[n + 1]) / dz;
        const double tk = 0.5 * (sumt + sumtm);
        const double tkp = 0.5 * (sumtp + sumt);
        const double gt = (tk - tkp) / dz;
        const double jmagp_vert = 10.0 * kBoltz * (gne * sumt + gt * halfne);

        const double horlon_ne_raw =
            0.5 * (neE[n] + neE[n + 1]) - 0.5 * (neW[n] + neW[n + 1]);
        const double horlon_t_raw = teE[n] + tiE[n] - (teW[n] + tiW[n]);
        const double horlon_ne = horlon_ne_raw * sumt;
        const double horlon_t = horlon_t_raw * halfne;
        const double jmagp_horlon = -10.0 * kBoltz * (horlon_ne + horlon_t) *
                                    fac_horlon / (kRe + halfz);

        const double horlat_ne_raw =
            0.5 * (neN[n] + neN[n + 1]) - 0.5 * (neS[n] + neN[n + 1]);
        const double horlat_t_raw = teN[n] + tiN[n] - (teS[n] + tiS[n]);
        const double horlat_ne = horlat_ne_raw * sumt;
        const double horlat_t = horlat_t_raw * halfne;
        const double jmagp_horlat_raw = -10.0 * kBoltz *
                                        (horlat_ne + horlat_t) /
                                        (fac_horlat * (kRe + halfz));
        const double jmagp_horlat =
            (lat != 1 || lat != nlat) ? jmagp_horlat_raw : 0.0;

        const double oB2 = fac_hgt * fac_hgt * fac_hgt / (bmod * bmod);
        const double j_glon =
            (-jmagp_horlat * zb - (jmagp_vert + jgrav) * xb) * oB2;
        const double j_glat =
            ((jmagp_vert + jgrav) * yb + jmagp_horlon * zb) * oB2;
        const double j_gz = (jmagp_horlon * xb - jmagp_horlat * yb) * oB2;

        const double r0or = kR0 / (kR0 + halfz - kH0);
        const double hgt1 = r0or * std::sqrt(r0or);
        const double hgt2 =
            hgt1 * std::sqrt((4.0 - 3.0 * clm2) / (4.0 - 3.0 * r0or * clm2));
        je1p[n] = (d11 * j_glon + d21 * j_glat + d31 * j_gz) / hgt2 / dee;
        je2p[n] = (d12 * j_glon + d22 * j_glat + d32 * j_gz) / hgt1 / dee;
      };
      {
        const double sumt = tep[0] + tip[0];
        const double sumtm = 2.0 * tep[0] - tep[1] + 2.0 * tip[0] - tip[1];
        const double sumtp = nlevp1 == 2 ? 2.0 * sumt - sumtm : tep[1] + tip[1];
        cell(0, sumt, sumtm, sumtp);
      }
#pragma GCC ivdep
      for (int k = 2; k <= nlevp1 - 2; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - 1);
        const double sumt = tep[n] + tip[n];
        const double sumtm = tep[n - 1] + tip[n - 1];
        const double sumtp = tep[n + 1] + tip[n + 1];
        cell(n, sumt, sumtm, sumtp);
      }
      if (nlevp1 > 2) {
        const std::size_t n = static_cast<std::size_t>(nlevp1 - 2);
        const double sumt = tep[n] + tip[n];
        const double sumtm = tep[n - 1] + tip[n - 1];
        const double sumtp = 2.0 * sumt - sumtm;
        cell(n, sumt, sumtm, sumtp);
      }

      const std::size_t ktop = static_cast<std::size_t>(nlevp1 - 1);
      je1p[ktop] = 1.5 * je1p[ktop - 1] - 0.5 * je1p[ktop - 2];
      je2p[ktop] = 1.5 * je2p[ktop - 1] - 0.5 * je2p[ktop - 2];
    }
  }
}

std::expected<void, std::string> PressureCurrent(
    const Grid& grid, const Domain& domain, const MagneticGeometry& geom,
    const State& state, std::vector<double>* je1, std::vector<double>* je2,
    PressureCurrentScratch* sc) {
  const int nlon = grid.Nlon();
  const int nlat = grid.Nlat();
  const int nlev = grid.Nlevp1();
  g_pg_probe.Restart();
  g_pg_probe.Mark(0);
  const int i0 = std::max(3, domain.Lon0());
  const int i1 = std::min(nlon + 2, domain.Lon1());
  const int j0 = domain.Lat0();
  const int j1 = domain.Lat1();
  g_pg_probe.Mark(1);
  g_pg_probe.Mark(2);

  int mpi_size = 1;
  int mpi_rank = 0;
  LocalComm(&mpi_size, &mpi_rank);
  if (sc != nullptr && sc->je1_nm != nullptr && sc->je2_nm != nullptr &&
      sc->je_nmlev >= nlev && sc->je_extra >= 0) {
    ComputePressureCurrentBlock(geom, state, nlon, nlat, nlev, i0, i1, j0, j1,
                                sc->je1_nm, sc->je2_nm, i0, j0, i1 - i0 + 1,
                                sc->je_nmlev, sc->je_extra, true);
    g_pg_probe.Mark(3);
    g_pg_probe.Mark(4);
    g_pg_probe.Mark(5);
    g_pg_probe.Finish();
    return {};
  }

  static thread_local MagpresOutput current;
  current.nlon = nlon;
  current.nlat = nlat;
  current.nlevp1 = nlev;
  current.i_lo = i0;
  current.j_lo = j0;
  current.iw = i1 - i0 + 1;
  const std::size_t nout =
      static_cast<std::size_t>(nlev) * current.iw * (j1 - j0 + 1);
  current.je1.resize(nout);
  current.je2.resize(nout);
  ComputePressureCurrentBlock(geom, state, nlon, nlat, nlev, i0, i1, j0, j1,
                              current.je1.data(), current.je2.data(), i0, j0,
                              current.iw, nlev, 0, false);
  g_pg_probe.Mark(3);

  const std::size_t ngeo = static_cast<std::size_t>(nlon) * nlat * nlev;
  je1->resize(ngeo);
  je2->resize(ngeo);
  std::vector<double>* dst[2] = {je1, je2};
  const auto store = [&](const int f, const int k, const int ii, const int jj,
                         const double v) {
    if (ii < 3 || ii > nlon + 2 || jj < 1 || jj > nlat) {
      return;
    }
    (*dst[f])[GeoAt(nlon, nlev, ii - 2, jj, k)] = v;
  };

  // Each rank contributes its rectangular block; je1/je2 share one Alltoallv to assemble the full grid.
  g_pg_probe.Mark(4);
  // Send je1 only to its owner and je2 only to its owner (fields 4 and 5 among
  // the seven fields, see DynamoGeoNeedsSchedule): previously this used an
  // Allgatherv where each rank received 9.4 MB at np16 (150 MB across the node)
  // even though only 2 of the 16 ranks actually needed it (`periodic` in the probe
  // took 0.050 s/step, almost all of the pg stage). Switching to two single-field
  // Gathervs cuts bytes by 8x and restricts full-domain scattering to the recipient;
  // both roots come from the shared dependency table.
  if (mpi_size > 1) {
    // The box table and derived counts/displs are invariant over a run: only the
    // first call needs Allgather, and subsequent calls look up send/recv descriptors
    // from the table -> pg drops to 1 collective per step (down from 3: Allgather
    // + two Gathervs, §6.104).
    std::vector<int>& boxes = sc->boxes;
    std::vector<int>& counts = sc->counts;
    std::vector<int>& displs = sc->displs;
    if (sc->boxes_ready != mpi_size) {
      const int corners[4] = {i0, i1, j0, j1};
      boxes.resize(static_cast<std::size_t>(mpi_size) * 4);
      MPI_Allgather(corners, 4, MPI_INT, boxes.data(), 4, MPI_INT, ModelComm());
      counts.assign(static_cast<std::size_t>(mpi_size), 0);
      displs.assign(static_cast<std::size_t>(mpi_size), 0);
      int total = 0;
      for (int r = 0; r < mpi_size; ++r) {
        const int* q = boxes.data() + static_cast<std::size_t>(r) * 4;
        const int rn = std::max(0, q[1] - q[0] + 1);
        const int rj = std::max(0, q[3] - q[2] + 1);
        counts[static_cast<std::size_t>(r)] = rn * rj * nlev;
        displs[static_cast<std::size_t>(r)] = total;
        total += counts[static_cast<std::size_t>(r)];
      }
      sc->total = total;
      sc->boxes_ready = mpi_size;
    }
    const DynamoGeoNeeds needs = DynamoGeoNeedsSchedule(mpi_size);
    // When size > 1, owners of fields 4 and 5 differ by 1, so the two recipients
    // are guaranteed distinct -> each recipient receives only one field, and
    // staging order matches counts/displs (bit-identical shape to the two Gathervs).
    const int root_of[2] = {needs.je1_roots.front(), needs.je2_roots.front()};
    const int mine_field =
        mpi_rank == root_of[0] ? 0 : (mpi_rank == root_of[1] ? 1 : -1);
    const int myblk = counts[static_cast<std::size_t>(mpi_rank)];

    // Pack as (j, i, k) with k-fastest: contiguous on both source window and
    // receive side (same rationale as 8d2c89d). The two fields' blocks are placed
    // side-by-side: je1 at offset 0, je2 at offset myblk; +1 ensures a valid pointer even for empty boxes.
    std::vector<double>& local = sc->local;
    local.resize(static_cast<std::size_t>(2 * myblk) + 1);
    for (int f = 0; f < 2; ++f) {
      const std::vector<double>& s = f == 0 ? current.je1 : current.je2;
      std::size_t p = static_cast<std::size_t>(f) * myblk;
      for (int j = j0; j <= j1; ++j) {
        for (int i = i0; i <= i1; ++i) {
          for (int k = 1; k <= nlev; ++k) {
            local[p++] = s[current.At(k, i, j)];
          }
        }
      }
    }

    std::vector<int>& scount = sc->sendcounts;
    std::vector<int>& sdisp = sc->senddispls;
    std::vector<int>& rcount = sc->recvcounts;
    std::vector<int>& rdisp = sc->recvdispls;
    scount.assign(static_cast<std::size_t>(mpi_size), 0);
    sdisp.assign(static_cast<std::size_t>(mpi_size), 0);
    rcount.assign(static_cast<std::size_t>(mpi_size), 0);
    rdisp.assign(static_cast<std::size_t>(mpi_size), 0);
    scount[static_cast<std::size_t>(root_of[0])] = myblk;
    scount[static_cast<std::size_t>(root_of[1])] = myblk;
    sdisp[static_cast<std::size_t>(root_of[1])] = myblk;
    if (mine_field >= 0) {
      for (int r = 0; r < mpi_size; ++r) {
        rcount[static_cast<std::size_t>(r)] =
            counts[static_cast<std::size_t>(r)];
        rdisp[static_cast<std::size_t>(r)] =
            displs[static_cast<std::size_t>(r)];
      }
    }
    std::vector<double>& all = sc->all;  // Full-domain staging buffer used only by recipients
    all.resize(mine_field >= 0 ? static_cast<std::size_t>(sc->total) : 1);
    MPI_Alltoallv(local.data(), scount.data(), sdisp.data(), MPI_DOUBLE,
                  all.data(), rcount.data(), rdisp.data(), MPI_DOUBLE,
                  ModelComm());
    if (mine_field >= 0) {
      const int f = mine_field;
      for (int r = 0; r < mpi_size; ++r) {
        const int* q = boxes.data() + static_cast<std::size_t>(r) * 4;
        const int rn = std::max(0, q[1] - q[0] + 1);
        const int rj = std::max(0, q[3] - q[2] + 1);
        if (rn <= 0 || rj <= 0) {
          continue;
        }
        std::size_t at =
            static_cast<std::size_t>(displs[static_cast<std::size_t>(r)]);
        for (int j = 0; j < rj; ++j) {
          for (int i = 0; i < rn; ++i) {
            const int ii = q[0] + i;
            const int jj = q[2] + j;
            for (int k = 1; k <= nlev; ++k) {
              store(f, k, ii, jj, all[at++]);
            }
          }
        }
      }
    }
  } else {
    for (int f = 0; f < 2; ++f) {
      const std::vector<double>& s = f == 0 ? current.je1 : current.je2;
      for (int j = j0; j <= j1; ++j) {
        for (int i = i0; i <= i1; ++i) {
          for (int k = 1; k <= nlev; ++k) {
            store(f, k, i, j, s[current.At(k, i, j)]);
          }
        }
      }
    }
  }

  g_pg_probe.Mark(5);
  g_pg_probe.Finish();
  return {};
}

// Whether interior boxes tile the entire geographic grid. Single Allreduce; decomposition is invariant within a run.
bool TilesCoverSphere(const Grid& grid, const Domain& domain) {
  static int cached = -1;
  static int cached_size = -1;
  int size = 1;
  MPI_Comm_size(ModelComm(), &size);
  if (cached_size != size) {
    const int i0 = std::max(3, domain.Lon0());
    const int i1 = std::min(grid.Nlon() + 2, domain.Lon1());
    const int j0 = domain.Lat0();
    const int j1 = domain.Lat1();
    const int ni = std::max(0, i1 - i0 + 1);
    const int nj = std::max(0, j1 - j0 + 1);
    int total = 0;
    const int local = ni * nj;
    MPI_Allreduce(&local, &total, 1, MPI_INT, MPI_SUM, ModelComm());
    cached = total == grid.Nlon() * grid.Nlat() ? 1 : 0;
    cached_size = size;
  }
  return cached == 1;
}

// mag2geo_2d from pdynamo.F. Uses the owned map to batch-regrid with src_nlev=1 and zero padded allocations.
std::expected<void, std::string> MagToGeo2dBatch3(
    const DynamoRegrid& map, const DynamoRect& rect,
    const std::vector<double>& m0, const std::vector<double>& m1,
    const std::vector<double>& m2, Surface* g0, Surface* g1, Surface* g2) {
  const std::size_t n2 = static_cast<std::size_t>(map.nmlonp1) *
                         static_cast<std::size_t>(map.nmlat);
  const int ni = rect.i1 - rect.i0 + 1;
  const int nj = rect.j1 - rect.j0 + 1;
  if (g0 == nullptr || g1 == nullptr || g2 == nullptr || map.nmlev < 1 ||
      m0.size() != n2 || m1.size() != n2 || m2.size() != n2 || ni <= 0 ||
      nj <= 0) {
    return std::unexpected("mag2geo_2d: 源场或目的矩形尺寸不符");
  }
  const std::size_t ndst = static_cast<std::size_t>(ni) * nj;
  static thread_local std::vector<double> d0, d1, d2;
  d0.resize(ndst);
  d1.resize(ndst);
  d2.resize(ndst);
  const double* srcs[3] = {m0.data(), m1.data(), m2.data()};
  double* dsts[3] = {d0.data(), d1.data(), d2.data()};
  EsmfMagToGeo2dBatchFromMag(*map.routes, rect.i0, rect.i1, rect.j0, rect.j1, 3,
                             srcs, dsts);
  Surface* gs[3] = {g0, g1, g2};
  for (int f = 0; f < 3; ++f) {
    const double* src = dsts[f];
    Surface* geo = gs[f];
    for (int j = rect.j0; j <= rect.j1; ++j) {
      for (int i = rect.i0; i <= rect.i1; ++i) {
        (*geo)(i, j) = src[static_cast<std::size_t>(j - rect.j0) *
                               static_cast<std::size_t>(ni) +
                           static_cast<std::size_t>(i - rect.i0)];
      }
    }
  }
  return {};
}

}  // namespace

std::expected<DynamoSession, std::string> OpenDynamo(
    const Grid& grid, const Domain& domain, const MagneticGeometry& geometry,
    const MagneticGrid& magnetic_grid, const State& state) {
  if (geometry.nmlon != grid.Nmlon() || geometry.nmlat != grid.Nmlat() ||
      magnetic_grid.nmlon != grid.Nmlon() ||
      magnetic_grid.nmlat != grid.Nmlat()) {
    return std::unexpected("OpenDynamo: 磁网格与模式网格不一致");
  }
  std::vector<double> geo_lon(grid.Nlon()), geo_lat(grid.Nlat());
  for (int i = 1; i <= grid.Nlon(); ++i) {
    geo_lon[i - 1] = grid.Glon(i);
  }
  for (int j = 1; j <= grid.Nlat(); ++j) {
    geo_lat[j - 1] = grid.Glat(j);
  }
  // Destination grid is fixed to the full domain (model columns 1..nlonp4, rows
  // 1..nlat): every rank builds the same route and writes only its own columns
  // on writeback (identical to column-by-column when np=1).
  const int out_nlon = grid.Nlonp4();
  const int out_nlat = grid.Nlat();
  std::vector<double> dest_lon(static_cast<std::size_t>(out_nlon) * out_nlat);
  std::vector<double> dest_lat(dest_lon.size());
  for (int j = 0; j < out_nlat; ++j) {
    for (int i = 0; i < out_nlon; ++i) {
      const std::size_t at = static_cast<std::size_t>(j) * out_nlon + i;
      dest_lon[at] = ModelLonDeg(grid, i + 1);
      dest_lat[at] = grid.Glat(j + 1);
    }
  }
  auto maps = MakeDynamoRegrid(
      grid.Nlon(), grid.Nlat(), grid.Nlevp1(), grid.NmlevDiff(), grid.Nmlon(),
      grid.Nmlat(), out_nlon, out_nlat, geo_lon, geo_lat, geometry.gdlondeg,
      geometry.gdlatdeg, dest_lon, dest_lat);
  if (!maps) {
    return std::unexpected(maps.error());
  }
  DynamoSession session;
  session.maps = std::move(*maps);
  session.grid = &grid;
  session.domain = &domain;
  session.geometry = &geometry;
  session.magnetic_grid = &magnetic_grid;
  const std::vector<double> poten =
      GatherState4d(grid, domain, state.poten, state.itp);
  CopyBasis(geometry, &session.basis_dvec, &session.basis_dddarr,
            &session.basis_be3, &session.basis_alatm, &session.basis_zb,
            &session.basis_bmod);
  session.phim3d = PotentialToMagnetic(session.maps, poten);
  session.phim3d_view = session.phim3d;
  return session;
}

std::expected<void, std::string> ApplyGeographicElectric(
    const DynamoSession& session, State* state) {
  if (state == nullptr || session.geometry == nullptr ||
      session.magnetic_grid == nullptr || session.domain == nullptr) {
    return std::unexpected("ApplyGeographicElectric: 会话不完整");
  }
  g_efield_probe.Restart();
  DynamoRect rect;
  rect.i0 = session.domain->Lon0();
  rect.i1 = session.domain->Lon1();
  rect.j0 = session.domain->Lat0();
  rect.j1 = session.domain->Lat1();
  const std::span<const double> phim3d =
      session.phim3d_view.empty() ? std::span<const double>(session.phim3d)
                                  : session.phim3d_view;
  static thread_local GeographicElectric electric;
  if (auto ok = GeographicElectricFieldInto(
          session.maps, rect, phim3d, session.geometry->dt0dts,
          session.magnetic_grid->rcos0s, &electric);
      !ok) {
    g_efield_probe.Mark(0);
    return std::unexpected(ok.error());
  }
  g_efield_probe.Mark(0);
  WriteElectric(session.maps, *session.domain, electric, state);
  g_efield_probe.Mark(1);
  g_efield_probe.Finish();
  return {};
}

std::expected<void, std::string> SolveDynamo(DynamoSession* session,
                                             const DynamoForcing& forcing,
                                             State* state,
                                             bool magnetic_electric) {
  if (session == nullptr || state == nullptr || session->grid == nullptr ||
      session->domain == nullptr || session->geometry == nullptr ||
      session->magnetic_grid == nullptr) {
    return std::unexpected("SolveDynamo: 会话不完整");
  }
  if (forcing.weimer) {
    if (forcing.prescribed == nullptr || !forcing.prescribed->has_weimer_oval ||
        forcing.prescribed->phihm.empty()) {
      return std::unexpected("SolveDynamo: Weimer 电位还没有算");
    }
  } else if (forcing.amie) {
    if (forcing.amie_phihm == nullptr || forcing.amie_phihm->empty()) {
      return std::unexpected("SolveDynamo: AMIE 电位还没有算");
    }
  } else if (!forcing.none && !forcing.heelis) {
    return std::unexpected(
        "DYNAMO=1 这一步只接了 HEELIS、WEIMER、AMIE 与 NONE");
  }
  if (forcing.sun == nullptr || !std::isfinite(forcing.sun->dipole_lon_deg)) {
    return std::unexpected("SolveDynamo: 没有日下点，无法算 heelis 的 sunlons");
  }
  const Grid& grid = *session->grid;
  const Domain& domain = *session->domain;
  g_dynamo_probe.Restart();
  CalcWn(*state, state->itp, 1, grid.Nlevp1(), domain.Lon0(), domain.Lon1(),
         domain.Lat0(), domain.Lat1(), state);
  g_dynamo_probe.Mark(0);

  const int itp = state->itp;
  int gsize = 1;
  int grank = 0;
  LocalComm(&gsize, &grank);
  (void)grank;
  const int nlev = grid.Nlevp1();
  const int extra = grid.NmlevDiff();
  const int nmlev = nlev + extra;
  const int nlon = grid.Nlon();
  const int nlat = grid.Nlat();
  const std::size_t n_one =
      static_cast<std::size_t>(nlon) * nlat * static_cast<std::size_t>(nmlev);
  double* shared[10] = {};
  // On the same node, each rank writes its block directly into the shared window,
  // avoiding "gather full field then wait for owner". Falls back to Alltoallv if
  // the map or decomposition mismatches; both paths evaluate identical expressions.
  const bool own_map = session->maps.routes != nullptr &&
                       EsmfOwnGeoToMag(*session->maps.routes) != nullptr;
  bool use_shared = false;
  if (own_map) {
    if (gsize > 1) {
      use_shared =
          DynamoSharedBase(n_one, shared) && TilesCoverSphere(grid, domain);
    } else if (TilesCoverSphere(grid, domain)) {
      const std::size_t need = n_one * 10;
      if (session->local_ten_buf.size() != need) {
        session->local_ten_buf.assign(need, 0.0);
      }
      for (int s = 0; s < 10; ++s) {
        shared[s] =
            session->local_ten_buf.data() + static_cast<std::size_t>(s) * n_one;
      }
      use_shared = true;
    }
  }
  if (!use_shared) {
    const DynamoGeoNeeds needs = DynamoGeoNeedsSchedule(gsize);
    std::vector<GlobalFieldWants> wants(6);
    wants[0] = GlobalFieldWants{
        [&](int k, int i, int j, int) { return state->ped(k, i, j); }, 0,
        needs.ped_roots};
    wants[1] = GlobalFieldWants{
        [&](int k, int i, int j, int) { return state->hall(k, i, j); }, 0,
        needs.hall_roots};
    wants[2] = GlobalFieldWants{
        [&](int k, int i, int j, int l) { return state->z(k, i, j, l); }, itp,
        needs.z_roots};
    wants[3] = GlobalFieldWants{
        [&](int k, int i, int j, int l) { return state->un(k, i, j, l); }, itp,
        needs.vel_roots};
    wants[4] = GlobalFieldWants{
        [&](int k, int i, int j, int l) { return state->vn(k, i, j, l); }, itp,
        needs.vel_roots};
    wants[5] = GlobalFieldWants{
        [&](int k, int i, int j, int) { return state->wn(k, i, j); }, 0,
        needs.vel_roots};
    GatherGlobalFieldsToRoots(grid, domain, nlev, wants,
                              &session->gather_scratch, &session->geo_global);
  } else {
    const int i0 = std::max(3, domain.Lon0());
    const int i1 = std::min(nlon + 2, domain.Lon1());
    const int j0 = domain.Lat0();
    const int j1 = domain.Lat1();
    const std::size_t col_bytes =
        static_cast<std::size_t>(nlev) * sizeof(double);
    double* const dst0 = shared[0] + static_cast<std::size_t>(extra);
    double* const dst1 = shared[1] + static_cast<std::size_t>(extra);
    double* const dst2 = shared[2] + static_cast<std::size_t>(extra);
    double* const dst3 = shared[3] + static_cast<std::size_t>(extra);
    double* const dst4 = shared[4] + static_cast<std::size_t>(extra);
    double* const dst5 = shared[5] + static_cast<std::size_t>(extra);
    for (int j = j0; j <= j1; ++j) {
      const std::size_t row_base = static_cast<std::size_t>(j - 1) * nlon;
      for (int i = i0; i <= i1; ++i) {
        const std::size_t col =
            (row_base + static_cast<std::size_t>(i - 3)) * nmlev;
        std::memcpy(dst0 + col, state->ped.ColumnK(1, nlev, i, j).data(),
                    col_bytes);
        std::memcpy(dst1 + col, state->hall.ColumnK(1, nlev, i, j).data(),
                    col_bytes);
        std::memcpy(dst2 + col, state->z.ColumnK(1, nlev, i, j, itp).data(),
                    col_bytes);
        std::memcpy(dst3 + col, state->un.ColumnK(1, nlev, i, j, itp).data(),
                    col_bytes);
        std::memcpy(dst4 + col, state->vn.ColumnK(1, nlev, i, j, itp).data(),
                    col_bytes);
        std::memcpy(dst5 + col, state->wn.ColumnK(1, nlev, i, j).data(),
                    col_bytes);
      }
    }
  }
  g_dynamo_probe.Mark(1);
  // Basis functions are arranged once in OpenDynamo and remain constant across the run.
  g_dynamo_probe.Mark(2);
  if (forcing.current_pg) {
    if (use_shared) {
      session->pg_scratch.je1_nm = shared[6];
      session->pg_scratch.je2_nm = shared[7];
      session->pg_scratch.je_nmlev = nmlev;
      session->pg_scratch.je_extra = extra;
    } else {
      session->pg_scratch.je1_nm = nullptr;
      session->pg_scratch.je2_nm = nullptr;
    }
    if (auto current =
            PressureCurrent(grid, domain, *session->geometry, *state,
                            &session->je1, &session->je2, &session->pg_scratch);
        !current) {
      return current;
    }
  }
  g_dynamo_probe.Mark(3);

  DynamoGeoColumns columns;
  columns.nlon = nlon;
  columns.nlat = nlat;
  columns.nlevp1 = nlev;
  columns.nmlev_diff = extra;
  columns.dvec = session->basis_dvec;
  columns.dddarr = session->basis_dddarr;
  columns.be3arr = session->basis_be3;
  columns.alatm = session->basis_alatm;
  columns.zb = session->basis_zb;
  columns.bmod = session->basis_bmod;
  columns.ylatm = session->magnetic_grid->ylatm;
  columns.rcos0s = session->magnetic_grid->rcos0s;
  columns.dt1dts = session->geometry->dt1dts;
  columns.current_pg = forcing.current_pg;
  if (use_shared) {
    auto ok = PrepareDynamoInputsSharedInto(columns, session->maps, shared,
                                            &session->prepared_scratch);
    if (!ok) {
      return std::unexpected(ok.error());
    }
  } else {
    const std::vector<std::vector<double>>& gg = session->geo_global;
    columns.un = gg[3];
    columns.vn = gg[4];
    columns.wn = gg[5];
    columns.z = gg[2];
    columns.ped = gg[0];
    columns.hall = gg[1];
    columns.je1 = session->je1;
    columns.je2 = session->je2;
    auto prepared = PrepareDynamoInputs(columns, session->maps);
    if (!prepared) {
      return std::unexpected(prepared.error());
    }
    session->prepared_scratch = std::move(*prepared);
  }
  g_dynamo_probe.Mark(4);

  const bool heelis_clamp = !forcing.weimer && !forcing.none && !forcing.amie;
  const double ctpoten =
      forcing.weimer ? forcing.prescribed->ctpoten : forcing.ctpoten;
  const HeelisParams heelis =
      AuroraConsHeelis(ctpoten, forcing.by_imf, heelis_clamp);
  PdynamoInput& in = session->pdynamo_input_scratch;
  std::swap(in.integrals, session->prepared_scratch.integrals);
  std::swap(in.zpotm3d, session->prepared_scratch.zpot_raw_km);
  in.current_kq = forcing.current_kq;
  in.dt0dts = session->geometry->dt0dts;
  in.sunlon_rad = forcing.sun->dipole_lon_deg * kDeg;
  if (forcing.weimer) {
    const HighLatOutput& w = *forcing.prescribed;
    in.oval.theta0_s = w.theta0[0];
    in.oval.theta0_n = w.theta0[1];
    in.oval.offc_s = w.offc[0];
    in.oval.offc_n = w.offc[1];
    in.oval.dskofc_s = w.dskofc[0];
    in.oval.dskofc_n = w.dskofc[1];
    in.oval.amie_crit = false;
    in.oval.gamera_crit = false;
    in.phihm = w.phihm;
  } else if (forcing.amie) {
    in.oval.theta0_s = forcing.amie_crad[0];
    in.oval.theta0_n = forcing.amie_crad[1];
    in.oval.offc_s = heelis.offc[0];
    in.oval.offc_n = heelis.offc[1];
    in.oval.dskofc_s = heelis.dskofc[0];
    in.oval.dskofc_n = heelis.dskofc[1];
    in.oval.amie_crit = true;
    in.oval.gamera_crit = false;
    in.phihm = *forcing.amie_phihm;
  } else {
    in.oval.theta0_s = heelis.theta0[0];
    in.oval.theta0_n = heelis.theta0[1];
    in.oval.offc_s = heelis.offc[0];
    in.oval.offc_n = heelis.offc[1];
    in.oval.dskofc_s = heelis.dskofc[0];
    in.oval.dskofc_n = heelis.dskofc[1];
    in.oval.amie_crit = false;
    in.oval.gamera_crit = false;
    in.phihm.assign(static_cast<std::size_t>(grid.Nmlon() + 1) * grid.Nmlat(),
                    0.0);
    if (!forcing.none) {
      HeelisPotential(heelis, session->magnetic_grid->ylatm,
                      session->magnetic_grid->ylonm, in.sunlon_rad, in.phihm);
    }
  }
  if (forcing.gamera_apotm != nullptr) {
    if (forcing.gamera_apotm->size() != in.phihm.size()) {
      std::swap(in.integrals, session->prepared_scratch.integrals);
      std::swap(in.zpotm3d, session->prepared_scratch.zpot_raw_km);
      return std::unexpected("GAMERA apotm 尺寸与 phihm 不一致");
    }
    in.phihm = *forcing.gamera_apotm;
    in.oval.gamera_crit = true;
    in.oval.aurllb_n_deg = forcing.gamera_aurllb_n;
    in.oval.aurllb_s_deg = forcing.gamera_aurllb_s;
  }
  g_dynamo_probe.Mark(5);
  auto solved_ok =
      RunPdynamoInto(*session->magnetic_grid, in, magnetic_electric,
                     &session->pdynamo_scratch, true);
  std::swap(in.integrals, session->prepared_scratch.integrals);
  std::swap(in.zpotm3d, session->prepared_scratch.zpot_raw_km);
  g_dynamo_probe.Mark(6);
  if (!solved_ok) {
    return std::unexpected(solved_ok.error());
  }
  PdynamoOutput& solved = session->pdynamo_scratch;
  if (!solved.pthreed.phim3d_view.empty() &&
      solved.pthreed.phim3d_view.data() != solved.pthreed.phim3d.data()) {
    session->phim3d_view = solved.pthreed.phim3d_view;
  } else {
    std::swap(session->phim3d, solved.pthreed.phim3d);
    session->phim3d_view = session->phim3d;
  }
  std::swap(session->phim2d, solved.phim2d);
  std::swap(session->ed1, solved.pthreed.ed13d);
  std::swap(session->ed2, solved.pthreed.ed23d);
  std::swap(session->jqr, solved.jqr);
  std::swap(session->je13d, solved.je1);
  std::swap(session->je23d, solved.je2);
  std::swap(session->kqphi, solved.kqphi);
  std::swap(session->kqlam, solved.kqlam);
  std::swap(session->zmag, solved.zmag);
  if ((forcing.gzigm1 != nullptr) != (forcing.gzigm2 != nullptr) ||
      (forcing.gzigm1 != nullptr) != (forcing.gnsrhs != nullptr)) {
    return std::unexpected("gzigm1/gzigm2/gnsrhs 必须一起给出");
  }
  if (forcing.gzigm1 != nullptr) {
    const DynamoRect geo{domain.Lon0(), domain.Lon1(), domain.Lat0(),
                         domain.Lat1()};
    if (auto placed = MagToGeo2dBatch3(
            session->maps, geo, solved.zigm1, solved.zigm2, solved.nsrhs,
            forcing.gzigm1, forcing.gzigm2, forcing.gnsrhs);
        !placed) {
      return placed;
    }
  }
  if (forcing.export_zigm1 != nullptr) {
    *forcing.export_zigm1 = solved.zigm1;
  }
  if (forcing.export_zigm2 != nullptr) {
    *forcing.export_zigm2 = solved.zigm2;
  }
  const DynamoRect rect{domain.Lon0(), domain.Lon1(), domain.Lat0(),
                        domain.Lat1()};
  const std::span<const double> phim3d =
      session->phim3d_view.empty() ? std::span<const double>(session->phim3d)
                                   : session->phim3d_view;
  MagneticToModelLevelsInto(session->maps, rect, phim3d,
                            &session->mag_to_model);
  WriteModelLevels(session->maps, domain, session->mag_to_model.model,
                   state->itc, &state->poten);
  g_dynamo_probe.Mark(7);
  g_dynamo_probe.Finish();
  return {};
}

}  // namespace tiegcm
