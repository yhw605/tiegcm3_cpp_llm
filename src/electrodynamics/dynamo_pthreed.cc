#include "dynamo_pthreed.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

#include "dynamo_efield.h"
#include "local_comm.h"
#include "phase_timing.h"
#include "vmath.h"

namespace tiegcm {

// Sub-phases of pthreed (TIEGCM_PHASE_TIMING=1). In np16 solve, `pthreed` is the largest bucket
// (0.032–0.041 s/step); without splitting it we cannot tell whether time goes into allocating/zeroing
// six full-domain 3D arrays, Allgatherv synchronization, or the trailing three stages. Doc 20 §6.81
// measured gather 0.019–0.021 / begin 0.009–0.010 / finish 0.003 / interior 0.002.
PhaseProbe g_pthreed_probe("pthreed",
                           {"begin", "interior", "finish", "gather"});

namespace {

constexpr double kPiDyn = 3.14159265358979312;
constexpr double kEps = 1.0e-10;

std::size_t I2(const int nmlonp1, const int i, const int j) {
  return static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
}

std::size_t I3(const int nmlonp1, const int nmlev, const int i, const int j,
               const int k) {
  return (static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)) * nmlev +
         (k - 1);
}

// Stage 1: bounds check + 2D E-field + 3D output allocation. Splitting into three stages lets
// stage 2 distribute magnetic latitudes across ranks, then stages 3–5 run on the reassembled grid;
// expressions in every stage match the serial version verbatim.
//
// `extra_fields` controls whether the five 3D fields besides `phim3d` are produced. In production
// only `phim3d` is read (`MagneticToModelLevelsInto` and `GeographicElectricField`, where the latter
// recomputes ephi3d/elam3d/emz3d on the fly from phim3d via `DynamoEField3D`); those five fields and
// the 2D E-fields feeding them only exist for field-by-field Fortran comparison—keeping them costs
// 5x4 MB zero-initialization plus five-way write-back per step. Disabling them leaves `phim3d` arithmetic
// bit-identical (doc 20 §6.99).
struct PthreedSharedState {
  MPI_Win win = MPI_WIN_NULL;
  std::size_t cap_doubles = 0;
  int cached_size = -1;
  int shared_ok = -1;
  int toggle = 0;
  double* base = nullptr;
};

double* PthreedSharedBuf(std::size_t slot_doubles, int size, int rank,
                         MPI_Win* out_win) {
  static PthreedSharedState st;
  if (st.shared_ok < 0 || st.cached_size != size) {
    if (st.win != MPI_WIN_NULL) {
      MPI_Win_unlock_all(st.win);
      MPI_Win_free(&st.win);
      st.win = MPI_WIN_NULL;
    }
    st.cap_doubles = 0;
    st.base = nullptr;
    st.toggle = 0;
    st.cached_size = size;
    MPI_Comm sh = MPI_COMM_NULL;
    MPI_Comm_split_type(ModelComm(), MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &sh);
    int ns = 0;
    MPI_Comm_size(sh, &ns);
    MPI_Comm_free(&sh);
    st.shared_ok = (ns == size) ? 1 : 0;
  }
  if (st.shared_ok != 1) {
    return nullptr;
  }
  const std::size_t need = slot_doubles * 2;
  if (st.win == MPI_WIN_NULL || need > st.cap_doubles) {
    if (st.win != MPI_WIN_NULL) {
      MPI_Win_unlock_all(st.win);
      MPI_Win_free(&st.win);
      st.win = MPI_WIN_NULL;
    }
    MPI_Aint bytes =
        (rank == 0) ? static_cast<MPI_Aint>(need * sizeof(double)) : 0;
    double* local = nullptr;
    if (MPI_Win_allocate_shared(bytes, static_cast<int>(sizeof(double)),
                                MPI_INFO_NULL, ModelComm(), &local,
                                &st.win) != MPI_SUCCESS) {
      st.shared_ok = 0;
      return nullptr;
    }
    MPI_Aint sz = 0;
    int disp = 0;
    void* q = nullptr;
    MPI_Win_shared_query(st.win, 0, &sz, &disp, &q);
    st.base = static_cast<double*>(q);
    MPI_Win_lock_all(0, st.win);
    st.cap_doubles = need;
  }
  st.toggle ^= 1;
  *out_win = st.win;
  return st.base + static_cast<std::size_t>(st.toggle) * (st.cap_doubles / 2);
}

std::expected<void, std::string> PthreedBeginInto(const PthreedInput& in,
                                                  bool extra_fields,
                                                  bool alloc_phim3d,
                                                  PthreedOutput* out) {
  const int nmlat = in.nmlat;
  const int nmlon = in.nmlon;
  const int nmlev = in.nmlev;
  if (nmlat < 5 || nmlon < 4 || nmlev < 3) {
    return std::unexpected("DynamoPthreed: 网格/层数过小");
  }
  const std::size_t n2 = static_cast<std::size_t>(nmlon + 1) * nmlat;
  const std::size_t n3 = n2 * static_cast<std::size_t>(nmlev);
  if (in.phim2d.size() != n2) {
    return std::unexpected("DynamoPthreed: phim2d 尺寸应为 nmlonp1*nmlat");
  }
  const int zrows = in.zpot_window.rows() > 0 ? in.zpot_window.rows() : nmlat;
  if (in.zpotm3d.size() != static_cast<std::size_t>(nmlon + 1) * zrows *
                               static_cast<std::size_t>(nmlev)) {
    return std::unexpected(
        "DynamoPthreed: zpotm3d 尺寸应为 nmlonp1*窗口行数*nmlev");
  }
  if (static_cast<int>(in.ylatm.size()) != nmlat ||
      static_cast<int>(in.dt0dts.size()) != nmlat ||
      static_cast<int>(in.dt1dts.size()) != nmlat ||
      static_cast<int>(in.rcos0s.size()) != nmlat) {
    return std::unexpected(
        "DynamoPthreed: ylatm/dt0dts/dt1dts/rcos0s 尺寸应为 nmlat");
  }
  if (in.table2.size() != 91) {
    return std::unexpected("DynamoPthreed: table2 应有 91 项");
  }

  PthreedOutput& o = *out;
  if (extra_fields) {
    EField2DInput e2;
    e2.nmlat = nmlat;
    e2.nmlon = nmlon;
    e2.r0 = in.r0;
    e2.phim2d = in.phim2d;
    e2.dt0dts = in.dt0dts;
    e2.dt1dts = in.dt1dts;
    e2.rcos0s = in.rcos0s;
    auto ef = DynamoEField2D(e2);
    if (!ef.has_value()) return std::unexpected(ef.error());
    o.ed1 = std::move(ef->ed1);
    o.ed2 = std::move(ef->ed2);
    o.ephi = std::move(ef->ephi);
    o.elam = std::move(ef->elam);
    o.ed13d.assign(n3, 0.0);
    o.ed23d.assign(n3, 0.0);
    o.ephi3d.assign(n3, 0.0);
    o.elam3d.assign(n3, 0.0);
    o.emz3d.assign(n3, 0.0);
  } else {
    o.ed13d.clear();
    o.ed23d.clear();
    o.ephi3d.clear();
    o.elam3d.clear();
    o.emz3d.clear();
  }
  if (alloc_phim3d) {
    o.phim3d.assign(n3, 0.0);
  }
  return {};
}

std::expected<PthreedOutput, std::string> PthreedBegin(
    const PthreedInput& in, bool extra_fields, bool alloc_phim3d = true) {
  PthreedOutput o;
  if (auto ok = PthreedBeginInto(in, extra_fields, alloc_phim3d, &o); !ok) {
    return std::unexpected(ok.error());
  }
  return o;
}

}  // namespace

// Stage 2: vertical interpolation along field lines for magnetic latitude rows j_begin..j_end (serial passes 2..nmlat-1).
// Both this stage and stages 3–5 only split along magnetic latitude: each cell reads only same-column zpot
// and same-row 2D fields, so band-by-band execution is bit-identical to whole-domain execution
// (guarded by `PthreedTest.BandsStitchIntoTheWholeDomainBitForBit`).
void PthreedInteriorImpl(const PthreedInput& in, const int j_begin,
                         const int j_end, double* __restrict__ phim3d,
                         PthreedOutput* out) {
  const int nmlat = in.nmlat;
  const int nmlon = in.nmlon;
  const int nmlonp1 = nmlon + 1;
  const int nmlath = (nmlat + 1) / 2;
  const int nmlev = in.nmlev;
  const double dlatm = kPiDyn / static_cast<double>(nmlat - 1);
  const int j0 = std::max(2, j_begin);
  const int j1 = std::min(nmlat - 1, j_end);
  const bool extra = !out->ed13d.empty();
  const int zjeq = (nmlat + 1) / 2;
  const double inv_pi_180 = 180.0 / kPiDyn;
  const double inv_dlatm = 1.0 / dlatm;
  const double half_pi = kPiDyn * 0.5;
  const double* __restrict__ p_tab2 = in.table2.data();
  const double* __restrict__ p_phi2d = in.phim2d.data();
  for (int j = j0; j <= j1; ++j) {
    const double sym = (j < nmlath) ? -1.0 : 1.0;
    const double cosltm = std::cos(in.ylatm[j - 1]);
    const double c_fac = cosltm * (1.0 - kEps);
    const double tanltm = extra ? std::tan(in.ylatm[j - 1]) : 0.0;
    const std::size_t z_row_off =
        static_cast<std::size_t>(in.zpot_window.slot(j, zjeq)) * nmlonp1;
    const std::size_t p_row_off = static_cast<std::size_t>(j - 1) * nmlonp1;
    for (int i = 1; i <= nmlon; ++i) {
      const double* __restrict__ z_col =
          in.zpotm3d.data() +
          (z_row_off + static_cast<std::size_t>(i - 1)) * nmlev;
      double* __restrict__ p_col =
          phim3d + (p_row_off + static_cast<std::size_t>(i - 1)) * nmlev;
      const double zref = in.re + z_col[0];
      if (!extra) {
        int k = 0;
        for (; k + 4 <= nmlev; k += 4) {
          double arg[4], th[4];
#pragma GCC ivdep
          for (int m = 0; m < 4; ++m) {
            arg[m] = std::sqrt(zref / (in.re + z_col[k + m])) * c_fac;
          }
          Acos4(arg, th);
          for (int m = 0; m < 4; ++m) {
            double pslot = th[m] * inv_pi_180 + 1.0;
            const int islot = static_cast<int>(pslot);
            pslot -= static_cast<double>(islot);
            const double tm =
                ((1.0 - pslot) * p_tab2[islot - 1] + pslot * p_tab2[islot]) *
                sym;
            double qslot = (tm + half_pi) * inv_dlatm + 1.0;
            const int jslot = static_cast<int>(qslot);
            qslot -= static_cast<double>(jslot);
            const std::size_t a =
                static_cast<std::size_t>(jslot - 1) * nmlonp1 + (i - 1);
            const std::size_t b = a + static_cast<std::size_t>(nmlonp1);
            p_col[k + m] = (1.0 - qslot) * p_phi2d[a] + qslot * p_phi2d[b];
          }
        }
        for (; k < nmlev; ++k) {
          double thetam =
              std::acos(std::sqrt(zref / (in.re + z_col[k])) * c_fac);
          double pslot = thetam * inv_pi_180 + 1.0;
          const int islot = static_cast<int>(pslot);
          pslot -= static_cast<double>(islot);
          thetam =
              ((1.0 - pslot) * p_tab2[islot - 1] + pslot * p_tab2[islot]) * sym;
          double qslot = (thetam + half_pi) * inv_dlatm + 1.0;
          const int jslot = static_cast<int>(qslot);
          qslot -= static_cast<double>(jslot);
          const std::size_t a =
              static_cast<std::size_t>(jslot - 1) * nmlonp1 + (i - 1);
          const std::size_t b = a + static_cast<std::size_t>(nmlonp1);
          p_col[k] = (1.0 - qslot) * p_phi2d[a] + qslot * p_phi2d[b];
        }
        continue;
      }
      int k = 0;
      for (; k + 4 <= nmlev; k += 4) {
        double arg[4], th[4];
#pragma GCC ivdep
        for (int m = 0; m < 4; ++m) {
          arg[m] = std::sqrt(zref / (in.re + z_col[k + m])) * c_fac;
        }
        Acos4(arg, th);
        for (int m = 0; m < 4; ++m) {
          const double fac_elam = tanltm / std::tan(th[m] * sym);
          double pslot = th[m] * inv_pi_180 + 1.0;
          const int islot = static_cast<int>(pslot);
          pslot -= static_cast<double>(islot);
          const double tm =
              ((1.0 - pslot) * p_tab2[islot - 1] + pslot * p_tab2[islot]) * sym;
          double qslot = (tm + half_pi) * inv_dlatm + 1.0;
          const int jslot = static_cast<int>(qslot);
          qslot -= static_cast<double>(jslot);
          const std::size_t a =
              static_cast<std::size_t>(jslot - 1) * nmlonp1 + (i - 1);
          const std::size_t b = a + static_cast<std::size_t>(nmlonp1);
          const double w0 = 1.0 - qslot;
          const std::size_t at = I3(nmlonp1, nmlev, i, j, k + m + 1);
          p_col[k + m] = w0 * p_phi2d[a] + qslot * p_phi2d[b];
          out->ed13d[at] = w0 * out->ed1[a] + qslot * out->ed1[b];
          out->ed23d[at] = w0 * out->ed2[a] + qslot * out->ed2[b];
          out->ephi3d[at] = w0 * out->ephi[a] + qslot * out->ephi[b];
          out->elam3d[at] =
              (w0 * out->elam[a] + qslot * out->elam[b]) * fac_elam;
        }
      }
      for (; k < nmlev; ++k) {
        double thetam = std::acos(std::sqrt(zref / (in.re + z_col[k])) * c_fac);
        const double fac_elam = tanltm / std::tan(thetam * sym);
        double pslot = thetam * inv_pi_180 + 1.0;
        const int islot = static_cast<int>(pslot);
        pslot -= static_cast<double>(islot);
        thetam =
            ((1.0 - pslot) * p_tab2[islot - 1] + pslot * p_tab2[islot]) * sym;
        double qslot = (thetam + half_pi) * inv_dlatm + 1.0;
        const int jslot = static_cast<int>(qslot);
        qslot -= static_cast<double>(jslot);
        const std::size_t a =
            static_cast<std::size_t>(jslot - 1) * nmlonp1 + (i - 1);
        const std::size_t b = a + static_cast<std::size_t>(nmlonp1);
        const double w0 = 1.0 - qslot;
        const std::size_t at = I3(nmlonp1, nmlev, i, j, k + 1);
        p_col[k] = w0 * p_phi2d[a] + qslot * p_phi2d[b];
        out->ed13d[at] = w0 * out->ed1[a] + qslot * out->ed1[b];
        out->ed23d[at] = w0 * out->ed2[a] + qslot * out->ed2[b];
        out->ephi3d[at] = w0 * out->ephi[a] + qslot * out->ephi[b];
        out->elam3d[at] = (w0 * out->elam[a] + qslot * out->elam[b]) * fac_elam;
      }
    }
  }
}

void PthreedFinishImpl(const PthreedInput& in, double* __restrict__ phim3d,
                       PthreedOutput* out, const int j_first,
                       const int j_last) {
  const int nmlat = in.nmlat;
  const int nmlon = in.nmlon;
  const int nmlonp1 = nmlon + 1;
  const int nmlev = in.nmlev;
  const double r0m = in.r0 * 1.0e-2;
  const int js0 = std::max(1, j_first);
  const int js1 = std::min(nmlat, j_last);
  const bool extra = !out->ed13d.empty();
  const bool do_south = (js0 <= 1 && 1 <= js1);
  const bool do_north = (js0 <= nmlat && nmlat <= js1);

  if (do_south || do_north) {
    double phims = 0.0;
    double phimn = 0.0;
    for (int i = 1; i <= nmlon; ++i) {
      phims += in.phim2d[I2(nmlonp1, i, 1)];
      phimn += in.phim2d[I2(nmlonp1, i, nmlat)];
    }
    phims /= static_cast<double>(nmlon);
    phimn /= static_cast<double>(nmlon);
    for (int i = 1; i <= nmlon; ++i) {
      for (int k = 1; k <= nmlev; ++k) {
        if (do_south) {
          phim3d[I3(nmlonp1, nmlev, i, 1, k)] = phims;
          if (extra) {
            out->ed13d[I3(nmlonp1, nmlev, i, 1, k)] =
                out->ed1[I2(nmlonp1, i, 1)];
            out->ed23d[I3(nmlonp1, nmlev, i, 1, k)] =
                out->ed2[I2(nmlonp1, i, 1)];
            out->ephi3d[I3(nmlonp1, nmlev, i, 1, k)] =
                out->ephi[I2(nmlonp1, i, 1)];
            out->elam3d[I3(nmlonp1, nmlev, i, 1, k)] =
                out->ed2[I2(nmlonp1, i, 1)] * r0m;
          }
        }
        if (do_north) {
          phim3d[I3(nmlonp1, nmlev, i, nmlat, k)] = phimn;
          if (extra) {
            out->ed13d[I3(nmlonp1, nmlev, i, nmlat, k)] =
                out->ed1[I2(nmlonp1, i, nmlat)];
            out->ed23d[I3(nmlonp1, nmlev, i, nmlat, k)] =
                out->ed2[I2(nmlonp1, i, nmlat)];
            out->ephi3d[I3(nmlonp1, nmlev, i, nmlat, k)] =
                out->ephi[I2(nmlonp1, i, nmlat)];
            out->elam3d[I3(nmlonp1, nmlev, i, nmlat, k)] =
                -out->ed2[I2(nmlonp1, i, nmlat)] * r0m;
          }
        }
      }
    }
  }

  if (extra) {
    for (int j = js0; j <= js1; ++j) {
      for (int i = 1; i <= nmlon; ++i) {
        for (int k = 2; k <= nmlev - 1; ++k) {
          out->emz3d[I3(nmlonp1, nmlev, i, j, k)] =
              -(phim3d[I3(nmlonp1, nmlev, i, j, k + 1)] -
                phim3d[I3(nmlonp1, nmlev, i, j, k - 1)]);
        }
      }
    }
    for (int j = js0; j <= js1; ++j) {
      for (int i = 1; i <= nmlon; ++i) {
        out->emz3d[I3(nmlonp1, nmlev, i, j, nmlev)] =
            out->emz3d[I3(nmlonp1, nmlev, i, j, nmlev - 1)];
        out->emz3d[I3(nmlonp1, nmlev, i, j, 1)] =
            out->emz3d[I3(nmlonp1, nmlev, i, j, 2)];
      }
    }
  }

  for (int j = js0; j <= js1; ++j) {
    for (int k = 1; k <= nmlev; ++k) {
      phim3d[I3(nmlonp1, nmlev, nmlonp1, j, k)] =
          phim3d[I3(nmlonp1, nmlev, 1, j, k)];
      if (!extra) continue;
      out->ed13d[I3(nmlonp1, nmlev, nmlonp1, j, k)] =
          out->ed13d[I3(nmlonp1, nmlev, 1, j, k)];
      out->ed23d[I3(nmlonp1, nmlev, nmlonp1, j, k)] =
          out->ed23d[I3(nmlonp1, nmlev, 1, j, k)];
      out->ephi3d[I3(nmlonp1, nmlev, nmlonp1, j, k)] =
          out->ephi3d[I3(nmlonp1, nmlev, 1, j, k)];
      out->elam3d[I3(nmlonp1, nmlev, nmlonp1, j, k)] =
          out->elam3d[I3(nmlonp1, nmlev, 1, j, k)];
      out->emz3d[I3(nmlonp1, nmlev, nmlonp1, j, k)] =
          out->emz3d[I3(nmlonp1, nmlev, 1, j, k)];
    }
  }
}

void PthreedInterior(const PthreedInput& in, const int j_begin, const int j_end,
                     PthreedOutput* out) {
  PthreedInteriorImpl(in, j_begin, j_end, out->phim3d.data(), out);
}

void PthreedFinish(const PthreedInput& in, PthreedOutput* out,
                   const int j_first, const int j_last) {
  PthreedFinishImpl(in, out->phim3d.data(), out, j_first, j_last);
}

std::expected<PthreedOutput, std::string> DynamoPthreed(
    const PthreedInput& in) {
  g_pthreed_probe.Restart();
  auto out = PthreedBegin(in, true);
  g_pthreed_probe.Mark(0);
  if (!out) return out;
  PthreedInterior(in, 2, in.nmlat - 1, &*out);
  g_pthreed_probe.Mark(1);
  PthreedFinish(in, &*out, 1, in.nmlat);
  g_pthreed_probe.Mark(2);
  g_pthreed_probe.Mark(3);
  g_pthreed_probe.Finish();
  return out;
}

std::expected<void, std::string> DynamoPthreedDistributedInto(
    const PthreedInput& in, const bool keep_electric, PthreedOutput* out,
    const bool allow_shared_view) {
  if (out == nullptr) {
    return std::unexpected("DynamoPthreedDistributedInto: out 为空");
  }
  g_pthreed_probe.Restart();
  int size = 1;
  int rank = 0;
  LocalComm(&size, &rank);
  const std::size_t n3 = static_cast<std::size_t>(in.nmlon + 1) *
                         static_cast<std::size_t>(in.nmlat) *
                         static_cast<std::size_t>(in.nmlev);
  MPI_Win win = MPI_WIN_NULL;
  double* sh_phim3d = (size > 1 && !keep_electric)
                          ? PthreedSharedBuf(n3, size, rank, &win)
                          : nullptr;
  auto ok = PthreedBeginInto(in, keep_electric, sh_phim3d == nullptr, out);
  g_pthreed_probe.Mark(0);
  if (!ok) return std::unexpected(ok.error());
  const DynamoMagBand mine = DynamoMagBandFor(size, rank, in.nmlat);
  double* phim_target = (sh_phim3d != nullptr) ? sh_phim3d : out->phim3d.data();
  if (mine.j_last >= mine.j_first) {
    PthreedInteriorImpl(in, mine.j_first, mine.j_last, phim_target, out);
  }
  g_pthreed_probe.Mark(1);
  if (mine.j_last >= mine.j_first) {
    PthreedFinishImpl(in, phim_target, out, mine.j_first, mine.j_last);
  }
  g_pthreed_probe.Mark(2);
  if (sh_phim3d != nullptr) {
    MPI_Win_sync(win);
    MPI_Barrier(ModelComm());
    MPI_Win_sync(win);
    if (allow_shared_view) {
      out->phim3d_view = std::span<const double>(sh_phim3d, n3);
    } else {
      out->phim3d.resize(n3);
      std::memcpy(out->phim3d.data(), sh_phim3d, n3 * sizeof(double));
      out->phim3d_view = out->phim3d;
    }
  } else {
    if (size > 1) {
      const std::size_t row = static_cast<std::size_t>(in.nmlon + 1) * in.nmlev;
      std::vector<int> counts(size, 0);
      std::vector<int> displs(size, 0);
      for (int r = 0; r < size; ++r) {
        const DynamoMagBand b = DynamoMagBandFor(size, r, in.nmlat);
        counts[r] = b.j_last >= b.j_first
                        ? static_cast<int>((b.j_last - b.j_first + 1) * row)
                        : 0;
        displs[r] =
            static_cast<int>(static_cast<std::size_t>(b.j_first - 1) * row);
      }
      MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, out->phim3d.data(),
                     counts.data(), displs.data(), MPI_DOUBLE, ModelComm());
      if (keep_electric) {
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, out->ed13d.data(),
                       counts.data(), displs.data(), MPI_DOUBLE, ModelComm());
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, out->ed23d.data(),
                       counts.data(), displs.data(), MPI_DOUBLE, ModelComm());
      }
    }
    out->phim3d_view = out->phim3d;
  }
  g_pthreed_probe.Mark(3);
  g_pthreed_probe.Finish();
  return {};
}

std::expected<PthreedOutput, std::string> DynamoPthreedDistributed(
    const PthreedInput& in, const bool keep_electric) {
  PthreedOutput out;
  if (auto ok = DynamoPthreedDistributedInto(in, keep_electric, &out); !ok) {
    return std::unexpected(ok.error());
  }
  return out;
}

}  // namespace tiegcm
