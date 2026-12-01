#include "laplacian.h"

#include <fftw3.h>
#include <mpi.h>

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include "interp.h"
#include "local_comm.h"

namespace tiegcm {
namespace {

// Normalization convention of fft991 (fft9.F:275-283): forward analysis (isign=-1)
// carries 1/N (A(K)=(1/N)*SUM), while backward synthesis (isign=+1) does not
// (X(J)=SUM C(K)*EXP). Neither FFTW r2c nor c2r carries this factor, so forward and
// inverse transforms differ by provable constant factors, handled explicitly in
// ForwardRow/BackwardRow below rather than hidden in configuration.
constexpr int kNmax = 35;
constexpr int kGatherTag = 73;
constexpr int kScatterTag = 74;

struct FftwPlans {
  fftw_plan forward = nullptr;
  fftw_plan backward = nullptr;
};

void DestroyPlans(void* p) {
  auto* plans = static_cast<FftwPlans*>(p);
  if (plans->forward != nullptr) fftw_destroy_plan(plans->forward);
  if (plans->backward != nullptr) fftw_destroy_plan(plans->backward);
  delete plans;
}

// Packed row layout matches fft991 (0-based): fx[0]=A0,
// fx[2m]/fx[2m+1] = m-th cosine/sine coefficient. Sine sign is pinned by unit tests.
// All row buffers use fftw_malloc: FFTW's SIMD codelets require strict alignment,
// and std::vector does not guarantee 32-byte alignment.
void ForwardRow(const FftwPlans* plans, int nlon, const double* row,
                double* buf_in, fftw_complex* buf_sp,
                std::vector<double>* packed) {
  for (int i = 0; i < nlon; ++i) buf_in[i] = row[i];
  fftw_execute_dft_r2c(plans->forward, buf_in, buf_sp);
  const double n = static_cast<double>(nlon);
  packed->assign(static_cast<std::size_t>(nlon), 0.0);
  (*packed)[0] = buf_sp[0][0] / n;
  for (int m = 1; 2 * m < nlon; ++m) {
    (*packed)[static_cast<std::size_t>(2 * m)] = 2.0 * buf_sp[m][0] / n;
    (*packed)[static_cast<std::size_t>(2 * m + 1)] = -2.0 * buf_sp[m][1] / n;
  }
}

void BackwardRow(const FftwPlans* plans, int nlon, const double* packed,
                 fftw_complex* buf_sp, double* buf_out, double* row) {
  const int ncomplex = nlon / 2 + 1;
  for (int m = 0; m < ncomplex; ++m) {
    buf_sp[m][0] = 0.0;
    buf_sp[m][1] = 0.0;
  }
  const double n = static_cast<double>(nlon);
  buf_sp[0][0] = packed[0] * n;
  for (int m = 1; 2 * m < nlon; ++m) {
    const double a = packed[static_cast<std::size_t>(2 * m)];
    const double b = packed[static_cast<std::size_t>(2 * m + 1)];
    buf_sp[m][0] = 0.5 * n * a;
    buf_sp[m][1] = -0.5 * n * b;
  }
  fftw_execute_dft_c2r(plans->backward, buf_sp, buf_out);
  for (int i = 0; i < nlon; ++i) row[i] = buf_out[i] / n;
}

double Coef(const std::vector<double>& table, int nlat, int lat, int m, int n) {
  return table[(static_cast<std::size_t>(n) *
                    static_cast<std::size_t>(nlat - 1) +
                static_cast<std::size_t>(m)) *
                   static_cast<std::size_t>(nlat) +
               static_cast<std::size_t>(lat - 1)];
}

struct OwnedRect {
  int i0 = 3;
  int i1 = 2;
  int j0 = 1;
  int j1 = 0;
};

OwnedRect InteriorOf(const Grid& grid, int ntask_lon, int ntask_lat, int rlon,
                     int rlat) {
  const auto [lon0, lon1] = Distribute1d(1, grid.Nlonp4(), ntask_lon, rlon);
  const auto [lat0, lat1] = Distribute1d(1, grid.Nlat(), ntask_lat, rlat);
  OwnedRect rect;
  rect.i0 = std::max(3, lon0);
  rect.i1 = std::min(grid.Nlon() + 2, lon1);
  rect.j0 = lat0;
  rect.j1 = lat1;
  return rect;
}

std::vector<double> WithPeriodicColumn(std::span<const double> field, int nlon,
                                       int nlat) {
  std::vector<double> out(static_cast<std::size_t>(nlon + 1) *
                          static_cast<std::size_t>(nlat));
  for (int j = 0; j < nlat; ++j) {
    for (int i = 0; i < nlon; ++i) {
      out[static_cast<std::size_t>(i) +
          static_cast<std::size_t>(nlon + 1) * j] =
          field[static_cast<std::size_t>(i) +
                static_cast<std::size_t>(nlon) * j];
    }
    out[static_cast<std::size_t>(nlon) +
        static_cast<std::size_t>(nlon + 1) * j] =
        field[static_cast<std::size_t>(nlon) * j];
  }
  return out;
}

std::vector<double> Resample(const std::vector<double>& src_lon,
                             const std::vector<double>& src_lat,
                             std::span<const double> src,
                             const std::vector<double>& dst_lon,
                             const std::vector<double>& dst_lat) {
  std::vector<double> src_lon_p = src_lon;
  src_lon_p.push_back(src_lon.front() + 360.0);
  const std::vector<double> wrapped = WithPeriodicColumn(
      src, static_cast<int>(src_lon.size()), static_cast<int>(src_lat.size()));
  return Interp2d(dst_lon, dst_lat, src_lon_p, src_lat, wrapped);
}

int RectCount(const OwnedRect& rect) {
  if (rect.i1 < rect.i0 || rect.j1 < rect.j0) return 0;
  return (rect.i1 - rect.i0 + 1) * (rect.j1 - rect.j0 + 1);
}

void PackRect(const Surface& arg, const OwnedRect& rect, double* buffer) {
  std::size_t cursor = 0;
  for (int j = rect.j0; j <= rect.j1; ++j) {
    for (int i = rect.i0; i <= rect.i1; ++i) {
      buffer[cursor++] = arg(i, j);
    }
  }
}

void UnpackRect(Surface* out, const OwnedRect& rect, const double* buffer) {
  std::size_t cursor = 0;
  for (int j = rect.j0; j <= rect.j1; ++j) {
    for (int i = rect.i0; i <= rect.i1; ++i) {
      (*out)(i, j) = buffer[cursor++];
    }
  }
}

}  // namespace

std::expected<SpectralLaplacian, std::string> SpectralLaplacian::Create(
    HeliumCoefs coefs) {
  if (coefs.nlat < 2 || coefs.nlon != coefs.nlat * 2) {
    return std::unexpected("氦系数的 nlon 必须是 2*nlat");
  }
  if (static_cast<int>(coefs.pmn.size()) !=
          coefs.nlat * (coefs.nlat - 1) * coefs.nlat ||
      coefs.zmn.size() != coefs.pmn.size()) {
    return std::unexpected("氦系数 pmn/zmn 的长度与 nlat 不符");
  }
  SpectralLaplacian lap;
  lap.nlat_ = coefs.nlat;
  lap.nlon_ = coefs.nlon;
  lap.truncdeg_ = (coefs.nlat == 36 && coefs.nlon == 72) ? 4 : 8;
  lap.coefs_ = std::move(coefs);
  auto* plans = new FftwPlans();
  const int ncomplex = lap.nlon_ / 2 + 1;
  double* plan_in =
      static_cast<double*>(fftw_malloc(sizeof(double) * lap.nlon_));
  fftw_complex* plan_sp =
      static_cast<fftw_complex*>(fftw_malloc(sizeof(fftw_complex) * ncomplex));
  if (plan_in == nullptr || plan_sp == nullptr) {
    fftw_free(plan_in);
    fftw_free(plan_sp);
    delete plans;
    return std::unexpected("FFTW 行缓冲分配失败");
  }
  plans->forward =
      fftw_plan_dft_r2c_1d(lap.nlon_, plan_in, plan_sp, FFTW_ESTIMATE);
  plans->backward =
      fftw_plan_dft_c2r_1d(lap.nlon_, plan_sp, plan_in, FFTW_ESTIMATE);
  fftw_free(plan_in);
  fftw_free(plan_sp);
  if (plans->forward == nullptr || plans->backward == nullptr) {
    DestroyPlans(plans);
    return std::unexpected("FFTW 建不出这个经度长度的变换");
  }
  lap.plans_ = std::shared_ptr<void>(plans, DestroyPlans);
  return lap;
}

void SpectralLaplacian::Apply(const std::span<const double> arg,
                              const std::span<double> out) const {
  const std::size_t npoint =
      static_cast<std::size_t>(nlon_) * static_cast<std::size_t>(nlat_);
  if (arg.size() != npoint || out.size() != npoint) return;
  if (plans_ == nullptr) return;

  const auto* plans = static_cast<const FftwPlans*>(plans_.get());
  const int ncomplex = nlon_ / 2 + 1;
  struct FftScratch {
    int cap_lon = 0;
    double* buf_in = nullptr;
    fftw_complex* buf_sp = nullptr;
    double* buf_out = nullptr;
    ~FftScratch() {
      if (buf_in) fftw_free(buf_in);
      if (buf_sp) fftw_free(buf_sp);
      if (buf_out) fftw_free(buf_out);
    }
  };
  static thread_local FftScratch fsc;
  if (fsc.cap_lon < nlon_) {
    if (fsc.buf_in) fftw_free(fsc.buf_in);
    if (fsc.buf_sp) fftw_free(fsc.buf_sp);
    if (fsc.buf_out) fftw_free(fsc.buf_out);
    fsc.buf_in = static_cast<double*>(fftw_malloc(sizeof(double) * nlon_));
    fsc.buf_sp = static_cast<fftw_complex*>(
        fftw_malloc(sizeof(fftw_complex) * ncomplex));
    fsc.buf_out = static_cast<double*>(fftw_malloc(sizeof(double) * nlon_));
    fsc.cap_lon = (fsc.buf_in && fsc.buf_sp && fsc.buf_out) ? nlon_ : 0;
  }
  if (fsc.cap_lon < nlon_) return;
  double* buf_in = fsc.buf_in;
  fftw_complex* buf_sp = fsc.buf_sp;
  double* buf_out = fsc.buf_out;

  static thread_local std::vector<double> fx, packed, row, amn, bmn;
  fx.assign(static_cast<std::size_t>(nlon_) * nlat_, 0.0);
  packed.resize(static_cast<std::size_t>(nlon_));
  row.resize(static_cast<std::size_t>(nlon_));
  for (int lat = 1; lat <= nlat_; ++lat) {
    for (int i = 1; i <= nlon_; ++i) {
      row[static_cast<std::size_t>(i - 1)] =
          arg[static_cast<std::size_t>(i - 1) +
              static_cast<std::size_t>(nlon_) * (lat - 1)];
    }
    ForwardRow(plans, nlon_, row.data(), buf_in, buf_sp, &packed);
    for (int i = 0; i < nlon_; ++i) {
      fx[static_cast<std::size_t>(i) +
         static_cast<std::size_t>(nlon_) * (lat - 1)] =
          packed[static_cast<std::size_t>(i)];
    }
  }

  amn.assign(static_cast<std::size_t>(kNmax) * (kNmax + 1), 0.0);
  bmn.assign(amn.size(), 0.0);
  const auto at = [](std::vector<double>& table, int m, int n) -> double& {
    return table[static_cast<std::size_t>(m) +
                 static_cast<std::size_t>(kNmax) * n];
  };
  for (int degree = 0; degree <= truncdeg_; ++degree) {
    for (int lat = 1; lat <= nlat_; ++lat) {
      at(amn, 0, degree) += Coef(coefs_.zmn, nlat_, lat, 0, degree) *
                            fx[static_cast<std::size_t>(nlon_) * (lat - 1)];
    }
    for (int m = 1; m <= degree; ++m) {
      for (int lat = 1; lat <= nlat_; ++lat) {
        const double weight = Coef(coefs_.zmn, nlat_, lat, m, degree);
        const std::size_t row_off = static_cast<std::size_t>(nlon_) * (lat - 1);
        at(amn, m, degree) +=
            weight * fx[row_off + static_cast<std::size_t>(2 * m)];
        at(bmn, m, degree) +=
            weight * fx[row_off + static_cast<std::size_t>(2 * m + 1)];
      }
    }
  }

  std::fill(fx.begin(), fx.end(), 0.0);
  for (int degree = 0; degree <= truncdeg_; ++degree) {
    const double scale = -static_cast<double>(degree) * (degree + 1);
    for (int lat = 1; lat <= nlat_; ++lat) {
      fx[static_cast<std::size_t>(nlon_) * (lat - 1)] +=
          scale * at(amn, 0, degree) * Coef(coefs_.pmn, nlat_, lat, 0, degree);
    }
    for (int m = 1; m <= degree; ++m) {
      for (int lat = 1; lat <= nlat_; ++lat) {
        const std::size_t row_off = static_cast<std::size_t>(nlon_) * (lat - 1);
        fx[row_off + static_cast<std::size_t>(2 * m)] +=
            scale * at(amn, m, degree) *
            Coef(coefs_.pmn, nlat_, lat, m, degree);
        fx[row_off + static_cast<std::size_t>(2 * m + 1)] +=
            scale * at(bmn, m, degree) *
            Coef(coefs_.pmn, nlat_, lat, m, degree);
      }
    }
  }

  for (int lat = 1; lat <= nlat_; ++lat) {
    for (int i = 0; i < nlon_; ++i) {
      packed[static_cast<std::size_t>(i)] =
          fx[static_cast<std::size_t>(i) +
             static_cast<std::size_t>(nlon_) * (lat - 1)];
    }
    BackwardRow(plans, nlon_, packed.data(), buf_sp, buf_out, row.data());
    for (int i = 1; i <= nlon_; ++i) {
      out[static_cast<std::size_t>(i - 1) +
          static_cast<std::size_t>(nlon_) * (lat - 1)] =
          row[static_cast<std::size_t>(i - 1)];
    }
  }
}

void SpectralLaplacian::ApplyOnModel(const Grid& grid,
                                     const std::span<const double> model,
                                     const std::span<double> out) const {
  const int nlon = grid.Nlon();
  const int nlat = grid.Nlat();
  const std::size_t npoint =
      static_cast<std::size_t>(nlon) * static_cast<std::size_t>(nlat);
  if (model.size() != npoint || out.size() != npoint) return;
  if (nlon == nlon_ && nlat == nlat_) {
    Apply(model, out);
    return;
  }
  std::vector<double> src_lon(static_cast<std::size_t>(nlon));
  std::vector<double> src_lat(static_cast<std::size_t>(nlat));
  for (int i = 1; i <= nlon; ++i)
    src_lon[static_cast<std::size_t>(i - 1)] = grid.Glon(i);
  for (int j = 1; j <= nlat; ++j)
    src_lat[static_cast<std::size_t>(j - 1)] = grid.Glat(j);
  const std::vector<double> on_coef =
      Resample(src_lon, src_lat, model, coefs_.glon_deg, coefs_.glat_deg);
  std::vector<double> coef_out(on_coef.size(), 0.0);
  Apply(on_coef, coef_out);
  const std::vector<double> back =
      Resample(coefs_.glon_deg, coefs_.glat_deg, coef_out, src_lon, src_lat);
  std::copy(back.begin(), back.end(), out.begin());
}

void ApplyHeliumLaplacian(const SpectralLaplacian& lap, const Grid& grid,
                          const Domain& domain, const int ntask_lon,
                          const int ntask_lat, const Surface& arg,
                          Surface* out) {
  const int nlon = grid.Nlon();
  const int nlat = grid.Nlat();
  const OwnedRect mine = InteriorOf(grid, ntask_lon, ntask_lat,
                                    domain.RankLon(), domain.RankLat());
  const int mine_count = RectCount(mine);
  std::vector<double> pack(static_cast<std::size_t>(std::max(mine_count, 0)));
  if (mine_count > 0) PackRect(arg, mine, pack.data());

  int rank = 0;
  MPI_Comm_rank(ModelComm(), &rank);
  const int ntask = ntask_lon * ntask_lat;
  const std::size_t npoint =
      static_cast<std::size_t>(nlon) * static_cast<std::size_t>(nlat);

  if (rank == 0) {
    std::vector<double> global(npoint, 0.0);
    const auto place = [&](int rlon, int rlat, const double* buffer) {
      const OwnedRect rect = InteriorOf(grid, ntask_lon, ntask_lat, rlon, rlat);
      std::size_t cursor = 0;
      for (int j = rect.j0; j <= rect.j1; ++j) {
        for (int i = rect.i0; i <= rect.i1; ++i) {
          global[static_cast<std::size_t>(i - 3) +
                 static_cast<std::size_t>(nlon) * (j - 1)] = buffer[cursor++];
        }
      }
    };
    if (mine_count > 0) place(domain.RankLon(), domain.RankLat(), pack.data());

    const int npeer = ntask - 1;
    std::vector<MPI_Request> requests(
        static_cast<std::size_t>(std::max(npeer, 0)));
    std::vector<std::vector<double>> buffers(
        static_cast<std::size_t>(std::max(npeer, 0)));
    std::vector<std::pair<int, int>> peers;
    peers.reserve(static_cast<std::size_t>(std::max(npeer, 0)));
    if (npeer > 0) {
      int slot = 0;
      for (int rlat = 0; rlat < ntask_lat; ++rlat) {
        for (int rlon = 0; rlon < ntask_lon; ++rlon) {
          if (rlat == 0 && rlon == 0) continue;
          const OwnedRect rect =
              InteriorOf(grid, ntask_lon, ntask_lat, rlon, rlat);
          const int count = RectCount(rect);
          buffers[static_cast<std::size_t>(slot)].resize(
              static_cast<std::size_t>(count));
          MPI_Irecv(buffers[static_cast<std::size_t>(slot)].data(), count,
                    MPI_DOUBLE, rlat * ntask_lon + rlon, kGatherTag,
                    ModelComm(), &requests[static_cast<std::size_t>(slot)]);
          peers.emplace_back(rlon, rlat);
          ++slot;
        }
      }
      MPI_Waitall(npeer, requests.data(), MPI_STATUSES_IGNORE);
      for (int slot = 0; slot < npeer; ++slot) {
        const auto [rlon, rlat] = peers[static_cast<std::size_t>(slot)];
        if (RectCount(InteriorOf(grid, ntask_lon, ntask_lat, rlon, rlat)) > 0) {
          place(rlon, rlat, buffers[static_cast<std::size_t>(slot)].data());
        }
      }
    }

    std::vector<double> result(npoint, 0.0);
    lap.ApplyOnModel(grid, global, result);

    const auto take = [&](const OwnedRect& rect, double* buffer) {
      std::size_t cursor = 0;
      for (int j = rect.j0; j <= rect.j1; ++j) {
        for (int i = rect.i0; i <= rect.i1; ++i) {
          buffer[cursor++] = result[static_cast<std::size_t>(i - 3) +
                                    static_cast<std::size_t>(nlon) * (j - 1)];
        }
      }
    };
    if (mine_count > 0) {
      take(mine, pack.data());
      UnpackRect(out, mine, pack.data());
    }
    if (npeer > 0) {
      int slot = 0;
      for (const auto& [rlon, rlat] : peers) {
        const OwnedRect rect =
            InteriorOf(grid, ntask_lon, ntask_lat, rlon, rlat);
        const int count = RectCount(rect);
        auto& buffer = buffers[static_cast<std::size_t>(slot)];
        if (count > 0) take(rect, buffer.data());
        MPI_Isend(buffer.data(), count, MPI_DOUBLE, rlat * ntask_lon + rlon,
                  kScatterTag, ModelComm(),
                  &requests[static_cast<std::size_t>(slot)]);
        ++slot;
      }
      MPI_Waitall(npeer, requests.data(), MPI_STATUSES_IGNORE);
    }
    return;
  }

  MPI_Send(pack.data(), mine_count, MPI_DOUBLE, 0, kGatherTag, ModelComm());
  MPI_Recv(pack.data(), mine_count, MPI_DOUBLE, 0, kScatterTag, ModelComm(),
           MPI_STATUS_IGNORE);
  if (mine_count > 0) UnpackRect(out, mine, pack.data());
}

}  // namespace tiegcm
