// Standalone verification of 3D diagnostic halo exchange, corresponding to
// mp_bndlats_f3d + mp_bndlons_f3d (ExchangeHalo3d) and mp_polelats_f3d
// (ExchangePoleHalos3d) in mpi.F. The last two tests cover mp_periodic_f3d /
// mp_periodic_f2d (PeriodicLons3d/2d, two new call sites from oplus).
//
// Avoids comparing against an np=1 run: an np=1 global reference cannot run in
// this implementation -- FillHalos and ExchangeHalo3d both use MPI_COMM_WORLD,
// and FillPole contains collective calls like MPI_Comm_split, so a single rank
// cannot walk through it alone. Instead, an analytic field serves as the oracle:
// all (k,i,j) values are pairwise distinct, so every rank can compute the
// expected value at any global index in closed form without a second run.
//
// The two assertions have distinct roles that together cover all failure modes:
//   * Data movement correctness: fill the whole domain with analytic values;
//     after exchange, every position must still hold the value for its own
//     global index. Wrong objects, slot orders, or row/col ranges move a
//     value from a different global index, which is guaranteed to be caught
//     since analytic values are distinct. This also covers the four corners.
//   * Boundary guards: fill interior with analytic values and halos with
//     poison; non-corner halo positions must either be filled by a neighbor's
//     interior value or remain poisoned under Fortran's guards (polar edges
//     lat0==1/lat1==nlat, east/west edges lon0==1/lon1==nlonp4).
//
// Corners are excluded from the second assertion because corners are written by
// the longitude exchange reading from a neighbor's latitude halo row; when that
// row falls on the neighbor's own guard (e.g. adjacent tasks both at lat0==1),
// an unfilled value is copied. Fortran behaves identically -- hdif1 computes
// locally up to lat1+1 and relies on these two exchanges to fill the outermost
// ring, leaving unreachable positions untouched. Corner validity can therefore
// only be verified inside the real pipeline; see multi-process comparison in
// test_temperature.
#include <gtest/gtest.h>
#include <mpi.h>

#include <cmath>
#include <optional>
#include <utility>
#include <vector>

#include "diag_halo.h"
#include "domain.h"
#include "field.h"
#include "grid.h"
#include "test_data.h"

namespace {

constexpr double kPoison = -7.777e11;

// Uniquely determined for every global (k,i,j), pairwise distinct.
double Analytic(int k, int i, int j) {
  return 1.0 + 1.7 * k + 0.013 * i + 0.41 * j;
}

class DiagHaloTest : public ::testing::Test {
 protected:
  void SetUp() override {
    MPI_Comm_size(MPI_COMM_WORLD, &size_);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    auto decomposed = tiegcm::testing::Decompose(size_, rank_);
    ASSERT_TRUE(decomposed.has_value());
    decomposition_ = *decomposed;

    auto grid = tiegcm::testing::LoadOneDayGrid();
    ASSERT_TRUE(grid.has_value()) << grid.error();
    auto domain = tiegcm::Domain::Create(
        *grid, decomposition_.ntask_lon, decomposition_.ntask_lat,
        decomposition_.rank_lon, decomposition_.rank_lat);
    ASSERT_TRUE(domain.has_value()) << domain.error();
    grid_ = *grid;
    domain_ = *domain;
  }

  // Same extents as ThermalWorkspace volumes: (1:nlevp1, lon0-2:lon1+2,
  // lat0-2:lat1+2).
  [[nodiscard]] tiegcm::Field<3> MakeField() const {
    return tiegcm::Field<3>({1, Lon0() - 2, Lat0() - 2},
                            {grid_.Nlevp1(), Lon1() + 2, Lat1() + 2});
  }

  // When everywhere is true, fills the entire block (including halos) with analytic values.
  void Fill(tiegcm::Field<3>* field, bool everywhere) const {
    for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
      for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
        const bool inside = everywhere || IsInterior(i, j);
        for (int k = 1; k <= grid_.Nlevp1(); ++k) {
          (*field)(k, i, j) = inside ? Analytic(k, i, j) : kPoison;
        }
      }
    }
  }

  [[nodiscard]] bool IsInterior(int i, int j) const {
    return i >= Lon0() && i <= Lon1() && j >= Lat0() && j <= Lat1();
  }

  // Non-corner positions handled by latitude exchange: halo rows x interior longitudes.
  [[nodiscard]] bool IsRowHalo(int i, int j) const {
    const bool row = j == Lat0() - 2 || j == Lat0() - 1 || j == Lat1() + 1 ||
                     j == Lat1() + 2;
    return row && i >= Lon0() && i <= Lon1();
  }

  // Non-corner positions handled by longitude exchange: halo columns x interior latitudes.
  [[nodiscard]] bool IsColumnHalo(int i, int j) const {
    const bool col = i == Lon0() - 2 || i == Lon0() - 1 || i == Lon1() + 1 ||
                     i == Lon1() + 2;
    return col && j >= Lat0() && j <= Lat1();
  }

  // Positions among the two categories above blocked by Fortran guards, which must not be written.
  [[nodiscard]] bool IsGuarded(int i, int j) const {
    if (IsRowHalo(i, j)) {
      return j <= Lat0() - 1 ? Lat0() == 1 : Lat1() == grid_.Nlat();
    }
    if (IsColumnHalo(i, j)) {
      return i <= Lon0() - 1 ? Lon0() == 1 : Lon1() == grid_.Nlonp4();
    }
    return true;
  }

  // ---- ExchangePoleHalos3d ----
  // Only the two rows bordering the geographic poles have work to do (mpi.F:2321).
  [[nodiscard]] bool SouthEdge() const { return decomposition_.rank_lat == 0; }
  [[nodiscard]] bool NorthEdge() const {
    return decomposition_.rank_lat + 1 == decomposition_.ntask_lat;
  }

  // Closed-form oracle for cross-pole fill: if (i,j) is in the outermost two
  // rings filled by this task, returns the source (lon, lat). j=0<-1, j=-1<-2,
  // j=nlat+1<-nlat, j=nlat+2<-nlat-1, always taking the opposite longitude.
  // Writes only interior longitudes, so corners (halo cols x pole rows) are
  // excluded -- Fortran's irecvfm range is restricted to lon0:lon1, as noted
  // at dynamics.F:316-318.
  [[nodiscard]] std::optional<std::pair<int, int>> PoleSource(int i,
                                                              int j) const {
    const int nlat = grid_.Nlat();
    if (i < Lon0() || i > Lon1()) {
      return std::nullopt;
    }
    int source_j = 0;
    if (SouthEdge() && (j == 0 || j == -1)) {
      source_j = 1 - j;
    } else if (NorthEdge() && (j == nlat + 1 || j == nlat + 2)) {
      source_j = 2 * nlat + 1 - j;
    } else {
      return std::nullopt;
    }
    return std::make_pair(tiegcm::OppositeLongitude(i, grid_.Nlonp4()),
                          source_j);
  }

  [[nodiscard]] double ExpectedAfterPoles(int k, int i, int j) const {
    if (auto source = PoleSource(i, j); source.has_value()) {
      return Analytic(k, source->first, source->second);
    }
    return Analytic(k, i, j);
  }

  [[nodiscard]] int size() const { return size_; }
  [[nodiscard]] const tiegcm::Grid& grid() const { return grid_; }
  [[nodiscard]] int Lon0() const { return domain_->Lon0(); }
  [[nodiscard]] int Lon1() const { return domain_->Lon1(); }
  [[nodiscard]] int Lat0() const { return domain_->Lat0(); }
  [[nodiscard]] int Lat1() const { return domain_->Lat1(); }

  void Exchange(std::initializer_list<tiegcm::Field<3>*> fields) const {
    tiegcm::ExchangeHalo3d(grid_, *domain_, decomposition_.ntask_lon,
                           decomposition_.ntask_lat, fields);
  }

  void ExchangePoles(std::initializer_list<tiegcm::Field<3>*> fields) const {
    tiegcm::ExchangePoleHalos3d(grid_, *domain_, decomposition_.ntask_lon,
                                decomposition_.ntask_lat, fields);
  }

  // np=1 mapping for mp_periodic_f3d (mpi.F:2940-2947): dest cols 1, 2 take
  // nlon+1, nlon+2; dest cols nlonp4-1, nlonp4 take 3, 4. When np>1 data comes
  // from the opposite edge task, yet every rank can compute the expected value
  // from the analytic field in closed form, so both process counts share one expectation.
  [[nodiscard]] static int PeriodicSourceLon(int i, int nlon, int nlonp4) {
    if (i == 1) {
      return nlon + 1;
    }
    if (i == 2) {
      return nlon + 2;
    }
    if (i == nlonp4 - 1) {
      return 3;
    }
    if (i == nlonp4) {
      return 4;
    }
    return i;
  }

  void Periodic3d(tiegcm::Field<3>* field, int lat0, int lat1) const {
    tiegcm::PeriodicLons3d(grid_, *domain_, decomposition_.ntask_lon, 1,
                           grid_.Nlevp1(), lat0, lat1, field);
  }

  void Periodic2d(tiegcm::Surface* surface, int lat0, int lat1) const {
    tiegcm::PeriodicLons2d(grid_, *domain_, decomposition_.ntask_lon, lat0,
                           lat1, surface);
  }

 private:
  int size_ = 1;
  int rank_ = 0;
  tiegcm::testing::MpiDecomposition decomposition_{};
  tiegcm::Grid grid_;
  std::optional<tiegcm::Domain> domain_;
};

// Data movement correctness: full-domain analytic values must remain bit-exact
// after exchange. Any offset in object, slot, or range brings in an analytic
// value from a different global index, and analytic values are pairwise distinct.
TEST_F(DiagHaloTest, ExchangeIsExactNoOpOnConsistentField) {
  tiegcm::Field<3> field = MakeField();
  Fill(&field, /*everywhere=*/true);

  Exchange({&field});

  for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
    for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        ASSERT_EQ(field(k, i, j), Analytic(k, i, j))
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
}

// Boundary guards: non-corner halos are either filled by neighbor interior values
// or kept poisoned per guards. Under single process all branches are blocked by
// guards, so this test naturally degenerates to "nothing written".
TEST_F(DiagHaloTest, HaloIsWrittenExceptWhereGuarded) {
  tiegcm::Field<3> field = MakeField();
  Fill(&field, /*everywhere=*/false);

  Exchange({&field});

  int written = 0;
  int guarded = 0;
  for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
    for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
      const bool corner =
          !IsInterior(i, j) && !IsRowHalo(i, j) && !IsColumnHalo(i, j);
      if (corner) {
        continue;  // corners are verified by the previous test; see file header
      }
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        if (IsInterior(i, j)) {
          ASSERT_EQ(field(k, i, j), Analytic(k, i, j))
              << "内部格点被交换改写 @(k,i,j)=" << k << ',' << i << ',' << j;
        } else if (IsGuarded(i, j)) {
          ASSERT_EQ(field(k, i, j), kPoison)
              << "守卫位置 @(i,j)=" << i << ',' << j
              << " 被越界写入（极地或东西端应跳过）";
          ++guarded;
        } else {
          ASSERT_NE(field(k, i, j), kPoison)
              << "晕区 @(i,j)=" << i << ',' << j
              << " 没被写入（对象、槽位次序或行列范围错了）";
          ASSERT_EQ(field(k, i, j), Analytic(k, i, j))
              << "晕区 @(i,j)=" << i << ',' << j << " 值不对";
          ++written;
        }
      }
    }
  }
  if (size() == 1) {
    EXPECT_EQ(written, 0) << "单进程下交换不应写任何东西";
  } else {
    EXPECT_GT(written, 0) << "一次都没写进晕区，交换可能是整个空操作";
  }
  if (size() == 1 || Lat0() == 1 || Lat1() == grid().Nlat() || Lon0() == 1 ||
      Lon1() == grid().Nlonp4()) {
    EXPECT_GT(guarded, 0) << "本任务在全局边缘，但守卫分支没有被执行";
  }
}

// Batch exchange of multiple fields (Fortran nf=6, corresponding to the six
// kld* fields in hdif_bndlatlons): each field must receive its own neighbor
// values without cross-field mixing.
TEST_F(DiagHaloTest, ExchangeHandlesSeveralFieldsAtOnce) {
  constexpr int kFields = 6;
  std::vector<tiegcm::Field<3>> storage;
  for (int n = 0; n < kFields; ++n) {
    storage.push_back(MakeField());
    // Distinct constant offset per field so any slot mix-up is caught.
    for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
      for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
        for (int k = 1; k <= grid().Nlevp1(); ++k) {
          storage.back()(k, i, j) = Analytic(k, i, j) + 1000.0 * n;
        }
      }
    }
  }

  Exchange({&storage[0], &storage[1], &storage[2], &storage[3], &storage[4],
            &storage[5]});

  for (int n = 0; n < kFields; ++n) {
    const tiegcm::Field<3>& field = storage[static_cast<std::size_t>(n)];
    for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
      for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
        for (int k = 1; k <= grid().Nlevp1(); ++k) {
          ASSERT_EQ(field(k, i, j), Analytic(k, i, j) + 1000.0 * n)
              << "field " << n << " @(k,i,j)=" << k << ',' << i << ',' << j;
        }
      }
    }
  }
}

// ExchangePoleHalos3d (mpi.F:2278 mp_polelats_f3d).
//
// Closed-form oracle without reference files: pole halo (i,0) must equal the
// value at the opposite longitude on j=1. The analytic function depends only on
// global indices, so np=1 and np=16 run the exact same assertion -- "parallel
// consistency" is pinned directly here rather than by comparing two runs.
TEST_F(DiagHaloTest, PoleRowsTakeTheOppositeLongitude) {
  tiegcm::Field<3> field = MakeField();
  Fill(&field, /*everywhere=*/true);

  ExchangePoles({&field});

  int pole_points = 0;
  for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
    for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
      const bool is_pole_row = PoleSource(i, j).has_value();
      if (is_pole_row) {
        ++pole_points;
      }
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        ASSERT_EQ(field(k, i, j), ExpectedAfterPoles(k, i, j))
            << "@(k,i,j)=" << k << ',' << i << ',' << j << " "
            << (is_pole_row ? "是极点晕区，应取对面经度的值"
                            : "不该被极点交换改写");
      }
    }
  }
  // Under single process, this task sits on both polar edges and fills all four
  // rows. Serial Fortran only fills the two north-pole rows (both branches at
  // mpi.F:2438 and 2500 hit mytidj==0==ntaskj-1, while the serial mk_polelat
  // branch at 2312-2319 is commented out); this implementation intentionally
  // completes the south pole to match FillHalos for prognostic fields, making
  // np=1 comparable to np=16.
  if (SouthEdge() || NorthEdge()) {
    EXPECT_GT(pole_points, 0) << "本任务在纬度带边缘，却没有极点行被填";
  } else {
    EXPECT_EQ(pole_points, 0) << "本任务不在纬度带边缘，不该有极点行";
  }
}

// Guards and range: only tasks on the latitude band edges act, and only
// interior longitudes are written. Corners therefore stay untouched -- Fortran's
// irecvfm interval lies on lon0:lon1 (dynamics.F:316-318 explicitly states
// neither polelats nor bndlats/bndlons defines "outside corners").
TEST_F(DiagHaloTest, PoleExchangeOnlyTouchesLatitudeEdges) {
  tiegcm::Field<3> field = MakeField();
  Fill(&field, /*everywhere=*/false);

  ExchangePoles({&field});

  int written = 0;
  for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
    for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
      const bool is_pole_row = PoleSource(i, j).has_value();
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        if (is_pole_row) {
          ASSERT_NE(field(k, i, j), kPoison)
              << "极点晕区 @(i,j)=" << i << ',' << j << " 没被写入";
          ASSERT_EQ(field(k, i, j), ExpectedAfterPoles(k, i, j))
              << "极点晕区 @(i,j)=" << i << ',' << j << " 值不对";
          ++written;
        } else {
          const double want = IsInterior(i, j) ? Analytic(k, i, j) : kPoison;
          ASSERT_EQ(field(k, i, j), want)
              << "@(i,j)=" << i << ',' << j
              << " 被极点交换改写（内部格点、角点与邻居晕区都不该动）";
        }
      }
    }
  }
  if (SouthEdge() || NorthEdge()) {
    EXPECT_GT(written, 0) << "一次都没写进极点行，交换可能是整个空操作";
  } else {
    EXPECT_EQ(written, 0)
        << "不在纬度带边缘的任务写了东西（mpi.F:2321 的守卫）";
  }
}

// Batch exchange of multiple fields: oplus.F:136/430/838 passes tmpf3d with
// nf=2; fields must stay separate, as field-order mix-up would write field A's
// values into field B's pole rows.
TEST_F(DiagHaloTest, PoleExchangeHandlesSeveralFieldsAtOnce) {
  constexpr int kFields = 2;
  std::vector<tiegcm::Field<3>> storage;
  for (int n = 0; n < kFields; ++n) {
    storage.push_back(MakeField());
    for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
      for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
        for (int k = 1; k <= grid().Nlevp1(); ++k) {
          // Fill with own analytic values: pole rows initially hold "this lon,
          // this lat" values, distinct from the opposite longitude, so a total
          // no-op is also caught. The offset catches cross-field mix-ups.
          storage.back()(k, i, j) = Analytic(k, i, j) + 1000.0 * n;
        }
      }
    }
  }

  ExchangePoles({&storage[0], &storage[1]});

  for (int n = 0; n < kFields; ++n) {
    const tiegcm::Field<3>& field = storage[static_cast<std::size_t>(n)];
    for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
      for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
        for (int k = 1; k <= grid().Nlevp1(); ++k) {
          ASSERT_EQ(field(k, i, j), ExpectedAfterPoles(k, i, j) + 1000.0 * n)
              << "field " << n << " @(k,i,j)=" << k << ',' << i << ',' << j;
        }
      }
    }
  }
}

// mp_periodic_f3d (used by opout at oplus.F:933 to fill the four periodic
// columns after solving). Full-domain analytic fill lets one assertion verify
// all three properties: "dest cols get opposite interior cols", "other cols
// untouched", and "lat halo rows untouched", since analytic values are pairwise
// distinct and any miswrite leaves a value from another global index. Poison is
// intentionally omitted here -- v1 used poison, which turned "out-of-bounds
// write into halo row" into "copying poison over poison", masking that mutant
// (lesson recorded in doc 20, sec 6.12).
TEST_F(DiagHaloTest, PeriodicLons3dFillsWrapColumnsOnly) {
  auto field = MakeField();
  Fill(&field, /*everywhere=*/true);
  const int nlon = grid().Nlon();
  const int nlonp4 = grid().Nlonp4();

  Periodic3d(&field, Lat0(), Lat1());

  for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
    for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
      const bool requested_row = j >= Lat0() && j <= Lat1();
      const bool owned_column = i >= Lon0() && i <= Lon1();
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        const double want =
            requested_row && owned_column
                ? Analytic(k, PeriodicSourceLon(i, nlon, nlonp4), j)
                : Analytic(k, i, j);
        ASSERT_EQ(field(k, i, j), want)
            << "周期填充 @(k,i,j)=" << k << ',' << i << ',' << j
            << (requested_row ? "（请求纬度段内）" : "（纬度晕区行，不该被碰）");
      }
    }
  }
}

// mp_periodic_f2d (used by dvb, oplus.F:324). Surface has no halos, so
// "no out-of-bounds writes" is tested by the **requested latitude range**:
// only pass the first three rows, and subsequent rows must retain original values.
TEST_F(DiagHaloTest, PeriodicLons2dStaysInsideTheRequestedLats) {
  const int nlon = grid().Nlon();
  const int nlonp4 = grid().Nlonp4();
  auto value = [](int i, int j) { return 1.0 + 0.013 * i + 0.41 * j; };

  tiegcm::Surface surface(Lon0(), Lon1(), Lat0(), Lat1());
  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = Lon0(); i <= Lon1(); ++i) {
      surface(i, j) = value(i, j);
    }
  }
  const int lat_first = Lat0();
  const int lat_last = Lat0() + 2 <= Lat1() ? Lat0() + 2 : Lat1();

  Periodic2d(&surface, lat_first, lat_last);

  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = Lon0(); i <= Lon1(); ++i) {
      const bool requested = j >= lat_first && j <= lat_last;
      const double want = requested
                              ? value(PeriodicSourceLon(i, nlon, nlonp4), j)
                              : value(i, j);
      ASSERT_EQ(surface(i, j), want)
          << "二维周期填充 @(i,j)=" << i << ',' << j
          << (requested ? "（请求范围内）" : "（请求范围外，不该被碰）");
    }
  }
}

}  // namespace
