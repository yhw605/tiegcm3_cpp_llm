// Standalone verification of GatherLons3d / ScatterLons3d, corresponding to
// mp_gatherlons_f3d (mpi.F:2554) and mp_scatterlons_f3d (mpi.F:2666).
//
// Uses the same analytic-field oracle approach as test_diag_halo: every (k,i,j)
// value is distinct, and each rank can compute the expected value for any global
// index in closed form, so any mismatch in destination, packing order, or segment
// bounds pulls in values from another index and is caught.
//
// Both functions are no-ops under np=1 (the full longitude circle is already local),
// so running under np=16 is required to test them—see MPI_NP 16 in tests/CMakeLists.txt.
#include <gtest/gtest.h>
#include <mpi.h>

#include <optional>

#include "domain.h"
#include "field.h"
#include "global_lons.h"
#include "grid.h"
#include "test_data.h"

namespace {

constexpr double kPoison = -7.777e11;

// Uniquely determined by global (k,i,j), with all values pairwise distinct.
double Analytic(int k, int i, int j) {
  return 1.0 + 1.7 * k + 0.013 * i + 0.41 * j;
}

// Offset by a constant to distinguish "scatter actually moved new values" from "left untouched in place".
double Analytic2(int k, int i, int j) { return Analytic(k, i, j) + 5.0e5; }

class GlobalLonsTest : public ::testing::Test {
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

  // Same range as fkij in filter_w/filter_uv: full longitude circle, interior latitudes without halos.
  [[nodiscard]] tiegcm::Field<3> MakeField() const {
    return tiegcm::Field<3>({1, 1, Lat0()},
                            {grid_.Nlevp1(), grid_.Nlonp4(), Lat1()});
  }

  // Fill only this task's owned longitude slice; poison the rest.
  void FillOwned(tiegcm::Field<3>* field) const {
    for (int j = Lat0(); j <= Lat1(); ++j) {
      for (int i = 1; i <= grid_.Nlonp4(); ++i) {
        const bool mine = i >= Lon0() && i <= Lon1();
        for (int k = 1; k <= grid_.Nlevp1(); ++k) {
          (*field)(k, i, j) = mine ? Analytic(k, i, j) : kPoison;
        }
      }
    }
  }

  void Gather(tiegcm::Field<3>* field) const {
    tiegcm::GatherLons3d(grid_, *domain_, decomposition_.ntask_lon, 1,
                         grid_.Nlevp1(), field);
  }
  void Scatter(tiegcm::Field<3>* field) const {
    tiegcm::ScatterLons3d(grid_, *domain_, decomposition_.ntask_lon, 1,
                          grid_.Nlevp1(), field);
  }

  [[nodiscard]] int size() const { return size_; }
  [[nodiscard]] const tiegcm::Grid& grid() const { return grid_; }
  [[nodiscard]] const tiegcm::Domain& domain() const { return *domain_; }
  [[nodiscard]] bool IsLeftmost() const { return domain_->RankLon() == 0; }
  [[nodiscard]] int NtaskLon() const { return decomposition_.ntask_lon; }
  [[nodiscard]] int Lon0() const { return domain_->Lon0(); }
  [[nodiscard]] int Lon1() const { return domain_->Lon1(); }
  [[nodiscard]] int Lat0() const { return domain_->Lat0(); }
  [[nodiscard]] int Lat1() const { return domain_->Lat1(); }

 private:
  int size_ = 1;
  int rank_ = 0;
  tiegcm::testing::MpiDecomposition decomposition_{};
  tiegcm::Grid grid_;
  std::optional<tiegcm::Domain> domain_;
};

// After gather: the leftmost task receives the full circle with each entry holding
// its own global index's value; other tasks' fields are untouched (poison stays
// poison, owned slice keeps its original values).
TEST_F(GlobalLonsTest, GatherFillsWholeCircleOnLeftmostTaskOnly) {
  tiegcm::Field<3> field = MakeField();
  FillOwned(&field);

  Gather(&field);

  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = 1; i <= grid().Nlonp4(); ++i) {
      const bool mine = i >= Lon0() && i <= Lon1();
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        if (IsLeftmost() || mine) {
          ASSERT_EQ(field(k, i, j), Analytic(k, i, j))
              << "@(k,i,j)=" << k << ',' << i << ',' << j
              << " leftmost=" << IsLeftmost();
        } else {
          ASSERT_EQ(field(k, i, j), kPoison)
              << "非最左任务不该被收集写动 @(k,i,j)=" << k << ',' << i << ','
              << j;
        }
      }
    }
  }
}

// After scatter: each task receives the new values written by the leftmost task on
// its owned slice. Overwrite the full circle with Analytic2 before scattering so
// any "did not actually move" bug is exposed by leftover kPoison or Analytic values.
TEST_F(GlobalLonsTest, ScatterDeliversTheLeftmostTasksValues) {
  tiegcm::Field<3> field = MakeField();
  FillOwned(&field);

  Gather(&field);
  if (IsLeftmost()) {
    for (int j = Lat0(); j <= Lat1(); ++j) {
      for (int i = 1; i <= grid().Nlonp4(); ++i) {
        for (int k = 1; k <= grid().Nlevp1(); ++k) {
          field(k, i, j) = Analytic2(k, i, j);
        }
      }
    }
  }
  Scatter(&field);

  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = Lon0(); i <= Lon1(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        // Leftmost task skips communication and keeps Analytic2 on its slice; others receive from it.
        ASSERT_EQ(field(k, i, j), Analytic2(k, i, j))
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
}

// An unedited round trip must restore this task's slice bit-for-bit. Catches
// asymmetric pack/unpack ordering bugs (e.g., packing in (k,i,j) on gather and
// unpacking in (k,j,i) on scatter).
TEST_F(GlobalLonsTest, RoundTripWithoutEditingIsIdentity) {
  tiegcm::Field<3> field = MakeField();
  FillOwned(&field);

  Gather(&field);
  Scatter(&field);

  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = Lon0(); i <= Lon1(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        ASSERT_EQ(field(k, i, j), Analytic(k, i, j))
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
}

// First test of the lat-chunk pair: after gather, this rank holds the correct
// full-circle values (Analytic) on [full circle columns x own latitude chunk],
// while entries outside the chunk stay as passed in (own columns = Analytic,
// other columns = poison). Catches asymmetry in send/recv counts and displs.
TEST_F(GlobalLonsTest, LatChunkGatherDeliversWholeCircleForOwnChunk) {
  tiegcm::Field<3> field = MakeField();
  FillOwned(&field);

  const auto [sub0, sub1] = tiegcm::GatherLonsToLatChunks(
      grid(), domain(), NtaskLon(), 1, grid().Nlevp1(), &field);

  for (int j = Lat0(); j <= Lat1(); ++j) {
    const bool in_chunk = (j >= sub0 && j <= sub1);
    for (int i = 1; i <= grid().Nlonp4(); ++i) {
      const bool mine = (i >= Lon0() && i <= Lon1());
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        const double want =
            in_chunk || mine ? Analytic(k, i, j) : static_cast<double>(kPoison);
        ASSERT_EQ(field(k, i, j), want)
            << "@(k,i,j)=" << k << ',' << i << ',' << j << " chunk=[" << sub0
            << ',' << sub1 << ']';
      }
    }
  }
}

// Second test of the lat-chunk pair: overwrite [own chunk x full circle] with
// Analytic2 (simulating filter writeback); after scatter, every rank's
// [own columns x all latitudes] must equal Analytic2. Catches reverse-direction
// slice bounds and packing order bugs (any misindexed cell leaves Analytic or poison).
TEST_F(GlobalLonsTest, LatChunkRoundTripDeliversEditedValues) {
  tiegcm::Field<3> field = MakeField();
  FillOwned(&field);

  const auto [sub0, sub1] = tiegcm::GatherLonsToLatChunks(
      grid(), domain(), NtaskLon(), 1, grid().Nlevp1(), &field);
  for (int j = sub0; j <= sub1; ++j) {
    for (int i = 1; i <= grid().Nlonp4(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        field(k, i, j) = Analytic2(k, i, j);
      }
    }
  }
  tiegcm::ScatterLonsFromLatChunks(grid(), domain(), NtaskLon(), 1,
                                   grid().Nlevp1(), &field);

  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = Lon0(); i <= Lon1(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        ASSERT_EQ(field(k, i, j), Analytic2(k, i, j))
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
}

// Single rank: both functions must be no-ops, leaving even this task's own slice untouched.
TEST_F(GlobalLonsTest, SingleProcessIsNoOp) {
  if (size() != 1) {
    GTEST_SKIP() << "只在 np=1 下有意义";
  }
  tiegcm::Field<3> field = MakeField();
  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = 1; i <= grid().Nlonp4(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        field(k, i, j) = kPoison;
      }
    }
  }
  Gather(&field);
  Scatter(&field);
  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = 1; i <= grid().Nlonp4(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        ASSERT_EQ(field(k, i, j), kPoison)
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
}

// Under np=1, the lat-chunk pair is also a no-op and the returned chunk covers all interior latitudes.
TEST_F(GlobalLonsTest, LatChunksSingleProcessIsNoOp) {
  if (size() != 1) {
    GTEST_SKIP() << "只在 np=1 下有意义";
  }
  tiegcm::Field<3> field = MakeField();
  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = 1; i <= grid().Nlonp4(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        field(k, i, j) = kPoison;
      }
    }
  }
  const auto [sub0, sub1] = tiegcm::GatherLonsToLatChunks(
      grid(), domain(), NtaskLon(), 1, grid().Nlevp1(), &field);
  EXPECT_EQ(sub0, Lat0());
  EXPECT_EQ(sub1, Lat1());
  tiegcm::ScatterLonsFromLatChunks(grid(), domain(), NtaskLon(), 1,
                                   grid().Nlevp1(), &field);
  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = 1; i <= grid().Nlonp4(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        ASSERT_EQ(field(k, i, j), kPoison)
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
}

}  // namespace
