#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "constants.h"
#include "grid.h"
#include "state.h"
#include "wind.h"
#include "workspace.h"

namespace {

tiegcm::Grid CoarseGrid() {
  tiegcm::GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = -7;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto grid = tiegcm::Grid::FromSpec(spec);
  if (!grid) {
    throw std::runtime_error(grid.error());
  }
  return *grid;
}

TEST(PressureGradient, LinearLongitudeHasConstantZonalSlope) {
  const tiegcm::Grid grid = CoarseGrid();
  const tiegcm::DerivedConstants constants(grid, 60, 0);
  tiegcm::State state(grid);
  const int level = state.itp;
  const int lat0 = -1;
  const int lat1 = grid.Nlat() + 2;
  const int lon0 = 1;
  const int lon1 = grid.Nlonp4();
  for (int j = lat0; j <= lat1; ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = 1; k <= grid.Nlevp1(); ++k) {
        state.tn(k, i, j, level) = 250;
        state.tn(k, i, j, state.itc) = 250;
        state.tn_nm(k, i, j, level) = 250;
        state.mbar(k, i, j, level) = 28;
        state.z(k, i, j, level) = 1.0e7 + i;
      }
    }
  }
  const int nlev = grid.Nlevp1();
  const int nlon = grid.Nlonp4();
  const int nlon_model = grid.Nlon();
  const int nlat = grid.Nlat();
  std::vector<double> zl(static_cast<std::size_t>(nlev * nlon * nlat));
  std::vector<double> zp(zl.size());
  tiegcm::PressureGradient(constants, state, level, state.itc, 1, nlev, 1, nlon,
                           1, nlat, nlon, zl.data(), zp.data());
  const int lat = 10;
  const int i = 20;
  const int k = 3;
  const int at = (k - 1) + nlev * ((i - 1) + nlon * (lat - 1));
  const double expected =
      constants.Grav() * constants.Racs(lat) / constants.Dlamda();
  EXPECT_NEAR(zl[static_cast<std::size_t>(at)], expected,
              std::abs(expected) * 1e-12);
  EXPECT_NEAR(zp[static_cast<std::size_t>(at)], 0.0, 1e-8);
}

// Periodic overwrite in glp (duv.F:647-649): periodic columns of ztmp must be
// replaced with copies of interior columns even when ntask_lon==1. dt's tridiagonal
// solve does not write periodic columns, so tn_upd periodic columns remain 0 on the
// first step; omitting this causes >1e4 cm/s wind errors on the first/last four
// longitude columns (measured 2026-10-17: UN 14841.9 -> 0.0046).
TEST(PressureGradient, PeriodicColumnsAreOverwrittenEvenOnOneTask) {
  const tiegcm::Grid grid = CoarseGrid();
  const tiegcm::DerivedConstants constants(grid, 60, 0);
  tiegcm::State poisoned(grid);
  tiegcm::State manual(grid);
  const int level = poisoned.itp;
  const int nlev = grid.Nlevp1();
  const int nlon = grid.Nlonp4();
  const int nlon_model = grid.Nlon();
  const int nlat = grid.Nlat();
  auto fill = [&](tiegcm::State& state) {
    for (int j = -1; j <= nlat + 2; ++j) {
      for (int i = -1; i <= nlon + 2; ++i) {
        for (int k = 1; k <= nlev; ++k) {
          state.tn(k, i, j, level) = 250;
          state.tn_nm(k, i, j, level) = 250;
          state.mbar(k, i, j, level) = 28;
          state.z(k, i, j, level) = 1.0e7;
          state.tn(k, i, j, state.itc) = 250.0 + 0.01 * i + 0.001 * k;
        }
      }
    }
  };
  fill(poisoned);
  fill(manual);
  // poisoned: periodic columns hold arbitrary values; manual: exact copies of interior columns.
  for (int j = -1; j <= nlat + 2; ++j) {
    for (int k = 1; k <= nlev; ++k) {
      poisoned.tn(k, 1, j, poisoned.itc) = -12345;
      poisoned.tn(k, 2, j, poisoned.itc) = -12345;
      poisoned.tn(k, nlon_model + 3, j, poisoned.itc) = -12345;
      poisoned.tn(k, nlon_model + 4, j, poisoned.itc) = -12345;
      manual.tn(k, 1, j, manual.itc) =
          manual.tn(k, nlon_model + 1, j, manual.itc);
      manual.tn(k, 2, j, manual.itc) =
          manual.tn(k, nlon_model + 2, j, manual.itc);
      manual.tn(k, nlon_model + 3, j, manual.itc) =
          manual.tn(k, 3, j, manual.itc);
      manual.tn(k, nlon_model + 4, j, manual.itc) =
          manual.tn(k, 4, j, manual.itc);
    }
  }
  bool called = false;
  const tiegcm::ZtmpHaloExchanger periodic = [&](tiegcm::Field<3>* ztmp) {
    called = true;
    for (int j = 1; j <= nlat; ++j) {
      for (int k = 1; k <= nlev; ++k) {
        (*ztmp)(k, 1, j) = (*ztmp)(k, nlon_model + 1, j);
        (*ztmp)(k, 2, j) = (*ztmp)(k, nlon_model + 2, j);
        (*ztmp)(k, nlon_model + 3, j) = (*ztmp)(k, 3, j);
        (*ztmp)(k, nlon_model + 4, j) = (*ztmp)(k, 4, j);
      }
    }
  };
  std::vector<double> zl_poison(static_cast<std::size_t>(nlev * nlon * nlat));
  std::vector<double> zp_poison(zl_poison.size());
  std::vector<double> zl_manual(zl_poison.size());
  std::vector<double> zp_manual(zl_poison.size());
  tiegcm::PressureGradient(constants, poisoned, level, poisoned.itc, 1, nlev, 1,
                           nlon, 1, nlat, nlon, zl_poison.data(),
                           zp_poison.data(), periodic);
  tiegcm::PressureGradient(constants, manual, level, manual.itc, 1, nlev, 1,
                           nlon, 1, nlat, nlon, zl_manual.data(),
                           zp_manual.data());
  ASSERT_TRUE(called) << "单进程下也必须调用周期覆盖回调";
  bool same = true;
  for (std::size_t i = 0; i < zl_poison.size(); ++i) {
    if (zl_poison[i] != zl_manual[i] || zp_poison[i] != zp_manual[i]) {
      same = false;
      break;
    }
  }
  EXPECT_TRUE(same) << "周期列没有完全换成内部列的副本";
}

TEST(AdvanceWind, UniformColumnResidualAndBoundaryStore) {
  const tiegcm::Grid grid = CoarseGrid();
  const tiegcm::DerivedConstants constants(grid, 60, 0);
  tiegcm::State state(grid);
  tiegcm::ThermalWorkspace work(grid, 1, grid.Nlonp4(), 1, grid.Nlat());
  const int previous = state.itp;
  const int updated = state.itc;
  for (int j = -1; j <= grid.Nlat() + 2; ++j) {
    for (int i = -1; i <= grid.Nlonp4() + 2; ++i) {
      for (int k = 1; k <= grid.Nlevp1(); ++k) {
        state.tn(k, i, j, previous) = 250;
        state.tn(k, i, j, updated) = 250;
        state.tn_nm(k, i, j, previous) = 250;
        state.mbar(k, i, j, previous) = 28;
        state.scht(k, i, j, previous) = 5.0e6;
        state.schti(k, i, j, previous) = 5.0e6;
        state.z(k, i, j, previous) = 1.0e7;
        state.un(k, i, j, previous) = 80;
        state.vn(k, i, j, previous) = 0;
        state.un_nm(k, i, j, previous) = 80;
        state.vn_nm(k, i, j, previous) = 0;
      }
    }
  }
  for (int j = 1; j <= grid.Nlat(); ++j) {
    for (int i = 1; i <= grid.Nlonp4(); ++i) {
      work.u_lbc(i, j) = 80;
      work.v_lbc(i, j) = 0;
      work.ulbc(i, j) = 10;
      work.vlbc(i, j) = -2;
      work.tlbc_nm(i, j) = 250;
    }
  }
  const double residual = tiegcm::AdvanceWind(
      constants, state, previous, updated, 1, grid.Nlevp1(), 1, grid.Nlonp4(),
      1, grid.Nlat(), grid.Nlonp4(), 81, nullptr, &work, &state);
  EXPECT_LT(residual, 1e-8) << residual;
  EXPECT_DOUBLE_EQ(work.ulbc_nm(10, 10), 10);
  EXPECT_DOUBLE_EQ(work.ulbc(10, 10), 80);
  EXPECT_DOUBLE_EQ(work.vlbc_nm(10, 10), -2);
  EXPECT_DOUBLE_EQ(work.vlbc(10, 10), 0);
  EXPECT_TRUE(std::isfinite(state.un(4, 20, 10, updated)));
  EXPECT_DOUBLE_EQ(state.un(grid.Nlevp1(), 20, 10, updated), 1.0e36);
  EXPECT_DOUBLE_EQ(state.vn(grid.Nlevp1(), 20, 10, updated), 1.0e36);
}

}  // namespace
