// Google Test 管线冒烟测试。
//
// 目的：验证 find_package(GTest) + gtest_discover_tests + 与项目库
// （tiegcm::electrodynamics，含 Fortran/NetCDF/MKL 链接）在 C++23 下共存。
// 今后所有新增测试都按这个模式写（见 cpp/tests/CMakeLists.txt 的 tiegcm_add_gtest）。
// 这不是对 PotentialSolver 的完整验证——完整验证在 cpp/src/check_potential.cc。

#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#include "potential_solver.h"

namespace {

// 构造一个 nmlon x nmlat0 的对角占优 9 点系统（赤道行 South 槽折叠为 0）。
tiegcm::PotentialSystem MakeDominantSystem(int nmlon, int nmlat0) {
  tiegcm::PotentialSystem s;
  s.nmlon = nmlon;
  s.nmlat0 = nmlat0;
  s.cofum.assign(static_cast<std::size_t>(nmlon) * nmlat0 * 9, 0.0);
  s.rhs.assign(static_cast<std::size_t>(nmlon) * nmlat0, 0.0);
  s.pole_phi.assign(nmlon, 0.0);

  for (int j = 0; j < nmlat0; ++j) {
    for (int i = 0; i < nmlon; ++i) {
      const std::size_t base = (static_cast<std::size_t>(j) * nmlon + i) * 9;
      if (j == nmlat0 - 1) {
        s.cofum[base + 8] = 1.0;  // 极行 Dirichlet，内容会被覆盖。
        s.pole_phi[i] = 3.0 + i;
        continue;
      }
      double sum = 0.0;
      for (int slot = 0; slot < 8; ++slot) {
        const int dj = (slot == 0 || slot == 4 || slot == 8) ? 0 : (slot < 4 ? 1 : -1);
        if (j + dj < 0 || j + dj >= nmlat0) continue;  // 赤道行 South 邻居不计入。
        s.cofum[base + slot] = 1.0;
        sum += 1.0;
      }
      s.cofum[base + 8] = -sum - 2.0;  // 严格对角占优，中心为负。
      s.rhs[static_cast<std::size_t>(j) * nmlon + i] = 0.5;
    }
  }
  return s;
}

}  // namespace

TEST(GTestSmoke, HarnessRuns) {
  EXPECT_EQ(2 + 2, 4);
}

TEST(PotentialSolverSmoke, SolveReturnsCorrectlySizedMirroredField) {
  const int nmlon = 8;
  const int nmlat0 = 5;
  const tiegcm::PotentialSystem sys = MakeDominantSystem(nmlon, nmlat0);

  auto sol = tiegcm::PotentialSolver::Solve(sys);
  ASSERT_TRUE(sol.has_value()) << sol.error();

  EXPECT_EQ(sol->phi.size(), static_cast<std::size_t>(nmlon) * nmlat0);
  const int nmlat = 2 * nmlat0 - 1;
  EXPECT_EQ(sol->phi_full.size(), static_cast<std::size_t>(nmlon) * nmlat);

  // 北极行应精确等于 Dirichlet 值。
  for (int i = 0; i < nmlon; ++i) {
    EXPECT_NEAR(sol->phi[static_cast<std::size_t>(nmlat0 - 1) * nmlon + i],
                sys.pole_phi[i], 1e-12);
  }
}
