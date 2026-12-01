// mage_coupling.F import_mage 的单位换算、下标和平移，以及 process_import 的
// 周期边界与极光共纬。参考位型由双精度 Fortran 打出。
#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "mage_import.h"

namespace {

constexpr int kNlon = 4;
constexpr int kNlat = 3;
constexpr int kNmlon = 4;
constexpr int kNmlat = 5;

std::vector<double> Geo() {
  constexpr int nlatp2 = kNlat + 2;
  constexpr int nlonp1 = kNlon + 1;
  std::vector<double> gvar(static_cast<std::size_t>(nlatp2) * nlonp1 * 2);
  for (int v = 1; v <= 2; ++v) {
    for (int i = 1; i <= nlonp1; ++i) {
      for (int j = 1; j <= nlatp2; ++j) {
        gvar[(static_cast<std::size_t>(v - 1) * nlonp1 + (i - 1)) * nlatp2 +
             (j - 1)] = 0.1 * j + 0.01 * i + v;
      }
    }
  }
  return gvar;
}

std::vector<double> Apex() {
  constexpr int nmlonp1 = kNmlon + 1;
  std::vector<double> avar(static_cast<std::size_t>(kNmlat) * nmlonp1 * 2,
                           1.0e6);
  for (int i = 1; i <= nmlonp1; ++i) {
    for (int j = 1; j <= kNmlat; ++j) {
      avar[(static_cast<std::size_t>(i - 1)) * kNmlat + (j - 1)] =
          0.01 * j + 0.001 * i;
    }
    const std::size_t flux =
        (static_cast<std::size_t>(1) * nmlonp1 + (i - 1)) * kNmlat;
    avar[flux + 3] = 2.0e7;
    avar[flux + 1] = 3.0e7;
  }
  const std::size_t flux3 =
      (static_cast<std::size_t>(1) * nmlonp1 + 2) * kNmlat;
  avar[flux3 + 4] = 4.0e7;
  return avar;
}

}  // namespace

TEST(MageImport, SyntheticBufferMatchesFortran) {
  const double gmlat[5] = {-90.0, -45.0, 0.0, 45.0, 90.0};
  auto imported =
      tiegcm::ImportMage(kNlon, kNlat, kNmlon, kNmlat, Geo(), Apex(), gmlat);
  ASSERT_TRUE(imported.has_value()) << imported.error();
  std::ifstream ref(std::filesystem::path(TIEGCM_TESTS_SOURCE_DIR) /
                    "mage_import_ref.txt");
  ASSERT_TRUE(ref.good());
  std::string tag;
  std::string hex;
  int compared = 0;
  while (ref >> tag) {
    double value = 0.0;
    if (tag == "AURN") {
      ASSERT_TRUE(ref >> std::hex >> hex >> std::dec);
      value = imported->aurllb_n;
    } else if (tag == "AURS") {
      ASSERT_TRUE(ref >> std::hex >> hex >> std::dec);
      value = imported->aurllb_s;
    } else {
      int i = 0;
      int j = 0;
      ASSERT_TRUE(ref >> i >> j >> std::hex >> hex >> std::dec);
      if (tag == "GENG" || tag == "GFLX") {
        const std::size_t at =
            static_cast<std::size_t>(j - 1) * (kNlon + 4) + (i - 1);
        value = tag == "GENG" ? imported->geng[at] : imported->gflx[at];
      } else {
        const std::size_t at =
            static_cast<std::size_t>(j - 1) * (kNmlon + 1) + (i - 1);
        value = tag == "APOTM" ? imported->apotm[at] : imported->aflxm[at];
      }
    }
    EXPECT_EQ(std::bit_cast<std::uint64_t>(value),
              std::stoull(hex, nullptr, 16))
        << tag;
    ++compared;
  }
  EXPECT_EQ(compared, 2 * (kNlon + 4) * kNlat + 2 * (kNmlon + 1) * kNmlat + 2);
}
