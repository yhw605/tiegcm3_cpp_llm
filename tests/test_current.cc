// current.F90 的 noso_coef / noso_crrt / noso_crdens 与双精度 Fortran 逐位对拍。
// 参考文件由 tiegcm/src/current.F90 在 9×8 的合成电导上打出，长度单位是厘米。
#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "current_density.h"

namespace {

constexpr int kNmlat = 9;
constexpr int kNmlon = 8;
constexpr int kNmlev = 4;
constexpr double kPiDyn = 3.14159265358979312;
constexpr double kRe = 6.37122e8;
constexpr double kH0 = 9.0e6;
const std::filesystem::path kRef =
    std::filesystem::path(TIEGCM_TESTS_SOURCE_DIR) / "noso_current_ref.txt";

std::size_t I2(int i, int j) {
  return static_cast<std::size_t>(j - 1) * (kNmlon + 1) + (i - 1);
}

std::size_t I3(int i, int j, int k) { return (I2(i, j) * kNmlev) + (k - 1); }

std::string HexOf(double value) {
  std::ostringstream out;
  out << std::hex << std::uppercase << std::bit_cast<std::uint64_t>(value);
  return out.str();
}

}  // namespace

TEST(CurrentDensity, SyntheticGridMatchesFortran) {
  const int nmlonp1 = kNmlon + 1;
  const std::size_t n2 = static_cast<std::size_t>(nmlonp1) * kNmlat;
  const std::size_t n3 = n2 * kNmlev;
  tiegcm::ConductanceCurrentInput conductance;
  conductance.nmlat = kNmlat;
  conductance.nmlon = kNmlon;
  conductance.r0 = kRe + kH0;
  conductance.length_to_m = 1.0e-2;
  conductance.zigm11.assign(n2, 0.0);
  conductance.zigm22.assign(n2, 0.0);
  conductance.zigmc.assign(n2, 0.0);
  conductance.zigm2.assign(n2, 0.0);
  conductance.rim1.assign(n2, 0.0);
  conductance.rim2.assign(n2, 0.0);
  conductance.phim.assign(n2, 0.0);
  conductance.ylatm.assign(kNmlat, 0.0);
  conductance.dt0dts.assign(kNmlat, 1.0);
  conductance.rcos0s.assign(kNmlat, 0.5);
  const double dlatm = kPiDyn / (kNmlat - 1.0);
  tiegcm::ShellCurrentInput shell;
  shell.nmlat = kNmlat;
  shell.nmlon = kNmlon;
  shell.nmlev = kNmlev;
  shell.r0 = conductance.r0;
  shell.re = kRe;
  shell.h0 = kH0;
  shell.length_to_m = 1.0e-2;
  shell.current_pg = true;
  shell.ped.assign(n3, 0.0);
  shell.hall.assign(n3, 0.0);
  shell.adotv1.assign(n3, 0.1);
  shell.adotv2.assign(n3, 0.2);
  shell.je1pg.assign(n3, 0.0);
  shell.zpot.assign(n3, 1.8e7);
  shell.ed1.assign(n3, 0.0);
  shell.ed2.assign(n3, 0.0);
  shell.adota1.assign(n2, 1.5);
  shell.a1dta2.assign(n2, 0.3);
  shell.be3.assign(n2, 0.4);
  shell.sini.assign(n2, 0.8);
  shell.ylatm = conductance.ylatm;
  for (int j = 1; j <= kNmlat; ++j) {
    conductance.ylatm[j - 1] = -kPiDyn / 2.0 + (j - 1) * dlatm;
    for (int i = 1; i <= nmlonp1; ++i) {
      const std::size_t a = I2(i, j);
      conductance.zigm11[a] = (i + 3.0 * j) / 10.0;
      conductance.zigm22[a] = (i + 2.0 * j) / 5.0 + 1.0;
      conductance.zigmc[a] = (2.0 * i - j) / 8.0;
      conductance.zigm2[a] = (i - 2.0 * j) / 9.0;
      conductance.rim1[a] = (i + j) / 4.0;
      conductance.rim2[a] = (2.0 * i + j) / 6.0;
      conductance.phim[a] = 100.0 * i + j;
      for (int k = 1; k <= kNmlev; ++k) {
        const std::size_t b = I3(i, j, k);
        shell.ped[b] = (i + j + k) / 1000.0;
        shell.hall[b] = k / 5000.0;
        shell.ed1[b] = i / 100.0;
        shell.ed2[b] = j / 50.0;
        shell.je1pg[b] = k * 1.0e-8;
      }
    }
  }
  shell.ylatm = conductance.ylatm;

  auto upward = tiegcm::ConductanceCurrentFromPotential(conductance);
  ASSERT_TRUE(upward.has_value()) << upward.error();
  shell.jqr = upward->jqr;
  auto density = tiegcm::ShellCurrentDensity(shell);
  ASSERT_TRUE(density.has_value()) << density.error();

  std::ifstream ref(kRef);
  ASSERT_TRUE(ref.good());
  std::string tag;
  std::string hex;
  int i = 0;
  int j = 0;
  int k = 0;
  int compared = 0;
  while (ref >> tag) {
    std::uint64_t got = 0;
    if (tag == "JE1" || tag == "JE2") {
      ASSERT_TRUE(ref >> i >> j >> k >> std::hex >> hex >> std::dec);
      const double value =
          tag == "JE1" ? density->je1[I3(i, j, k)] : density->je2[I3(i, j, k)];
      got = std::bit_cast<std::uint64_t>(value);
    } else {
      ASSERT_TRUE(ref >> i >> j >> std::hex >> hex >> std::dec);
      const double value = tag == "JQR"     ? upward->jqr[I2(i, j)]
                           : tag == "KQPHI" ? density->kqphi[I2(i, j)]
                                            : density->kqlam[I2(i, j)];
      got = std::bit_cast<std::uint64_t>(value);
    }
    EXPECT_EQ(got, std::stoull(hex, nullptr, 16))
        << tag << " i=" << i << " j=" << j << " k=" << k
        << " cpp=" << HexOf(std::bit_cast<double>(got));
    ++compared;
  }
  EXPECT_EQ(compared, 3 * kNmlat * nmlonp1 + 2 * kNmlev * kNmlat * nmlonp1);
}

// mage_coupling.F mage_ucurrent。4×5 的合成 rim，参考位型由双精度 Fortran 打出。
TEST(CurrentDensity, MageNeutralCurrentMatchesFortran) {
  constexpr int nmlon = 4;
  constexpr int nmlat = 5;
  constexpr int nmlonp1 = nmlon + 1;
  std::vector<double> rim1(static_cast<std::size_t>(nmlonp1 * nmlat));
  std::vector<double> rim2(rim1.size());
  for (int j = 1; j <= nmlat; ++j) {
    for (int i = 1; i <= nmlonp1; ++i) {
      const std::size_t at =
          static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
      rim1[at] = 0.1 * i + 0.01 * j;
      rim2[at] = 0.2 * i - 0.03 * j;
    }
  }
  auto nsrhs =
      tiegcm::MageNeutralCurrent(rim1, rim2, nmlon, nmlat, 6.46122e8, 1.0e-2);
  ASSERT_TRUE(nsrhs.has_value()) << nsrhs.error();
  std::ifstream ref(std::filesystem::path(TIEGCM_TESTS_SOURCE_DIR) /
                    "mage_ucurrent_ref.txt");
  ASSERT_TRUE(ref.good());
  std::string tag;
  std::string hex;
  int i = 0;
  int j = 0;
  int compared = 0;
  while (ref >> tag) {
    ASSERT_EQ(tag, "NSRHS");
    ASSERT_TRUE(ref >> i >> j >> std::hex >> hex >> std::dec);
    const double value =
        (*nsrhs)[static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)];
    EXPECT_EQ(std::bit_cast<std::uint64_t>(value),
              std::stoull(hex, nullptr, 16))
        << "i=" << i << " j=" << j << " cpp=" << HexOf(value);
    ++compared;
  }
  EXPECT_EQ(compared, nmlonp1 * nmlat);
}
