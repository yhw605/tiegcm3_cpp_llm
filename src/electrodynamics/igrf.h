#ifndef TIEGCM_ELECTRODYNAMICS_IGRF_H_
#define TIEGCM_ELECTRODYNAMICS_IGRF_H_

#include <array>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace tiegcm {

// apex.F90 的 ncoef：nmax=13 时 13^2+2*13+1 = 196。gb/gv 各这么长，下标 0
// 对应 Fortran 的 gb(1)（占位，恒为 0）。
inline constexpr int kApexMaxDegree = 13;
inline constexpr int kApexCoefSize =
    kApexMaxDegree * kApexMaxDegree + 2 * kApexMaxDegree + 1;

// 一代 IGRF 的球谐系数表，来自 IAGA V-MOD 的官方文本文件（igrfNNcoeffs.txt）。
// 只存原始 Schmidt 半归一化系数：主场 nT，长期变化 nT/yr，不做 apex 缩放。
class IgrfTable {
 public:
  // 读官方系数文件。失败返回原因（打不开、表头不认识、行列数对不上）。
  [[nodiscard]] static std::expected<IgrfTable, std::string> Load(
      const std::filesystem::path& file);

  [[nodiscard]] int nmax() const { return nmax_; }
  [[nodiscard]] std::span<const double> epochs() const { return epochs_; }
  [[nodiscard]] bool has_secular_variation() const { return has_sv_; }
  // 由末历元推得的世代名，仅用于日志（2025.0 -> "IGRF-14"）。
  [[nodiscard]] const std::string& generation() const { return generation_; }
  [[nodiscard]] double first_epoch() const { return epochs_.front(); }
  [[nodiscard]] double last_epoch() const { return epochs_.back(); }

  // 历元下标 e、阶 n、度数 m 的系数（nT）。调用方须保证 e < epochs().size()，
  // 1 <= n <= nmax()，g 取 0 <= m <= n，h 取 1 <= m <= n。
  [[nodiscard]] double g(std::size_t e, int n, int m) const {
    return g_[e * stride_ + n * n + m];
  }
  [[nodiscard]] double h(std::size_t e, int n, int m) const {
    return h_[e * stride_ + n * n + m];
  }
  // 末历元之后的长期变化（nT/yr），没有则全 0。
  [[nodiscard]] double sv_g(int n, int m) const { return sv_g_[n * n + m]; }
  [[nodiscard]] double sv_h(int n, int m) const { return sv_h_[n * n + m]; }

  // 该历元实际给到的最高阶。IGRF 在 1995 年以前只到 10 阶，长期变化只到 8 阶；
  // 由系数是否全零推出，不写死年份。
  [[nodiscard]] int epoch_nmax(std::size_t e) const { return epoch_nmax_[e]; }
  [[nodiscard]] int sv_nmax() const { return sv_nmax_; }

 private:
  int nmax_ = 0;
  std::size_t stride_ = 0;
  std::vector<double> epochs_;
  std::vector<int> epoch_nmax_;
  std::vector<double> g_, h_, sv_g_, sv_h_;
  int sv_nmax_ = 0;
  bool has_sv_ = false;
  std::string generation_;
};

// apex.F90 里 cofrm 产出的 gb/gv（已经乘上 apex 的场系数归一化因子）。
struct ApexFieldCoefficients {
  std::array<double, kApexCoefSize> gb{};
  std::array<double, kApexCoefSize> gv{};
  int nmax = 0;       // 本次给到的最高阶，高于它的首数为 0
  std::string note;   // 外推之类的提示，空表示正常
};

// 日期 date（小数年）-> gb/gv，对应 apex.F90::cofrm：
//   首历元 <= date <= 末历元   相邻两历元线性插值；
//   date > 末历元              用长期变化线性外推（Fortran 在这里是警告后继续算，
//                              早于首历元才拒绝，因为没有可外推的约束）。
// date 早于首历元返回错误。
[[nodiscard]] std::expected<ApexFieldCoefficients, std::string> ApexCoefficients(
    const IgrfTable& table, double date);

// 仓库内 pin 的官方系数文件绝对路径（构建时写入：cpp/data/igrf/igrf14coeffs.txt）。
// 这是没配 magnetic.igrf_coeffs 时用的默认世代。
[[nodiscard]] const std::filesystem::path& DefaultIgrfCoeffsPath();

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_IGRF_H_
