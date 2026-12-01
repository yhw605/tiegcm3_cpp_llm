#ifndef TIEGCM_CORE_GRID_H_
#define TIEGCM_CORE_GRID_H_

#include <expected>
#include <optional>
#include <string>
#include <vector>

namespace tiegcm {

// JSON `grid` 对象。zibot 省略时为 -7。
struct GridSpec {
  double dlat_deg = 0;
  double dlon_deg = 0;
  double dlev = 0;
  double zibot = -7;
  double zitop = 0;
  int nres_grid = 0;
  double glon1_deg = 0;
};

// 与 tiegcmrun 的 resolution_solver 一致。分辨率未知时没有值。
[[nodiscard]] std::optional<int> RecommendedStepSeconds(double dlat_deg);

// 由 GridSpec 按 params.F / set_geogrid 推出的网格。下标从 1 计。
class Grid {
 public:
  Grid() = default;
  Grid(const Grid&) = default;
  Grid(Grid&&) = default;
  Grid& operator=(const Grid&) = default;
  Grid& operator=(Grid&&) = default;

  static std::expected<Grid, std::string> FromSpec(const GridSpec& spec);

  [[nodiscard]] int Nlat() const { return nlat_; }
  [[nodiscard]] int Nlon() const { return nlon_; }
  [[nodiscard]] int Nlev() const { return nlev_; }
  [[nodiscard]] int Nlevp1() const { return nlevp1_; }
  [[nodiscard]] int Nlonp4() const { return nlon_ + 4; }
  [[nodiscard]] int Nmlon() const { return nmlon_; }
  [[nodiscard]] int Nmlonp1() const { return nmlon_ + 1; }
  [[nodiscard]] int Nmlat() const { return nmlat_; }
  [[nodiscard]] int NmlevDiff() const { return nmlev_diff_; }
  [[nodiscard]] int Nmlevp1() const { return nlevp1_ + nmlev_diff_; }

  // 1-based，与 Fortran 的 glon/glat/zpmid/zpint 一致。
  [[nodiscard]] double Glon(int i) const;
  [[nodiscard]] double Glat(int j) const;
  [[nodiscard]] double Zpmid(int k) const;
  [[nodiscard]] double Zpint(int k) const;

 private:
  Grid(int nlat, int nlon, int nlev, int nmlon, int nmlat, int nmlev_diff,
       std::vector<double> glon, std::vector<double> glat,
       std::vector<double> zpmid, std::vector<double> zpint);

  int nlat_ = 0;
  int nlon_ = 0;
  int nlev_ = 0;
  int nlevp1_ = 0;
  int nmlon_ = 0;
  int nmlat_ = 0;
  int nmlev_diff_ = 0;
  std::vector<double> glon_;
  std::vector<double> glat_;
  std::vector<double> zpmid_;
  std::vector<double> zpint_;
};

}  // namespace tiegcm

#endif  // TIEGCM_CORE_GRID_H_
