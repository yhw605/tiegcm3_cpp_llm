#ifndef TIEGCM_COMPOSITION_LAPLACIAN_H_
#define TIEGCM_COMPOSITION_LAPLACIAN_H_

#include <expected>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "domain.h"
#include "grid.h"
#include "helium.h"
#include "surface.h"

namespace tiegcm {

// laplacian.F 根任务上的那一段。Apply 的输入输出都在系数网格上，经度最快。
// 系数网格与模式网格不一致时，ApplyHeliumLaplacian 按 laplacian.F:71-79 与
// 165-173 用 interp2d 转过去再转回来。
class SpectralLaplacian {
 public:
  [[nodiscard]] static std::expected<SpectralLaplacian, std::string> Create(
      HeliumCoefs coefs);

  void Apply(std::span<const double> arg, std::span<double> out) const;

  // 模式网格与系数网格不同时，先 interp2d 到系数网格再变回来。相同则直接 Apply。
  // model 与 out 都是模式内部经度 × 纬度，经度最快，长度 Nlon*Nlat。
  void ApplyOnModel(const Grid& grid, std::span<const double> model,
                    std::span<double> out) const;

  [[nodiscard]] int Nlat() const { return nlat_; }
  [[nodiscard]] int Nlon() const { return nlon_; }
  [[nodiscard]] const std::vector<double>& Glon() const {
    return coefs_.glon_deg;
  }
  [[nodiscard]] const std::vector<double>& Glat() const {
    return coefs_.glat_deg;
  }

 private:
  HeliumCoefs coefs_;
  int nlat_ = 0;
  int nlon_ = 0;
  int truncdeg_ = 8;
  // FFTW 实数变换正反计划（每行 nlon 点，FFTW_ESTIMATE）。Create 一次、整个 run 复用；
  // shared_ptr 只管 fftw_destroy_plan，拷贝它不会重复释放。
  std::shared_ptr<void> plans_;
};

// 把本任务的 flx_arg 收到 rank 0，做谱拉普拉斯，再散回。ntask=1 时没有通信。
// 只读写各任务与内部经度 3..nlon+2 的交集；周期列保持调用方原来的值。
void ApplyHeliumLaplacian(const SpectralLaplacian& lap, const Grid& grid,
                          const Domain& domain, int ntask_lon, int ntask_lat,
                          const Surface& arg, Surface* out);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_LAPLACIAN_H_
