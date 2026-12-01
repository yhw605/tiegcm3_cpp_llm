#ifndef TIEGCM_FORCING_SEE_H_
#define TIEGCM_FORCING_SEE_H_

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

// soldata.F 的 rd_soldata / get_soldata。see_ncfile 非空时，每步的太阳通量
// 不再走 EUVAC（ssflux），而是对这张表做时间插值（qrj.F init_sflux 的 else
// 分支）。注意 Fortran 的 SEE 分支**不乘**日地距离因子 sfeps，这一点在装配
// 光谱时必须原样保留。
struct SeeTable {
  static constexpr int kBins = 37;
  int ndate = 0;
  int nwave = 0;
  // DATE（整数，yyyydoy.frac），只用来报错，不参与插值。
  std::vector<std::int32_t> date;
  // YFRAC(:,1)（soldata.F 的 istruct=1，即第 0 个结构）。只用第 0 列，
  // 其余结构读进来但不用——与 Fortran 全量读入、只用 istruct=1 同口径。
  std::vector<double> yfrac;
  // SP_FLUX(:, :, 1)，按 [d * nwave + w] 存放（Fortran 步幅，见 see.cc）。
  std::vector<double> spflux;
};

[[nodiscard]] std::expected<SeeTable, std::string> LoadSee(
    const std::filesystem::path& path);

// soldata.F get_soldata：iyfrac 越界、bsearch 落空、两侧全零谱都拒绝
//（对应 Fortran 的 shutdown）。零谱跳过是精确 ==0.0 比较，不是容差。
// nwave != 37 时拒绝（qrj.F 的 lmax=37，init_sflux 会 shutdown）。
[[nodiscard]] std::expected<std::array<double, SeeTable::kBins>, std::string>
SampleSee(const SeeTable& table, int year, int day, int ut_sec);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_SEE_H_
