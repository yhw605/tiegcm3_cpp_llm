#ifndef TIEGCM_FORCING_HOUGH_H_
#define TIEGCM_FORCING_HOUGH_H_

#include <array>
#include <complex>
#include <cstddef>
#include <expected>
#include <string>
#include <vector>

namespace tiegcm {

// lbc.F 的 Hough 模态下边界（tide/tide2 解析潮汐）。init 时建好 lat 廓线与
// 经度波，每步按复指数推进加到下边界上。全部显式传参，不读 COMMON。
//
// 公式与求值顺序逐字对照 lbc.F（bndry_diurnal/bndry_semidiurnal）与
// sphpac.F（alfk/lfpt，用哪段搬哪段）：
// - sddot 即点积（util.F 在 Linux 下就是 dot_product）。
// - 半日 b 是 5 列 x 19 行（Fortran 列优先 data 逐列读），全日 b 是 19x1。
// - alfk 的 cp 长 n/2+1（0-based 大小 n/2+1，下标 l-1）；n=20,ma=2 时 Fortran
//   侧写到 cp(11)，而调用方只备了 10 个——差分时若对不上，先查这一笔。

// alfk：sphpac 的连带勒让德系数（goto 链已拉直，求值顺序不变）。
[[nodiscard]] std::vector<double> HoughAlfk(int n, int m);

// lfpt：sphpac 的连带勒让德函数值。cp 是 HoughAlfk 的输出。
[[nodiscard]] double HoughLfpt(int n, int m, double theta,
                               const std::vector<double>& cp);

[[nodiscard]] inline double HoughSddot(const std::vector<double>& x,
                                       const std::vector<double>& y) {
  double sum = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) sum += x[i] * y[i];
  return sum;
}

// 建廓线需要的网格与常数（cons/lbc 模块值，调用方显式传入）。
// lat 廓线向量按 Fortran 1-based 下标 j 建（[0] 不用），与 cor/cs 对齐。
struct HoughGrid {
  int nlat = 0;                // 纬度数（Fortran nlat）
  int nlonp4 = 0;              // 经度数 + 4（周期列，Fortran nlonp4）
  double dlamda = 0.0;         // 经度步长（弧度）
  std::vector<double> cor;     // [j] = 2*omega*sin(phi)，大小 nlat+1
  std::vector<double> cs;      // [j] = cos(phi)，大小 nlat+1
  std::vector<double> tanphi;  // [j] = tan(phi)，大小 nlat+1
};

// Hough 常数（cons 模块值）。freq_semidi = 4*pi/(24*3600)。
struct HoughConsts {
  double tbound = 181.0;
  double dz = 0.0;
  double tgrad = 6.0;
  double gask = 8.314e7;
  double atm_amu = 28.9;
  double grav = 870.0;
  double re = 6.37122e8;
  double freq_semidi = 0.0;
  double pi = 0.0;
};

// 一套潮汐（半日或全日）的 lat 廓线（复数，[j] 1-based）与经度波。
struct HoughProfiles {
  std::vector<std::complex<double>> t, u, v, z;  // 大小 nlat+1
  std::vector<std::complex<double>> bnd;         // 大小 nlonp4+1
};

// 每步下边界用的 Hough 状态（run_model 在 init 时建好，常驻）。
// use_* 为真 = 对应 GSWM 文件缺席且无 SABER/TIDI/CTMT（lbc.F 的 else 分支）。
// tide 全零时廓线全零，增量恒为 ±0.0，加不加结果逐位相同——照原文每次都加。
struct HoughTides {
  HoughProfiles semidiurnal;
  HoughProfiles diurnal;
  bool use_semidiurnal = false;
  bool use_diurnal = false;
  // 建廓线用的同一套常数，每步复指数也用它（freq_semidi）。
  HoughConsts co;
};

// bndry_semidiurnal：tide(10)（前 5 振幅、后 5 相位/小时）。tide 全零直接
// 返回零廓线（bnd 经度波照算，与原文一致——零廓线乘上去仍是零）。
[[nodiscard]] HoughProfiles BuildSemidiurnalTide(
    const std::array<double, 10>& tide, const HoughGrid& grid,
    const HoughConsts& co);

// bndry_diurnal：tide2(2)（振幅、相位/小时）。tide2 全零直接返回零廓线。
[[nodiscard]] HoughProfiles BuildDiurnalTide(const std::array<double, 2>& tide2,
                                             const HoughGrid& grid,
                                             const HoughConsts& co);

// 每步增量（tuvz_lbc 的 Hough 分支）：把 real(prof*bnd*expt) 加到面的
// (tn,un,vn,z) 四场上。面按 LowerBoundary 布局（idx = i + nlonp4*j，
// 0-based）。iter 是从 day 0 起的绝对步数（= elapsed/step），step_seconds
// 是步长（Fortran 的 step 与 dt 同值，只用一个）。
// semidiurnal=true 用 freq，false 用 freq/2（全日）。
void AddHoughTide(const HoughProfiles& prof, bool semidiurnal,
                  std::int64_t iter, double step_seconds, const HoughConsts& co,
                  int nlonp4, int nlat, std::vector<double>& tn,
                  std::vector<double>& un, std::vector<double>& vn,
                  std::vector<double>& z);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_HOUGH_H_
