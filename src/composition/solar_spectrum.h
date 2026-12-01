#ifndef TIEGCM_COMPOSITION_SOLAR_SPECTRUM_H_
#define TIEGCM_COMPOSITION_SOLAR_SPECTRUM_H_

#include <array>

namespace tiegcm {

// EUVAC 37 个波段。下标 0 对应 qrj.F 的波段 1。前 15 个是
// Schumann-Runge，其余是极紫外。
struct SolarSpectrum {
  static constexpr int kBins = 37;
  static constexpr int kSrcBins = 15;

  std::array<double, kBins> feuv{};
  std::array<double, kSrcBins> fsrc{};
  std::array<double, kBins> wavelength_inv{};
  std::array<double, kSrcBins> src_wavelength_inv{};
  std::array<std::array<double, kBins>, 3> sigma{};
  std::array<double, kSrcBins> sigsrc{};
  std::array<double, kBins> sig_n4s{};
};

// ssflux 与 init_sflux。没有 SEE 文件时用 F10.7 缩放，再乘日地距离因子。
[[nodiscard]] SolarSpectrum MakeSolarSpectrum(double f107, double f107a,
                                              double sfeps);

// init_sflux 的 SEE 分支（qrj.F:475）：soldata 直接进 fsrc/feuv，不乘 sfeps。
// 截面与波长倒数和 EUVAC 路径是同一套表，由内部共用函数填写。
[[nodiscard]] SolarSpectrum MakeSolarSpectrum(
    const std::array<double, SolarSpectrum::kBins>& soldata);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_SOLAR_SPECTRUM_H_
