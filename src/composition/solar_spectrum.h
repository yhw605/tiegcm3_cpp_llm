#ifndef TIEGCM_COMPOSITION_SOLAR_SPECTRUM_H_
#define TIEGCM_COMPOSITION_SOLAR_SPECTRUM_H_

#include <array>

namespace tiegcm {

// 37 EUVAC bands. Index 0 corresponds to qrj.F band 1. The first 15 are
// Schumann-Runge; the rest are EUV.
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

// ssflux and init_sflux. Without a SEE file, scale by F10.7 and multiply by the
// Sun-Earth distance factor.
[[nodiscard]] SolarSpectrum MakeSolarSpectrum(double f107, double f107a,
                                              double sfeps);

// SEE branch of init_sflux (qrj.F:475): soldata feeds directly into fsrc/feuv
// without multiplying by sfeps. Cross sections and inverse wavelengths share
// the same tables as the EUVAC path via an internal helper.
[[nodiscard]] SolarSpectrum MakeSolarSpectrum(
    const std::array<double, SolarSpectrum::kBins>& soldata);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_SOLAR_SPECTRUM_H_
