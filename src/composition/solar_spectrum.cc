#include "solar_spectrum.h"

#include "solar_tables.h"

namespace tiegcm {

namespace {

void FillCrossSections(SolarSpectrum* out) {
  for (int bin = 0; bin < SolarSpectrum::kBins; ++bin) {
    out->wavelength_inv[static_cast<std::size_t>(bin)] =
        1.0 / solar_tables::krlmeuv[static_cast<std::size_t>(bin)];
    out->sigma[0][static_cast<std::size_t>(bin)] =
        solar_tables::ksigeuvO2[static_cast<std::size_t>(bin)] * 1.0e-18;
    out->sigma[1][static_cast<std::size_t>(bin)] =
        solar_tables::ksigeuvO[static_cast<std::size_t>(bin)] * 1.0e-18;
    out->sigma[2][static_cast<std::size_t>(bin)] =
        solar_tables::ksigeuvN2[static_cast<std::size_t>(bin)] * 1.0e-18;
    out->sig_n4s[static_cast<std::size_t>(bin)] =
        solar_tables::ksigin4s[static_cast<std::size_t>(bin)] * 1.0e-18;
    if (bin < SolarSpectrum::kSrcBins) {
      out->src_wavelength_inv[static_cast<std::size_t>(bin)] =
          out->wavelength_inv[static_cast<std::size_t>(bin)];
      out->sigsrc[static_cast<std::size_t>(bin)] =
          out->sigma[0][static_cast<std::size_t>(bin)];
    }
  }
}

}  // namespace

SolarSpectrum MakeSolarSpectrum(double f107, double f107a, double sfeps) {
  SolarSpectrum out;
  FillCrossSections(&out);
  const double pind = 0.5 * (f107 + f107a);
  for (int bin = 0; bin < SolarSpectrum::kBins; ++bin) {
    const double floor = solar_tables::ksfmin[static_cast<std::size_t>(bin)];
    double flux =
        floor * (1.0 + solar_tables::kafac[static_cast<std::size_t>(bin)] *
                           (pind - 80.0));
    if (flux <= 0.1 * floor) {
      flux = 0.1 * floor;
    }
    if (bin < SolarSpectrum::kSrcBins) {
      out.fsrc[static_cast<std::size_t>(bin)] = flux * sfeps;
    } else {
      out.feuv[static_cast<std::size_t>(bin)] = flux * sfeps;
    }
  }
  return out;
}

// SEE branch of qrj.F init_sflux: bins 1..15 go into fsrc, the rest into feuv, none scaled by sfeps.
SolarSpectrum MakeSolarSpectrum(
    const std::array<double, SolarSpectrum::kBins>& soldata) {
  SolarSpectrum out;
  FillCrossSections(&out);
  for (int bin = 0; bin < SolarSpectrum::kBins; ++bin) {
    if (bin < SolarSpectrum::kSrcBins) {
      out.fsrc[static_cast<std::size_t>(bin)] =
          soldata[static_cast<std::size_t>(bin)];
    } else {
      out.feuv[static_cast<std::size_t>(bin)] =
          soldata[static_cast<std::size_t>(bin)];
    }
  }
  return out;
}

}  // namespace tiegcm
