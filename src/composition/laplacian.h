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

// The root-task portion of laplacian.F. Apply's inputs and outputs are on the coefficient grid, lon-fastest.
// When coefficient and model grids differ, ApplyHeliumLaplacian converts back and forth with interp2d
// per laplacian.F:71-79 and 165-173.
class SpectralLaplacian {
 public:
  [[nodiscard]] static std::expected<SpectralLaplacian, std::string> Create(
      HeliumCoefs coefs);

  void Apply(std::span<const double> arg, std::span<double> out) const;

  // When model and coefficient grids differ, interp2d to coefficient grid first then back; if identical, Apply directly.
  // model and out are both model interior lon x lat, lon-fastest, length Nlon*Nlat.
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
  // FFTW real forward/inverse plans (nlon points per row, FFTW_ESTIMATE). Created once, reused for the whole run;
  // shared_ptr only manages fftw_destroy_plan, so copying it will not double-free.
  std::shared_ptr<void> plans_;
};

// Gather this task's flx_arg to rank 0, apply spectral Laplacian, and scatter back. No comm when ntask=1.
// Reads/writes only each task's intersection with interior longitudes 3..nlon+2; periodic columns keep caller's values.
void ApplyHeliumLaplacian(const SpectralLaplacian& lap, const Grid& grid,
                          const Domain& domain, int ntask_lon, int ntask_lat,
                          const Surface& arg, Surface* out);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_LAPLACIAN_H_
