#include "surface.h"

#include <algorithm>

namespace tiegcm {

Surface::Surface(const int lon0, const int lon1, const int lat0, const int lat1)
    : lon0_(lon0),
      lat0_(lat0),
      nlon_(lon1 - lon0 + 1),
      values_(static_cast<std::size_t>(nlon_ * (lat1 - lat0 + 1)), 0.0) {}

double& Surface::operator()(const int i, const int j) {
  return values_[static_cast<std::size_t>((i - lon0_) + nlon_ * (j - lat0_))];
}

const double& Surface::operator()(const int i, const int j) const {
  return values_[static_cast<std::size_t>((i - lon0_) + nlon_ * (j - lat0_))];
}

void Surface::Fill(const double value) {
  std::fill(values_.begin(), values_.end(), value);
}

}  // namespace tiegcm
