#include "constants.h"

#include <cmath>

namespace tiegcm {
namespace {

// Same if-chain as cons.F:331-361: resolution simultaneously determines
// default_step, nlat_filter, and chunk_array. All three must share one source
// or polar-filter ring counts and Shapiro step normalization will mismatch.
// The nlat=288 branch uses the uncommented 34-entry table in cons.F (the
// 40-entry version is commented out).
struct FilterTable {
  int default_step;
  std::vector<int> chunks;
};

FilterTable MakeFilterTable(int nlat) {
  switch (nlat) {
    case 36:
      return {60, {3, 9, 18, 36, 36}};
    case 72:
      return {30, {3, 3, 9, 9, 18, 18, 36, 36, 72, 72}};
    case 144:
      return {10,
              {3,   3,   3,   9,   9,   9,   18,  18,  18,  36, 36,
               36,  72,  72,  72,  72,  144, 144, 144, 144, 144}};
    default:
      return {5,
              {3,   3,   3,   9,   9,   9,   18,  18,  18,  36,  36,  36,
               36,  36,  72,  72,  72,  72,  72,  72,  72,  72,  144, 144,
               144, 144, 144, 144, 288, 288, 288, 288, 288, 288}};
  }
}

}  // namespace

DerivedConstants::DerivedConstants(const Grid& grid, int step_seconds,
                                   int eddy_dif) {
  const int nlat = grid.Nlat();
  const int nlon = grid.Nlon();
  nlev_ = grid.Nlev();
  dz_ = grid.Zpint(2) - grid.Zpint(1);
  const double pi = Pi();
  dphi_ = pi / nlat;
  dlamda_ = 2.0 * pi / nlon;
  dphi_2div3_ = 2.0 / (3.0 * dphi_);
  dphi_1div12_ = 1.0 / (12.0 * dphi_);
  dlamda_2div3_ = 2.0 / (3.0 * dlamda_);
  dlamda_1div12_ = 1.0 / (12.0 * dlamda_);
  const double step = static_cast<double>(step_seconds);
  dtx2inv_ = 1.0 / (2.0 * step);
  const FilterTable filter = MakeFilterTable(nlat);
  shapiro_ = step / filter.default_step * 3.0e-3;
  nlat_ = nlat;
  chunk_array_ = filter.chunks;
  nlat_filter_ = static_cast<int>(chunk_array_.size());
  zbound_ = BackgroundGeopotential();
  expzmid_ = std::exp(-0.5 * dz_);
  expzmid_inv_ = 1.0 / expzmid_;

  const double expdz = std::exp(-dz_);
  expz_.assign(static_cast<std::size_t>(grid.Nlevp1()), 0.0);
  // [k][m]: k=1..nlev+1 (0-based k-1), m=1..366 (0-based (m-1)*nlevp1).
  dift_.assign(static_cast<std::size_t>(grid.Nlevp1()) *
                   static_cast<std::size_t>(kEddyDays),
               0.0);
  auto at = [&](int k, int m) -> double& {
    return dift_[(static_cast<std::size_t>(m - 1) *
                  static_cast<std::size_t>(grid.Nlevp1())) +
                 static_cast<std::size_t>(k - 1)];
  };
  constexpr double kPrandtl = 1.0;  // cons.F:44
  if (eddy_dif > 0) {
    // cons.F:188-235: 9-coefficient semiannual Fourier series (k=1), scaled by expdz per level.
    constexpr double kCoeff[9] = {4.06e-06,  -8.77e-07, -2.28e-06,
                                  1.77e-06,  2.15e-06,  -3.05e-07,
                                  -2.66e-07, 4.08e-07,  1.59e-07};
    const double pi = Pi();
    for (int m = 1; m <= kEddyDays; ++m) {
      const double theta = 2.0 * pi * (m - 1) / (kEddyDays - 1);
      at(1, m) =
          kCoeff[0] + kCoeff[1] * std::sin(theta) +
          kCoeff[2] * std::cos(theta) + kCoeff[3] * std::sin(2.0 * theta) +
          kCoeff[4] * std::cos(2.0 * theta) +
          kCoeff[5] * std::sin(3.0 * theta) +
          kCoeff[6] * std::cos(3.0 * theta) +
          kCoeff[7] * std::sin(4.0 * theta) + kCoeff[8] * std::cos(4.0 * theta);
      at(1, m) /= kPrandtl;
      for (int k = 2; k <= nlev_ + 1; ++k) {
        at(k, m) = at(k - 1, m) * expdz;
      }
    }
  } else {
    // cons.F:243-254: constant profile replicated across days (identical per-element to original, bit-for-bit).
    const double zmid = grid.Zpint(1) + 0.5 * dz_;
    expz_[0] = std::exp(-zmid);
    for (int m = 1; m <= kEddyDays; ++m) {
      at(1, m) = 5.0e-6;
    }
    for (int k = 2; k <= nlev_; ++k) {
      for (int m = 1; m <= kEddyDays; ++m) {
        at(k, m) = at(k - 1, m) * expdz;
      }
      expz_[static_cast<std::size_t>(k - 1)] =
          expz_[static_cast<std::size_t>(k - 2)] * expdz;
    }
    for (int m = 1; m <= kEddyDays; ++m) {
      at(nlev_ + 1, m) = at(nlev_, m) * expdz;
    }
    expz_[static_cast<std::size_t>(nlev_)] =
        expz_[static_cast<std::size_t>(nlev_ - 1)] * expdz;
  }

  // Indexed by j+1 so j = -1 maps to 0.
  cs_.assign(static_cast<std::size_t>(nlat + 4), 0.0);
  racs_.assign(static_cast<std::size_t>(nlat), 0.0);
  cor_.assign(static_cast<std::size_t>(nlat), 0.0);
  tanphi_.assign(static_cast<std::size_t>(nlat), 0.0);
  const int js = -(nlat / 2);
  constexpr double kOmega = 7.292e-5;
  for (int j = 1; j <= nlat; ++j) {
    const double phi = (j + js - 0.5) * dphi_;
    const double cosine = std::cos(phi);
    cs_[static_cast<std::size_t>(j + 1)] = cosine;
    racs_[static_cast<std::size_t>(j - 1)] = 1.0 / (Re() * cosine);
    cor_[static_cast<std::size_t>(j - 1)] = 2.0 * kOmega * std::sin(phi);
    tanphi_[static_cast<std::size_t>(j - 1)] = std::tan(phi);
  }
  cs_[0] = -cs_[3];
  cs_[1] = -cs_[2];
  cs_[static_cast<std::size_t>(nlat + 2)] =
      -cs_[static_cast<std::size_t>(nlat + 1)];
  cs_[static_cast<std::size_t>(nlat + 3)] =
      -cs_[static_cast<std::size_t>(nlat)];
}

double DerivedConstants::Expz(int k) const {
  return expz_[static_cast<std::size_t>(k - 1)];
}

double DerivedConstants::T0(int k) const {
  (void)k;
  return 0;
}

double DerivedConstants::Cor(int j) const {
  return cor_[static_cast<std::size_t>(j - 1)];
}

double DerivedConstants::TanPhi(int j) const {
  return tanphi_[static_cast<std::size_t>(j - 1)];
}

double DerivedConstants::Xmue(int k, int day) const {
  if (k >= nlev_ + 1) {
    return Dift(nlev_, day);
  }
  return Dift(k, day);
}

double DerivedConstants::Dift(int k, int day) const {
  // Fortran iday is always in 1..366; clamp to prevent out-of-bounds access (unreachable in normal runs).
  const int m = day < 1 ? 1 : (day > kEddyDays ? kEddyDays : day);
  return dift_[(static_cast<std::size_t>(m - 1) *
                static_cast<std::size_t>(nlev_ + 1)) +
               static_cast<std::size_t>(k - 1)];
}

double DerivedConstants::Cs(int j) const {
  return cs_[static_cast<std::size_t>(j + 1)];
}

double DerivedConstants::Racs(int j) const {
  return racs_[static_cast<std::size_t>(j - 1)];
}

int DerivedConstants::FilterChunks(int lat) const {
  if (lat <= nlat_filter_) {
    return chunk_array_[static_cast<std::size_t>(lat - 1)];
  }
  if (lat >= nlat_ - nlat_filter_ + 1) {
    return chunk_array_[static_cast<std::size_t>(nlat_ - lat)];
  }
  return 0;
}

double DerivedConstants::SolarDistanceFactor(int day) {
  const double pi = 4.0 * std::atan(1.0);
  const double theta = 2.0 * pi * static_cast<double>(day) / 365.0;
  return 1.000110 + 0.034221 * std::cos(theta) + 0.001280 * std::sin(theta) +
         0.000719 * std::cos(2.0 * theta) + 0.000077 * std::sin(2.0 * theta);
}

double DerivedConstants::Co2MixingRatio(int year, int day, double seconds) {
  const double uttime = seconds / 3600.0;
  const double year_length = year % 4 == 0 ? 366.0 : 365.0;
  const double yfrac = year + (day - 1 + uttime / 24.0) / year_length;
  double co2u = yfrac > 1953.0
                    ? 248.0 + 30.0 * std::exp(0.014 * (yfrac - 1900.0))
                    : 280.0 + 0.30 * (yfrac - 1850.0);
  if (co2u < 280.0) {
    co2u = 280.0;
  }
  return co2u * 1.0e-6;
}

}  // namespace tiegcm
