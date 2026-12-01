#include "grid.h"

#include <cmath>
#include <optional>
#include <utility>

namespace tiegcm {
namespace {

constexpr double kExactTolerance = 1e-8;
constexpr double kMatchTolerance = 1e-12;
constexpr double kDynamoInterfaceBottom = -8.5;

struct ResolutionRow {
  double dlat_deg;
  int step_seconds;
  double dlev;
  int nres_grid;
};

constexpr ResolutionRow kResolutions[] = {
    {5.0, 60, 0.5, 5},
    {2.5, 30, 0.25, 5},
    {1.25, 10, 0.125, 6},
    {0.625, 5, 0.0625, 7},
};

bool Near(double lhs, double rhs) {
  return std::abs(lhs - rhs) < kMatchTolerance;
}

std::optional<int> ExactCount(double numerator, double denominator) {
  if (denominator == 0.0) {
    return std::nullopt;
  }
  const double quotient = numerator / denominator;
  const double nearest = std::nearbyint(quotient);
  if (std::abs(quotient - nearest) >= kExactTolerance || nearest < 1.0) {
    return std::nullopt;
  }
  return static_cast<int>(nearest);
}

const ResolutionRow* FindResolution(double dlat_deg) {
  for (const ResolutionRow& row : kResolutions) {
    if (Near(row.dlat_deg, dlat_deg)) {
      return &row;
    }
  }
  return nullptr;
}

bool AllowedZitop(double zitop) {
  for (double allowed : {7.0, 8.0, 9.0, 10.0, 11.0}) {
    if (Near(zitop, allowed)) {
      return true;
    }
  }
  return false;
}

}  // namespace

std::optional<int> RecommendedStepSeconds(double dlat_deg) {
  const ResolutionRow* row = FindResolution(dlat_deg);
  if (row == nullptr) {
    return std::nullopt;
  }
  return row->step_seconds;
}

Grid::Grid(int nlat, int nlon, int nlev, int nmlon, int nmlat, int nmlev_diff,
           std::vector<double> glon, std::vector<double> glat,
           std::vector<double> zpmid, std::vector<double> zpint)
    : nlat_(nlat),
      nlon_(nlon),
      nlev_(nlev),
      nlevp1_(nlev + 1),
      nmlon_(nmlon),
      nmlat_(nmlat),
      nmlev_diff_(nmlev_diff),
      glon_(std::move(glon)),
      glat_(std::move(glat)),
      zpmid_(std::move(zpmid)),
      zpint_(std::move(zpint)) {}

double Grid::Glon(int i) const {
  return glon_[static_cast<std::size_t>(i - 1)];
}

double Grid::Glat(int j) const {
  return glat_[static_cast<std::size_t>(j - 1)];
}

double Grid::Zpmid(int k) const {
  return zpmid_[static_cast<std::size_t>(k - 1)];
}

double Grid::Zpint(int k) const {
  return zpint_[static_cast<std::size_t>(k - 1)];
}

std::expected<Grid, std::string> Grid::FromSpec(const GridSpec& spec) {
  const ResolutionRow* row = FindResolution(spec.dlat_deg);
  if (row == nullptr) {
    return std::unexpected("dlat_deg 只接受 5、2.5、1.25、0.625");
  }
  if (!Near(spec.dlon_deg, spec.dlat_deg)) {
    return std::unexpected("dlon_deg 必须与 dlat_deg 相同");
  }
  if (!Near(spec.dlev, row->dlev)) {
    return std::unexpected("dlev 与水平分辨率不匹配");
  }
  if (spec.nres_grid != row->nres_grid) {
    return std::unexpected("nres_grid 与水平分辨率不匹配");
  }
  if (!AllowedZitop(spec.zitop)) {
    return std::unexpected("zitop 只接受 7、8、9、10、11");
  }

  const std::optional<int> nlat = ExactCount(180.0, spec.dlat_deg);
  const std::optional<int> nlon = ExactCount(360.0, spec.dlon_deg);
  const std::optional<int> nlev =
      ExactCount(spec.zitop - spec.zibot, spec.dlev);
  if (!nlat || !nlon || !nlev) {
    return std::unexpected(
        "180/dlat、360/dlon、(zitop-zibot)/dlev 必须是正整数");
  }

  const int nmlon = 5 * (1 << (spec.nres_grid - 1));
  const int nmlat = 3 * (1 << spec.nres_grid) + 1;
  const double diff_raw = (spec.zibot - kDynamoInterfaceBottom) / spec.dlev;
  const int nmlev_diff = static_cast<int>(std::trunc(diff_raw));

  const double glat1 = -90.0 + spec.dlat_deg / 2.0;
  const double zmbot = spec.zibot + spec.dlev / 2.0;
  std::vector<double> glon(static_cast<std::size_t>(*nlon));
  std::vector<double> glat(static_cast<std::size_t>(*nlat));
  std::vector<double> zpmid(static_cast<std::size_t>(*nlev + 1));
  std::vector<double> zpint(static_cast<std::size_t>(*nlev + 1));
  for (int i = 1; i <= *nlon; ++i) {
    glon[static_cast<std::size_t>(i - 1)] =
        spec.glon1_deg + (i - 1) * spec.dlon_deg;
  }
  for (int j = 1; j <= *nlat; ++j) {
    glat[static_cast<std::size_t>(j - 1)] = glat1 + (j - 1) * spec.dlat_deg;
  }
  for (int k = 1; k <= *nlev + 1; ++k) {
    zpmid[static_cast<std::size_t>(k - 1)] = zmbot + (k - 1) * spec.dlev;
    zpint[static_cast<std::size_t>(k - 1)] = spec.zibot + (k - 1) * spec.dlev;
  }

  return Grid(*nlat, *nlon, *nlev, nmlon, nmlat, nmlev_diff, std::move(glon),
              std::move(glat), std::move(zpmid), std::move(zpint));
}

}  // namespace tiegcm
