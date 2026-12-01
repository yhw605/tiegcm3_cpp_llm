#include "high_lat_potential.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <utility>

#include "heelis.h"

namespace tiegcm {
namespace {
constexpr double kR2d = 57.2957795130823208767981548147;  // 180/pi

std::string Upper(std::string s) {
  for (char& ch : s)
    ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  return s;
}
}  // namespace

HighLatOutput HeelisPotentialModel::Compute(const MagneticGrid& grid,
                                            double sunlon_rad,
                                            const HighLatInput& in) {
  const std::size_t nmlonp1 = static_cast<std::size_t>(grid.nmlon + 1);
  HighLatOutput out;
  out.phihm.assign(nmlonp1 * static_cast<std::size_t>(grid.nmlat), 0.0);
  const HeelisParams p =
      AuroraConsHeelis(in.ctpoten, in.by_imf, /*heelis=*/true);
  HeelisPotential(p, grid.ylatm, grid.ylonm, sunlon_rad, out.phihm);
  out.ctpoten = in.ctpoten;
  return out;
}

WeimerPotentialModel::WeimerPotentialModel(WeimerCoeffs coeffs)
    : model_(std::move(coeffs)) {}

HighLatOutput WeimerPotentialModel::Compute(const MagneticGrid& grid,
                                            double sunlon_rad,
                                            const HighLatInput& in) {
  const int nmlon = grid.nmlon, nmlat = grid.nmlat;
  const std::size_t nmlonp1 = static_cast<std::size_t>(nmlon + 1);
  const int nmlat0 = (nmlat + 1) / 2;  // Magnetic equator row index (matches Fortran)

  // At least one component nonzero (matches weimer05).
  double by = in.by_imf, bz = in.bz_imf;
  if (by == 0.0 && bz == 0.0) bz = 0.01;
  const double bt = std::sqrt(by * by + bz * bz);
  const double angl = std::atan2(by, bz) * kR2d;

  int imo = 0, ida = 0;
  WeimerModel::Cvt2md(in.iyear, in.iday, &imo, &ida);
  const double tilt = WeimerModel::DipoleTiltDeg(in.iyear, imo, ida, in.ut_hr);

  HighLatOutput out;
  out.phihm.assign(nmlonp1 * static_cast<std::size_t>(nmlat), 0.0);

  // Per hemisphere: call SetModel(epot), evaluate potential pointwise (kV->V),
  // then determine weictpoten from that hemisphere's phihm extrema (including
  // the 0 baseline, corresponding to vnx initialized to 0 in wei05loc).
  double weictpoten[2] = {0.0, 0.0};
  double byloc = in.by_imf;
  if (byloc > 7.0) byloc = 7.0;
  if (byloc < -11.0) byloc = -11.0;
  const double plevel = in.power >= 1.0 ? 2.09 * std::log(in.power) : 0.0;
  const double rahp = 14.20 + 0.96 * plevel;
  for (int ih = 0; ih < 2; ++ih) {
    const double hem = (ih == 0) ? -1.0 : 1.0;  // 0=SH, 1=NH
    model_.SetModel(hem * angl, bt, hem * tilt, in.swvel, in.swden,
                    WeimerQuantity::kEpot);
    // bndyfitr must be read immediately after this epot SetModel call: a later
    // SetModel (for field-aligned current) would overwrite it. wei05loc uses
    // this value.
    const double crad = model_.bndyfitr() / 2.0;
    const int j1 = (ih == 0) ? 1 : nmlat0 + 1;
    const int j2 = (ih == 0) ? nmlat0 : nmlat;

    double vmax = 0.0, vmin = 0.0;
    for (int j = j1; j <= j2; ++j) {
      const double mlat = std::fabs(grid.ylatm[j - 1]) * kR2d;
      for (int i = 1; i <= nmlon; ++i) {
        const double rmlt =
            (grid.ylonm[i - 1] - sunlon_rad) * kR2d / 15.0 + 12.0;
        const double v = model_.EpotValue(mlat, rmlt) * 1000.0;
        out.phihm[static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)] = v;
        vmax = std::max(vmax, v);
        vmin = std::min(vmin, v);
      }
    }
    weictpoten[ih] = 0.001 * (vmax - vmin);
    const double rccp = -3.80 + 8.48 * std::pow(weictpoten[ih], 0.1875);
    const double racp = -0.43 + 9.69 * std::pow(weictpoten[ih], 0.1875);
    const double arad = crad + (std::max(racp, rahp) - rccp);
    const double mltd = 9.39 - hem * 0.21 * byloc;
    const double mltn = 23.50 - hem * 0.15 * byloc;
    out.phid[ih] = (mltd - 12.0) * 15.0 / kR2d;
    out.phin[ih] = (mltn - 12.0) * 15.0 / kR2d;
    out.offc[ih] = 4.2 / kR2d;
    out.offa[ih] = 4.2 / kR2d;
    out.dskofc[ih] = 0.0;
    out.dskofa[ih] = -2.5 / kR2d;
    out.theta0[ih] = crad / kR2d;
    out.rrad[ih] = arad / kR2d;
  }
  out.has_weimer_oval = true;

  // Longitude periodicity: last column = first column.
  for (int j = 1; j <= nmlat; ++j) {
    const std::size_t base = static_cast<std::size_t>(j - 1) * nmlonp1;
    out.phihm[base + static_cast<std::size_t>(nmlon)] = out.phihm[base];
  }

  out.ctpoten = 0.5 * (weictpoten[0] + weictpoten[1]);
  return out;
}

PotentialModelKind ClassifyPotentialModel(const std::string_view name) {
  std::string upper(name);
  for (char& ch : upper) {
    ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  }
  PotentialModelKind kind;
  if (upper.empty() || upper == "HEELIS") {
    kind.heelis = true;
  } else if (upper == "WEIMER" || upper == "WEIMER05") {
    kind.weimer05 = true;
  } else if (upper == "WEIMER01") {
    kind.weimer01 = true;
  } else if (upper == "NONE") {
    kind.none = true;
  } else if (upper == "AMIE") {
    kind.amie = true;
  }
  return kind;
}

std::expected<std::unique_ptr<HighLatPotential>, std::string>
MakeHighLatPotential(const std::string& potential_model,
                     const std::string& wei05sc_ncfile) {
  const std::string name = Upper(potential_model);
  if (name == "HEELIS") {
    return std::make_unique<HeelisPotentialModel>();
  }
  if (name == "WEIMER") {
    auto coeffs = LoadWeimerCoeffs(wei05sc_ncfile);
    if (!coeffs) return std::unexpected(coeffs.error());
    return std::make_unique<WeimerPotentialModel>(std::move(*coeffs));
  }
  return std::unexpected("未知的 potential_model: " + potential_model);
}

}  // namespace tiegcm
