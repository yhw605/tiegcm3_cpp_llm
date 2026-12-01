#include "lower_boundary.h"

#include <cstddef>

namespace tiegcm {

std::expected<LowerBoundary, std::string> AssembleLowerBoundary(
    const int nlonp4, const int nlat,
    const std::vector<GswmModelField>& tides) {
  if (nlonp4 < 5 || nlat < 1) {
    return std::unexpected("AssembleLowerBoundary: 网格过小");
  }
  const std::size_t n = static_cast<std::size_t>(nlonp4) * nlat;
  for (const GswmModelField& tide : tides) {
    if (tide.nlonp4 != nlonp4 || tide.nlat != nlat || tide.tn.size() != n ||
        tide.un.size() != n || tide.vn.size() != n || tide.z.size() != n) {
      return std::unexpected("AssembleLowerBoundary: 潮汐场尺寸与网格不符");
    }
  }

  LowerBoundary out;
  out.nlonp4 = nlonp4;
  out.nlat = nlat;
  out.tn.assign(n, kLowerBoundaryTemperature);
  out.un.assign(n, 0.0);
  out.vn.assign(n, 0.0);
  out.z.assign(n, LowerBoundaryGeopotential());
  for (const GswmModelField& tide : tides) {
    for (std::size_t t = 0; t < n; ++t) {
      out.tn[t] += tide.tn[t];
      out.un[t] += tide.un[t];
      out.vn[t] += tide.vn[t];
      out.z[t] += tide.z[t];
    }
  }
  return out;
}

}  // namespace tiegcm
