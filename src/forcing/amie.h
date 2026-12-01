#ifndef TIEGCM_FORCING_AMIE_H_
#define TIEGCM_FORCING_AMIE_H_

#include <array>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace tiegcm {

// getamie from amie.F. When either amienh or amiesh is non-empty, input.F switches
// potential_model to AMIE and advance.F overwrites phihm globally with tiepot. If one
// hemisphere file is missing, that side stays 0, and cusp latitude is still clamped to 60°–75°.
//
// Both hemispheres' year/jday land in the same module array: NH is read first, then SH,
// with SH overwriting overlapping time slots. Time interpolation uses this shared calendar,
// not each file's own jday.

struct AmieHemisphere {
  int ntime = 0;
  int lonp1 = 0;
  int latp1 = 0;
  std::vector<int> year;
  std::vector<int> jday;
  std::vector<double> ut;
  std::vector<double> cusplat;
  std::vector<double> cuspmlt;
  std::vector<double> hpi;
  std::vector<double> pcp;
  // (lon, lat, time), longitude fastest.
  std::vector<double> pot;
  std::vector<double> ekv;
  std::vector<double> efx;
};

struct AmieTable {
  AmieHemisphere north;
  AmieHemisphere south;
  bool has_north = false;
  bool has_south = false;
  int lonp1 = 0;
  int latp1 = 0;
  int ithmx = 0;
  int jmxm = 0;
  // Shared calendar. Length is max(nt_nh, nt_sh); missing slots are 0.
  std::vector<int> jday;
  int year = 0;
  // When model day exceeds the last day in file, getamie clears iamie and returns immediately; subsequent steps stop overwriting.
  bool active = true;
};

struct AmieTargets {
  std::span<const double> ylonm;
  std::span<const double> ylatm;
  int nlon = 0;
  int nlat = 0;
  // Magnetic interpolation base points on the geographic halo, Geo(i, j) = j * nlonp1 + (i - 1), j starting at 0.
  // mag2geo takes im(1,0) as actual argument, so subroutine's jg corresponds to j = jg - 1 here.
  std::span<const int> im;
  std::span<const int> jm;
  std::span<const double> dim;
  std::span<const double> djm;
  // Nullable. When non-null, reads rlatm at index (lat - 1) * nlonp4 + (i - 1), where i is model longitude.
  std::span<const double> rlatm;
  int nlonp4 = 0;
};

struct AmieSample {
  bool active = false;
  std::vector<double> tiepot;
  std::vector<double> tieekv;
  std::vector<double> tieefx;
  // Geographic, j = 0 .. nlat+1, longitude fastest, length nlonp1 * (nlat + 2).
  std::vector<double> potg;
  std::vector<double> ekvg;
  std::vector<double> efxg;
  std::array<double, 2> crad{};
  std::array<double, 2> phida{};
  double hpi_south = 0;
  double hpi_north = 0;
  // Hemisphere fastest: hem * nlon + (i - 1), hem 0 south, 1 north. Initialized to 15.
  std::vector<double> aurbound;
};

// Empty path skips reading that hemisphere. Both hemispheres must have the same lon/lat.
[[nodiscard]] std::expected<AmieTable, std::string> LoadAmie(
    const std::filesystem::path& north, const std::filesystem::path& south);

// sunlon_deg is sunlons converted to degrees. ibkg: 0 linear time interpolation, 1 take frame 1,
// 3 take frame 241, otherwise follow amie.F's path summing frame 1 nn times and dividing by nn.
// Points with energy flux > 50 mutate efx in the table, so subsequent steps see the updated values.
[[nodiscard]] std::expected<AmieSample, std::string> SampleAmie(
    AmieTable* table, const AmieTargets& targets, int year, int day,
    int ut_seconds, int ibkg, double sunlon_deg);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_AMIE_H_
