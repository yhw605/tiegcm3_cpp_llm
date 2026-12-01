#ifndef TIEGCM_FORCING_MAGE_ONEWAY_H_
#define TIEGCM_FORCING_MAGE_ONEWAY_H_

#include <expected>
#include <span>
#include <string>
#include <vector>

namespace tiegcm {

// Coordinates (radians) used by ca_receive after reading the MIX grid.
// lon/lat have Fortran shape (nlon, nlat), indexed as (lat-1)*nlon+(lon-1).
// pot, eng, and flux have Fortran shape (nlat, nlon), indexed as (lon-1)*nlat+(lat-1).
// Potential is already in volts (kV values in the file are multiplied by 1e3 on read).
// Longitude on the first latitude ring must already be copied from the second ring
// (mixlon(:,1)=mixlon(:,2) in ca_init).
struct MixGrid {
  int nlon = 0;
  int nlat = 0;
  std::vector<double> lon;
  std::vector<double> lat;
  std::vector<double> pot_n;
  std::vector<double> eng_n;
  std::vector<double> flux_n;
  std::vector<double> pot_s;
  std::vector<double> eng_s;
  std::vector<double> flux_s;
};

// geng/gflx/gpot have shape (nlonp4 x nlat), indexed as [(j-1)*nlonp4+(i-1)].
// Energy is multiplied by 0.5; geng/gflx include periodic columns from process_import.
// Periodic columns for gpot are commented out in Fortran, so its halos stay 0.
// gpotm has shape (nlonp4 x (nlat+2)), latitude index 0..nlat+1, with only 1..nlat written.
struct OneWayFields {
  std::vector<double> geng;
  std::vector<double> gflx;
  std::vector<double> gpot;
  std::vector<double> gpotm;
};

// Convert geographic lon/lat (degrees, lengths nlon and nlat) to SM, bilinearly
// interpolate to ting_* via tgcm_search + mix, then scatter into geng/gflx/gpot/gpotm.
// Time is UT for RECALC.
[[nodiscard]] std::expected<OneWayFields, std::string> PlaceOneWay(
    const MixGrid& mix, std::span<const double> glon_deg,
    std::span<const double> glat_deg, int year, int iday, int hour, int minute,
    int second);

// Compute geo2mag ig/jg/wt from inverse quasi-dipole geographic lon/lat (degrees) in getapex.F.
// Angles are indexed as (j-1)*nmlonp1+(i-1), with i magnetic longitude and j magnetic latitude.
struct Geo2MagWeights {
  std::vector<int> ig;
  std::vector<int> jg;
  std::vector<double> wt;
};

[[nodiscard]] std::expected<Geo2MagWeights, std::string> MakeGeo2MagWeights(
    int nlon, int nlat, int nmlon, int nmlat, std::span<const double> gdlat_deg,
    std::span<const double> gdlon_deg);

// mage_pot2mag: interpolate gpotm onto phihm using the weights above, then copy the
// last column to the first column. phihm is indexed as (j-1)*nmlonp1+(i-1).
[[nodiscard]] std::expected<std::vector<double>, std::string> Pot2Mag(
    int nlon, int nlat, int nmlon, int nmlat, std::span<const double> gpotm,
    const Geo2MagWeights& weights);

// Build MixGrid coordinates from root-group X/Y variables (file dimensions lon, lat,
// each 1 larger than the MIX grid). Potential/energy/flux arrays are left empty for the caller to fill.
[[nodiscard]] std::expected<MixGrid, std::string> MixGridFromXY(
    std::span<const double> x, int x_nlon, int x_nlat,
    std::span<const double> y, int y_nlon, int y_nlat);

// Step numbers and MJDs in a MIX file. Group names are Step#<step_number[k]>.
// Entry 1140 is skipped during scanning; slot 1140 in the MJD sequence copies the
// previous slot, matching StepInfo/StepMJDs.
struct OneWayFile {
  std::string path;
  MixGrid grid;
  int s0 = 0;
  std::vector<int> step_number;
  std::vector<double> mjd;
};

[[nodiscard]] std::expected<OneWayFile, std::string> OpenOneWayFile(
    const std::string& path);

// Select a step by comparing day-of-year and seconds as in ca_receive, read
// potential/energy/flux (potential * 1e3), and call PlaceOneWay.
// iday is day of year, secs is seconds of day; year is ignored in the comparison as in Fortran.
[[nodiscard]] std::expected<OneWayFields, std::string> SampleOneWay(
    const OneWayFile& file, std::span<const double> glon_deg,
    std::span<const double> glat_deg, int year, int iday, double secs);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_MAGE_ONEWAY_H_
