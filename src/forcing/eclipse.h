#ifndef TIEGCM_FORCING_ECLIPSE_H_
#define TIEGCM_FORCING_ECLIPSE_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

// Single observation from eclipse.F90. magnitude is the obscured solar diameter
// fraction; factor is Curto's photosphere/corona area weight applied to qrj's EUV
// and Schumann-Runge sources.
struct EclipseMask {
  double magnitude = 0;
  double factor = 1;
};

// 155 solar eclipses in eclipse_list.nc. Select picks one by Gregorian year/month/day;
// if none matches, HasEclipse() is false and Mask returns factor=1. Mask mutates cached
// circumference state in the catalog—call sequentially across longitudes for the same
// eclipse, do not call concurrently.
class EclipseCatalog {
 public:
  [[nodiscard]] static std::expected<EclipseCatalog, std::string> Load(
      const std::filesystem::path& path);

  void Select(int year, int month, int day);
  [[nodiscard]] bool HasEclipse() const { return has_eclipse_; }

  [[nodiscard]] EclipseMask Mask(double latitude_deg, double longitude_deg,
                                 double height_km, double ut_hours,
                                 double slt_hours);

 private:
  struct Event {
    int year = 0;
    int month = 0;
    int day = 0;
    double elements[28] = {};
  };

  EclipseCatalog() = default;

  std::vector<Event> events_;
  std::vector<double> c2_limb_;
  std::vector<double> c3_limb_;
  bool has_eclipse_ = false;
  int year_ = 0;
  int month_ = 0;
  int day_ = 0;
  double elements_[28] = {};
  // Same as module variables in eclipse_module: retains previous zeta across longitudes.
  double observer_[6] = {};
  double c1_[40] = {};
  double c2_[40] = {};
  double c3_[40] = {};
  double c4_[40] = {};
  double mid_[40] = {};
};

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_ECLIPSE_H_
