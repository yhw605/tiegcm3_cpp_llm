#ifndef TIEGCM_FORCING_ECLIPSE_H_
#define TIEGCM_FORCING_ECLIPSE_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

// eclipse.F90 的一次观测。magnitude 是被遮挡的日面直径比，factor 是
// Curto 的光球/日冕面积权重，乘进 qrj 的 EUV 与 Schumann-Runge 源。
struct EclipseMask {
  double magnitude = 0;
  double factor = 1;
};

// eclipse_list.nc 里的 155 次日食。Select 按公历年月日挑一次；没有就
// HasEclipse() 为假，Mask 返回 factor=1。Mask 会改目录里的临时圆周量，
// 同一次日食上逐经度调用，不要并发。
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
  // 与 eclipse_module 的 module 量一样，跨经度保留上一次的 zeta。
  double observer_[6] = {};
  double c1_[40] = {};
  double c2_[40] = {};
  double c3_[40] = {};
  double c4_[40] = {};
  double mid_[40] = {};
};

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_ECLIPSE_H_
