#ifndef TIEGCM_CORE_SURFACE_H_
#define TIEGCM_CORE_SURFACE_H_

#include <cstddef>
#include <vector>

namespace tiegcm {

// 二维面，下标为经度、纬度。fields.F 里 tlbc/ulbc/vlbc 那一组量的形状是
// (lond0:lond1,latd0:latd1)，但 Fortran 的调用点只走 i=lon0:lon1、j=lat0:lat1
// （chapman.F:103、addiag.F:139、dt.F:225、duv.F:231），所以这里不预留晕区，
// 只带本子域（含它拥有的周期列）。
//
// 它原来住在 dynamics 的 workspace.h 里，挪到 core 是因为 io 读源历史里的
// TLBC/ULBC/VLBC（nchist.F:816-828 的 rdlbc）也要用它，而 io 不许向上依赖
// dynamics。
class Surface {
 public:
  Surface() = default;
  Surface(int lon0, int lon1, int lat0, int lat1);

  [[nodiscard]] double& operator()(int i, int j);
  [[nodiscard]] const double& operator()(int i, int j) const;
  void Fill(double value);

 private:
  int lon0_ = 1;
  int lat0_ = 1;
  int nlon_ = 0;
  std::vector<double> values_;
};

}  // namespace tiegcm

#endif  // TIEGCM_CORE_SURFACE_H_
