#ifndef TIEGCM_CORE_SURFACE_H_
#define TIEGCM_CORE_SURFACE_H_

#include <cstddef>
#include <vector>

namespace tiegcm {

// 2D surface indexed by longitude and latitude. In fields.F, the group tlbc/ulbc/vlbc has shape
// (lond0:lond1,latd0:latd1), but Fortran call sites only traverse i=lon0:lon1, j=lat0:lat1
// (chapman.F:103, addiag.F:139, dt.F:225, duv.F:231), so no halo is reserved here — it holds
// only this subdomain (including the periodic columns it owns).
//
// It previously lived in dynamics/workspace.h and was moved to core because io also needs it when
// reading TLBC/ULBC/VLBC from the source history (rdlbc at nchist.F:816-828), and io must not depend
// upward on dynamics.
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
