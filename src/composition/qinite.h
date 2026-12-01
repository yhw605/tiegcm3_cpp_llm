#ifndef TIEGCM_COMPOSITION_QINITE_H_
#define TIEGCM_COMPOSITION_QINITE_H_

#include <array>

#include "constants.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// lbc.F:525-593 的 bndcmp：组分（o2, o, he）的下边界关系
// psi(-1/2) = b·psi(1/2) + fb。e/f/g 三个量在 Fortran 里整个写死，只有 dz 来自
// 网格，所以这个矩阵是只依赖 dz 的常量。qinite 用它铺最底下那个界面层的混合比，
// WP5 的 comp 用同一个矩阵做隐式下边界（comp.F:19 的 use lbc,only: b,fb）。
struct SpeciesBoundary {
  std::array<std::array<double, 3>, 3> b;
  std::array<double, 3> fb;
};

[[nodiscard]] SpeciesBoundary SpeciesBoundaryMatrix(double dz);

// lbc.F:36 的 pshelb。calc_helium=0 时非逃逸氦通量整块关掉（comp.F:129-131 把
// flx_he 置 0，顶层那段氦的外逸通量修正因此恒为 +0），Fortran 于是在两个地方把
// He 钉回这个背景值：读取时（rdsource.F:178-183，io/source.cc 那份同名常量就是
// 它）与每步步末（comp.F:923-926，major_species.cc）。
inline constexpr double kPshelb = 0.1154e-5;

// qinite.F：把背景电离率**加**到 qrj 已经写好的 qo2p/qop/qn2p/qnp/qtef/qnop 上。
// 是累加不是覆写，所以调用点必须排在 SolarHeating 之后——dynamics.F 里是
// qrj(216) → qinite(248) → aurora(264)，三步都往同一批数组上叠。
void Qinite(const DerivedConstants& constants, const State& state,
            int time_level, int lev0, int lev1, int lon0, int lon1, int lat,
            ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_QINITE_H_
