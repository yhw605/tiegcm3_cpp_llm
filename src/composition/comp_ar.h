#ifndef TIEGCM_COMPOSITION_COMP_AR_H_
#define TIEGCM_COMPOSITION_COMP_AR_H_

#include <vector>

#include "grid.h"
#include "minor_species.h"

namespace tiegcm {

// Argon 的物种常数（comp_ar.F:83-84 与 dynamics.F:616-629 的 minor_ar）：
// rmass_ar=40、phi_ar=(1.042,1.509,0.732,1.176)（第三格 Ar~He=0.732 按
// comp_ar.F:81-82 注的是 Wasik & McCulloh 1969）、alfa_ar=0.17。
// alfa 是四个微量物种里唯一非零的那一个：minor.F:379-388 的热扩散项只对 AR 生效。
inline constexpr MinorSpecies kMinorAR{
    "AR", 40.0, 0.17, {{1.042, 1.509, 0.732, 1.176}}};

// alloc_ar（comp_ar.F:111-121）里那份 `ar_glbm(nlevp1)`：29 点、0.5 km 分辨率的
// Argon 全球平均廓线（取自 2014 年 8 月一次 glbmean 运行，comp_ar.F:106-109 的
// 注释），按 interp1d 的「范围外夹到第一/最后一段」规则插到模型的界面层上再取
// exp。Fortran 在分配模块量的同一次调用里算好它，此后整个 run 不变；它只依赖网格。
//
// comp_ar 只用到前两格（comp_ar.F:41），但 rdsource.F:169-170 在 Argon 不在历史
// 文件里时把整条廓线当作初值，所以这里给的是完整的 nlevp1 个点。
[[nodiscard]] std::vector<double> ArgonGlcmProfile(const Grid& grid);

// comp_ar（comp_ar.F:28-51）：Argon 的两条边界条件与源汇，排在 minor_ar
//（dynamics.F:616）之前逐纬度调用。形参表里没有场——Fortran 的 comp_ar 只
// `use` 自己的模块量，唯一读进来的数值就是上面那条廓线的前两格。
//
// 产生与损失恒为 0：Argon 不参与化学，它的收支全在下边界那条扩散通量里，也就是
// C = -sqrt(ar_glbm(1)*ar_glbm(2))（comp_ar.F:41）。三条系数进的是 minor 的下边界
// 折叠 A*(ψ0-ψ-1)/dz + B*(ψ0+ψ-1)/2 + C = 0（minor.F:451-455），A=0、B=1 把它退化
// 成一个 Dirichlet 条件：物种在底部界面的混合比 = -C = 廓线前两格的几何平均。
// Fortran 每次都写 `ar_prod = 0.` 整份清零（comp_ar.F:48-49），这里按 prod/loss
// 的实际形状逐层写 0，等价。
void CompAR(const std::vector<double>& ar_glbm, int lon0, int lon1, int lat,
            MinorSpeciesData* data);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_COMP_AR_H_
