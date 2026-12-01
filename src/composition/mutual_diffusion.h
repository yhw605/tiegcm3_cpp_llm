#ifndef TIEGCM_COMPOSITION_MUTUAL_DIFFUSION_H_
#define TIEGCM_COMPOSITION_MUTUAL_DIFFUSION_H_

namespace tiegcm {

// 主成分互扩散的那张系数表。minor.F:131-136 与 comp.F:82-87 写的是**同一份**数
// 字、同一个用途（两边都用它拼那个 3×3 的 alpha/alfa 矩阵），所以这里只留一份。
//
// Fortran 按列写：`phi(:,1)=(/0.,0.673,0.270/)` 意思是 phi(1,1)=0、phi(2,1)=0.673、
// phi(3,1)=0.270。这里存成 kPhi[第一下标-1][第二下标-1]，第一下标是物种行、第二
// 下标 1..4 是 Fortran 的四列。
//
// 第四列（1.11/0.769/0.322）属于这张表本身，**不是**微量物种那个 phix(4)：alpha
// 矩阵用它的第四列，而 minor 的 salfax 与 ax 的分母用的是物种自己的 phix
//（comp_n2d.F:26 那张 per-物种 的表）。两者搞混不会报错，只会让四个物种一起偏。
//
// 第三个下标在两个文件里都当 **He** 那一行用（minor.F:323-340 的 alfa(3,·) 配的
// 是 pshe，comp.F:292 的 alpha(ihe,3) 用的是同一行），而 ss(3)=1.718 那一项
// Fortran 自己的注释写的是 `for o2,o,n2`（minor.F:136、comp.F:87）与
// `Correction factors for mutual diffusion of helium with o2,o,n2`（minor.F:318、
// comp.F:163）——也就是「氦与氮的互扩散修正」用氮的指数。这是源码的形状，不是
// 我们的选择，照搬。
constexpr double kPhi[3][4] = {
    {0.0, 1.35, 2.16, 1.11},     // 行 1 = o2
    {0.673, 0.0, 1.616, 0.769},  // 行 2 = o
    {0.270, 0.404, 0.0, 0.322},  // 行 3 = he（表上那一行标的是 n2）
};
// ss = (/1.710, 1.749, 1.718/)：diff_fac = (T_interface/273)^(1.75-ss(n)) 的指数。
constexpr double kSs[3] = {1.710, 1.749, 1.718};

// 同一条互扩散链上的两个标量，minor.F:82 与 comp.F:89/94 写的也是同一份数：
// tau=1.86e3 是 ak 的那个 1/tau，t00=273 是 diff_fac 与 (t00/T)^0.25 的参考温度。
// 密度下限 small 反而**不**共享：minor 用 1e-12（minor.F:82），comp 用 1e-9
//（comp.F:95），差三个数量级，所以它留在各自的实现文件里。
constexpr double kTau = 1.86e+3;
constexpr double kT00 = 273.;

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_MUTUAL_DIFFUSION_H_
