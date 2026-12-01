#ifndef TIEGCM_COMPOSITION_COMP_O2O_H_
#define TIEGCM_COMPOSITION_COMP_O2O_H_

#include <array>
#include <cstddef>

#include "constants.h"
#include "field.h"
#include "grid.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// chemrates_module 的 fs（chemrates.F:84 声明、154 按 lon0:lon1/nlevp1/3/0:3/
// lat0:lat1 分配）：主成分 O2、O、He 那一组隐式化学链的系数。Fortran 是一个五
// 下标数组 `fs(i,k,isp,m,lat)`，这里拆成「每个物种行一个 Field<4>」，每个的下标
// 是 (k, i, m, lat)：
//   at(isp, k, i, m, lat)，isp=1..3 是 O2/O/He 那一行；m=0 是该行的净源，
//   m=1..3 是损失矩阵那一行的三列。
// 全树只有两个当事人：写者是 comp_o2o（comp_o2o.F，18 处），读者是 comp（comp.F，
// 6 处），加上 chemrates.F 的声明与分配——没有第三个读者，所以它不住在 State 里，
// 而是像 MinorScratch 一样由编排层持有、串在这两个调用之间。
//
// 顶层 k=lev1 那一格 Fortran **从来不写**（comp_o2o.F 的 k 循环上界是 lev1-1），
// comp 也只读到 lev1-1。这里照搬：构造时它是 0，此后一直是 0。
class MajorChemistry {
 public:
  MajorChemistry() = default;
  MajorChemistry(const Grid& grid, int lon0, int lon1, int lat0, int lat1);

  [[nodiscard]] double& at(const int isp, const int k, const int i, const int m,
                           const int lat) {
    return rows_[static_cast<std::size_t>(isp - 1)](k, i, m, lat);
  }
  [[nodiscard]] const double& at(const int isp, const int k, const int i,
                                 const int m, const int lat) const {
    return rows_[static_cast<std::size_t>(isp - 1)](k, i, m, lat);
  }

  // 整个物种行。(k, i, m, lat) 的下标范围在构造时定死，测试要靠它逐元素比对两条
  // 调用路径，所以这里给出 Field 本身而不是只给 at()。非const 那份是给测试灌哨兵
  // 用的（Fortran 的整块清零语义在 fs 上没有对应写法，comp_o2o 自己覆写它写的每一
  // 格）。
  [[nodiscard]] Field<4>& row(const int isp) {
    return rows_[static_cast<std::size_t>(isp - 1)];
  }
  [[nodiscard]] const Field<4>& row(const int isp) const {
    return rows_[static_cast<std::size_t>(isp - 1)];
  }

 private:
  std::array<Field<4>, 3> rows_;
};

// comp_o2o（comp_o2o.F:2-168）：装配 fs。逐纬度调用（dynamics.F:938-953），排在
// duv（893）之后、comp（960）之前，是本步化学与输运的最后一段准备工作。
//
// 实参表的时间层是齐的：带时间维的十二个量全取 time_level，dynamics.F 传的是
// itp（940-948），连 elden 本步刚写过 itc 的 o2p 也取 itp——这与隔壁 comp_no 那种
// 「n2d 取 itc、n4s 取 itp」的混层不同，这里没有可混的东西。不带时间维的三个
// （n2p/nplus/nop）是 elden 写的三维场。
//
// 三处容易按习惯抄错的地方，都在「界面怎么平均」上：
//   · rj/qo2p/qop 三条是算术平均 0.5(f(k)+f(k+1))；beta8 也是算术平均，但整份
//     文件里只有它一条不带任何密度因子（pox1 第三行）。
//   · 体复合那一项里的电子密度是**几何**平均 sqrt(ne(k)*ne(k+1))（comp_o2o.F:87），
//     不是平均之后自乘，也不是邻层插值。
//   · 分子量在这份文件里两种写法并存：产生/损失用的是除法（`n4s/rmass_n4s`、
//     `no/rmass_no`、`n2d/rmass_n2d`），而写进 fs 的那六行用的是乘法
//     （`rmassinv_o1`、`rmass_o2`、`rmassinv_o2`）。除法与「乘以一个预先算好的
//     倒数」在二进制下不等价，所以照搬各自的写法，不要统一——这与 comp_no/
//     comp_n4s 整份都用 rmassinv 乘法不同。
//
// He 那一行与那一列被硬编码为 0（comp_o2o.F:130-136，注释 `Helium prod/loss set
// to zero for now`）⇒ 主成分链里 He 没有化学，只有扩散。
void CompO2O(const DerivedConstants& constants, const State& state,
             int time_level, const ThermalWorkspace& work, int lev0, int lev1,
             int lon0, int lon1, int lat, MajorChemistry* fs);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_COMP_O2O_H_
