#ifndef TIEGCM_ELECTRODYNAMICS_MAG_GRID_H_
#define TIEGCM_ELECTRODYNAMICS_MAG_GRID_H_

#include <vector>

#include "grid.h"

namespace tiegcm {

// 发电机磁网格（cons.F 的 consdyn）。单位弧度。
// ylatm 非均匀：等距于辅助角 theta0，再按 r0/r1/alfa 映射到磁纬，
//   赤道附近压缩、向极区拉伸。ylatm(1)=-π/2、ylatm(nmlat)=+π/2 取极点原值。
// ylonm 均匀：-π + (i-1)*dlonm，i=1..nmlon+1，末点 = +π（经度周期）。
struct MagneticGrid {
  int nmlat = 0;               // 3*2^nres + 1
  int nmlon = 0;               // 5*2^(nres-1)
  std::vector<double> ylatm;   // nmlat
  std::vector<double> ylonm;   // nmlon + 1
  std::vector<double> rcos0s;  // nmlat：sqrt((1+tanths²)/(1+tanth0²))，极点=1
  // consdyn 的 table(:,2)（cons.F:488-515）：91 项，索引 0..90 对应 Fortran
  // 1..91。table(i,1)=(i-1)*dtheta（θ0，dtheta=π/180），table(i,2) 是 7 次
  // Newton 迭代解出的 θ0，使 ylatm 正向映射（θ0→λs）像为 (i-1)°。pthreed 的
  // 场线垂直插值用它把足点磁纬 λ 反查回 θ0，再定位到 ylatm 网格行。
  std::vector<double> table2;  // 91

  [[nodiscard]] static MagneticGrid FromGrid(const Grid& grid);
};

// 历史文件里的 mlon/mlat/mlev/imlev。经纬来自 cons.F 的 gmlon=ylonm*rtd、
// gmlat=ylatm*rtd；层来自 zpbot_dyn=-8.25、zpibot_dyn=-8.5，步长与地理 dlev 相同。
struct MagneticHistoryAxes {
  std::vector<double> mlon;
  std::vector<double> mlat;
  std::vector<double> mlev;
  std::vector<double> imlev;

  [[nodiscard]] static MagneticHistoryAxes FromGrid(const Grid& grid);
};

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_MAG_GRID_H_
