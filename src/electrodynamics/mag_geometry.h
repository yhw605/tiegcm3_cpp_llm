#ifndef TIEGCM_ELECTRODYNAMICS_MAG_GEOMETRY_H_
#define TIEGCM_ELECTRODYNAMICS_MAG_GEOMETRY_H_

#include <cstddef>
#include <expected>
#include <string>
#include <vector>

#include "apex.h"
#include "grid.h"
#include "mag_grid.h"

namespace tiegcm {

// 完整的发电机磁几何，对应 getapex.F/apxparm 加 cons.F/consdyn 装配出的
// magfield_module 数组。这是 pdynamo 的直接输入。
//
// 三套索引，全部 1-based（ylatg 例外，含 j=0）：
//   地理带晕网格  i=1..nlonp1, j=0..nlatp1  -> Geo(i,j)
//   地理内点      i=1..nlonp1, j=1..nlat    -> Interior(i,j)
//   磁网格        i=1..nmlonp1, j=1..nmlat  -> Mag(i,j)
// 多维数组（av/rjac/dvec/wt）把慢变的 (i,j) 放外层，(k,m)/(n) 放内层。
struct MagneticGeometry {
  int nlon = 0, nlonp1 = 0, nlat = 0, nlatp1 = 0;
  int nmlon = 0, nmlonp1 = 0, nmlat = 0;

  // 地理坐标（弧度）。ylatg 直接用 j=0..nlatp1 索引（含两极晕点）；
  // ylong 用 i-1 索引，i=1..nlonp1。
  std::vector<double> ylatg, ylong;

  // 地理带晕网格量（大小 (nlatp1+1)*nlonp1）。
  std::vector<double> alatm, alonm;   // 磁纬/磁经（弧度，alatm 已按 ylatm 末值截断）
  std::vector<double> xb, yb, zb;     // 磁场北/东/下分量（高斯）
  std::vector<double> bmod;           // 磁场强度（高斯）
  std::vector<double> p;              // 1e5*|sim/si|/(bmag*d)
  std::vector<double> rjacd;          // rjac 行列式 = f
  std::vector<double> dim, djm;       // 磁插值经/纬分数
  std::vector<int> im, jm;            // 磁插值经/纬基点
  std::vector<double> av;             // (nlonp1,nlatp1+1,3,2) 磁基向量 a1,a2
  std::vector<double> rjac;           // (nlonp1,nlatp1+1,2,2) 磁坐标对地理的导数

  // 地理内点量（大小 nlat*nlonp1）。
  std::vector<double> dvec;           // (nlonp1,nlat,3,2) d1,d2
  std::vector<double> dddarr, be3arr; // D 与按 90km 缩放的 B_e3
  std::vector<double> cslatm, snlatm; // cos/sin(alatm)
  std::vector<double> cslonm, snlonm; // cos/sin(alonm)

  // 地理一维三角量。
  std::vector<double> cslatg, snlatg; // (0:nlatp1) cos/sin(ylatg)
  std::vector<double> cslong, snlong; // (nlonp1) cos/sin(ylong)

  // 磁网格 -> 地理插值（大小 nmlat*nmlonp1；wt 再乘 4）。
  std::vector<double> gdlatdeg, gdlondeg;  // 每个磁点的地理纬/经（度）
  std::vector<int> ig, jg;                 // 地理插值基点
  std::vector<double> wt;                  // (4,nmlonp1,nmlat) 双线性权重

  // consdyn：theta 坐标导数（大小 nmlat）。
  std::vector<double> dt0dts, dt1dts;

  [[nodiscard]] std::size_t Geo(int i, int j) const {
    return static_cast<std::size_t>(j) * nlonp1 + (i - 1);
  }
  [[nodiscard]] std::size_t Interior(int i, int j) const {
    return static_cast<std::size_t>(j - 1) * nlonp1 + (i - 1);
  }
  [[nodiscard]] std::size_t Mag(int i, int j) const {
    return static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
  }
  [[nodiscard]] std::size_t AvIdx(int i, int j, int k, int m) const {
    return Geo(i, j) * 6 + (m - 1) * 3 + (k - 1);
  }
  [[nodiscard]] std::size_t RjacIdx(int i, int j, int k, int m) const {
    return Geo(i, j) * 4 + (m - 1) * 2 + (k - 1);
  }
  [[nodiscard]] std::size_t DvecIdx(int i, int j, int k, int m) const {
    return Interior(i, j) * 6 + (m - 1) * 3 + (k - 1);
  }
  [[nodiscard]] std::size_t WtIdx(int n, int i, int j) const {
    return Mag(i, j) * 4 + (n - 1);
  }
};

// 装配完整磁几何。date 为年+小数（磁场历元），dynamo 为 cons.F 的发电机标志
// （<=0 无发电机，dt1dts=0；>0 有发电机）。apex 必须已可调用（内部会先 Setup）。
[[nodiscard]] std::expected<MagneticGeometry, std::string>
SetupMagneticGeometry(double date, const Grid& grid, const MagneticGrid& mgrid,
                      ApexBackend& apex, int dynamo);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_MAG_GEOMETRY_H_
