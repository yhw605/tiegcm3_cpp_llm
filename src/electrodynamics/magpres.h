#ifndef TIEGCM_ELECTRODYNAMICS_MAGPRES_H_
#define TIEGCM_ELECTRODYNAMICS_MAGPRES_H_

#include <cstddef>
#include <vector>

namespace tiegcm {

// magpres_g.F 的 magpres_grav。算出地理网格上的压强梯度/重力电流
// je1oD、je2oD（A/cm^2），供 pdynamo 加进发电机右端。
//
// Fortran 只在 idynamo>0 且 current_pg>0 时调用（advance.F:609-633）。
// 这里是那一段的公式，不放进 AdvanceDynamics：DYNAMO=0 时它没有读者。
//
// 下标与 Fortran 相同，从 1 计。等离子体场带经度晕区 i=1..nlon+4 和纬度晕区
// j=0..nlat+1（水平差分要读 i±1、j±1）。磁几何是地理点：i=1..nlon+1，
// j=0..nlat+1。磁场用 bmod(i-2)（ionvel 的同一偏移）；dvec/D 用模式经度
// 本身，i>nlon+1 时改取 i-nlon。这两套下标差 2，照 magpres_g.F:117-242 写。
struct MagpresInput {
  int nlon = 0;
  int nlat = 0;
  int nlevp1 = 0;

  // 等离子体场实际存的那块窗口（缺省是整网格）。水平差分的模板只有 i±1、lat±1、
  // k±1，所以子域调用方给「计算块 + 一圈邻居」就够了：整网格形状在 np16 下每次要
  // 零初始化 45 MB，比内核本身贵一个数量级。几何场不吃这个窗口——它们按绝对下标
  // Geo/Dvec/Interior 读，保持整域。
  int i_lo = 1;
  int j_lo = 0;
  int iw = 0;  // 0 表示用 Nlonp4()

  // (k,i,j)，k 最快。j 从 0 计。
  std::vector<double> z, te, ti, ne, op, o2p, nplus, n2p, nop;
  // 地理点，j 从 0 计，i=1..nlonp1。
  std::vector<double> xb, yb, zb, bmod, alatm;
  // (i,j,3,2)，j=1..nlat。分量顺序与 MagneticGeometry::DvecIdx 相同。
  std::vector<double> dvec, dddarr;

  [[nodiscard]] int Nlonp1() const { return nlon + 1; }
  [[nodiscard]] int Nlonp4() const { return nlon + 4; }
  [[nodiscard]] int Width() const { return iw > 0 ? iw : Nlonp4(); }

  [[nodiscard]] std::size_t Plasma(int k, int i, int j) const {
    return (static_cast<std::size_t>(j - j_lo) * Width() + (i - i_lo)) *
               nlevp1 +
           (k - 1);
  }
  [[nodiscard]] std::size_t Geo(int i, int j) const {
    return static_cast<std::size_t>(j) * Nlonp1() + (i - 1);
  }
  [[nodiscard]] std::size_t Dvec(int i, int j, int comp, int which) const {
    return (static_cast<std::size_t>(j - 1) * Nlonp1() + (i - 1)) * 6 +
           (which - 1) * 3 + (comp - 1);
  }
  [[nodiscard]] std::size_t Interior(int i, int j) const {
    return static_cast<std::size_t>(j - 1) * Nlonp1() + (i - 1);
  }
};

struct MagpresOutput {
  int nlon = 0;
  int nlat = 0;
  int nlevp1 = 0;
  // 与 MagpresInput 同一个意思：只存实际写的那块窗口，缺省是整网格。
  // FillMagpresPeriodicColumns 要的是整网格形状，窗口版别调它。
  int i_lo = 1;
  int j_lo = 1;
  int iw = 0;               // 0 表示用 nlon+4
  std::vector<double> je1;  // (k,i,j)，k 最快
  std::vector<double> je2;

  [[nodiscard]] int Width() const { return iw > 0 ? iw : nlon + 4; }

  [[nodiscard]] std::size_t At(int k, int i, int j) const {
    return (static_cast<std::size_t>(j - j_lo) * Width() + (i - i_lo)) *
               nlevp1 +
           (k - 1);
  }
};

// 串行整域。周期列按 mp_periodic_f3d 的 np=1 分支就地抄。尺寸不够时返回全零。
[[nodiscard]] MagpresOutput MagneticPressureGravity(const MagpresInput& in);

// 只算 i_begin..i_end × lat_begin..lat_end（含端点，且必须在物理列 3..nlon+2
// 与 1..nlat 内），写入调用方已按整网格分配好的 out。这正是 Fortran 的
// magpres_grav 在子域上的口径：每个格子仍用同一组表达式。周期列不在这里填，
// 拼回整网格后调 FillMagpresPeriodicColumns。
void MagneticPressureGravityBlock(const MagpresInput& in, int i_begin,
                                  int i_end, int lat_begin, int lat_end,
                                  MagpresOutput* out);

// mp_periodic_f3d 的 np=1 分支：把内侧列抄进四个周期列。
void FillMagpresPeriodicColumns(MagpresOutput* out);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_MAGPRES_H_
