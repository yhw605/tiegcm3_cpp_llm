#ifndef TIEGCM_DYNAMICS_CONSTANTS_H_
#define TIEGCM_DYNAMICS_CONSTANTS_H_

#include <cmath>
#include <vector>

#include "grid.h"

namespace tiegcm {

// cons.F 的 zbound = 136.291/sqrt(2)*1e5 cm。潮汐未加上时的位势下边界。
[[nodiscard]] inline double BackgroundGeopotential() {
  return 136.291 / std::sqrt(2.0) * 1.0e5;
}

// cons.F 里这一步用到的常数。t0 在 init_lbc 里被清成 0，这里保持为 0。
class DerivedConstants {
 public:
  // eddy_dif: 0/1 开关（input.F:750-753，>0 用 DOY 相关涡扩散）。
  static constexpr int kEddyDays = 366;
  DerivedConstants(const Grid& grid, int step_seconds, int eddy_dif);

  [[nodiscard]] double RmassO2() const { return 32; }
  [[nodiscard]] double RmassO1() const { return 16; }
  [[nodiscard]] double RmassHe() const { return 4; }
  [[nodiscard]] double RmassN2() const { return 28; }
  [[nodiscard]] double RmassNo() const { return 30; }
  // N(4S) 的摩尔质量，cons.F:63 写的就是 14（不是 N2 的 28）。qjoule_ti 用它给
  // N+ 加权平均离子质量（qjoule.F:63-64）。
  [[nodiscard]] double RmassN4s() const { return 14; }
  // N2D 与 Ar 的分子量（cons.F:64）。14 与 RmassN4s 同值但不同源，分开写是为了
  // 让 minor 的每个物种都能指回自己那一行。
  [[nodiscard]] double RmassN2d() const { return 14; }
  [[nodiscard]] double RmassAr() const { return 40; }
  // brn2d = 0.6（cons.F:33）：N2 的光离解里进入 N(2D) 分支的比例，comp_n2d 的
  // 产生项与下边界都乘它。
  [[nodiscard]] double Brn2d() const { return 0.6; }
  // hor(nlat) = 0.25（cons.F:41）：涡流扩散的水平变率幅值。全树没有任何地方改写
  // 它，所以这里是一个数而不是一个按 j 的数组；minor 的 dfactor（minor.F:400-410）
  // 与 comp 用它都是同一个值。
  [[nodiscard]] double Hor() const { return 0.25; }
  // nob(nlat) = 4.0e6（cons.F:39，注释写着 "N(NO) LBC from old /RUNMDS/"）：NO 的
  // 下边界数密度（cm^-3）。Fortran 把它声明成按纬度的数组，但初值是纯量广播、全树
  // 只有 comp_no.F:99 读它而没有第二处写它，所以这里与上面的 Hor() 同样处理成一个数。
  [[nodiscard]] double Nob() const { return 4.0e6; }
  // O+ 的相对原子质量，cons.F:64。oplus 用它算双极扩散系数
  // dj = k_B/(m_p*rmass_op*vni) 与 gmr = G*rmass_op/(2*R)（oplus.F:374/446）。
  [[nodiscard]] double RmassOp() const { return 16; }
  [[nodiscard]] double RmassCo2() const { return 44; }
  [[nodiscard]] double RmassInvO2() const { return 1.0 / 32; }
  [[nodiscard]] double RmassInvO1() const { return 1.0 / 16; }
  [[nodiscard]] double RmassInvHe() const { return 1.0 / 4; }
  [[nodiscard]] double RmassInvN2() const { return 1.0 / 28; }
  [[nodiscard]] double RmassInvNo() const { return 1.0 / 30; }
  // N2D 的摩尔质量在 Fortran 里写的就是 14（cons.F:64），不是 N2 的 28。照搬，
  // 不要"顺手修好"——它进了 elden 的 nplus 分母与 n2 生成项。
  [[nodiscard]] double RmassInvN2d() const { return 1.0 / 14; }
  [[nodiscard]] double RmassInvN4s() const { return 1.0 / 14; }

  [[nodiscard]] double Avo() const { return 6.023e23; }
  [[nodiscard]] double Boltz() const { return 1.38e-16; }
  [[nodiscard]] double P0() const { return 5.0e-4; }
  [[nodiscard]] double Gask() const { return 8.314e7; }
  [[nodiscard]] double Grav() const { return 870; }
  [[nodiscard]] double Re() const { return 6.37122e8; }
  [[nodiscard]] double ReInv() const { return 1.0 / 6.37122e8; }
  [[nodiscard]] double Tsurplus() const { return 5.11 * 1.602e-12; }
  // cons.F:45 的 evergs = 1.602e-12（1 eV = 1.602e-12 erg）。qjion 与 settei 把
  // 以 eV 计的电离/加热率换成 erg/s/g 时全程乘它。
  [[nodiscard]] double Evergs() const { return 1.602e-12; }
  [[nodiscard]] double Dtsmooth() const { return 0.95; }
  [[nodiscard]] double DtsmoothDiv2() const { return 0.5 * (1.0 - 0.95); }
  [[nodiscard]] double Zbound() const { return zbound_; }

  // cons.F:269/271-272 的 pi=4*atan(1)、rtd=180/pi、dtr=pi/180。oplus 用 dtr 把
  // 太阳天顶角与 80/100 度的昼夜判据放在同一单位里（oplus.F:287-292），用 rtd
  // 把磁纬弧度换成度进 O+ floor 的纬度高斯（oplus.F:1031）。
  [[nodiscard]] static double Pi() { return 4.0 * std::atan(1.0); }
  [[nodiscard]] static double Dtr() { return Pi() / 180.0; }
  [[nodiscard]] static double Rtd() { return 180.0 / Pi(); }

  [[nodiscard]] double Dz() const { return dz_; }
  [[nodiscard]] double Dzgrav() const { return grav_ / gask_; }
  [[nodiscard]] double Dtx2inv() const { return dtx2inv_; }
  [[nodiscard]] double Shapiro() const { return shapiro_; }
  [[nodiscard]] double Expzmid() const { return expzmid_; }
  [[nodiscard]] double ExpzmidInv() const { return expzmid_inv_; }

  [[nodiscard]] double Dphi() const { return dphi_; }
  // cons.F:286 的 dipmin = sin(dlat*2*dtr)。dlat*dtr 就是纬度间距的弧度 dphi_，
  // 所以 dipmin = sin(2*dphi_)。settei（settei.F:307-310）与 magfield 都用它给
  // 磁倾角设下限，防止赤道附近 1/sin 型项爆炸。
  [[nodiscard]] double Dipmin() const { return std::sin(2.0 * dphi_); }
  [[nodiscard]] double Dlamda() const { return dlamda_; }
  [[nodiscard]] double Dphi2div3() const { return dphi_2div3_; }
  [[nodiscard]] double Dphi1div12() const { return dphi_1div12_; }
  [[nodiscard]] double Dlamda2div3() const { return dlamda_2div3_; }
  [[nodiscard]] double Dlamda1div12() const { return dlamda_1div12_; }

  // 下标与 Fortran 相同，从 1 计。k = nlev+1 的 expz 为 0。
  [[nodiscard]] double Expz(int k) const;
  [[nodiscard]] double T0(int k) const;
  // 涡扩散背景。day 是年积日 1..366（Fortran iday，advance_day 折完的值；
  // 越界会被钳到 [1,366]，Fortran 侧 iday 不可能出这个范围）。
  // eddy_dif<=0 时 366 天都是同一份常数廓线（cons.F:243-254）；
  // eddy_dif>0 时是逐日的 9 系数傅里叶 + 逐层 expdz（cons.F:208-235）。
  // difk 与 dift 在 prndtl=1（cons.F:44）下是同一份数，xmue(k)=difk(k)，
  // k = nlev+1 时取 difk(nlev)——下面这个别名不是第二条廓线：
  // comp 读 difk(k,iday)（comp.F:489-493），minor 读同一条（minor.F:428-441）。
  [[nodiscard]] double Dift(int k, int day) const;
  [[nodiscard]] double Difk(int k, int day) const { return Dift(k, day); }
  // j 可以是 -1、0、nlat+1、nlat+2。
  [[nodiscard]] double Cs(int j) const;
  [[nodiscard]] double Racs(int j) const;
  // cor = 2*omega*sin(phi)，tan(phi)。j 从 1 到 nlat。eddy_dif = 0 时
  // xmue(k) = difk(k)，k = nlev+1 时等于 difk(nlev)。
  [[nodiscard]] double Cor(int j) const;
  [[nodiscard]] double TanPhi(int j) const;
  [[nodiscard]] double Xmue(int k, int day) const;

  // ringfilter 的极区范围与分块数，cons.F:331-361。
  [[nodiscard]] int NlatFilter() const { return nlat_filter_; }
  // ringfilter.F:27-38 的 nchnk：lat 落在离哪一极 nlat_filter 圈以内，就取
  // chunk_array 的对应项；圈外返回 0，调用方据此整条纬圈直接跳过。
  [[nodiscard]] int FilterChunks(int lat) const;

  // 日地距离引起的太阳辐射变化。与 init.F / advance_day 相同。
  [[nodiscard]] static double SolarDistanceFactor(int day);
  // newton.F 里的 CO2 混合比。seconds 是世界时的秒数。
  [[nodiscard]] static double Co2MixingRatio(int year, int day, double seconds);

 private:
  double grav_ = 870;
  double gask_ = 8.314e7;
  double zbound_ = 0;
  double dz_ = 0;
  double dtx2inv_ = 0;
  double shapiro_ = 0;
  double expzmid_ = 0;
  double expzmid_inv_ = 0;
  double dphi_ = 0;
  double dlamda_ = 0;
  double dphi_2div3_ = 0;
  double dphi_1div12_ = 0;
  double dlamda_2div3_ = 0;
  double dlamda_1div12_ = 0;
  int nlev_ = 0;
  int nlat_ = 0;
  int nlat_filter_ = 0;
  std::vector<int> chunk_array_;
  std::vector<double> expz_;
  std::vector<double> dift_;
  std::vector<double> cs_;
  std::vector<double> racs_;
  std::vector<double> cor_;
  std::vector<double> tanphi_;
};

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_CONSTANTS_H_
