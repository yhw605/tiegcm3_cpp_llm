#ifndef TIEGCM_ELECTRODYNAMICS_WEIMER_H_
#define TIEGCM_ELECTRODYNAMICS_WEIMER_H_

#include <array>
#include <expected>
#include <string>
#include <vector>

namespace tiegcm {

// wei05sc.F 的固定维度参数（NetCDF 文件 wei05sc.nc 的维度）。
inline constexpr int kWeiNa = 6;        // bndya
inline constexpr int kWeiNb = 7;        // bndyb（本模型未用）
inline constexpr int kWeiNex = 2;       // 指数拟合常数
inline constexpr int kWeiN1Scha = 19;   // allnkm 第一维
inline constexpr int kWeiN2Scha = 7;    // allnkm 第二维
inline constexpr int kWeiN3Scha = 68;   // allnkm 第三维 / th0s 长度
inline constexpr int kWeiCsize = 28;    // SCHA 系数个数
inline constexpr int kWeiNSchfits = 15;  // EOF 拟合项数
inline constexpr int kWeiMaxTable = 500; // plmtable 行数上限

// 从 wei05sc.nc 读入的模型系数。数组按 Fortran 1-based 语义扁平存储，
// 索引 helper 与 Fortran 列主序读入保持一致。
struct WeimerCoeffs {
  int maxk_scha = 0, maxm_scha = 0, maxl_pot = 0, maxm_pot = 0;
  std::array<double, kWeiNa> bndya{};
  std::array<double, kWeiNex> ex_bndy{}, ex_epot{}, ex_bpot{};
  std::vector<double> th0s;  // (n3_scha)
  // allnkm(i1,i2,i3) 1-based：flat[(i3-1)*n2*n1 + (i2-1)*n1 + (i1-1)]
  std::vector<double> allnkm;
  std::array<int, kWeiCsize> ab{}, ls{}, ms{};
  // epot_schfits(i,j) 1-based (i=1..n_schfits, j=1..csize)：flat[(j-1)*n_schfits+(i-1)]
  std::vector<double> epot_schfits, bpot_schfits;

  double Allnkm(int i1, int i2, int i3) const {
    return allnkm[static_cast<std::size_t>(i3 - 1) * kWeiN2Scha * kWeiN1Scha +
                  static_cast<std::size_t>(i2 - 1) * kWeiN1Scha + (i1 - 1)];
  }
  double EpotFit(int i, int j) const {
    return epot_schfits[static_cast<std::size_t>(j - 1) * kWeiNSchfits + (i - 1)];
  }
  double BpotFit(int i, int j) const {
    return bpot_schfits[static_cast<std::size_t>(j - 1) * kWeiNSchfits + (i - 1)];
  }
};

// 读取 wei05sc.nc。失败时返回错误串。
[[nodiscard]] std::expected<WeimerCoeffs, std::string> LoadWeimerCoeffs(
    const std::string& ncfile);

// 模型类别：电位（epot）或场向电流磁位（bpot）。
enum class WeimerQuantity { kEpot, kBpot };

// Weimer 2005 高纬电位/磁位模型（wei05sc.F 计算核心）。
// 与 Fortran 模块状态一致：SetModel 内部先调 SetBoundary 得 bndyfitr，再算
// esphc/bsphc；scplm 的关联勒让德表按 th0=bndyfitr 缓存。
class WeimerModel {
 public:
  explicit WeimerModel(WeimerCoeffs coeffs);

  // 日期/世界时 -> 偶极倾角（度）。对应 get_tilt。
  static double DipoleTiltDeg(int iyr, int imo, int ida, double ut_hr);
  // 年积日 -> 月/日。对应 cvt2md。
  static void Cvt2md(int iyear, int nda, int* mon, int* day);

  // 给定 IMF 角（度，自北向 +Y）、|B|（nT）、倾角（度）、太阳风速（km/s）、
  // 密度（cm^-3），装配 SCHA 系数（对应 setmodel + setboundary）。
  void SetModel(double angle_deg, double bt, double tilt_deg, double swvel,
                double swden, WeimerQuantity q);

  // 某点的电位（kV）或场向电流因子（uA/m^2）。lat/mlt 单位：度/小时。
  // 落在低纬边界之外时返回 0（fill）。
  double EpotValue(double lat_deg, double mlt) const;
  double MpFac(double lat_deg, double mlt) const;

  double bndyfitr() const { return bndyfitr_; }

 private:
  void SetBoundary(double angle_deg, double bt, double tilt_deg, double swvel,
                   double swden);
  // 关联勒让德表缓存（th0=bndyfitr 改变时重建）。
  void EnsureTable() const;
  double Scplm(int index0, double colat, double* nlm_out) const;
  void CheckInputs(double lat_deg, double mlt, bool* inside, double* phir,
                   double* colat) const;
  void DoRotation(double lat_deg, double lon_deg, double* latout,
                  double* lonout) const;
  double NkmLookup(int k, int m, double th0) const;

  WeimerCoeffs c_;
  double rad2deg_ = 0, deg2rad_ = 0;
  double bndyfitr_ = 0;
  std::array<double, kWeiCsize> esphc_{}, bsphc_{};
  std::array<double, 9> tmat_{};  // 3x3 行主序

  // scplm 缓存（mutable：随 th0 惰性重建；与 epot/bpot 无关，可跨调用复用）。
  mutable double prev_th0_ = -1e30;
  mutable int tablesize_ = 0;
  mutable std::vector<double> colattable_, plmtable_;  // plmtable[j*maxtable+i]
  mutable std::array<double, kWeiCsize> nlms_{};
};

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_WEIMER_H_
