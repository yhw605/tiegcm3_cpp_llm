#ifndef TIEGCM_CORE_INPUT_H_
#define TIEGCM_CORE_INPUT_H_

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "grid.h"
#include "model_time.h"

namespace tiegcm {

struct Calendar {
  int start_year = 0;
  int start_day = 0;
  int advance = 0;
};

struct SourceSpec {
  std::filesystem::path file;
  ModelTime start;
};

struct HistoryWindow {
  ModelTime start;
  ModelTime stop;
  ModelTime interval;
};

struct HistorySpec {
  // 时间窗序列（>=1；[0] 是第一窗）。Fortran 的 PRISTART/PRISTOP/PRIHIST
  // 允许多组（mxseries=10，次历史 50 组），JSON 里 start/stop/interval 既可
  // 以是单个 [day,hr,min,sec]，也可以是这种四元组的数组；三者组数必须一致。
  // 单组写法与原来逐字节等价。
  std::vector<HistoryWindow> series;
  std::filesystem::path output;
  int max_histories = 0;
  std::vector<std::string> fields;
  // 次历史变量的字节数（Fortran 的 sech_nbyte，input.F:1536 缺省 4，只许 4/8）。
  // primary 段忽略它（主历史恒 double）。
  int sech_nbyte = 4;
};

struct BoundaryFiles {
  std::filesystem::path gswm_mi_di;
  std::filesystem::path gswm_mi_sdi;
  std::filesystem::path gswm_nm_di;
  std::filesystem::path gswm_nm_sdi;
  // 三者与 GSWM 互斥。SABER 与 TIDI 可以同时给；CTMT 单独给。
  std::filesystem::path saber_ncfile;
  std::filesystem::path tidi_ncfile;
  std::filesystem::path ctmt_ncfile;
  // 背景下边界（bgrd_data.F）：SABER/WINDII-HRDI 的 T/U/V/Z，只支 2.5° 网格。
  // 与上面三者与 GSWM 都不互斥——它是背景的替代，不是扰动。
  std::filesystem::path bgrddata_ncfile;
};

// advance.F set_index 的一行：日、时、分、秒、值。
struct IndexSample {
  int day = 0;
  int hour = 0;
  int minute = 0;
  int second = 0;
  double value = 0;
};

struct ForcingSpec {
  std::string potential_model;
  double power = 0;
  bool power_set = false;
  double ctpoten = 0;
  double f107 = 0;
  double f107a = 0;
  bool f107_set = false;
  bool f107a_set = false;
  bool ctpoten_set = false;
  std::filesystem::path he_coefs;
  // Weimer 2005 的常值 IMF / 太阳风。键可省。WEIMER 时每一项要么写常值、
  // 要么写对应的 *_time，要么由 imf_ncfile 提供。wei05sc 可省，省了就用
  // data/wei05sc.nc。
  double bx_imf = 0;
  double by_imf = 0;
  double bz_imf = 0;
  double swvel = 0;
  double swden = 0;
  bool bx_imf_set = false;
  bool by_imf_set = false;
  bool bz_imf_set = false;
  bool swvel_set = false;
  bool swden_set = false;
  std::vector<IndexSample> bx_imf_time;
  std::vector<IndexSample> by_imf_time;
  std::vector<IndexSample> bz_imf_time;
  std::vector<IndexSample> swvel_time;
  std::vector<IndexSample> swden_time;
  // input.F 的 *_time 数组，覆盖同名常值。kp_time 会让 power/ctpoten 按
  // hp_from_kp/ctpoten_from_kp 现算（与 advance.F:292-302 相同）。
  std::vector<IndexSample> power_time;
  std::vector<IndexSample> ctpoten_time;
  std::vector<IndexSample> kp_time;
  std::vector<IndexSample> f107_time;
  std::vector<IndexSample> f107a_time;
  // AL 指数没有物理读者，只进历史。
  double al = 1.0e36;
  bool al_set = false;
  std::vector<IndexSample> al_time;
  // Joule 加热乘子（qjoule.F:137-139）。namelist 缺省 1.5（input.F:623-626）。
  double joulefac = 1.5;
  // indices_interp=0 时时间序列取左端点，不线性插值。默认 1。
  bool indices_interp = true;
  std::filesystem::path wei05sc;
  std::filesystem::path imf_ncfile;
  // 空着不用 GPI。非空时，没写的 f107/f107a/power/ctpoten 由 getgpi 每步补上。
  std::filesystem::path gpi_ncfile;
  // 空着走 EUVAC（ssflux）。非空时每步太阳通量由该文件的 get_soldata 插值
  // 给出（qrj.F init_sflux 的 else 分支），不再乘 sfeps。
  std::filesystem::path see_ncfile;
  // 任一非空就把 potential_model 改成 AMIE（input.F:759-764）。amie_ibkg 默认 0。
  std::filesystem::path amienh;
  std::filesystem::path amiesh;
  int amie_ibkg = 0;
  // 未写时是 1e36（input.F 的 spval）。SAPS 在那种情况下用 GPI 的 fkp；
  // 没有 GPI 文件时按模块初值 0。
  double kp = 1.0e36;
  bool kp_set = false;
};

// 物理过程开关，对应 namelist 的 DYNAMO/AURORA/CALC_HELIUM/CURRENT_PG/
// CURRENT_KQ。默认值取 input.F 的默认：dynamo=1（738-739）、aurora=1
// （532-534）、calc_helium=1（699-701）、current_pg=1（305）、current_kq=0
// （306）。第六个降级开关 POTENTIAL_MODEL 留在 forcing 里——它选的是高纬电位
// 模型这份外强迫，不是某个过程的开关。
// physics 段整段可省（沿用上面这组默认）；写了就必须五个键齐全。
// eclipse / eclipse_list 可省：doEclipse 默认 .false.（input.F:324），
// 路径空着就用 data/eclipse_list.nc。
struct PhysicsSpec {
  bool dynamo = true;
  bool aurora = true;
  bool calc_helium = true;
  bool current_pg = true;
  bool current_kq = false;
  bool eclipse = false;
  std::filesystem::path eclipse_list;
  // SAPS、太阳质子、高能电子、cion。默认都关（input.F）。
  bool saps = false;
  std::filesystem::path subaur_data;
  bool add_sproton = false;
  bool add_helectron = false;
  bool use_cion = false;
  // #ifdef GAMERA。默认关，一天算例不进这条路径。开着时 gamera_ncfile
  // 是 REMIX 收到的那两块缓冲（gvar/avar），不是经验极光。
  bool gamera = false;
  std::filesystem::path gamera_ncfile;
  // oneway 为真时不走那两块缓冲，改读 MIX 的 netCDF4 组（mage_oneway.F）。
  // 默认关（input.F:325）。开着时必须同时打开 gamera，并给出 mixfile。
  bool oneway = false;
  std::filesystem::path mixfile;
  // N2 高层对数外推（comp.F:990-1015）：O2+O+He~=1 的地方让 N2 按数密度
  // 而不是质量混合比定标。默认关（input.F:321）。
  bool enforce_n2 = false;
};

// nudge.F90。整段可省。写出文件之后，没写的松弛参数按 inp_lbc：
// 海绵 0、delta 与 power 为 1、alpha 为 0。lbc/f4d 没写就是全关，运行时不读文件。
struct NudgeFieldSpec {
  std::string name;
  bool lbc = false;
  bool volume = false;
};

struct NudgeSpec {
  std::string prefix;
  std::vector<std::filesystem::path> files;
  std::string postfix;
  std::vector<NudgeFieldSpec> fields;
  bool use_refdate = false;
  int ref_year = 0;
  int ref_doy = 0;
  // 下面三项不来自 nudge 键，打开文件时由日历和网格填上。
  int start_year = 0;
  int start_day = 0;
  double zibot = -7;
  double sponge_deg = 0;
  double sponge_lev = 0;
  double delta_deg = 1;
  double delta_lev = 1;
  double power_h = 1;
  double power_v = 1;
  double alpha = 0;
};

struct MpiSpec {
  int ntask_lat = 0;
  int ntask_lon = 0;
};

// 电离层推进的数值参数，对应 namelist 的 COLFAC/OPDIFFCAP/OPDIFFRATE/OPDIFFLEV/
// OPFLOOR/OPRATE/OPLEV/OPLATWIDTH。整段可省，逐键也可省——每个键自己按
// input.F:618-683 的默认取值，而那一组的默认全是「关」：三个 cap/floor 幅度取
// 0.，两个过渡高度保持「未给」哨兵（Fortran 用 spval 判，这里用 optional）。
// 参考算例一个都没给，所以判到位形走的是关闭分支；开启分支只有闭式单元测试。
//
// COLFAC 是 O+~O 共振碰撞因子，lamdas（conductivity.F）与 oplus（oplus.F:371）
// 共用同一个 namelist 键，因此这里只存一份，两个消费者都得从这里取。
struct IonosphereSpec {
  double colfac = 1.5;
  // 双极扩散的随高度上限：dj <= cap/(1+exp(rate*(z-lev)))。三个键任一不满足
  // （cap=0、rate=0、lev 未给）整条分支就不执行（oplus.F:391-402）。
  double opdiffcap = 0;
  double opdiffrate = 0;
  std::optional<double> opdifflev;
  // O+ 的「平滑下限」：
  // opfloor*exp(-(rlatm/rtd/latwidth)^2)/(1+exp(-rate*(z-lev)))。
  // 四个键里任意为 0 或未给就整条关掉（oplus.F:1024-1037）。
  double opfloor = 0;
  double oprate = 0;
  std::optional<double> oplev;
  double oplatwidth = 0;
  // settei.F 用到的四个电子/离子温度参数，全部沿用 input.F 的默认：
  // et=.false.（322）、electron_heating 默认 6（684，即 Smithtro & Solomon 2008
  // 六阶公式；只能取 4 或 6）、te_cap=ti_cap=10000（318-319）。参考算例一个都
  // 没给，所以走默认分支。
  bool et = false;
  int electron_heating = 6;
  double te_cap = 10000.0;
  double ti_cap = 10000.0;
};

// 地磁输入。igrf_coeffs 指向 IAGA V-MOD 格式的 IGRF 系数文本文件；不写这一段
// 就沿用 apex.F90 里写死的那张表（Fortran 原版行为）。
struct MagneticSpec {
  std::filesystem::path igrf_coeffs;
};

// 一天算例用到的 JSON。Load 拒绝缺键、类型错误和未识别的键。
struct Input {
  std::string label;
  Calendar calendar;
  Grid grid;
  int step_seconds = 0;
  int nstep_sub = 0;
  std::int64_t nstep = 0;
  // input.F 的 tide(10)/tide2(2)：半日潮与全日潮的振幅/相位。Hough 下边界
  // 见 forcing/hough.h；零值只影响历史里的 dtide/sdtide。
  std::array<double, 10> tide{};
  std::array<double, 2> tide2{};
  // input.F 的 tide3m3(2)：2 日波的振幅/相位。Fortran 只要有任一分量 > 0 就
  // 直接 shutdown（input.F:521-523），即该功能从未真正存在；C++ 同口径拒绝，
  // 缺省/零值照常跑。
  std::array<double, 2> tide3m3{};
  // input.F 的 eddy_dif：0/1 开关。>0 用 DOY 相关涡扩散（cons.F:188-235），
  // 否则常数廓线。缺省 0（input.F:750-753，ispval/≤0 → 0）。
  int eddy_dif = 0;
  // input.F 的 duff：N(2D)+O2->NO+O 速率取 Duff et al.(2003) 还是常数
  // 5.0e-12（chemrates.F:261）。缺省 false（input.F:326）。
  bool duff = false;
  SourceSpec source;
  HistorySpec primary;
  HistorySpec secondary;
  BoundaryFiles boundary;
  ForcingSpec forcing;
  PhysicsSpec physics;
  IonosphereSpec ionosphere;
  std::optional<MagneticSpec> magnetic;
  std::optional<MpiSpec> mpi;
  std::optional<NudgeSpec> nudge;
  // hpss_path：HPSS 归档目录（input.F:43/203/271，缺省空=不建 dispose 脚本）。
  // 非空时 0 号秩建 dispose_<pid>.hsi，每写完一卷历史追加 hsi put + annotate。
  std::string hpss_path;
  std::vector<std::string> warnings;

  static std::expected<Input, std::string> Load(
      const std::filesystem::path& path);
};

}  // namespace tiegcm

#endif  // TIEGCM_CORE_INPUT_H_
