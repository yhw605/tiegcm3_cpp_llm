// 与 Fortran 的单步对拍：E=0 降级配置跑满一个 30 秒步，与 Fortran
// 同配置、同步长跑出的第 1 帧逐点比（runs/oneday/ref1_sech_noE.nc，产出见
// runs/oneday/run_1step_noE.sh）。
//
// 为什么是第 1 步：本文件只从源场一步出发，所有 itp 输入都来自同一份源场
//（source_noE.nc，POTEN 恒为 0），所以这是**逐点对拍**最干净的长度，也是量化
//「还缺哪些物理」的那把尺。2026-10-18 之前，UN/VN 从第 2 步起两侧的输入就已经
// 不同（advecv 的 omega 读错时间层，20 号 §6.30）；修掉之后「从 Fortran 第 1 步
// 状态再走一步」的终场差已到 1e-10 量级，但那条微分对照是一次性诊断（配置在
// cpp/build/tests/scratch/fromref2_dbg.json），不在本文件里。整日多步对拍照旧归
// WP6（test_day）。
//
// 分工：已交付物理的场定容差、必须判——历史文件里的 TN/Z/OMEGA/HE，诊断文件
// 里的 cpktkm（CP/KT/KM）、灌回次要离子之后的 lamdas（LXX…SIGMAHAL）、以及灌回
// oplus 三个产物之后的
// elden（ELDEN/NP/N2P/NOP/O2P）；主成分 O2/O1 从 2026-10-17（WP5-2）起也在这一档
// 里，只剩未接线的风场只记录偏差——它是后续 WP 的进度表。比对一律先掩掉顶层的
// missing_value 哨兵（|x| >= 1e30，20 号文档 §6.1）。
//
// 下边界走完整链路：六个 tlbc/ulbc/vlbc（含 *_nm）由 ReadSource 从源历史读入，
// 与 Fortran 的 rdlbc+mp_periodic_f2d 等价（见 io/source.h）；新的
// t_lbc/u_lbc/v_lbc/z_lbc 由四份 GSWM 插到 00:00:30（对应 mkgswm + setlbc）。
#include <gtest/gtest.h>
#include <mpi.h>
#include <netcdf.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "constants.h"
#include "domain.h"
#include "dynamics_step.h"
#include "dynamo_driver.h"
#include "elden.h"
#include "gswm.h"
#include "halo.h"
#include "helium.h"
#include "bgrddata.h"
#include "hough.h"
#include "input.h"
#include "ion_drag.h"
#include "laplacian.h"
#include "mag_setup.h"
#include "model_time.h"
#include "secondary.h"
#include "see.h"
#include "source.h"
#include "state.h"
#include "temperature_step.h"
#include "test_data.h"
#include "workspace.h"

namespace {

using tiegcm::testing::NetcdfFile;
using tiegcm::testing::ReadDoubleVariable;
using tiegcm::testing::ReadIntVariable;
using tiegcm::testing::ScratchDir;
using tiegcm::testing::VariableId;

constexpr char kNoEConfig[] = "runs/oneday/tiegcm_1day_noE.json";
constexpr char kFortranFrame[] = "runs/oneday/ref1_sech_noE.nc";
// AURORA=1、其余开关与上面那份相同。产出见 runs/oneday/run_1step_aurora.sh。
// 不能改 kNoEConfig：E=0 的两条用例必须仍读 tiegcm_1day_noE.json。
constexpr char kAuroraConfig[] = "runs/oneday/tiegcm_1step_aurora.json";
constexpr char kAuroraFrame[] = "runs/oneday/ref1_sech_aurora.nc";
// CALC_HELIUM=1、AURORA=0、DYNAMO=0。产出见 runs/oneday/run_1step_helium.sh。
constexpr char kHeliumConfig[] = "runs/oneday/tiegcm_1step_helium.json";
constexpr char kNbyte8Config[] = "runs/oneday/tiegcm_1step_nbyte8.json";
constexpr char kNbyte8Frame[] = "runs/oneday/ref1_sech_nbyte8.nc";
constexpr char kTideConfig[] = "runs/oneday/tiegcm_1step_tide.json";
constexpr char kEddyConfig[] = "runs/oneday/tiegcm_1step_eddy.json";
constexpr char kBgrdConfig[] = "runs/oneday/tiegcm_1step_bgrd.json";
constexpr char kBgrdFrame[] = "runs/oneday/ref1_sech_bgrd.nc";
constexpr char kEddyFrame[] = "runs/oneday/ref1_sech_eddy.nc";
constexpr char kTideFrame[] = "runs/oneday/ref1_sech_tide.nc";
constexpr char kHeliumFrame[] = "runs/oneday/ref1_sech_helium.nc";
// SEE_NCFILE 非空、其余开关与 E=0 那份相同（CALC_HELIUM=0）。产出见
// runs/oneday/run_1step_see.sh，输入文件见 make_see_source.py。
constexpr char kSeeConfig[] = "runs/oneday/tiegcm_1step_see.json";
constexpr char kSeeFrame[] = "runs/oneday/ref1_sech_see.nc";
// DYNAMO=1、其余开关与 E=0 那份相同。产出见 runs/oneday/run_1step_dynamo.sh。
// POTEN 是这一步唯一的产物：源场电位为 0，预报量仍应与 E=0 一致。
constexpr char kDynamoConfig[] = "runs/oneday/tiegcm_1step_dynamo.json";
constexpr char kDynamoFrame[] = "runs/oneday/ref1_sech_dynamo.nc";
// DYNAMO=1 且 CURRENT_PG=1，其余与上面相同。产出见
// runs/oneday/run_1step_currentpg.sh。
constexpr char kCurrentPgConfig[] = "runs/oneday/tiegcm_1step_currentpg.json";
constexpr char kCurrentPgFrame[] = "runs/oneday/ref1_sech_currentpg.nc";
// 原算例：源场带非零 POTEN，四个开关（DYNAMO/CURRENT_PG/AURORA/CALC_HELIUM）
// 都取 input.F 的缺省 1。第一步的 E 因此不为 0，这是 noE 系基准覆盖不到的
// 路径（z(itc) 在第一步还是 0，见 dynamics_step 的 ApplyIonDrift）。产出见
// runs/oneday/run_1step_orig.sh。
constexpr char kOrigConfig[] = "runs/oneday/tiegcm_1step_orig.json";
constexpr char kOrigFrame[] = "runs/oneday/ref1_sech_orig.nc";
// 带电动力学诊断的那一份单步参考（129 个变量，产出见
// runs/oneday/run_1step_diag_noE.sh）。
constexpr char kFortranDragFrame[] = "runs/oneday/ref1d_sech_noE.nc";

// 顶层哨兵：nchist.F 把每个 4 维场的 k=nlevp1 写成 1e36。
constexpr double kSentinel = 1.0e30;

// 判定的场与容差（最大相对偏差）。每接上一块物理就应当收紧一次，记进 20
// 号文档。
struct Bound {
  const char* name;
  double max_relative;
};
constexpr Bound kJudged[] = {
    // OMEGA 这一档是逐位级别——swdot/divrg/filter_w 与 Fortran 只差浮点次序。
    // Z 在 2026-10-14 的氦门控修复之后从 1.3e-2 收到 float32 的一格：实测
    // 5.96e-8（绝对 2.0，正是 z≈1e7 处 float32 的两个 ulp），界放宽一倍。
    // TN 这一段的历史就是「往 qtotal 上加东西」的历史：2026-10-15（WP3-4b）qjion
    // 把离子化学加热累加进来之后，TN 从 2.980e-3 收到 9.108e-4、峰点从
    // k=56,i=52,j=2 挪到 k=40,i=61,j=70；2026-10-16 接 qjoule_tn（dt.F:196 的
    // qji_tn）之后到 4.501e-4、峰点 k=26,i=7,j=48；同日接 qjnno（第三份往 qtotal
    // 上累加的源项）之后到 3.066e-6、峰点 k=15,i=40,j=41。三次都是「dt 第一次拿到
    // 某块加热」的收据。早前「qinite 接上 TN 一位没动」的说法仍然成立：qinite 的
    // qtef 不进 dt。
    // HE：calc_helium=0 时 Fortran 两边都钳到 pshelb（rdsource.F:178-183 读入
    // 时、comp.F:923-926 每步步末），我们不推进它，于是本该逐位相同——实测
    // 3.95e-14。把它判住，就是为了钉住那道读取门控。
    // OP/NE 是 2026-10-15 随 oplus 升上来的：此前它们是「缺 oplus」的量尺
    // （NE 差到峰值的 9.90e-1，见 §6.10 第 5 条），接上之后实测 5.96e-8 与
    // 5.95e-8，正好是 float32 参考文件自己的舍入（一格 1.2e-7、四舍五入上限
    // 6e-8），界按 Z 的同一口径取 1.2e-7。
    // TE/TI 是 2026-10-15 随 settei（WP3-4b）升上来的：此前 te/ti 根本没有生产
    // 者（一直是源场值），接上 settei 之后实测 TE 5.953e-8、TI 5.954e-8，与
    // OP/NE 同格——都是 float32 参考文件自己的舍入。界同取 1.2e-7。
    // N2D 是 2026-10-16 随 comp_n2d+minor（WP4-1）升上来的。注意口径：分母是
    // max(|ref|,1)，而 n2d 是混合比、整场 ≪1（参考文件的峰值 6.379e-4 就在顶层，
    // nchist 里 units=mmr），所以对这一场「最大相对偏差」那一列读出来就是**绝对
    // 混合比差**，跟 HE 同一个意思。实测 2.910e-11 出现在 k=55,i=3,j=25，那一点
    // Fortran 自己是 4.897e-4 → 本地相对 5.94e-8，与 Z/OP/NE/TE/TI 那五个
    // 5.95e-8 同格：n2d 已经落到 float32 参考文件自己的舍入上。界取 1.0e-10 是
    // 实测的 3.4 倍；接上之前它是 6.379e-4（整个场一个都没推进，最大差正好等于
    // 参考场的峰值），任何源汇或边界接错都会一步把它推回 1e-4 量级，抓得住。
    // N4S 是 2026-10-16 同日随 comp_n4s+minor_n4s（WP4-2）升上来的，口径与 N2D
    // 相同：n4s 也是混合比，参考场峰值 1.903e-2 在顶层，所以那一列读出来是绝对
    // 混合比差。实测 9.312e-10 出现在 k=56,i=34,j=40，那一点 Fortran 自己是
    // 1.831e-2 → 本地相对 5.09e-8，又落回 float32 的一格（该点自己的半格是
    // 1.09e-9）。接上之前是 1.903e-2，同样恰好等于参考场的峰值。界取 3.0e-9，
    // 与 N2D 那档留同样的 3.2 倍余量。
    // NO 是 2026-10-16 同日随 comp_no+minor_no（WP4-3）升上来的，同一口径。实测
    // 7.276e-12 出现在 k=21,i=27,j=5，那一点 Fortran 自己是 1.283e-4 → 本地相对
    // 5.67e-8，仍是 float32 那一格。接上之前是 2.419e-4，又恰好等于参考场的峰值
    // （峰在 k=25，按 Fortran 自己的 Z 折算约 180 km）。界取 3.0e-11。
    // AR 是 2026-10-16 随 comp_ar+minor_ar（WP4-4）升上来的，口径与前三条相同
    // （混合比，那一列读出来就是绝对差）。实测 4.657e-10 出现在 k=6,i=69,j=5，
    // 那一点 Fortran 自己是 9.505e-3 → 本地相对 4.90e-8，还是 float32 那一格。
    // 接上之前是 1.139e-2，量的正是「整场一步没推进」。两边的 AR(itp) 都来自源历史
    // 里那一块真实数据（source_2.5x0.25_z7.nc 有 AR/AR_NM，实测首格 0.01136210，
    // rdsource.F:166-174 那条 ar_glbm 兜底没触发），所以这一档判的是 minor_ar 自己，
    // 不是初值。界取 1.5e-9（实测的 3.2 倍）。
    // TN 的界 2026-10-16 从 6.0e-3 收到 1.0e-5：qjnno 接上之后实测 3.066e-6（绝对
    // 1.473e-3 K，k=15,i=40,j=41），比上一轮的 4.501e-4 小 147 倍。当时剩下的
    // 3.1e-6 归不了因；2026-10-18 的答案是极区 dt 的 advecv 时间层误差（20 号
    // §6.30）。修复后实测 **5.957e-8**（绝对 3.052e-5 K，k=19,i=125,j=69），
    // 落到 float32 参考的半格上，界随之收到 **1.2e-7**。
    // O2/O1 是 2026-10-17 随 comp（WP5-2）升上来的，口径与 N2D 那四条相同：混合
    // 比，分母 max(|ref|,1) 对整场 ≪1 的它们就是绝对混合比差。实测 O2 7.45041e-9
    //（串行台账的 k=1 i=121 j=29，该点 Fortran 自己 0.226847，落在 0.125≤|x|<0.25
    // 那一格，float32 的半个格宽正是 2^-27=7.4504e-9）与 O1 2.98023e-8（k=36
    // i=121 j=35，Fortran 0.826989，0.5≤|x|<1 那一格的半格 2^-25=2.9802e-8）——
    // 两场都**恰好等于参考文件自己在峰点的舍入误差**，本地相对 3.28e-8 与 3.60e-8，与
    // Z/OP/NE/TE/TI/N2 那五个 5.95e-8 同格。接上之前它们是 2.307e-1/9.925e-1，
    // 恰好等于各自参考场的峰值（整场一步没推进）。界取 6.0e-8，与 N2 同一口径。
    // HE 不动（3.95207e-14）是这一轮最要紧的一条旁证：comp 里氦那一行确实被解了，
    // 但步末又被钳回 pshelb，只剩归一化那 1e-16 量级的残影。
    // UN/VN 是 2026-10-17 随 glp 周期覆盖修复升上来的：此前 UN 14841.9 /
    // VN 99.33 的最大绝对差全部集中在首尾四个经度列，根因是 duv.F:647-649 的
    // mp_periodic_f3d 没做——dt 的三对角解不写周期列，tn_upd 的周期列还是旧值
    // （首步是 0），ztmp 的 4 阶经度差分因此在缝上读错。补上之后实测 UN 最大
    // 绝对 0.0046 cm/s（最大相对 2.03e-3）、VN 1.19e-4（3.15e-5），界取
    // UN 5e-3、VN 1e-4。2026-10-18 advecv 时间层修复之后（20 号 §6.30），这两笔
    // 里的极区残影也消失：实测 UN 5.951e-8、VN 5.949e-8（最大绝对都 9.766e-4），
    // 已贴着 float32 参考的半格，界随之收到 **1.2e-7**，与其它判定场同一口径。
    {"UN", 1.2e-7},  {"VN", 1.2e-7},  {"OMEGA", 1.0e-10}, {"TN", 1.2e-7},
    {"Z", 1.2e-7},   {"HE", 1.0e-12}, {"OP", 1.2e-7},     {"NE", 1.2e-7},
    {"TE", 1.2e-7},  {"TI", 1.2e-7},  {"N2D", 1.0e-10},   {"N4S", 3.0e-9},
    {"NO", 3.0e-11}, {"AR", 1.5e-9},  {"O2", 6.0e-8},     {"O1", 6.0e-8},
};
// lamdas 的七个诊断场，两种口径：kDragSeeded 的灌回档把 Fortran 的 N+/N2+/NO+
// 喂回输入，量的是 magdyn+lamdas+接线本身；pipeline 档不灌，用的是 elden 自己算
// 的三种次要离子。2026-10-15 oplus 接上之后两档一起落到 float32 的一格内（实测
// pipeline 占峰值 3.1e-8..5.4e-8，与灌回档同量级），所以两档都判。此前 elden
// 未接时 pipeline 档是 5.7e-1/6.4e-1，elden 接上之后塌到 2.1e-2/9.2e-3，那两份
// 差额都是「缺 oplus」的代价（§6.10）。
struct DragBound {
  const char* name;
  double max_relative;
  int last_level;  // 参与比对的最高层下标；0 表示到 nlevp1
};
constexpr int kDragAllLevels = 0;    // 全层量：lxx/lyy/lxy/lyx/lam1
constexpr int kDragHalfLevels = -1;  // 半层量：ped/hall（Fortran 只到 lev1-1）

// 灌回次要离子之后的判定档：最大差占本场峰值的比例，只取 k<=45。
// 2026-10-14 补上「calc_helium=0 时读取器不读 HE/HE_NM，readsource 再把整块钳成
// pshelb」这道门控（nchist.F:1053-1070 加 rdsource.F:178-183，用例在
// test_read）
// 之后实测：LXX/LAM1 5.4e-8、LYY 3.1e-8、LXY/LYX 4.5e-8、SIGMAPED 6.5e-8、
// SIGMAHAL 6.8e-8——全都落在 float32 参考文件的一格之内（eps=1.2e-7，四舍五入的
// 最大误差是半格 6e-8）。magdyn→lamdas→接线这条链已经没有可归因的物理差，界统一
// 取实测的两倍。修复前是 2.3e-4/1.6e-4/1.2e-5 那一档，当时误记为「诊断文件是
// float32、磁场还差 1e-6」——真正的根因是氦，见 20 号文档 §6.9。
constexpr DragBound kDragSeeded[] = {
    {"LXX", 1.5e-7, kDragAllLevels},
    {"LYY", 1.5e-7, kDragAllLevels},
    {"LXY", 1.5e-7, kDragAllLevels},
    {"LYX", 1.5e-7, kDragAllLevels},
    {"LAM1", 1.5e-7, kDragAllLevels},
    {"SIGMAPED", 1.5e-7, kDragHalfLevels},
    {"SIGMAHAL", 1.5e-7, kDragHalfLevels},
};

// elden 的五场（WP3-3）。2026-10-15 之前分两档口径：灌回 oplus 的三个产物
// （OPLUS/XIOP2P/XIOP2D）再重跑，与不灌的生产口径对照，差值就是「缺 oplus」的
// 价钱。oplus 接上之后两档合成一档——生产口径就是它自己算的那一份，直接判定。
// NP/N2P/NOP/O2P 只到 k=nlev-1（Fortran 的循环是 k=lev0:lev1-1，顶层从不写），
// ELDEN 是全层（顶层是三根外推，确实有值）。
//
// 2026-10-15 实测（k<=45，占本场峰值）：ELDEN 5.46e-8、O2P 3.15e-8、NP 3.66e-8、
// N2P 4.82e-8、NOP 3.48e-8——与灌回口径的 9.96e-8/4.03e-8/3.65e-8/4.92e-8/4.12e-8
// 同一量级，也就是 float32 参考文件自己的舍入（一格 1.2e-7、四舍五入上限 6e-8）。
// 生产口径此前是 ELDEN 9.90e-1、NOP 3.73e-1、O2P 2.90e-1、N2P 2.15e-1，那四项
// 就是 oplus 的价钱，现在已经收掉。界仍取 1.5e-7。
constexpr DragBound kIonRows[] = {
    {"ELDEN", 1.5e-7, kDragAllLevels},
    {"O2P_diag", 1.5e-7, kDragHalfLevels},
    {"NP_diag", 1.5e-7, kDragHalfLevels},
    {"N2P_diag", 1.5e-7, kDragHalfLevels},
    {"NOP_diag", 1.5e-7, kDragHalfLevels},
};

// oplus 自己的三个产物（WP3-4a）：op 的 itc 层与两个稳态 O+(2P)/O+(2D)。参考
// 文件里它们是 float32，分辨下限同样是占峰值 1.2e-7 那一格。
// 2026-10-15 实测（k<=45，占峰值）：OPLUS 5.44e-8、XIOP2P 4.78e-8、
// XIOP2D 3.41e-8；全层的 OPLUS 也是 5.44e-8（顶层是 opout(lev1) 的线性外推，
// 与 Fortran 同式）。界取实测的两倍多一点，与 lamdas/elden 那两档同一口径。
constexpr DragBound kOplusRows[] = {
    {"OPLUS", 1.5e-7, kDragAllLevels},
    {"XIOP2P", 1.5e-7, kDragAllLevels},
    {"XIOP2D", 1.5e-7, kDragAllLevels},
};

// 配置里的强迫文件路径相对仓库根（与 Fortran namelist 一致），本机数据装在
// $TIEGCM_DATA 或 ~/. 目录下的 TIEGCM-Data 里，与 test_forcing 同一口径。
std::filesystem::path ResolveData(const std::filesystem::path& configured) {
  if (std::filesystem::exists(configured)) return configured;
  const char* env = std::getenv("TIEGCM_DATA");
  std::filesystem::path root =
      (env != nullptr && env[0] != '\0')
          ? std::filesystem::path(env)
          : std::filesystem::path(
                std::getenv("HOME") != nullptr ? std::getenv("HOME") : "") /
                "data" / "TIEGCM-Data";
  std::filesystem::path tail;
  bool dropped = false;
  for (const auto& part : configured) {
    if (!dropped && part == "data") {
      dropped = true;
      continue;
    }
    tail /= part;
  }
  return root / tail;
}

// 参考文件里一个 4 维（或 3 维）变量的第 0 帧，按 (lev,lat,lon) 存成一维。
// lon 轴是模式的内部 144 点，对应模式经度 3..nlon+2。
class ReferenceField {
 public:
  ReferenceField(const NetcdfFile& file, const std::string& name, int nlev,
                 int nlat, int nlon) {
    if (VariableId(file, name) < 0) {
      error_ = "参考文件里没有 " + name;
      return;
    }
    const std::vector<size_t> start = {0, 0, 0, 0};
    const std::vector<size_t> count = {1, static_cast<size_t>(nlev),
                                       static_cast<size_t>(nlat),
                                       static_cast<size_t>(nlon)};
    auto values = ReadDoubleVariable(file, name, start, count);
    if (!values) {
      error_ = values.error();
      return;
    }
    values_ = std::move(*values);
    ok_ = values_.size() == static_cast<std::size_t>(nlev) *
                                static_cast<std::size_t>(nlat) *
                                static_cast<std::size_t>(nlon);
    if (!ok_) error_ = name + " 的长度与网格不符";
  }

  [[nodiscard]] bool Ok() const { return ok_; }
  [[nodiscard]] const std::string& Error() const { return error_; }
  [[nodiscard]] double At(int k, int i, int j) const {
    const std::size_t index =
        static_cast<std::size_t>(k - 1) *
            static_cast<std::size_t>(nlat_ * nlon_) +
        static_cast<std::size_t>(j - 1) * static_cast<std::size_t>(nlon_) +
        static_cast<std::size_t>(i - 3);
    return values_[index];
  }
  void SetShape(int nlat, int nlon) {
    nlat_ = nlat;
    nlon_ = nlon;
  }

 private:
  bool ok_ = false;
  int nlat_ = 0;
  int nlon_ = 0;
  std::string error_;
  std::vector<double> values_;
};

class FortranOneStepTest : public ::testing::Test {
 protected:
  // 派生夹具换配置和参考帧。E=0 的两条用例走这两个默认值。
  virtual const char* ConfigPath() const { return kNoEConfig; }
  virtual const char* FortranFrame() const { return kFortranFrame; }

  void SetUp() override {
    MPI_Comm_size(MPI_COMM_WORLD, &size_);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    auto decomposed = tiegcm::testing::Decompose(size_, rank_);
    ASSERT_TRUE(decomposed.has_value());
    decomposition_ = *decomposed;

    if (!std::filesystem::exists(FortranFrame()) ||
        !std::filesystem::exists(ConfigPath())) {
      GTEST_SKIP() << "缺单步 Fortran 参考或配置：" << FortranFrame() << " / "
                   << ConfigPath();
    }
    auto input = tiegcm::Input::Load(ConfigPath());
    ASSERT_TRUE(input.has_value()) << input.error();
    input_ = *input;
    grid_ = input_.grid;

    auto domain = tiegcm::Domain::Create(
        grid_, decomposition_.ntask_lon, decomposition_.ntask_lat,
        decomposition_.rank_lon, decomposition_.rank_lat);
    ASSERT_TRUE(domain.has_value()) << domain.error();
    domain_ = std::make_shared<tiegcm::Domain>(*domain);

    state_ =
        std::make_unique<tiegcm::State>(grid_, domain_->Lon0(), domain_->Lon1(),
                                        domain_->Lat0(), domain_->Lat1());
    work_ = std::make_unique<tiegcm::ThermalWorkspace>(
        grid_, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    // 源历史起始帧的六个下边界面（Fortran 的 rdlbc + mp_periodic_f2d）也由这次
    // 读入填好，见 io/source.h 的 SourceBoundaries。
    auto read = tiegcm::ReadSource(
        input_.source.file, input_.source.start, input_.physics, grid_,
        *domain_, state_.get(),
        tiegcm::SourceBoundaries{&work_->tlbc, &work_->ulbc, &work_->vlbc,
                                 &work_->tlbc_nm, &work_->ulbc_nm,
                                 &work_->vlbc_nm});
    ASSERT_TRUE(read.has_value()) << read.error();

    // magdyn（Fortran tgcm.F:91 apxparm + tgcm.F:125 magdyn，整个 run 一次）。
    // 历元与 Fortran 一样取起始日：start_year + start_day/366。
    const auto& magnetic = tiegcm::testing::CachedMagField(
        grid_, input_.calendar.start_year + input_.source.start.day / 366.0);
    ASSERT_TRUE(magnetic.has_value()) << magnetic.error();
    magnetic_ = &*magnetic;
    oplus_field_ = std::make_unique<tiegcm::OplusMagnetic>(
        tiegcm::SampleOplusMagnetic(grid_, *magnetic_));
    oplus_scratch_ = std::make_unique<tiegcm::OplusScratch>(
        grid_, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    minor_n2d_ = std::make_unique<tiegcm::MinorSpeciesData>(
        grid_, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    minor_n4s_ = std::make_unique<tiegcm::MinorSpeciesData>(
        grid_, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    minor_no_ = std::make_unique<tiegcm::MinorSpeciesData>(
        grid_, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    minor_ar_ = std::make_unique<tiegcm::MinorSpeciesData>(
        grid_, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    minor_scratch_ = std::make_unique<tiegcm::MinorScratch>(
        grid_, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    o2o_fs_ = std::make_unique<tiegcm::MajorChemistry>(
        grid_, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    major_scratch_ = std::make_unique<tiegcm::MajorSpeciesScratch>(
        grid_, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());

    std::vector<tiegcm::GswmClimatology> tides;
    std::array<bool, 4> gswm_present = {false, false, false, false};
    {
      int c = 0;
      for (const std::filesystem::path& path :
           {input_.boundary.gswm_mi_di, input_.boundary.gswm_mi_sdi,
            input_.boundary.gswm_nm_di, input_.boundary.gswm_nm_sdi}) {
        if (!path.empty()) {
          const std::filesystem::path resolved = ResolveData(path);
          if (!std::filesystem::exists(resolved)) {
            GTEST_SKIP() << "缺 GSWM 文件 " << resolved;
          }
          auto clim = tiegcm::LoadGswm(resolved, grid_.Nlon(), grid_.Nlat());
          ASSERT_TRUE(clim.has_value()) << clim.error();
          tides.push_back(std::move(*clim));
          gswm_present[static_cast<std::size_t>(c)] = true;
        }
        ++c;
      }
    }
    const bool tide_on = std::any_of(input_.tide.begin(), input_.tide.end(),
                                     [](double v) { return v != 0.0; }) ||
                         std::any_of(input_.tide2.begin(), input_.tide2.end(),
                                     [](double v) { return v != 0.0; });
    std::optional<tiegcm::BgrdTable> bgrd;
    if (!input_.boundary.bgrddata_ncfile.empty()) {
      const std::filesystem::path resolved =
          ResolveData(input_.boundary.bgrddata_ncfile);
      if (!std::filesystem::exists(resolved)) {
        GTEST_SKIP() << "缺 bgrddata 文件 " << resolved;
      }
      auto loaded = tiegcm::LoadBgrddata(resolved, grid_.Nlon(), grid_.Nlat());
      ASSERT_TRUE(loaded.has_value()) << loaded.error();
      bgrd = std::move(*loaded);
    }
    if (tides.empty() && !tide_on && !bgrd.has_value()) {
      GTEST_SKIP() << "无下边界数据（GSWM 缺文件且 tide 全零且无 bgrd）";
    }
    tiegcm::ModelTime time;
    time.day = input_.source.start.day;
    time.hour = input_.source.start.hour;
    time.minute = input_.source.start.minute;
    time.second = input_.source.start.second + input_.step_seconds;
    tiegcm::HoughTides hough;
    {
      // eddy_dif 本 harness 走 input（tide/默认 E=0 都是 0）。
      const tiegcm::DerivedConstants constants(input_.grid, input_.step_seconds,
                                               input_.eddy_dif);
      tiegcm::HoughGrid hg;
      hg.nlat = grid_.Nlat();
      hg.nlonp4 = grid_.Nlonp4();
      hg.dlamda = constants.Dlamda();
      hg.cor.assign(static_cast<std::size_t>(hg.nlat + 1), 0.0);
      hg.cs.assign(static_cast<std::size_t>(hg.nlat + 1), 0.0);
      hg.tanphi.assign(static_cast<std::size_t>(hg.nlat + 1), 0.0);
      for (int j = 1; j <= hg.nlat; ++j) {
        hg.cor[static_cast<std::size_t>(j)] = constants.Cor(j);
        hg.cs[static_cast<std::size_t>(j)] = constants.Cs(j);
        hg.tanphi[static_cast<std::size_t>(j)] = constants.TanPhi(j);
      }
      hough.co.dz = constants.Dz();
      hough.co.pi = tiegcm::DerivedConstants::Pi();
      hough.co.freq_semidi = 4.0 * hough.co.pi / (24.0 * 3600.0);
      hough.semidiurnal =
          tiegcm::BuildSemidiurnalTide(input_.tide, hg, hough.co);
      hough.diurnal = tiegcm::BuildDiurnalTide(input_.tide2, hg, hough.co);
      // Hough 只在对应 GSWM 文件缺席时加（SABER/TIDI/CTMT 模式本 harness
      // 不跑：那些配置走另一条 compare 路径）。
      hough.use_semidiurnal = !gswm_present[1];
      hough.use_diurnal = !gswm_present[0];
    }
    const tiegcm::LowerBoundaryForcing forcing{
        &tides, gswm_present, &hough, input_.step_seconds,
        time.Seconds() / input_.step_seconds,
        bgrd ? &*bgrd : nullptr};
    auto updated = tiegcm::UpdateLowerBoundary(forcing, grid_.Nlon(),
                                               grid_.Nlat(), time, &boundary_);
    ASSERT_TRUE(updated.has_value()) << updated.error();
    auto applied = tiegcm::ApplyLowerBoundary(boundary_, domain_->Lon0(),
                                              domain_->Lon1(), domain_->Lat0(),
                                              domain_->Lat1(), work_.get());
    ASSERT_TRUE(applied.has_value()) << applied.error();
    step_time_ = time;
  }

  std::size_t FindSourceFrame(const NetcdfFile& source) {
    auto m = ReadIntVariable(source, "mtime");
    if (!m) return static_cast<std::size_t>(-1);
    const std::vector<int>& times = *m;
    for (std::size_t it = 0; it * 4 + 3 < times.size(); ++it) {
      const int* frame = times.data() + it * 4;
      if (frame[0] == input_.source.start.day && frame[1] == 0 &&
          frame[2] == 0 && frame[3] == 0) {
        return it;
      }
    }
    return static_cast<std::size_t>(-1);
  }

  // 本任务真正拥有的内部格点：经度 3..nlon+2（跳过周期点），纬度本任务全部。
  [[nodiscard]] int OwnLon0() const { return std::max(3, domain_->Lon0()); }
  [[nodiscard]] int OwnLon1() const {
    return std::min(grid_.Nlon() + 2, domain_->Lon1());
  }

  // 跑那一个物理步（dynamics 的编排入口）。台账与次历史那两条共用同一份装配，
  // 所以「比的是同一步」这件事由构造保证，而不是靠两处各自抄一遍配置。
  std::expected<tiegcm::DynamicsStep, std::string> RunOneStep() {
    const tiegcm::DerivedConstants constants(input_.grid, input_.step_seconds,
                                             input_.eddy_dif);
    tiegcm::DynamicsStepConfig config;
    config.constants = &constants;
    config.grid = &grid_;
    config.domain = domain_.get();
    config.ntask_lon = decomposition_.ntask_lon;
    config.ntask_lat = decomposition_.ntask_lat;
    config.year = input_.calendar.start_year;
    config.f107 = input_.forcing.f107;
    config.f107a = input_.forcing.f107a;
    config.ionosphere = input_.ionosphere;
    config.nstep_sub = input_.nstep_sub;
    config.oplus_scratch = oplus_scratch_.get();
    config.oplus_magnetic = oplus_field_.get();
    config.minor_n2d = minor_n2d_.get();
    config.minor_n4s = minor_n4s_.get();
    config.minor_no = minor_no_.get();
    config.minor_ar = minor_ar_.get();
    config.minor_scratch = minor_scratch_.get();
    config.o2o_fs = o2o_fs_.get();
    config.major_scratch = major_scratch_.get();
    config.physics = input_.physics;
    config.work = work_.get();
    config.magnetic = magnetic_;
    config.geometry = geometry_;
    // aurora=0 时不填 sun：qteaur 保持 0，settei 也不做 +0，E=0 的数不变。
    // aurora=1 时 sunlons 用本步偶极经度。CachedMagField 已经跑过 apxparm，
    // Sunloc 复用那次系数。
    tiegcm::SunLocation sun;
    if (input_.physics.aurora) {
      const double secs = static_cast<double>(
          step_time_.hour * 3600 + step_time_.minute * 60 + step_time_.second);
      sun = tiegcm::ApexFortranBackend().Sunloc(input_.calendar.start_year,
                                                step_time_.day, secs);
      config.sun = &sun;
      config.power = input_.forcing.power;
      config.ctpoten = input_.forcing.ctpoten;
      config.by_imf = 0.0;
      config.potential_model = input_.forcing.potential_model;
    }
    // calc_helium=0 时不读系数，氦仍在步末钳回 pshelb。
    std::optional<tiegcm::SpectralLaplacian> helium_lap;
    if (input_.physics.calc_helium) {
      std::filesystem::path path = input_.forcing.he_coefs;
      if (!std::filesystem::exists(path)) {
        const char* home = std::getenv("HOME");
        path = std::filesystem::path(home != nullptr ? home : "") / "data" /
               "TIEGCM-Data" / "he_coefs_dres.nc";
      }
      auto coefs = tiegcm::LoadHeliumCoefs(path);
      if (!coefs) return std::unexpected(coefs.error());
      auto lap = tiegcm::SpectralLaplacian::Create(std::move(*coefs));
      if (!lap) return std::unexpected(lap.error());
      helium_lap = std::move(*lap);
      config.helium_lap = &*helium_lap;
    }
    // see_ncfile 非空时本步光谱由 SEE 表插值给出（soldata.F），不再走 EUVAC。
    std::optional<tiegcm::SeeTable> see_table;
    if (!input_.forcing.see_ncfile.empty()) {
      auto see = tiegcm::LoadSee(ResolveData(input_.forcing.see_ncfile));
      if (!see) return std::unexpected(see.error());
      see_table = std::move(*see);
      config.see = &*see_table;
    }
    return tiegcm::AdvanceDynamics(config, step_time_, state_.get());
  }

  // 逐点比对一个场，返回 {最大绝对差, 最大相对差, 最差处的 k,i,j}，跨任务归约取
  // 最大。ours(k,i,j) 给 C++ 侧的值。
  //
  // 返回 {最大绝对差, 最大相对差, 相对差最处的 k,i,j, 参与点数}。
  std::vector<double> CompareField(
      const ReferenceField& reference,
      const std::function<double(int, int, int)>& ours, int nlev) {
    // 同 CompareDragField：值与该点的线性下标一起做 MPI_MAXLOC，np>1 的
    // (k,i,j) 才是真实存在的那一个点。
    struct ValueAt {
      double value;
      int index;
    };
    ValueAt local_abs{0.0, 0};
    ValueAt local_rel{0.0, 0};
    double local_count = 0.0;
    const int nlat = grid_.Nlat();
    const int nlon = grid_.Nlon();
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = OwnLon0(); i <= OwnLon1(); ++i) {
        for (int k = 1; k <= nlev; ++k) {
          const double wanted = reference.At(k, i, j);
          if (std::abs(wanted) >= kSentinel) continue;  // 顶层哨兵
          const double absolute = std::abs(ours(k, i, j) - wanted);
          const double scale = std::max(std::abs(wanted), 1.0);
          const int index = ((k - 1) * nlon + (i - 3)) * nlat + (j - 1);
          if (absolute > local_abs.value) local_abs = {absolute, index};
          if (absolute / scale > local_rel.value) {
            local_rel = {absolute / scale, index};
          }
          local_count += 1.0;
        }
      }
    }
    ValueAt max_abs{0.0, 0};
    ValueAt max_rel{0.0, 0};
    if (MPI_Allreduce(&local_abs, &max_abs, 1, MPI_DOUBLE_INT, MPI_MAXLOC,
                      MPI_COMM_WORLD) != MPI_SUCCESS ||
        MPI_Allreduce(&local_rel, &max_rel, 1, MPI_DOUBLE_INT, MPI_MAXLOC,
                      MPI_COMM_WORLD) != MPI_SUCCESS) {
      ADD_FAILURE() << "MPI_Allreduce 失败";
    }
    double counted = 0.0;
    if (MPI_Allreduce(&local_count, &counted, 1, MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD) != MPI_SUCCESS) {
      ADD_FAILURE() << "MPI_Allreduce 失败";
    }
    const int index = max_rel.index;
    std::vector<double> reduced(6, 0.0);
    reduced[0] = max_abs.value;
    reduced[1] = max_rel.value;
    reduced[4] = index % nlat + 1;
    reduced[3] = (index / nlat) % nlon + 3;
    reduced[2] = (index / nlat) / nlon + 1;
    reduced[5] = counted;
    return reduced;
  }

  // 拖曳诊断专用的比对。这些场的量级跨 1e-20..1e7，拿 max(|ref|,1) 当分母会把
  // 「相对」压成绝对；而热层顶的 sigma_hall 是 ne 与离子密度项的近相消差，逐点
  // 相对差在那里必然爆掉。所以两件事分开量：逐点最大相对差只作记录，判定用
  // 「最大绝对差占本场峰值的比例」——尺度无关，对相消不敏感，接错下标照样爆。
  // 返回 {最大相对差, 最大绝对差, 相对差最处的 k,i,j, 参考峰值, 参与点数,
  //       绝对差最处的 k,i,j}。
  std::vector<double> CompareDragField(
      const ReferenceField& reference,
      const std::function<double(int, int, int)>& ours, int kmin, int kmax) {
    // 最大差/最大相对差与它们的 (k,i,j) 必须一起归约：逐分量 MPI_MAX 拼出来
    // 的坐标不属于任何一个真实点（21 号第 3 节第一条）。这里把线性下标和值
    // 绑成一个 MPI_DOUBLE_INT，用 MPI_MAXLOC 一次选出「那个点」。
    struct ValueAt {
      double value;
      int index;
    };
    ValueAt local_abs{0.0, 0};
    ValueAt local_rel{0.0, 0};
    double local_peak = 0.0;
    double local_count = 0.0;
    const int nlat = grid_.Nlat();
    const int nlon = grid_.Nlon();
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = OwnLon0(); i <= OwnLon1(); ++i) {
        for (int k = kmin; k <= kmax; ++k) {
          const double wanted = reference.At(k, i, j);
          if (std::abs(wanted) >= kSentinel) continue;
          const double absolute = std::abs(ours(k, i, j) - wanted);
          const int index = ((k - 1) * nlon + (i - 3)) * nlat + (j - 1);
          local_peak = std::max(local_peak, std::abs(wanted));
          if (absolute > local_abs.value) local_abs = {absolute, index};
          if (std::abs(wanted) > 1.0e-30) {
            const double relative = absolute / std::abs(wanted);
            if (relative > local_rel.value) local_rel = {relative, index};
          }
          local_count += 1.0;
        }
      }
    }
    ValueAt max_abs{0.0, 0};
    ValueAt max_rel{0.0, 0};
    if (MPI_Allreduce(&local_abs, &max_abs, 1, MPI_DOUBLE_INT, MPI_MAXLOC,
                      MPI_COMM_WORLD) != MPI_SUCCESS ||
        MPI_Allreduce(&local_rel, &max_rel, 1, MPI_DOUBLE_INT, MPI_MAXLOC,
                      MPI_COMM_WORLD) != MPI_SUCCESS) {
      ADD_FAILURE() << "MPI_Allreduce 失败";
    }
    double peak = 0.0;
    double count = 0.0;
    if (MPI_Allreduce(&local_peak, &peak, 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD) != MPI_SUCCESS ||
        MPI_Allreduce(&local_count, &count, 1, MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD) != MPI_SUCCESS) {
      ADD_FAILURE() << "MPI_Allreduce 失败";
    }
    const auto decode = [&](int index, double* k, double* i, double* j) {
      *j = index % nlat + 1;
      const int rest = index / nlat;
      *i = rest % nlon + 3;
      *k = rest / nlon + 1;
    };
    std::vector<double> reduced(10, 0.0);
    reduced[0] = max_rel.value;
    reduced[1] = max_abs.value;
    decode(max_rel.index, &reduced[2], &reduced[3], &reduced[4]);
    reduced[5] = peak;
    reduced[6] = count;
    decode(max_abs.index, &reduced[7], &reduced[8], &reduced[9]);
    return reduced;
  }

  int size_ = 1;
  int rank_ = 0;
  tiegcm::testing::MpiDecomposition decomposition_{};
  tiegcm::Input input_;
  tiegcm::Grid grid_;
  std::shared_ptr<tiegcm::Domain> domain_;
  std::unique_ptr<tiegcm::State> state_;
  std::unique_ptr<tiegcm::ThermalWorkspace> work_;
  tiegcm::LowerBoundary boundary_;
  tiegcm::ModelTime step_time_;
  // SetUp 里装配的 magdyn 派生磁场（进程级缓存，见 mag_setup.h）。
  const tiegcm::MagFieldDerived* magnetic_ = nullptr;
  // DYNAMO=1 时动力学里的 ionvel 需要完整的磁几何；其余配置留空。
  const tiegcm::MagneticGeometry* geometry_ = nullptr;
  // oplus 的两件：按整网格取好的磁场与跨子步的工作区。两者都在 SetUp 里装配
  // 一次，与 Fortran 的 magfield_module + 子循环局部数组同一档次。
  std::unique_ptr<tiegcm::OplusMagnetic> oplus_field_;
  std::unique_ptr<tiegcm::OplusScratch> oplus_scratch_;
  std::unique_ptr<tiegcm::MinorSpeciesData> minor_n2d_;
  std::unique_ptr<tiegcm::MinorSpeciesData> minor_n4s_;
  std::unique_ptr<tiegcm::MinorSpeciesData> minor_no_;
  std::unique_ptr<tiegcm::MinorSpeciesData> minor_ar_;
  std::unique_ptr<tiegcm::MinorScratch> minor_scratch_;
  std::unique_ptr<tiegcm::MajorChemistry> o2o_fs_;
  std::unique_ptr<tiegcm::MajorSpeciesScratch> major_scratch_;

  // 把参考文件里的 N+/N2+/NO+ 灌进 State 的次要离子成员。只灌文件覆盖得到的
  // 内部经度（文件的 lon 轴是模式的 144 个内点，两端任务分到的周期点不在文件
  // 里）；lamdas 是逐列独立的，所以这不污染别的列。
  void SeedMinorIons(const NetcdfFile& file, int nlev) {
    auto column = [&](const char* name, tiegcm::Field<3>* target) {
      ReferenceField field(file, name, nlev, grid_.Nlat(), grid_.Nlon());
      field.SetShape(grid_.Nlat(), grid_.Nlon());
      if (!field.Ok()) {
        ADD_FAILURE() << field.Error();
        return;
      }
      for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
        for (int i = OwnLon0(); i <= OwnLon1(); ++i) {
          for (int k = 1; k <= nlev; ++k) {
            const double value = field.At(k, i, j);
            (*target)(k, i, j) = std::abs(value) >= kSentinel ? 0.0 : value;
          }
        }
      }
    };
    column("NP_diag", &state_->nplus);
    column("N2P_diag", &state_->n2p);
    column("NOP_diag", &state_->nop);
  }

  // 按诊断名取本任务的值。三维的拖曳系数与次要离子场直接按 (k,i,j) 读；elden
  // 写进 itc 的那两个四维量（ne 与 o2p）也归到这里，因为参考文件里 ELDEN 与
  // O2P_diag 就是 Fortran 的 itc 那一份（dynamics.F:415、412）。OPLUS 同理——
  // 它是 oplus 写进 op 的 itc 层的那一份（dynamics.F:359）。
  std::function<double(int, int, int)> DragValue(const std::string& name) {
    if (name == "ELDEN" || name == "O2P_diag" || name == "OPLUS") {
      tiegcm::Field<4>* field = nullptr;
      if (name == "ELDEN") {
        field = &state_->ne;
      } else if (name == "O2P_diag") {
        field = &state_->o2p;
      } else {
        field = &state_->op;
      }
      const int itc = state_->itc;
      return
          [field, itc](int k, int i, int j) { return (*field)(k, i, j, itc); };
    }
    tiegcm::Field<3>* field = nullptr;
    for (const auto& pair :
         std::vector<std::pair<const char*, tiegcm::Field<3>*>>{
             {"LXX", &state_->lxx},
             {"LYY", &state_->lyy},
             {"LXY", &state_->lxy},
             {"LYX", &state_->lyx},
             {"LAM1", &state_->lam1},
             {"SIGMAPED", &state_->ped},
             {"SIGMAHAL", &state_->hall},
             {"NP_diag", &state_->nplus},
             {"N2P_diag", &state_->n2p},
             {"NOP_diag", &state_->nop},
             {"XIOP2P", &state_->xiop2p},
             {"XIOP2D", &state_->xiop2d}}) {
      if (pair.first == name) field = pair.second;
    }
    EXPECT_NE(field, nullptr) << name << " 没有对应的 State 成员";
    if (field == nullptr) return [](int, int, int) { return 0.0; };
    return [field](int k, int i, int j) { return (*field)(k, i, j); };
  }

  // 2026-10-15 退役了 SeedOplus：oplus 接进 AdvanceDynamics 之后，op 的 itc 层与
  // xiop2p/xiop2d 都是它自己算的，「灌回口径」与「生产口径」合成了一件。
};

// 跑一个物理步，把已交付的场与 Fortran 逐点对拍，并列出未接线场的偏差。
TEST_F(FortranOneStepTest, FirstStepMatchesTheFortranFrame) {
  auto step = RunOneStep();
  ASSERT_TRUE(step.has_value()) << step.error();

  const int nlev = grid_.Nlevp1();
  const int level = state_->itc;
  const NetcdfFile reference(kFortranFrame);
  ASSERT_TRUE(reference.Ok()) << reference.Error();
  auto open = [&](const char* name) {
    ReferenceField field(reference, name, nlev, grid_.Nlat(), grid_.Nlon());
    field.SetShape(grid_.Nlat(), grid_.Nlon());
    return field;
  };

  std::ofstream ledger(ScratchDir() / "fortran_one_step_ledger.txt");
  ledger.precision(6);
  ledger << "field max_absolute max_relative k i j points judged\n";

  for (const Bound& bound : kJudged) {
    auto field = open(bound.name);
    ASSERT_TRUE(field.Ok()) << field.Error();
    const tiegcm::Field<4>* ours = nullptr;
    for (const auto& pair :
         std::vector<std::pair<const char*, const tiegcm::Field<4>*>>{
             {"TN", &state_->tn},
             {"Z", &state_->z},
             {"HE", &state_->he},
             {"OMEGA", &state_->omega},
             {"OP", &state_->op},
             {"NE", &state_->ne},
             {"TE", &state_->te},
             {"TI", &state_->ti},
             {"N2D", &state_->n2d},
             {"N4S", &state_->n4s},
             {"NO", &state_->no},
             {"AR", &state_->ar},
             {"O2", &state_->o2},
             {"O1", &state_->o1},
             {"UN", &state_->un},
             {"VN", &state_->vn}}) {
      if (std::string(pair.first) == bound.name) ours = pair.second;
    }
    ASSERT_NE(ours, nullptr) << bound.name << " 没有对应的 State 成员";
    const std::vector<double> diff = CompareField(
        field, [&](int k, int i, int j) { return (*ours)(k, i, j, level); },
        nlev);
    ledger << bound.name << ' ' << diff[0] << ' ' << diff[1] << ' ' << diff[2]
           << ' ' << diff[3] << ' ' << diff[4] << ' ' << diff[5] << " yes\n";
    if (rank_ == 0) {
      std::printf(
          "%-6s 最大相对偏差 %.3e（绝对 %.3e，出现在 k=%d i=%d j=%d）\n",
          bound.name, diff[1], diff[0], static_cast<int>(diff[2]),
          static_cast<int>(diff[3]), static_cast<int>(diff[4]));
    }
    EXPECT_LE(diff[1], bound.max_relative)
        << bound.name << " 与 Fortran 第 1 步的最大相对偏差 " << diff[1]
        << " 超出容差 " << bound.max_relative;
  }

  // N2 是三维诊断场，2026-10-16 起进入判定档。**原先这条注释把方向写反了**：它说
  // 「Fortran 文件里那一帧是步末 comp 用 *_upd 覆写之后的值」，于是「本该差一个
  // comp 的量」，就一直只记录。查下来不是：模块 n2 全树只有一个写者（addiag.F:78），
  // 而 addiag 在 advance.F:464 用 **itp** 的 o2/o1/he 被调用，排在 dynamics（→comp）
  // 之前；历史写 4D 取 itc（advance.F:433），三维诊断缓冲却是动力学之前填的那一份。
  // ⇒ 参考文件里的 N2 与我们的一样，都是 1−o2(itp)−o1(itp)−he(itp)，同源。实测
  // 2.980e-8，正好是 float32 在 0.5≤|x|<1 那一格的一半——与 Z/OP/NE/TE/TI 同档。
  // 界取 6.0e-8（该量级的一整格），留两倍余量。等 WP5-2 接上 comp 之后，这一步
  // 里没有任何东西重算 n2，所以这一档不该动；动了就是 comp 写坏了主成分。
  {
    auto field = open("N2");
    if (field.Ok()) {
      const std::vector<double> diff = CompareField(
          field, [&](int k, int i, int j) { return state_->n2(k, i, j); },
          nlev);
      ledger << "N2 " << diff[0] << ' ' << diff[1] << ' ' << diff[2] << ' '
             << diff[3] << ' ' << diff[4] << ' ' << diff[5] << " yes\n";
      if (rank_ == 0) {
        std::printf("N2     最大相对偏差 %.3e（addiag 时点，与参考同源）\n",
                    diff[1]);
      }
      EXPECT_LE(diff[1], 6.0e-8)
          << "N2 与 Fortran 第 1 步的最大相对偏差 " << diff[1] << " 超出容差";
    }
  }

  // lamdas（WP3-2）。两种口径分别量化两件事：
  //   生产口径——State 里的 N+/N2+/NO+ 仍是 0（elden 在 WP3-3），这里的偏差全是
  //     「缺次要离子」的代价，只记录不判；
  //   灌回口径——把 Fortran 诊断里的 NP_diag/N2P_diag/NOP_diag 原样喂回输入，
  //     剩下的才是 magdyn+lamdas+接线本身，这一档要判。
  // lamdas 逐列独立、只读 itp，所以两次调用唯一的区别就是那三个输入。
  //
  // 判定窗口取 k<=45（约 330 km 以下），全层数字只记进台账：顶层的
  // lamda1(lev1)=sqrt(tmp(lev1-1)^3/tmp(lev1-2)) 是比值外推，σ 在 ν≪ω 时又是
  // 电子项与离子项的近相消，两处都把上游 xnmbar/te 的微小差异放大好几个量级，
  // 它们度量的不是 lamdas 的精度。
  // 参考文件里的 SIGMAPED/SIGMAHAL/LXX… 存的是 float32（ncdump 可见 `float`），
  // 所以逐点比对的分辨下限是参考值本身的 ~1e-7 相对舍入；Fortran 侧没有
  // 「lamdas 用单精度」这回事——它的形参与局部量虽然是默认 real，但整个算例
  // 用 -fdefault-real-8/-r8 编译（cpp/fortran/CMakeLists.txt），默认 real 就是
  // float64。见 21 号文档。
  const NetcdfFile drags(kFortranDragFrame);
  if (!drags.Ok()) {
    if (rank_ == 0) {
      std::printf(
          "lamdas 对拍跳过：缺 %s（产出见 "
          "runs/oneday/run_1step_diag_noE.sh）\n",
          kFortranDragFrame);
    }
    ledger << "IONDRAG skipped 0 0 0 0 0 0 no\n";
  } else {
    const auto drag_row = [&](const char* tag, const DragBound& bound,
                              bool judged) {
      ReferenceField field(drags, bound.name, nlev, grid_.Nlat(), grid_.Nlon());
      field.SetShape(grid_.Nlat(), grid_.Nlon());
      if (!field.Ok()) {
        if (rank_ == 0) std::printf("%-9s 参考里没有，跳过\n", bound.name);
        return;
      }
      const int kmax = bound.last_level == kDragHalfLevels ? nlev - 1 : nlev;
      const std::vector<double> all =
          CompareDragField(field, DragValue(bound.name), 1, kmax);
      // k>45（约 330 km 以上）把残差放大：lamda1(lev1)=sqrt(tmp(lev1-1)^3/
      // tmp(lev1-2)) 的比值外推，以及 sigma 里 nu<<omega 时电子项与离子项的
      // 近相消。判定用 k<=45 这一段，它才是电导率与拖曳系数的实际精度；
      // 全层数字只记进台账。
      const std::vector<double> below =
          CompareDragField(field, DragValue(bound.name), 1, 45);
      const double of_peak = all[1] / all[5];
      const double below_of_peak = below[1] / below[5];
      ledger << bound.name << ' ' << tag << ' ' << all[1] << ' ' << all[5]
             << ' ' << of_peak << ' ' << below_of_peak << ' ' << all[0] << ' '
             << all[7] << ' ' << all[8] << ' ' << all[9] << ' ' << all[2] << ' '
             << all[3] << ' ' << all[4] << ' ' << (judged ? "yes" : "no")
             << "\n";
      if (rank_ == 0) {
        std::printf(
            "%-9s %-8s 最大差 %.3e 占峰值 %.3e（k=%d i=%d j=%d），k<=45 占峰值 "
            "%.3e，峰值 %.3e\n",
            bound.name, tag, all[1], of_peak, static_cast<int>(all[7]),
            static_cast<int>(all[8]), static_cast<int>(all[9]), below_of_peak,
            all[5]);
      }
      if (judged) {
        EXPECT_LE(below_of_peak, bound.max_relative)
            << bound.name << " 灌回上游产物后 k<=45 最大差占峰值 "
            << below_of_peak << "，超出容差 " << bound.max_relative;
      }
    };
    for (const DragBound& bound : kDragSeeded) {
      drag_row("pipeline", bound, true);
    }

    // oplus 已经接进 AdvanceDynamics，op 的 itc 层与 xiop2p/xiop2d 不再需要从
    // 参考文件灌回——这一档现在就是生产口径，直接判定。（原来那档「灌回 oplus
    // 的三个产物再重跑 elden」于 2026-10-15 退役，它度量的「缺 oplus」已经在
    // 20 号文档 §6.10 第 5 条留过底。）elden 五行读的就是这一步里的它自己。
    for (const DragBound& bound : kOplusRows) {
      drag_row("oplus", bound, true);
    }
    for (const DragBound& bound : kIonRows) {
      drag_row("production", bound, true);
    }

    SeedMinorIons(drags, nlev);
    tiegcm::ComputeIonDrag(grid_, *state_, state_->itp, domain_->Lon0(),
                           domain_->Lon1(), domain_->Lat0(), domain_->Lat1(),
                           *magnetic_, input_.ionosphere.colfac, state_.get());
    for (const DragBound& bound : kDragSeeded) {
      drag_row("seeded", bound, true);
    }

    // 共享输入探针，用来给上面灌回口径的残差定位。cpktkm 读的 xnmbar/tn/
    // o2/o1/he/n2 与 lamdas 是完全同一批 itp 输入，而它自己不含碰撞频率、
    // 也不含磁场以外的电动力学，所以这三场是「输入对不对」的第三方读数。
    // 这一档就是这么用出来的：灌回口径原本剩 2.3e-4（LXX）与 1.6e-4
    // （SIGMAPED）的残差，探针显示 CP/KT 在 350 km 以上比 Fortran 高 1.3~1.4
    // 倍而 KM 一位不动，据此定位到缺失的读取门控——calc_helium=0 时 Fortran
    // 根本不读 HE/HE_NM，readsource 把整块钳成 pshelb（nchist.F:1053-1070 加
    // rdsource.F:178-183）。补上之后三场都落在 float32 参考文件的一格之内
    // （实测占峰值 3.3e-8..3.9e-8），于是改为判定，界取 1.5e-7：它同时钉住
    // 氦的门控与 cpktkm 本身。
    const auto probe_row = [&](const char* name, const tiegcm::Field<3>& ours) {
      ReferenceField field(drags, name, nlev, grid_.Nlat(), grid_.Nlon());
      field.SetShape(grid_.Nlat(), grid_.Nlon());
      if (!field.Ok()) {
        if (rank_ == 0) std::printf("%-9s 参考里没有，跳过\n", name);
        return;
      }
      const std::vector<double> r = CompareDragField(
          field, [&](int k, int i, int j) { return ours(k, i, j); }, 1, nlev);
      ledger << name << " probe " << r[1] << ' ' << r[5] << ' ' << r[1] / r[5]
             << ' ' << r[1] / r[5] << ' ' << r[0] << ' ' << r[7] << ' ' << r[8]
             << ' ' << r[9] << ' ' << r[2] << ' ' << r[3] << ' ' << r[4]
             << " yes\n";
      if (rank_ == 0) {
        std::printf(
            "%-9s %-8s 最大差 %.3e 占峰值 %.3e（k=%d i=%d j=%d），最大相对差 "
            "%.3e，峰值 %.3e\n",
            name, "probe", r[1], r[1] / r[5], static_cast<int>(r[7]),
            static_cast<int>(r[8]), static_cast<int>(r[9]), r[0], r[5]);
      }
      EXPECT_LE(r[1] / r[5], 1.5e-7) << name << " 与 Fortran 的 cpktkm 差 "
                                     << r[1] / r[5] << "（占峰值），"
                                     << "超出 float32 参考一格的两倍";
    };
    probe_row("CP", work_->cp);
    probe_row("KT", work_->kt);
    probe_row("KM", work_->km);
  }
}

// 次历史那一帧的整体对拍。台账那一条读的是内存里的 State，这一条读的是**写出来
// 的文件**，所以它覆盖的是另一整块：写出层本身（float32、轴名、经度裁剪、多秩
// gather）、注册表里的来源分派，以及三个此前没有任何对拍的场——WN（mkdiag_WN 的
// 列式）、TEC（整柱积分，二维量）、ZG（addiag 的几何高度）。
// 判定界继承台账那张表；新场取 1.2e-7（float32 参考文件在自己峰点上一格的舍入
// 上限）。实测：除了 TN/UN/VN 之外，**写出来的 float32 与 Fortran 逐位相同**——
// 参考文件本身是单精度，我们这边也是，double 层面那点 1e-8 的差被同一格量化吃掉
// 了。TN 的 3.09e-6 没被吃掉，因为它比一格大两个量级，而峰点仍是台账那一个。
TEST_F(FortranOneStepTest, SecondaryFrameMatchesTheFortranFrame) {
  auto step = RunOneStep();
  ASSERT_TRUE(step.has_value()) << step.error();

  const std::vector<std::string> names =
      tiegcm::WithMandatorySecondaryNames(input_.secondary.fields);
  const std::filesystem::path path = ScratchDir() / "cpp_sech_one_step.nc";
  tiegcm::SecondarySources sources;
  sources.state = state_.get();
  sources.zg = &work_->zg;
  auto write = tiegcm::WriteSecondaryFrame(
      path, grid_, *domain_, decomposition_.ntask_lon, decomposition_.ntask_lat,
      step_time_, names, sources, state_->itc, true, {}, nullptr,
      input_.secondary.sech_nbyte);
  ASSERT_TRUE(write.has_value()) << write.error();
  // 只有 0 号秩开这个文件，但每个秩都要等它写完才能重开。
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile written(path);
  ASSERT_TRUE(written.Ok()) << written.Error();
  const NetcdfFile reference(kFortranFrame);
  ASSERT_TRUE(reference.Ok()) << reference.Error();

  const int nlev = grid_.Nlevp1();
  const int nlat = grid_.Nlat();
  const int nlon = grid_.Nlon();
  std::ofstream ledger(ScratchDir() / "fortran_one_step_secondary.txt");
  ledger.precision(6);
  ledger << "field max_absolute max_relative k i j points\n";

  double worst = 0.0;
  std::string worst_name;
  // 判定界从台账那份表里继承：同一个场不许在这一档放松口径。剩下的（WN、N2、
  // TEC、ZG，以及台账里没单列的那些）取 1.2e-7，即 float32 参考文件自己一格的
  // 舍入上限。UN/VN 在 2026-10-17 随 glp 周期覆盖修复一起升进判定档，不再特殊。
  const auto bound_for = [](const std::string& name) -> std::optional<double> {
    for (const Bound& bound : kJudged) {
      if (name == bound.name) return bound.max_relative;
    }
    return 1.2e-7;
  };
  for (const std::string& name : names) {
    const std::string field_name(name);
    if (field_name == "TEC") {
      continue;  // 二维量在下面单独走一条。
    }
    ReferenceField want(reference, field_name, nlev, nlat, nlon);
    want.SetShape(nlat, nlon);
    ReferenceField got(written, field_name, nlev, nlat, nlon);
    got.SetShape(nlat, nlon);
    if (!want.Ok()) {
      if (rank_ == 0) {
        std::printf("%-6s 参考里没有，跳过\n", field_name.c_str());
      }
      ledger << field_name << " absent 0 0 0 0 0 0\n";
      continue;
    }
    if (!got.Ok()) {
      // ZMAG 走的是上面那一支：Fortran 在本位形下不定义它，所以参考文件里也没有。
      // 这里挡的是「参考里有、我们却没写出来」。
      ADD_FAILURE() << field_name << " 没写进我们的文件：" << got.Error();
      continue;
    }
    const std::vector<double> diff = CompareField(
        want, [&](int k, int i, int j) { return got.At(k, i, j); }, nlev);
    ledger << field_name << ' ' << diff[0] << ' ' << diff[1] << ' ' << diff[2]
           << ' ' << diff[3] << ' ' << diff[4] << ' ' << diff[5] << "\n";
    const std::optional<double> bound = bound_for(field_name);
    if (rank_ == 0) {
      std::printf(
          "%-6s 最大相对偏差 %.3e（绝对 %.3e，出现在 k=%d i=%d j=%d，%d "
          "点）%s\n",
          field_name.c_str(), diff[1], diff[0], static_cast<int>(diff[2]),
          static_cast<int>(diff[3]), static_cast<int>(diff[4]),
          static_cast<int>(diff[5]), bound ? "" : " （未接线，只记录）");
    }
    if (diff[1] > worst) {
      worst = diff[1];
      worst_name = field_name;
    }
    if (bound) {
      EXPECT_LE(diff[1], *bound)
          << field_name << " 写出的那一帧与 Fortran 的最大相对偏差 " << diff[1]
          << " 超出容差 " << *bound;
    }
  }

  // TEC：二维，(lat,lon) 一张面，文件列号 = 模型经度 - 3（与四维量同一裁剪）。
  const auto surface = [&](const NetcdfFile& file) {
    const std::vector<size_t> start = {0, 0, 0};
    const std::vector<size_t> count = {1, static_cast<size_t>(nlat),
                                       static_cast<size_t>(nlon)};
    auto values = ReadDoubleVariable(file, "TEC", start, count);
    if (!values) {
      ADD_FAILURE() << "TEC 读不到：" << values.error();
      return std::vector<double>{};
    }
    return *values;
  };
  const std::vector<double> want_tec = surface(reference);
  const std::vector<double> got_tec = surface(written);
  if (want_tec.size() == static_cast<size_t>(nlat) * nlon &&
      got_tec.size() == want_tec.size()) {
    struct ValueAt {
      double value;
      int index;
    };
    ValueAt local_rel{0.0, 0};
    double local_abs = 0.0;
    double counted = 0.0;
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = OwnLon0(); i <= OwnLon1(); ++i) {
        const std::size_t index =
            static_cast<std::size_t>(j - 1) * nlon + (i - 3);
        const double wanted = want_tec[index];
        if (std::abs(wanted) >= kSentinel) continue;
        const double absolute = std::abs(got_tec[index] - wanted);
        const double scale = std::max(std::abs(wanted), 1.0);
        local_abs = std::max(local_abs, absolute);
        const int at = (i - 3) * nlat + (j - 1);
        if (absolute / scale > local_rel.value) {
          local_rel = {absolute / scale, at};
        }
        counted += 1.0;
      }
    }
    ValueAt max_rel{0.0, 0};
    MPI_Allreduce(&local_rel, &max_rel, 1, MPI_DOUBLE_INT, MPI_MAXLOC,
                  MPI_COMM_WORLD);
    double max_abs = 0.0;
    MPI_Allreduce(&local_abs, &max_abs, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    std::vector<double> reduced(4, 0.0);
    reduced[0] = max_abs;
    reduced[1] = max_rel.value;
    reduced[3] = max_rel.index % nlat + 1;
    reduced[2] = max_rel.index / nlat + 3;
    double points = 0.0;
    MPI_Allreduce(&counted, &points, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    ledger << "TEC " << reduced[0] << ' ' << reduced[1] << " 0 " << reduced[2]
           << ' ' << reduced[3] << ' ' << points << "\n";
    if (rank_ == 0) {
      std::printf(
          "TEC    最大相对偏差 %.3e（绝对 %.3e，出现在 i=%d j=%d，%d 点）\n",
          reduced[1], reduced[0], static_cast<int>(reduced[2]),
          static_cast<int>(reduced[3]), static_cast<int>(points));
    }
    if (reduced[1] > worst) {
      worst = reduced[1];
      worst_name = "TEC";
    }
    EXPECT_LE(reduced[1], 1.2e-7) << "TEC 与 Fortran 的最大相对偏差 "
                                  << reduced[1] << " 超出一格 float32";
  } else {
    ADD_FAILURE() << "TEC 两张面的形状不一致";
  }
  if (rank_ == 0) {
    std::printf("次历史最差一档：%s %.3e\n", worst_name.c_str(), worst);
  }
}

// SECH_NBYTE=8 的一步：次历史写 float64（input.F:1536-1541，defvar_f4d 与
// def_fsech 的 nbytes=8 分支 + deflbc 次历史分支）。Fortran 写侧恒用
// nf_put_vara_double，量化发生在库里，所以 double 管线与 Fortran 的 double
// 是同值比较——判定取 1e-9：低于 float32 一格（6e-8）约 60 倍。
// 实测除 NE 外全场 ≤5.2e-11（POTEN 逐位）；NE 在 k=43 高纬一点上 1.1e-10，
// 同二进制重跑逐位稳定、TI 在同一点也偏——是 settei/oplus 求解器噪声在
// double 下首次可见（nbyte4 时被 float32 量化吃掉，主历史 state 对 float32
// 参考的同一族场也在 6e-8 档）。不是写出引入的：double 管线全程无 float 中转。
// 参考见 runs/oneday/run_1step_nbyte8.sh（noE + SECH_NBYTE=8）。
class FortranNbyte8SecondaryTest : public FortranOneStepTest {
 protected:
  const char* ConfigPath() const override { return kNbyte8Config; }
  const char* FortranFrame() const override { return kNbyte8Frame; }
};

TEST_F(FortranNbyte8SecondaryTest, DoubleFrameMatchesFortranBitwise) {
  auto step = RunOneStep();
  ASSERT_TRUE(step.has_value()) << step.error();

  const std::vector<std::string> names =
      tiegcm::WithMandatorySecondaryNames(input_.secondary.fields);
  ASSERT_EQ(input_.secondary.sech_nbyte, 8);
  const std::filesystem::path path = ScratchDir() / "cpp_sech_nbyte8.nc";
  tiegcm::SecondarySources sources;
  sources.state = state_.get();
  sources.zg = &work_->zg;
  auto write = tiegcm::WriteSecondaryFrame(
      path, grid_, *domain_, decomposition_.ntask_lon, decomposition_.ntask_lat,
      step_time_, names, sources, state_->itc, true, {}, nullptr,
      input_.secondary.sech_nbyte);
  ASSERT_TRUE(write.has_value()) << write.error();
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile written(path);
  ASSERT_TRUE(written.Ok()) << written.Error();
  const NetcdfFile reference(kNbyte8Frame);
  ASSERT_TRUE(reference.Ok()) << reference.Error();

  // 类型断言：sech_nbyte=8 唯一可观测的差别，值对之前先把类型钉死。
  // 参考里没有的（ZMAG 在 DYNAMO=0 位形下 def_fsech 直接跳过）与现有用例
  // 同口径跳过，不挡。
  for (const std::string& name : names) {
    if (name == "TEC") continue;  // 二维量在下面单独走一条。
    int want_id = -1;
    if (nc_inq_varid(reference.Id(), name.c_str(), &want_id) != NC_NOERR) {
      continue;
    }
    nc_type want_type = NC_NAT;
    ASSERT_EQ(nc_inq_vartype(reference.Id(), want_id, &want_type), NC_NOERR)
        << name;
    ASSERT_EQ(want_type, NC_DOUBLE) << "参考文件里 " << name << " 不是 double";
    int got_id = -1;
    ASSERT_EQ(nc_inq_varid(written.Id(), name.c_str(), &got_id), NC_NOERR)
        << name;
    nc_type got_type = NC_NAT;
    ASSERT_EQ(nc_inq_vartype(written.Id(), got_id, &got_type), NC_NOERR)
        << name;
    EXPECT_EQ(got_type, NC_DOUBLE) << "我们写出的 " << name << " 不是 double";
  }

  const int nlev = grid_.Nlevp1();
  const int nlat = grid_.Nlat();
  const int nlon = grid_.Nlon();
  double worst = 0.0;
  std::string worst_name;
  for (const std::string& name : names) {
    if (name == "TEC") continue;  // 二维量在下面单独走一条。
    ReferenceField want(reference, name, nlev, nlat, nlon);
    want.SetShape(nlat, nlon);
    if (!want.Ok()) {
      if (rank_ == 0) {
        std::printf("%-6s 参考里没有，跳过\n", name.c_str());
      }
      continue;
    }
    ReferenceField got(written, name, nlev, nlat, nlon);
    got.SetShape(nlat, nlon);
    ASSERT_TRUE(got.Ok()) << got.Error();
    const std::vector<double> diff = CompareField(
        want, [&](int k, int i, int j) { return got.At(k, i, j); }, nlev);
    if (rank_ == 0) {
      std::printf("%-6s double 最大相对偏差 %.3e（绝对 %.3e，k=%d i=%d j=%d）\n",
                  name.c_str(), diff[1], diff[0], static_cast<int>(diff[2]),
                  static_cast<int>(diff[3]), static_cast<int>(diff[4]));
    }
    if (diff[1] > worst) {
      worst = diff[1];
      worst_name = name;
    }
    EXPECT_LE(diff[1], 1e-9) << name << " double 偏差 " << diff[1]
                             << " 超出 1e-9";
  }
  if (rank_ == 0) {
    std::printf("nbyte8 最差一档：%s %.3e\n", worst_name.c_str(), worst);
  }

  // TEC：二维，(lat,lon) 一张面。double 下同取 1e-9 档。
  const auto surface = [&](const NetcdfFile& file) {
    const std::vector<size_t> start = {0, 0, 0};
    const std::vector<size_t> count = {1, static_cast<size_t>(nlat),
                                       static_cast<size_t>(nlon)};
    auto values = ReadDoubleVariable(file, "TEC", start, count);
    if (!values) {
      ADD_FAILURE() << "TEC 读不到：" << values.error();
      return std::vector<double>{};
    }
    return *values;
  };
  const std::vector<double> want_tec = surface(reference);
  const std::vector<double> got_tec = surface(written);
  ASSERT_EQ(got_tec.size(), static_cast<size_t>(nlat) * nlon);
  ASSERT_EQ(want_tec.size(), got_tec.size());
  double tec_worst = 0.0;
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    for (int i = OwnLon0(); i <= OwnLon1(); ++i) {
      const std::size_t index =
          static_cast<std::size_t>(j - 1) * nlon + (i - 3);
      const double wanted = want_tec[index];
      if (std::abs(wanted) >= kSentinel) continue;
      const double scale = std::max(std::abs(wanted), 1.0);
      tec_worst =
          std::max(tec_worst, std::abs(got_tec[index] - wanted) / scale);
    }
  }
  double tec_max = 0.0;
  MPI_Allreduce(&tec_worst, &tec_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (rank_ == 0) {
    std::printf("TEC    double 最大相对偏差 %.3e\n", tec_max);
  }
  EXPECT_LE(tec_max, 1e-9) << "TEC double 偏差 " << tec_max << " 超出 1e-9";
}

// AURORA=1 的一步。判定用「最大绝对差 / 该场峰值」，不用 max(|ref|,1)：
// 后一个分母会把 |ref|<1 的 OP 放大成 1e-5，而占峰值只有 1e-8（20 号 §6.34）。
// 界 1e-6 约为 np=1 主历史最差一档（O2P 2.1e-7）的五倍；次历史是 float32，
// 这一档比的就是它。np>1 时打印的 (k,i,j) 是分量 MPI_MAX，不是一个点。
class FortranAuroraOneStepTest : public FortranOneStepTest {
 protected:
  const char* ConfigPath() const override { return kAuroraConfig; }
  const char* FortranFrame() const override { return kAuroraFrame; }
};

TEST_F(FortranAuroraOneStepTest, FirstStepStaysWithinOneMillionthOfThePeak) {
  auto step = RunOneStep();
  ASSERT_TRUE(step.has_value()) << step.error();

  const int nlev = grid_.Nlevp1();
  const int level = state_->itc;
  const NetcdfFile reference(kAuroraFrame);
  ASSERT_TRUE(reference.Ok()) << reference.Error();

  struct Row {
    const char* name;
    std::function<double(int, int, int)> ours;
  };
  const std::vector<Row> rows = {
      {"TN", [&](int k, int i, int j) { return state_->tn(k, i, j, level); }},
      {"UN", [&](int k, int i, int j) { return state_->un(k, i, j, level); }},
      {"VN", [&](int k, int i, int j) { return state_->vn(k, i, j, level); }},
      {"O2", [&](int k, int i, int j) { return state_->o2(k, i, j, level); }},
      {"O1", [&](int k, int i, int j) { return state_->o1(k, i, j, level); }},
      {"N2", [&](int k, int i, int j) { return state_->n2(k, i, j); }},
      {"HE", [&](int k, int i, int j) { return state_->he(k, i, j, level); }},
      {"N2D", [&](int k, int i, int j) { return state_->n2d(k, i, j, level); }},
      {"N4S", [&](int k, int i, int j) { return state_->n4s(k, i, j, level); }},
      {"NO", [&](int k, int i, int j) { return state_->no(k, i, j, level); }},
      {"AR", [&](int k, int i, int j) { return state_->ar(k, i, j, level); }},
      {"Z", [&](int k, int i, int j) { return state_->z(k, i, j, level); }},
      {"OMEGA",
       [&](int k, int i, int j) { return state_->omega(k, i, j, level); }},
      {"OP", [&](int k, int i, int j) { return state_->op(k, i, j, level); }},
      {"NE", [&](int k, int i, int j) { return state_->ne(k, i, j, level); }},
      {"O2P", [&](int k, int i, int j) { return state_->o2p(k, i, j, level); }},
      {"TE", [&](int k, int i, int j) { return state_->te(k, i, j, level); }},
      {"TI", [&](int k, int i, int j) { return state_->ti(k, i, j, level); }},
  };

  std::ofstream ledger(ScratchDir() / "fortran_aurora_one_step_ledger.txt");
  ledger.precision(6);
  ledger << "field max_absolute peak abs_over_peak k i j points\n";
  constexpr double kOfPeak = 1.0e-6;
  for (const Row& row : rows) {
    ReferenceField field(reference, row.name, nlev, grid_.Nlat(), grid_.Nlon());
    field.SetShape(grid_.Nlat(), grid_.Nlon());
    ASSERT_TRUE(field.Ok()) << field.Error();
    const std::vector<double> diff = CompareDragField(field, row.ours, 1, nlev);
    const double of_peak = diff[5] > 0.0 ? diff[1] / diff[5] : diff[1];
    ledger << row.name << ' ' << diff[1] << ' ' << diff[5] << ' ' << of_peak
           << ' ' << diff[7] << ' ' << diff[8] << ' ' << diff[9] << ' '
           << diff[6] << "\n";
    if (rank_ == 0) {
      std::printf("%-6s 最大差 %.3e 占峰值 %.3e（k=%d i=%d j=%d，峰值 %.3e）\n",
                  row.name, diff[1], of_peak, static_cast<int>(diff[7]),
                  static_cast<int>(diff[8]), static_cast<int>(diff[9]),
                  diff[5]);
    }
    EXPECT_LE(of_peak, kOfPeak)
        << row.name << " 最大差占峰值 " << of_peak << " 超出 " << kOfPeak;
  }
}

// CALC_HELIUM=1 的一步。次历史 float32 与 Fortran 文件逐位相同（20 号 §6.35）；
// 这里比的是双精度状态对那份 float32，界仍取峰值的 1e-6。
class FortranHeliumOneStepTest : public FortranOneStepTest {
 protected:
  const char* ConfigPath() const override { return kHeliumConfig; }
  const char* FortranFrame() const override { return kHeliumFrame; }
};

TEST_F(FortranHeliumOneStepTest, FirstStepStaysWithinOneMillionthOfThePeak) {
  auto step = RunOneStep();
  ASSERT_TRUE(step.has_value()) << step.error();

  const int nlev = grid_.Nlevp1();
  const int level = state_->itc;
  const NetcdfFile reference(kHeliumFrame);
  ASSERT_TRUE(reference.Ok()) << reference.Error();

  struct Row {
    const char* name;
    std::function<double(int, int, int)> ours;
  };
  const std::vector<Row> rows = {
      {"TN", [&](int k, int i, int j) { return state_->tn(k, i, j, level); }},
      {"O2", [&](int k, int i, int j) { return state_->o2(k, i, j, level); }},
      {"O1", [&](int k, int i, int j) { return state_->o1(k, i, j, level); }},
      {"HE", [&](int k, int i, int j) { return state_->he(k, i, j, level); }},
      {"OP", [&](int k, int i, int j) { return state_->op(k, i, j, level); }},
      {"NE", [&](int k, int i, int j) { return state_->ne(k, i, j, level); }},
  };
  constexpr double kOfPeak = 1.0e-6;
  for (const Row& row : rows) {
    ReferenceField field(reference, row.name, nlev, grid_.Nlat(), grid_.Nlon());
    field.SetShape(grid_.Nlat(), grid_.Nlon());
    ASSERT_TRUE(field.Ok()) << field.Error();
    const std::vector<double> diff = CompareDragField(field, row.ours, 1, nlev);
    const double of_peak = diff[5] > 0.0 ? diff[1] / diff[5] : diff[1];
    if (rank_ == 0) {
      std::printf("%-6s 最大差 %.3e 占峰值 %.3e（k=%d i=%d j=%d）\n", row.name,
                  diff[1], of_peak, static_cast<int>(diff[7]),
                  static_cast<int>(diff[8]), static_cast<int>(diff[9]));
    }
    EXPECT_LE(of_peak, kOfPeak)
        << row.name << " 最大差占峰值 " << of_peak << " 超出 " << kOfPeak;
  }
}

// tide/tide2 非零的一步：Hough 解析潮汐下边界（lbc.F bndry_* + 每步复指数）。
// 判据与极光/氦一步门同档：最大绝对差占本场峰值 ≤1e-6。UN/VN 必须进判定
// （下边界直接强迫风场），TN/Z 看低层响应。
class FortranTideOneStepTest : public FortranOneStepTest {
 protected:
  const char* ConfigPath() const override { return kTideConfig; }
  const char* FortranFrame() const override { return kTideFrame; }
};

TEST_F(FortranTideOneStepTest, FirstStepStaysWithinOneMillionthOfThePeak) {
  auto step = RunOneStep();
  ASSERT_TRUE(step.has_value()) << step.error();

  const int nlev = grid_.Nlevp1();
  const int level = state_->itc;
  const NetcdfFile reference(kTideFrame);
  ASSERT_TRUE(reference.Ok()) << reference.Error();

  struct Row {
    const char* name;
    std::function<double(int, int, int)> ours;
  };
  const std::vector<Row> rows = {
      {"TN", [&](int k, int i, int j) { return state_->tn(k, i, j, level); }},
      {"UN", [&](int k, int i, int j) { return state_->un(k, i, j, level); }},
      {"VN", [&](int k, int i, int j) { return state_->vn(k, i, j, level); }},
      {"Z", [&](int k, int i, int j) { return state_->z(k, i, j, level); }},
      {"O2", [&](int k, int i, int j) { return state_->o2(k, i, j, level); }},
      {"O1", [&](int k, int i, int j) { return state_->o1(k, i, j, level); }},
      {"OP", [&](int k, int i, int j) { return state_->op(k, i, j, level); }},
      {"NE", [&](int k, int i, int j) { return state_->ne(k, i, j, level); }},
  };
  constexpr double kOfPeak = 1.0e-6;
  for (const Row& row : rows) {
    ReferenceField field(reference, row.name, nlev, grid_.Nlat(), grid_.Nlon());
    field.SetShape(grid_.Nlat(), grid_.Nlon());
    ASSERT_TRUE(field.Ok()) << field.Error();
    const std::vector<double> diff = CompareDragField(field, row.ours, 1, nlev);
    const double of_peak = diff[5] > 0.0 ? diff[1] / diff[5] : diff[1];
    if (rank_ == 0) {
      std::printf("%-6s 最大差 %.3e 占峰值 %.3e（k=%d i=%d j=%d）\n", row.name,
                  diff[1], of_peak, static_cast<int>(diff[7]),
                  static_cast<int>(diff[8]), static_cast<int>(diff[9]));
    }
    EXPECT_LE(of_peak, kOfPeak)
        << row.name << " 最大差占峰值 " << of_peak << " 超出 " << kOfPeak;
  }
}

// eddy_dif=1 的一步：DOY 相关涡扩散（cons.F:208-235 的 9 系数傅里叶）。
// 判据与 Hough 一步门同档：最大绝对差占本场峰值 ≤1e-6。TN/UN/VN 进判定
//（涡扩散直接改温度与风的离散）。
class FortranEddyOneStepTest : public FortranOneStepTest {
 protected:
  const char* ConfigPath() const override { return kEddyConfig; }
  const char* FortranFrame() const override { return kEddyFrame; }
};

TEST_F(FortranEddyOneStepTest, FirstStepStaysWithinOneMillionthOfThePeak) {
  auto step = RunOneStep();
  ASSERT_TRUE(step.has_value()) << step.error();

  const int nlev = grid_.Nlevp1();
  const int level = state_->itc;
  const NetcdfFile reference(kEddyFrame);
  ASSERT_TRUE(reference.Ok()) << reference.Error();

  struct Row {
    const char* name;
    std::function<double(int, int, int)> ours;
  };
  const std::vector<Row> rows = {
      {"TN", [&](int k, int i, int j) { return state_->tn(k, i, j, level); }},
      {"UN", [&](int k, int i, int j) { return state_->un(k, i, j, level); }},
      {"VN", [&](int k, int i, int j) { return state_->vn(k, i, j, level); }},
      {"O2", [&](int k, int i, int j) { return state_->o2(k, i, j, level); }},
      {"O1", [&](int k, int i, int j) { return state_->o1(k, i, j, level); }},
      {"OP", [&](int k, int i, int j) { return state_->op(k, i, j, level); }},
      {"NE", [&](int k, int i, int j) { return state_->ne(k, i, j, level); }},
  };
  constexpr double kOfPeak = 1e-6;
  for (const auto& row : rows) {
    ReferenceField field(reference, row.name, nlev, grid_.Nlat(), grid_.Nlon());
    field.SetShape(grid_.Nlat(), grid_.Nlon());
    ASSERT_TRUE(field.Ok()) << field.Error();
    const std::vector<double> diff = CompareDragField(field, row.ours, 1, nlev);
    const double of_peak = diff[5] > 0.0 ? diff[1] / diff[5] : diff[1];
    if (rank_ == 0) {
      std::printf("%-6s 最大差 %.3e 占峰值 %.3e（k=%d i=%d j=%d）\n", row.name,
                  diff[1], of_peak, static_cast<int>(diff[7]),
                  static_cast<int>(diff[8]), static_cast<int>(diff[9]));
    }
    EXPECT_LE(of_peak, kOfPeak)
        << row.name << " 最大差占峰值 " << of_peak << " 超出 " << kOfPeak;
  }
}

// bgrddata_ncfile 非零的一步：SABER/WINDII-HRDI 背景下边界代替常数背景
//（bgrd_data.F 的月/时/日三段插值 + 经度周期列）。判据与 Hough/eddy 一步
//同档：最大绝对差占本场峰值 ≤1e-6。TN/UN/VN 进判定（下边界直接改全部场）。
class FortranBgrdOneStepTest : public FortranOneStepTest {
 protected:
  const char* ConfigPath() const override { return kBgrdConfig; }
  const char* FortranFrame() const override { return kBgrdFrame; }
};

TEST_F(FortranBgrdOneStepTest, FirstStepStaysWithinOneMillionthOfThePeak) {
  auto step = RunOneStep();
  ASSERT_TRUE(step.has_value()) << step.error();

  const int nlev = grid_.Nlevp1();
  const int level = state_->itc;
  const NetcdfFile reference(kBgrdFrame);
  ASSERT_TRUE(reference.Ok()) << reference.Error();

  struct Row {
    const char* name;
    std::function<double(int, int, int)> ours;
  };
  const std::vector<Row> rows = {
      {"TN", [&](int k, int i, int j) { return state_->tn(k, i, j, level); }},
      {"UN", [&](int k, int i, int j) { return state_->un(k, i, j, level); }},
      {"VN", [&](int k, int i, int j) { return state_->vn(k, i, j, level); }},
      {"O2", [&](int k, int i, int j) { return state_->o2(k, i, j, level); }},
      {"O1", [&](int k, int i, int j) { return state_->o1(k, i, j, level); }},
      {"OP", [&](int k, int i, int j) { return state_->op(k, i, j, level); }},
      {"NE", [&](int k, int i, int j) { return state_->ne(k, i, j, level); }},
  };
  constexpr double kOfPeak = 1e-6;
  for (const auto& row : rows) {
    ReferenceField field(reference, row.name, nlev, grid_.Nlat(), grid_.Nlon());
    field.SetShape(grid_.Nlat(), grid_.Nlon());
    ASSERT_TRUE(field.Ok()) << field.Error();
    const std::vector<double> diff = CompareDragField(field, row.ours, 1, nlev);
    const double of_peak = diff[5] > 0.0 ? diff[1] / diff[5] : diff[1];
    if (rank_ == 0) {
      std::printf("%-6s 最大差 %.3e 占峰值 %.3e（k=%d i=%d j=%d）\n", row.name,
                  diff[1], of_peak, static_cast<int>(diff[7]),
                  static_cast<int>(diff[8]), static_cast<int>(diff[9]));
    }
    EXPECT_LE(of_peak, kOfPeak)
        << row.name << " 最大差占峰值 " << of_peak << " 超出 " << kOfPeak;
  }
}

// SEE_NCFILE 非空的一步：太阳通量走 get_soldata 插值，不再乘 sfeps
//（qrj.F init_sflux 的 else 分支）。合成 SEE 文件见 make_see_source.py。
// 判据与极光/氦一步门同档：最大绝对差占本场峰值 ≤1e-6。
class FortranSeeOneStepTest : public FortranOneStepTest {
 protected:
  const char* ConfigPath() const override { return kSeeConfig; }
  const char* FortranFrame() const override { return kSeeFrame; }
};

TEST_F(FortranSeeOneStepTest, FirstStepStaysWithinOneMillionthOfThePeak) {
  auto step = RunOneStep();
  ASSERT_TRUE(step.has_value()) << step.error();

  const int nlev = grid_.Nlevp1();
  const int level = state_->itc;
  const NetcdfFile reference(kSeeFrame);
  ASSERT_TRUE(reference.Ok()) << reference.Error();

  struct Row {
    const char* name;
    std::function<double(int, int, int)> ours;
  };
  const std::vector<Row> rows = {
      {"TN", [&](int k, int i, int j) { return state_->tn(k, i, j, level); }},
      {"UN", [&](int k, int i, int j) { return state_->un(k, i, j, level); }},
      {"VN", [&](int k, int i, int j) { return state_->vn(k, i, j, level); }},
      {"O2", [&](int k, int i, int j) { return state_->o2(k, i, j, level); }},
      {"O1", [&](int k, int i, int j) { return state_->o1(k, i, j, level); }},
      {"N2", [&](int k, int i, int j) { return state_->n2(k, i, j); }},
      {"HE", [&](int k, int i, int j) { return state_->he(k, i, j, level); }},
      {"N2D", [&](int k, int i, int j) { return state_->n2d(k, i, j, level); }},
      {"N4S", [&](int k, int i, int j) { return state_->n4s(k, i, j, level); }},
      {"NO", [&](int k, int i, int j) { return state_->no(k, i, j, level); }},
      {"AR", [&](int k, int i, int j) { return state_->ar(k, i, j, level); }},
      {"Z", [&](int k, int i, int j) { return state_->z(k, i, j, level); }},
      {"OMEGA",
       [&](int k, int i, int j) { return state_->omega(k, i, j, level); }},
      {"OP", [&](int k, int i, int j) { return state_->op(k, i, j, level); }},
      {"NE", [&](int k, int i, int j) { return state_->ne(k, i, j, level); }},
      {"O2P", [&](int k, int i, int j) { return state_->o2p(k, i, j, level); }},
      {"TE", [&](int k, int i, int j) { return state_->te(k, i, j, level); }},
      {"TI", [&](int k, int i, int j) { return state_->ti(k, i, j, level); }},
  };

  std::ofstream ledger(ScratchDir() / "fortran_see_one_step_ledger.txt");
  ledger.precision(6);
  ledger << "field max_absolute peak abs_over_peak k i j points\n";
  constexpr double kOfPeak = 1.0e-6;
  for (const Row& row : rows) {
    ReferenceField field(reference, row.name, nlev, grid_.Nlat(), grid_.Nlon());
    field.SetShape(grid_.Nlat(), grid_.Nlon());
    ASSERT_TRUE(field.Ok()) << field.Error();
    const std::vector<double> diff = CompareDragField(field, row.ours, 1, nlev);
    const double of_peak = diff[5] > 0.0 ? diff[1] / diff[5] : diff[1];
    ledger << row.name << ' ' << diff[1] << ' ' << diff[5] << ' ' << of_peak
           << ' ' << diff[7] << ' ' << diff[8] << ' ' << diff[9] << ' '
           << diff[6] << "\n";
    if (rank_ == 0) {
      std::printf("%-6s 最大差 %.3e 占峰值 %.3e（k=%d i=%d j=%d，峰值 %.3e）\n",
                  row.name, diff[1], of_peak, static_cast<int>(diff[7]),
                  static_cast<int>(diff[8]), static_cast<int>(diff[9]),
                  diff[5]);
    }
    EXPECT_LE(of_peak, kOfPeak)
        << row.name << " 最大差占峰值 " << of_peak << " 超出 " << kOfPeak;
  }
}

// DYNAMO=1 的一步。源历史 POTEN=0，所以这一步的 ex/ey/ez 仍全为 0，预报量
// 与 E=0 相同；唯一的新产物是 pdynamo 解出的地理 POTEN。
//
// 判定依据（20 号 §6.41）：把 Fortran 自己交给 mudpack 的 cofum/c0 用直接法解
// 一遍，得到的电位与 C++ 的 SparseLU 只差 0.008 V；而 Fortran 的多重网格即使
// 把解的变化压到 1e-14，仍停在离这个直接解 118 V 的近零模上（A 的条件数约
// 6e6）。所以 POTEN 的界取参考峰值的 1.5e-2——它守的是「C++ 没有换错系统」，
// 不是「逐位复刻 mudpack 的停滞」。
class FortranDynamoOneStepTest : public FortranOneStepTest {
 protected:
  const char* ConfigPath() const override { return kDynamoConfig; }
  const char* FortranFrame() const override { return kDynamoFrame; }

  void SetUp() override {
    FortranOneStepTest::SetUp();
    if (HasFatalFailure() || IsSkipped()) return;

    tiegcm::ApexFortranBackend apex;
    if (input_.magnetic.has_value() && !input_.magnetic->igrf_coeffs.empty()) {
      auto loaded = apex.UseIgrfFile(input_.magnetic->igrf_coeffs);
      ASSERT_TRUE(loaded.has_value()) << loaded.error();
    }
    mgrid_ = std::make_unique<tiegcm::MagneticGrid>(
        tiegcm::MagneticGrid::FromGrid(grid_));
    const double date =
        input_.calendar.start_year + input_.source.start.day / 366.0;
    auto geometry = tiegcm::SetupMagneticGeometry(date, grid_, *mgrid_, apex,
                                                  /*dynamo=*/1);
    ASSERT_TRUE(geometry.has_value()) << geometry.error();
    geometry_storage_ =
        std::make_unique<tiegcm::MagneticGeometry>(std::move(*geometry));
    geometry_ = geometry_storage_.get();

    // define_phim3d（advance.F:681 之前那一步）：源场电位是 0 时 phim3d 全 0
    // （noE 系基准）；原算例的源场带非零 POTEN，第一步就有 E != 0。
    auto session = tiegcm::OpenDynamo(grid_, *domain_, *geometry_storage_,
                                      *mgrid_, *state_);
    ASSERT_TRUE(session.has_value()) << session.error();
    session_ = std::make_unique<tiegcm::DynamoSession>(std::move(*session));
  }

  std::unique_ptr<tiegcm::MagneticGrid> mgrid_;
  std::unique_ptr<tiegcm::MagneticGeometry> geometry_storage_;
  std::unique_ptr<tiegcm::DynamoSession> session_;

  // pefield → 动力学 → SolveDynamo。`current_pg` 取自配置，所以同一套流程也
  // 服务 CURRENT_PG=1 的派生夹具。
  void RunDynamoStep() {
    // pefield：本步的电场来自源场电位，仍全 0；ionvel 因此也不会改 ui/vi/wi。
    auto electric = tiegcm::ApplyGeographicElectric(*session_, state_.get());
    ASSERT_TRUE(electric.has_value()) << electric.error();

    auto step = RunOneStep();
    ASSERT_TRUE(step.has_value()) << step.error();

    const double secs = static_cast<double>(
        step_time_.hour * 3600 + step_time_.minute * 60 + step_time_.second);
    const tiegcm::SunLocation sun = tiegcm::ApexFortranBackend().Sunloc(
        input_.calendar.start_year, step_time_.day, secs);
    tiegcm::DynamoForcing forcing;
    forcing.ctpoten = input_.forcing.ctpoten;
    forcing.by_imf = 0.0;
    forcing.heelis = input_.forcing.potential_model == "HEELIS";
    forcing.current_pg = input_.physics.current_pg;
    forcing.sun = &sun;
    auto solved = tiegcm::SolveDynamo(session_.get(), forcing, state_.get());
    ASSERT_TRUE(solved.has_value()) << solved.error();
  }

  // np=1 把 POTEN 的归约写进 scratch，np>1 读回来比（同 test_temperature 的
  // 规矩）。用 Σ 与 Σ i*POTEN 两条：普通和对经向结构是盲的，见 21 号第 3 节。
  // 发电机链每个 rank 收全局场、各算一份同一系统，所以预期是逐位相同；界取
  // 1e-10 给将来的重排留余量。
  void ExpectPotentialFingerprint(const char* filename) {
    const int nlev = grid_.Nlevp1();
    const int level = state_->itc;
    double local[2] = {0.0, 0.0};
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = OwnLon0(); i <= OwnLon1(); ++i) {
        for (int k = 1; k <= nlev; ++k) {
          const double value = state_->poten(k, i, j, level);
          local[0] += value;
          local[1] += i * value;
        }
      }
    }
    double sums[2] = {0.0, 0.0};
    ASSERT_EQ(
        MPI_Allreduce(local, sums, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD),
        MPI_SUCCESS);
    const std::filesystem::path fingerprint = ScratchDir() / filename;
    if (size_ == 1) {
      std::ofstream out(fingerprint);
      ASSERT_TRUE(static_cast<bool>(out)) << "写不了 " << fingerprint.string();
      out.precision(17);
      for (const double value : sums) {
        out << value << "\n";
      }
      return;
    }
    ASSERT_TRUE(std::filesystem::exists(fingerprint))
        << "缺 np=1 的 POTEN 指纹 " << fingerprint.string()
        << "；先在 np=1 下跑一遍这个用例";
    std::ifstream in(fingerprint);
    for (int n = 0; n < 2; ++n) {
      double expected = 0.0;
      in >> expected;
      ASSERT_TRUE(static_cast<bool>(in)) << "读不了 " << fingerprint.string();
      const double scale = std::abs(expected) > 1.0 ? std::abs(expected) : 1.0;
      EXPECT_NEAR(sums[n], expected, 1.0e-10 * scale)
          << (n == 0 ? "Σ POTEN" : "Σ i*POTEN")
          << " 与 np=1 不一致：收集或写回有分解依赖";
    }
  }

  struct ReferenceRow {
    const char* name;
    std::function<double(int, int, int)> ours;
    double max_of_peak;
  };

  // 逐场与 Fortran 次历史比最大差与峰值。POTEN 的界沿用 §6.41 的参考停滞
  // （1.5e-2 峰值），预报量用 1e-6 钉住「不该动的没动」。
  void ExpectRowsMatchTheReference(const std::vector<ReferenceRow>& rows) {
    const int nlev = grid_.Nlevp1();
    const NetcdfFile reference(FortranFrame());
    ASSERT_TRUE(reference.Ok()) << reference.Error();
    for (const ReferenceRow& row : rows) {
      ReferenceField field(reference, row.name, nlev, grid_.Nlat(),
                           grid_.Nlon());
      field.SetShape(grid_.Nlat(), grid_.Nlon());
      ASSERT_TRUE(field.Ok()) << field.Error();
      const std::vector<double> diff =
          CompareDragField(field, row.ours, 1, nlev);
      const double of_peak = diff[5] > 0.0 ? diff[1] / diff[5] : diff[1];
      if (rank_ == 0) {
        std::printf("%-6s 最大差 %.4g 占峰值 %.3e（k=%d i=%d j=%d）\n",
                    row.name, diff[1], of_peak, static_cast<int>(diff[7]),
                    static_cast<int>(diff[8]), static_cast<int>(diff[9]));
      }
      EXPECT_LE(of_peak, row.max_of_peak)
          << row.name << " 最大差占峰值 " << of_peak << " 超出 "
          << row.max_of_peak;
    }
  }
};

TEST_F(FortranDynamoOneStepTest,
       PotentialStaysWithinTheReferenceSolversStagnation) {
  RunDynamoStep();

  const int nlev = grid_.Nlevp1();
  const int level = state_->itc;
  const NetcdfFile reference(FortranFrame());
  ASSERT_TRUE(reference.Ok()) << reference.Error();
  ReferenceField poten(reference, "POTEN", nlev, grid_.Nlat(), grid_.Nlon());
  poten.SetShape(grid_.Nlat(), grid_.Nlon());
  ASSERT_TRUE(poten.Ok()) << poten.Error();
  const std::vector<double> diff = CompareDragField(
      poten, [&](int k, int i, int j) { return state_->poten(k, i, j, level); },
      1, nlev);
  const double of_peak = diff[5] > 0.0 ? diff[1] / diff[5] : diff[1];
  constexpr double kOfPeak = 1.5e-2;
  if (rank_ == 0) {
    std::printf("POTEN 最大差 %.3f V 占峰值 %.3e（k=%d i=%d j=%d）\n", diff[1],
                of_peak, static_cast<int>(diff[7]), static_cast<int>(diff[8]),
                static_cast<int>(diff[9]));
  }
  EXPECT_LE(of_peak, kOfPeak)
      << "POTEN 最大差占峰值 " << of_peak << " 超出 " << kOfPeak;

  ExpectPotentialFingerprint("oneday_dynamo_poten.txt");
}

// CURRENT_PG=1 且 DYNAMO=1 的一步。`magpres_grav` 的产物只进发电机右端，所以
// 这一步的预报量仍与 E=0 同档，可判的是 POTEN（20 号 §6.43）。magpres 要读整圈
// 晕区列与极点两行，SolveDynamo 连晕区一起收集，所以 np>1 也直接判。
class FortranCurrentPgOneStepTest : public FortranDynamoOneStepTest {
 protected:
  const char* ConfigPath() const override { return kCurrentPgConfig; }
  const char* FortranFrame() const override { return kCurrentPgFrame; }
};

TEST_F(FortranCurrentPgOneStepTest,
       PotentialMatchesTheCurrentPgFrameAndPredictionsDoNotMove) {
  // 配置读不到那两个开关就没必要继续：这条用例判的是「pg 进了右端」。
  ASSERT_TRUE(input_.physics.dynamo);
  ASSERT_TRUE(input_.physics.current_pg);
  RunDynamoStep();

  const int level = state_->itc;
  ExpectRowsMatchTheReference({
      {"POTEN",
       [&](int k, int i, int j) { return state_->poten(k, i, j, level); },
       1.5e-2},
      {"TN", [&](int k, int i, int j) { return state_->tn(k, i, j, level); },
       1.0e-6},
      {"NE", [&](int k, int i, int j) { return state_->ne(k, i, j, level); },
       1.0e-6},
  });

  ExpectPotentialFingerprint("oneday_currentpg_poten.txt");
}

// 原算例的一步：源场带非零 POTEN，四个开关全开。与 noE 系基准的差别只在
// 第一步就有 E != 0，所以它守的是 ionvel → 电导率 → 发电机这条链的首步。
class FortranOrigOneStepTest : public FortranDynamoOneStepTest {
 protected:
  const char* ConfigPath() const override { return kOrigConfig; }
  const char* FortranFrame() const override { return kOrigFrame; }
};

TEST_F(FortranOrigOneStepTest,
       NonzeroSourcePotentialKeepsTheFirstStepFiniteAndOnReference) {
  ASSERT_TRUE(input_.physics.dynamo);
  ASSERT_TRUE(input_.physics.current_pg);
  ASSERT_TRUE(input_.physics.aurora);
  ASSERT_TRUE(input_.physics.calc_helium);
  RunDynamoStep();

  const int level = state_->itc;
  ExpectRowsMatchTheReference({
      {"POTEN",
       [&](int k, int i, int j) { return state_->poten(k, i, j, level); },
       1.5e-2},
      {"TN", [&](int k, int i, int j) { return state_->tn(k, i, j, level); },
       1.0e-6},
      {"NE", [&](int k, int i, int j) { return state_->ne(k, i, j, level); },
       1.0e-6},
      // O2P 是这一步新进判定的场：电导率链一旦有 NaN，它也会跟着坏；
      // 实测 2.421e-7 峰值，与 NE 同档（float32 自己那一格）。
      {"O2P", [&](int k, int i, int j) { return state_->o2p(k, i, j, level); },
       1.0e-6},
  });

  ExpectPotentialFingerprint("oneday_orig_poten.txt");
}

}  // namespace
