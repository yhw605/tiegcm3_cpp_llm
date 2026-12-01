#ifndef TIEGCM_IO_HISTORY_META_H_
#define TIEGCM_IO_HISTORY_META_H_

#include <array>
#include <cstddef>
#include <string>

#include "domain.h"
#include "grid.h"
#include "model_time.h"
#include "surface.h"

namespace tiegcm {

// 不依赖运行时钟的那一批文件头。delhist_secs < 0 或 potential_model 为空时
// 不写对应属性，避免测试用的短文件编一个间隔或电位模型。
struct HistoryNotes {
  int delhist_secs = -1;
  std::string potential_model;
  // 时钟变量（time/year/day/iter/ut/timestep）。step_seconds <= 0 时整块不写；
  // 测试用的短文件不必编一个步长。calendar_advance>0 时，year/day 用
  // CalendarOf 把 ModelTime.day 折回公历；否则 year 仍是 start_year、day 仍是
  // 未回绕的 ModelTime.day。
  int start_year = 0;
  ModelTime start;
  int step_seconds = 0;
  // 每帧的溯源标量：calendar_advance 取 namelist；ntask_mpi 由写出方问 MPI；
  // coupled_mage：Fortran 是编译期 GAMERA 标志（hist.F:262-266，GAMERA 构建
  // 即 1）；C++ 无独立 GAMERA 构建，physics.gamera 为真即 1。
  int calendar_advance = 0;
  int coupled_mage = 0;

  HistoryNotes() = default;
  HistoryNotes(int delhist_secs_in, std::string potential_model_in,
               int start_year_in, ModelTime start_in, int step_seconds_in,
               int calendar_advance_in)
      : delhist_secs(delhist_secs_in),
        potential_model(std::move(potential_model_in)),
        start_year(start_year_in),
        start(start_in),
        step_seconds(step_seconds_in),
        calendar_advance(calendar_advance_in) {}
  // 下面这批与时钟一起定义。没给的 IMF / Kp / AL 用 1e36（Fortran 的 spval）。
  // f107 两个通量和半球功率、跨极电位由写出方每帧填；回显帧还没跑步，IMF
  // 只在常值被显式给出时才不是缺测。
  std::string source_file;
  std::string output_file;
  double f107 = 0;
  double f107a = 0;
  double hpower = 0;
  double ctpoten = 0;
  double kp = 1.0e36;
  double bximf = 1.0e36;
  double byimf = 1.0e36;
  double bzimf = 1.0e36;
  double swvel = 1.0e36;
  double swden = 1.0e36;
  double al = 1.0e36;
  double colfac = 1.5;
  double joulefac = 1.5;

  // nchist.F 的 define_ncfile。空串写出时换成 "[none]"（output.F:495-526）。
  // ncep/bgrddata 两条输入还没接，保持空串。see 已接（forcing.see_ncfile）。
  struct FilePaths {
    std::string ncep;
    std::string gpi;
    std::string saber;
    std::string tidi;
    std::string bgrddata;
    std::string ctmt;
    std::string amienh;
    std::string amiesh;
    std::string see;
    std::string imf;
    std::string gswm_mi_di;
    std::string gswm_mi_sdi;
    std::string gswm_nm_di;
    std::string gswm_nm_sdi;
  } files;

  // input.F 的 tide(10)/tide2(2)：半日潮、全日潮的振幅与相位。
  std::array<double, 10> sdtide{};
  std::array<double, 2> dtide{};

  // output.F:480-487 的极光参数。没算过时保持 1e36，与 Fortran 的 real_init
  // (=spval) 相同。
  double e1 = 1.0e36;
  double e2 = 1.0e36;
  double h1 = 1.0e36;
  double h2 = 1.0e36;
  double alfac = 1.0e36;
  double ec = 1.0e36;
  double alfad = 1.0e36;
  double ed = 1.0e36;
  double crit1 = 1.0e36;
  double crit2 = 1.0e36;
  // output.F:491-495。p0 是毫巴，p0_model 是微巴，grav 是 cm/s^2。
  double p0 = 0;
  double p0_model = 0;
  double grav = 0;
};

// 在 enddef 之前调用：定义 time/year/day/iter/ut/timestep。
[[nodiscard]] std::string DefineHistoryClock(int ncid, int time_dim,
                                             const HistoryNotes& notes);

// enddef 之后每帧写一次，只在 0 号秩调用。
[[nodiscard]] std::string WriteHistoryClock(int ncid, std::size_t record,
                                            ModelTime when,
                                            const HistoryNotes& notes);

// 主历史和次历史都写的下边界。六个指针必须同时非空。
// gzigm1/gzigm2/gnsrhs 是 mag2geo_2d 的地理场（nchist.F deflbc/wrlbc）。
// 三个一起非空才定义；空着就不写，旧测试的文件头保持原样。
struct LowerBoundaries {
  const Surface* tlbc = nullptr;
  const Surface* ulbc = nullptr;
  const Surface* vlbc = nullptr;
  const Surface* tlbc_nm = nullptr;
  const Surface* ulbc_nm = nullptr;
  const Surface* vlbc_nm = nullptr;
  const Surface* gzigm1 = nullptr;
  const Surface* gzigm2 = nullptr;
  const Surface* gnsrhs = nullptr;
};

// 在 enddef 之前调用。lbc_ids 有 6 个槽，lower 为空时保持不动。
// sech_nbyte 只对次历史有效（deflbc 次历史分支，nchist.F:2388-2396）：
// 8 时六个 LBC 面与 gzigm 三个面都定义成 double。主历史调用方传缺省 4，
// 行为与原来一样（float）。
[[nodiscard]] std::string DefineFixedHistory(int ncid, const Grid& grid,
                                             const char* history_type,
                                             const HistoryNotes& notes,
                                             const LowerBoundaries* lower,
                                             int lbc_ids[6],
                                             int sech_nbyte = 4);

// enddef 之后、只在 0 号秩：写磁坐标、LBC 标量，以及 0 号秩自己的下边界条带。
[[nodiscard]] std::string WriteFixedHistory(int ncid, const Grid& grid,
                                            const Domain& domain,
                                            const LowerBoundaries* lower,
                                            const int lbc_ids[6],
                                            std::size_t record);

// 追加时找回已定义的六个下边界变量。
[[nodiscard]] std::string LookupLowerBoundaries(int ncid, int lbc_ids[6]);

// 所有秩都要调用。lower 为空则立刻返回。0 号秩接收其余秩的条带并写入。
// sech_nbyte=8 时用 double 打包 + MPI_DOUBLE + nc_put_vara_double（与上面
// DefineFixedHistory 的 double 定义对应）；缺省 4 保持原 float 行为。
// 主历史调用方传 8（主历史 LBC 恒 double，与 sech_nbyte 无关）。
[[nodiscard]] std::string ExchangeLowerBoundaries(
    int ncid, int rank, int size, int ntask_lon, int ntask_lat,
    const Grid& grid, const Domain& domain, const LowerBoundaries* lower,
    const int lbc_ids[6], std::size_t record, int sech_nbyte = 4);

}  // namespace tiegcm

#endif  // TIEGCM_IO_HISTORY_META_H_
