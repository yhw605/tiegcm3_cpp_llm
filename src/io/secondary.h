#ifndef TIEGCM_IO_SECONDARY_H_
#define TIEGCM_IO_SECONDARY_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

#include "domain.h"
#include "field.h"
#include "history_meta.h"
#include "model_time.h"
#include "state.h"
#include "surface.h"

namespace tiegcm {

// 次历史的一个可写量的来源。zg 不在 State 里（它是 ThermalWorkspace 的逐纬暂存），
// 所以单独给；为空就意味着这个量此刻没有生产者，与 Fortran「data 未 associated
// ⇒ def_fsech 不定义这个变量」（nchist.F:2496-2501）同一条口径。
struct SecondarySources {
  const State* state = nullptr;
  const Field<3>* zg = nullptr;
  const Field<3>* qji_tn = nullptr;
  const Field<3>* co2_cool = nullptr;
  const Field<3>* no_cool = nullptr;
  const Field<3>* heating = nullptr;
  const Field<3>* den = nullptr;
  const Field<3>* km = nullptr;
  // dyndiag 的 QAMIE1/QWIND1（只有 amie active 才算并挂上指针，Fortran 的
  // iamie>0 门；平时空着，写出方按“无生产者”跳过，与 def_fsech 同口径）。
  const Field<3>* qamie_sec = nullptr;
  const Field<3>* qwind_sec = nullptr;
  // amieoutput 的 10 个次历史名（DEN_TEC 除外，Fortran 写从未赋值的数组，
  // 不复现）。与上面同门：amie 没算过时空着，写出方跳过。
  const Field<3>* ped_sec = nullptr;
  const Field<3>* hall_sec = nullptr;
  const Field<3>* qjoule_sec = nullptr;
  const Field<3>* work_sec = nullptr;
  const Field<3>* wtot_sec = nullptr;
  const Field<3>* fwindu_sec = nullptr;
  const Field<3>* fwindv_sec = nullptr;
  const Field<3>* famieu_sec = nullptr;
  const Field<3>* famiev_sec = nullptr;
  const Field<3>* fwind_sec = nullptr;
  const Field<3>* famie_sec = nullptr;
  const Field<3>* qjh_tot_sec = nullptr;
  // getamie 的 6 个二维向量（amie active 才有；平时空着，写出方跳过）。
  const std::vector<double>* tiepot = nullptr;
  const std::vector<double>* tieekv = nullptr;
  const std::vector<double>* tieefx = nullptr;
  const std::vector<double>* potg = nullptr;
  const std::vector<double>* ekvg = nullptr;
  const std::vector<double>* efxg = nullptr;
  // dyndiag 跑过（amie active）。SIGMA1/SIGMA2/QAMIE1/QWIND1 四个名的总开关：
  // 生产者 state.ped/hall 永远在，不能靠空指针挡，只能靠这一位。
  bool dyndiag = false;
  const Surface* bx = nullptr;
  const Surface* by = nullptr;
  const Surface* bz = nullptr;
  const Surface* bmag = nullptr;
  const Surface* cusp = nullptr;
  const Surface* drizzle = nullptr;
  const Surface* alfa = nullptr;
  const Surface* nflux = nullptr;
  const Surface* eflux = nullptr;
  // 磁网格诊断。phim2d 长 nmlonp1*nmlat；ed1/ed2 长 nmlonp1*nmlat*nmlev，k 最快。
  // 空指针或空数组表示这一步还没有（dynamo 没跑，或没点 ED1/ED2）。
  const std::vector<double>* phim2d = nullptr;
  const std::vector<double>* ed1 = nullptr;
  const std::vector<double>* ed2 = nullptr;
  // current_kq 的磁网格电流。jqr/kqphi/kqlam 长 nmlonp1*nmlat；
  // je1/je2 与 ed 同布局。空表示没开 current_kq。
  const std::vector<double>* jqr = nullptr;
  const std::vector<double>* je1 = nullptr;
  const std::vector<double>* je2 = nullptr;
  const std::vector<double>* kqphi = nullptr;
  const std::vector<double>* kqlam = nullptr;
  // 钳到 h0 之后的磁位势高度，千米。布局同 ed1，顶层 spval。
  const std::vector<double>* zmag = nullptr;
  // 回显帧在物理步之前。这些诊断要等 newton/dt/lamdas/oplus 跑过才 associated，
  // 与 def_fsech「data 未 associated 就不定义」同一条口径。
  bool step_fields = false;
};

// names 里没写全 input.F:213-220 那六个强制名时补上（顺序保持调用方的，新加的排在
// 后面）。装配层调用它，写出方自己不擅自改请求表。
[[nodiscard]] std::vector<std::string> WithMandatorySecondaryNames(
    std::vector<std::string> names);

// 名字是否在这份移植的注册表里（能生产、或按 Fortran 的口径应当警告后跳过）。
// Fortran 的 addfld 认不出的名字静默丢弃（addfld.F:187-195），C++ 同口径：
// 建文件时警告一次、之后跳过，不再是错误（§6.162）。
[[nodiscard]] bool KnownSecondaryName(const std::string& name);

// 由 0 号秩把各进程给定时间层的内部格点写成次历史的一帧。
// 与主历史的两处口径差别：变量是 float32（Fortran 的 sech_nbyte 默认 4，
// input.F:1536-1537，sech_nbyte=8 时是 float64），而顶层的哨兵来自产生它的
// 内核（dt/duv/settei 在 lev1 写 spval），写出层只负责照原样落盘。
// names 的顺序在所有秩上必须相同；没有生产者的名字被跳过，未知名字是错误。
// sech_nbyte 只许 4/8（input 层已校验），决定变量类型与 slab 精度。
std::expected<void, std::string> WriteSecondaryFrame(
    const std::filesystem::path& path, const Grid& grid, const Domain& domain,
    int ntask_lon, int ntask_lat, ModelTime when,
    const std::vector<std::string>& names, const SecondarySources& sources,
    int time_level, bool new_series, const HistoryNotes& notes = {},
    const LowerBoundaries* lower = nullptr, int sech_nbyte = 4);

}  // namespace tiegcm

#endif  // TIEGCM_IO_SECONDARY_H_
