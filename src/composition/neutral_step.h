#ifndef TIEGCM_COMPOSITION_NEUTRAL_STEP_H_
#define TIEGCM_COMPOSITION_NEUTRAL_STEP_H_

#include <expected>
#include <string>

#include "constants.h"
#include "domain.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

class EclipseCatalog;
struct SeeTable;

struct TemperatureStep {
  double max_relative_residual = 0;
};

// dt 之前的全部准备：填晕区、诊断量、swdot、chapman/chemrates/qrj/qinite、
// 比热、newton 冷却、n2 与扩散系数的晕区交换、hdif1/hdif2/hdif3。跑完之后
// work 里的 cp/kt/km/cool_*/hdt/kld*/qtotal（qrj+qinite 那部分）都已就绪，
// 但 **不解** dt 的三对角系统。
//
// 拆出这一层是为了让驱动能在 dt 之前插入 qjion/qjoule_ti/settei——它们往
// work->qtotal 上累加离子化学与电子碰撞加热，而 dt 消费的正是累加完的 qtotal
//（dynamics.F 的次序：qjion 666 → qjoule_ti 692 → settei 715 → dt 857）。
// eclipse 非空时按 calculate_ecf.F 给每个经度一个遮挡因子，再乘进太阳加热。
// 空指针不改 qrj 的表达式。
// see 非空时本步光谱由 SEE 表插值给出（qrj.F init_sflux 的 else 分支），
// 不再走 EUVAC；空指针保持旧行为。
std::expected<void, std::string> PrepareNeutralTemperature(
    const DerivedConstants& constants, const Grid& grid, const Domain& domain,
    int ntask_lon, int ntask_lat, int year, int day, double seconds,
    double f107, double f107a, State* state, ThermalWorkspace* work,
    EclipseCatalog* eclipse = nullptr, const SeeTable* see = nullptr,
    bool duff = false);

// 在本进程的次域上推进一次中性温度。太阳加热由 Chapman 斜柱和 qrj 写入 qtotal。
// qji_tn 仍由调用方提供：离子速度和 lam1 还没有磁场与电场。
// 水平扩散三步之间的两次晕区交换、swdot 的 filter_w 与 dt 的 filter_tn 所需的
// 整圈经度收集都在此完成（dynamics 层不碰 MPI），所以多进程下与单进程给出同一个
// 解（实测 np=1 与 np=16 的全局和相对差 3e-14，来自归约次序而非物理）。
//
// 等价于 PrepareNeutralTemperature 之后紧接着调 dt（AdvanceTemperature）。只推进
// 温度、不跑 oplus/elden/settei 的路径（bench_step、check_temperature、
// test_temperature）用这个整体入口；完整动力学步用 Prepare + 显式 dt。
std::expected<TemperatureStep, std::string> AdvanceNeutralTemperature(
    const DerivedConstants& constants, const Grid& grid, const Domain& domain,
    int ntask_lon, int ntask_lat, int year, int day, double seconds,
    double f107, double f107a, State* state, ThermalWorkspace* work,
    const SeeTable* see = nullptr, bool duff = false);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_NEUTRAL_STEP_H_
