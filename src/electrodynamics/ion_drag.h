#ifndef TIEGCM_ELECTRODYNAMICS_ION_DRAG_H_
#define TIEGCM_ELECTRODYNAMICS_ION_DRAG_H_

#include "grid.h"
#include "magfield.h"
#include "state.h"

namespace tiegcm {

// lamdas 的逐纬度编排，对应 dynamics.F:418-441 的
//   do lat=lat0,lat1 ; call lamdas(...,1,nlevp1,lon0,lon1,lat)
// 读 input 的 time_level（Fortran 传 itp）上的
// tn/xnmbar/o2/o1/he/ti/te/o2p/op，以及没有时间维的 n2/nplus/n2p/nop/etot；
// 写 state 的 lxx/lyy/lxy/lyx/lam1（全层 1..nlevp1）与 ped/hall/q1/q2（半层
// 1..nlevp1-1）。E=0 时电场为 0，q1/q2 保持 0；et 为真时 settei 读它们。
//
// lon0..lon1、lat0..lat1 是本任务的内部模型下标（Fortran mpi.F 的
// lon0:lon1、lat0:lat1，含两端任务分到的周期点）。lamdas 只在这个范围里循环，
// 既不读也不写 ±2 晕区，所以这里没有任何 MPI 通信。
//
// 磁量取自 DeriveMagField 的内点网格，按 magdyn 的周期延拓取模型经度上的值：
// Fortran 把 rlatm/dipmag/sndec/... 存在模型经度 i+2 处（magfield.F:122-131），
// 并把周期点写成内点末/首两列的副本（magfield.F:160-178）。
//
// colfac 是 namelist 的 COLFAC（input.F:618-620 默认 1.5），lamdas.F:163 与
// oplus.F:371 共用同一个键，所以它由调用方从 Input 一次性传进来，两个消费者
// 不许各留自己的默认。
void ComputeIonDrag(const Grid& grid, const State& input, int time_level,
                    int lon0, int lon1, int lat0, int lat1,
                    const MagFieldDerived& magnetic, double colfac,
                    State* state);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_ION_DRAG_H_
