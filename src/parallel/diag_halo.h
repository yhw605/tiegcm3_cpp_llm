#ifndef TIEGCM_PARALLEL_DIAG_HALO_H_
#define TIEGCM_PARALLEL_DIAG_HALO_H_

#include <initializer_list>

#include "domain.h"
#include "field.h"
#include "grid.h"
#include "surface.h"

namespace tiegcm {

// 三维诊断场的 ±2 晕区交换，对应 mpi.F 里成对出现的
// mp_bndlats_f3d + mp_bndlons_f3d（hdif.F:101-102、hdif_bndlatlons、
// dynamics.F:322-323）。场须按 (1:nlev_max, lon0-2:lon1+2, lat0-2:lat1+2)
// 分配，与 ThermalWorkspace 的体元一致。
//
// 次序有意义：纬度交换只在内部经度 lon0:lon1 上收发，经度交换在
// lat0-2:lat1+2 整段（含刚填好的纬度晕区行）上收发，四个角因此由经度一侧补齐。
// 这与 Fortran 一致，也和 dynamics.F:317 的注释相呼应——只走 polelats 的路径
// 不定义「外侧角点」，因为它们不做交叉求导。
//
// 单进程时四个写分支的条件（lat0/=1、lat1/=nlat、lon0/=1、lon1/=nlonp4）
// 全不成立，整个调用是空操作。
void ExchangeHalo3d(const Grid& grid, const Domain& domain, int ntask_lon,
                    int ntask_lat, std::initializer_list<Field<3>*> fields);

// 三维诊断场最外两圈纬度的跨极填充，对应 mpi.F:2278 的 mp_polelats_f3d：
// j=0,-1 取自同一纬度带对面经度的 j=1,2，j=nlat+1,nlat+2 取自 j=nlat,nlat-1。
// 交换只发生在经度行内（mpi.F:2369 的 itask_table 循环限定在本纬度带），且只有
// lat0==1 与 lat1==nlat 两行有活干，其余任务直接返回。
//
// 写入范围只有内部经度 lon0:lon1，所以角点不在这里定义——dynamics.F:316-318
// 的说法是 polelats 与 bndlats/bndlons 都不补「outside corner」，因为 n2 不做
// 交叉求导。次序要紧：Fortran 在 dynamics.F:320-323 先 polelats 再 bndlats 再
// bndlons，极点行先定下来，角点由后面的经度交换从邻居的极点行搬来。
//
// 三维诊断量都用 polesign=+1：n2 是混合比，oplus.F:136/430/838 传的也是
// (/1.,1./)。需要 -1 的是 4 维风场，那条路径在 halo.cc 的 FillHalos 里。
//
// 与 Fortran 的一处有意差别：串行时 Fortran 的两个分支都命中 mytidj==0==
// ntaskj-1，只有北极那两行被填（mpi.F:2438-2441 与 2500-2503，串行的
// mk_polelat 分支在 2312-2319 被注释掉了）。这里南北都填，和 FillHalos 对
// 预报量的做法一致，np=1 与 np=16 才可比。
void ExchangePoleHalos3d(const Grid& grid, const Domain& domain, int ntask_lon,
                         int ntask_lat,
                         std::initializer_list<Field<3>*> fields);

// 宽度 1 且无角点需求的 5 点十字模板单场晕区交换（含南北极 1 行、±1 纬行、±1 经列）。
// 同节点共享内存下把极行、纬向、经向合并进单次 MPI_Waitall，省掉两次串行等待并把搬运量
// 降到全 ±2 晕区的 1/4；跨节点自动退回 ExchangePoleHalos3d + ExchangeHalo3d。
void ExchangeCrossHaloWidth1_3d(const Grid& grid, const Domain& domain,
                                int ntask_lon, int ntask_lat, Field<3>* field);

// 合并极行填充与 ±2 纬向交换进单次同步，随后做 ±2 经向交换（含角点）。
// 数值与连续调用 ExchangePoleHalos3d + ExchangeHalo3d 逐位一致，省掉极行独立 Barrier。
void ExchangePoleAndHalo3d(const Grid& grid, const Domain& domain,
                           int ntask_lon, int ntask_lat,
                           std::initializer_list<Field<3>*> fields);

// 仅做 ±2 经向晕区交换（只覆盖内部纬行 lat0..lat1），供不读纬度晕区的经向差分使用。
void ExchangeLonsOnly3d(const Grid& grid, const Domain& domain, int ntask_lon,
                        int ntask_lat, std::initializer_list<Field<3>*> fields);

void PeriodicLons3dBatch(const Grid& grid, const Domain& domain, int ntask_lon,
                         int lev0, int lev1, int lat0, int lat1,
                         std::initializer_list<Field<3>*> fields);

// mp_periodic_f3d（mpi.F:2918）的三维诊断版：把四个周期列写成内部首末两列的
// 副本——f(:,1:2,:)<-f(:,nlon+1:nlon+2,:) 与
// f(:,nlonp4-1:nlonp4,:)<-f(:,3:4,:)。np=1 时 mpi.F:2940-2947 就是这两句就地
// 抄，np>1 时只有最东与最西两个任务动手（mpi.F:2954）。
//
// 关键的范围约定：Fortran 的实参是**不含纬度晕区**的切片，oplus.F:933 传的
// 就是 opout(:,lon0:lon1,lat0:lat1)。所以 lat0..lat1 之外的晕区行这一趟不碰，
// 它们由 ExchangePoleHalos3d/ExchangeHalo3d 负责。lon0..lon1 与 lat0..lat1 因此
// 由调用方给，不从场的 Origin/Extent 推（那两段是带晕区的）。
void PeriodicLons3d(const Grid& grid, const Domain& domain, int ntask_lon,
                    int lev0, int lev1, int lat0, int lat1, Field<3>* field);

// mp_periodic_f2d（mpi.F:3044）：同一件事的二维版，dvb 用（oplus.F:324-325）。
// Surface 的形状本来就是 (lon0:lon1, lat0:lat1)，没有晕区。
void PeriodicLons2d(const Grid& grid, const Domain& domain, int ntask_lon,
                    int lat0, int lat1, Surface* surface);

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_DIAG_HALO_H_
