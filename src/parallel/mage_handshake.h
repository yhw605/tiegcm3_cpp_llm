#ifndef TIEGCM_PARALLEL_MAGE_HANDSHAKE_H_
#define TIEGCM_PARALLEL_MAGE_HANDSHAKE_H_

#include <mpi.h>

#include <expected>
#include <span>
#include <string>
#include <vector>

namespace tiegcm {

// mpi.F 的应用号。字母序加出来的：TIEGCM=57，VOLTRON/REMIX=116，MAGE=26。
inline constexpr int kTiegcmAppId = 57;
inline constexpr int kVoltId = 116;
inline constexpr int kMageColor = 26;
inline constexpr int kHidraId = 40;
inline constexpr int kHidraNId = 54;
inline constexpr int kHidraSId = 59;
// (myAppId+voltId)*100。init 再在后面加 1..8。
inline constexpr int kRemixTag = (kTiegcmAppId + kVoltId) * 100;

// mp_coupling 切出来的对端。remix 是 CplComm，只有 mytid==0 进得去；
// 没有第二个根时 Fortran 把它 free 掉，这里留 MPI_COMM_NULL。
// remix_rank 是 voltId 在 CplComm 里的秩，没有就是 -1。
// hidra_*_rank 是 40/54/59 三个 HIDRA 对端在同一通信器里的秩（只发不收），
// 没有就是 -1（initialize_coupling/export_mage 的三 case）。
struct RemixLink {
  MPI_Comm remix = MPI_COMM_NULL;
  int remix_rank = -1;
  int hidra_rank = -1;
  int hidra_n_rank = -1;
  int hidra_s_rank = -1;
};

// mpi.F 在 mp_init 里按应用号切开的模型通信器。key 用世界秩，所以
// 纯 TIEGCM 作业里秩号和世界秩相同。
struct ModelSplit {
  MPI_Comm comm = MPI_COMM_NULL;
  int rank = 0;
  int size = 1;
};

[[nodiscard]] std::expected<ModelSplit, std::string> SplitModel(MPI_Comm world,
                                                                int app_id);

struct RemixBuffers {
  // gvar2d(nlatp2, nlonp1, 2)，纬度最快，还没做单位换算。
  std::vector<double> gvar;
  // avar2d(nmlat, nmlonp1, 2)，磁纬最快，电位仍是 kV。
  std::vector<double> avar;
};

// 全体进程都要调用。mytid 是模型通信器上的秩：只有 0 号用 mageId 去切，
// 其余用 MPI_UNDEFINED。self_id 是自己广播的应用号。
[[nodiscard]] std::expected<RemixLink, std::string> JoinRemix(MPI_Comm world,
                                                              int mytid,
                                                              int self_id);

// init_mpi_remix。glat/glon 是度，不含极点和周期经度；函数自己补 -90/90
// 和 glon(1)+360。gmlat/gmlon 是度，gmlon 含周期点。
[[nodiscard]] std::expected<void, std::string> SendRemixGrid(
    const RemixLink& link, std::span<const double> glat_deg,
    std::span<const double> glon_deg, std::span<const double> gmlat_deg,
    std::span<const double> gmlon_deg);

// import_remix。两块都收，标记相同，先地理后磁。
[[nodiscard]] std::expected<RemixBuffers, std::string> RecvRemix(
    const RemixLink& link, int nlon, int nlat, int nmlon, int nmlat);

// export_remix 的磁部分。nmixoutgeo 在源码里是 0，不发地理。
// zigm 是全磁网格 (nmlonp1 × nmlat)，经度最快。小于 0.2 的抬到 0.2。
// 空的 span 按 0 再抬到 0.2，对应 azigm 还没被 pdynamo 写过的第一步。
[[nodiscard]] std::expected<void, std::string> SendRemixConductance(
    const RemixLink& link, int nmlon, int nmlat, std::span<const double> zigm1,
    std::span<const double> zigm2);

// 模型通信器上的全体都要进。0 号收、广播，再把电导发回去。
[[nodiscard]] std::expected<RemixBuffers, std::string> ExchangeRemix(
    const RemixLink& link, int nlon, int nlat, int nmlon, int nmlat,
    std::span<const double> zigm1, std::span<const double> zigm2);

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_MAGE_HANDSHAKE_H_
