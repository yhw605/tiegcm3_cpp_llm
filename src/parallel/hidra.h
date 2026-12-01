#ifndef TIEGCM_PARALLEL_HIDRA_H_
#define TIEGCM_PARALLEL_HIDRA_H_

#include <mpi.h>

#include <cstddef>
#include <expected>
#include <string>
#include <vector>

#include "domain.h"
#include "grid.h"
#include "state.h"

namespace tiegcm {

// mage_coupling.F 的 HIDRA 分支（只发不收）：9 个场 TN/UN/VN/HE/O2/O1/NO/W/Z
// （ilist 顺序，mage_coupling.F:520，注意 HE 第 4），每步从 rank 0 发给
// hidra/hidraN/hidraS 对端。无对端时不建不发，与 Fortran 的 CplComm==NULL 门同。
inline constexpr int kHidraNFields = 9;

// 本 rank 内片的打包顺序（ilist）：tn, un, vn, he, o2, o1, no, omega, z。
// [v][k][j][i]，k=1..nlev，i=lon0..lon1，j=lat0..lat1，itp 层。
[[nodiscard]] std::vector<double> PackHidraSlab(const State& state, int itp,
                                                const Grid& grid,
                                                const Domain& domain);

// init_mpi_hidra：rank 0 发 7 个包（nlat/nlon/nlevp1 整型 + p0/1000/glat/glon/
// zpmid 双精度），tag=commId*100+1..7。commId=myAppId+hidra*Id。
[[nodiscard]] std::expected<void, std::string> SendHidraGrid(
    MPI_Comm comm, int peer_rank, int comm_id, const Grid& grid, double p0);

// export_hidra：全体进，rank 0 收齐 9 场后一次 MPI_Send 给对端，
// tag=commId*100。无对端（peer_rank<0）直接返回。
[[nodiscard]] std::expected<void, std::string> ExportHidra(
    MPI_Comm comm, int peer_rank, int comm_id, const State& state, int itp,
    const Grid& grid, const Domain& domain, int ntask_lon, int ntask_lat);

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_HIDRA_H_
