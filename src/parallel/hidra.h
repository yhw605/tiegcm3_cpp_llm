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

// HIDRA branch of mage_coupling.F (send-only): 9 fields TN/UN/VN/HE/O2/O1/NO/W/Z
// (ilist order, mage_coupling.F:520; note HE is 4th), sent each step from rank 0
// to hidra/hidraN/hidraS peers. Neither constructed nor sent when no peer exists,
// matching Fortran's CplComm==NULL gate.
inline constexpr int kHidraNFields = 9;

// Packing order for this rank's interior slab (ilist): tn, un, vn, he, o2, o1, no, omega, z.
// Layout [v][k][j][i], k=1..nlev, i=lon0..lon1, j=lat0..lat1, at itp level.
[[nodiscard]] std::vector<double> PackHidraSlab(const State& state, int itp,
                                                const Grid& grid,
                                                const Domain& domain);

// init_mpi_hidra: rank 0 sends 7 messages (int nlat/nlon/nlevp1 + double
// p0/1000, glat, glon, zpmid) with tag = commId*100 + 1..7, where commId = myAppId + hidra*Id.
[[nodiscard]] std::expected<void, std::string> SendHidraGrid(
    MPI_Comm comm, int peer_rank, int comm_id, const Grid& grid, double p0);

// export_hidra: collective entry; rank 0 gathers all 9 fields and sends them in a
// single MPI_Send to peer_rank with tag = commId*100. Returns immediately if peer_rank < 0.
[[nodiscard]] std::expected<void, std::string> ExportHidra(
    MPI_Comm comm, int peer_rank, int comm_id, const State& state, int itp,
    const Grid& grid, const Domain& domain, int ntask_lon, int ntask_lat);

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_HIDRA_H_
