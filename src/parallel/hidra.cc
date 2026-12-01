#include "hidra.h"

#include <sstream>

#include "local_comm.h"

namespace tiegcm {
namespace {

std::string HidraFail(const char* what, int ierr) {
  std::ostringstream why;
  why << "HIDRA 导出：" << what << " 失败 ierr=" << ierr;
  return why.str();
}

}  // namespace

std::vector<double> PackHidraSlab(const State& state, int itp, const Grid& grid,
                                  const Domain& domain) {
  const int lev0 = 1;
  const int lev1 = grid.Nlevp1();
  // Pack interior only (ReadLon0/1 strips 2 halo columns on each end, matching
  // Fortran's f3d_glb(:,3:nlon+2,:) strip); latitude has no halos.
  const int lon0 = domain.ReadLon0();
  const int lon1 = domain.ReadLon1(grid.Nlonp4());
  const int lat0 = domain.Lat0();
  const int lat1 = domain.Lat1();
  const std::size_t ncell = static_cast<std::size_t>(lev1 - lev0 + 1) *
                            static_cast<std::size_t>(lon1 - lon0 + 1) *
                            static_cast<std::size_t>(lat1 - lat0 + 1);
  std::vector<double> out;
  out.reserve(ncell * kHidraNFields);
  // ilist = (tn, un, vn, he, o2, o1, no, w, z), same order as Fortran.
  const Field<4>* fields[kHidraNFields] = {&state.tn, &state.un,    &state.vn,
                                           &state.he, &state.o2,    &state.o1,
                                           &state.no, &state.omega, &state.z};
  for (int v = 0; v < kHidraNFields; ++v) {
    for (int j = lat0; j <= lat1; ++j) {
      for (int i = lon0; i <= lon1; ++i) {
        for (int k = lev0; k <= lev1; ++k) {
          out.push_back((*fields[v])(k, i, j, itp));
        }
      }
    }
  }
  return out;
}

std::expected<void, std::string> SendHidraGrid(MPI_Comm comm, int peer_rank,
                                               int comm_id, const Grid& grid,
                                               double p0) {
  if (peer_rank < 0 || comm == MPI_COMM_NULL) {
    return {};
  }
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  if (rank != 0) {
    return {};
  }
  auto send_int = [&](int value,
                      int color) -> std::expected<void, std::string> {
    const int ierr =
        MPI_Send(&value, 1, MPI_INT, peer_rank, comm_id * 100 + color, comm);
    if (ierr != 0) return std::unexpected(HidraFail("发网格整数", ierr));
    return {};
  };
  auto send_doubles = [&](const double* data, int count,
                          int color) -> std::expected<void, std::string> {
    const int ierr = MPI_Send(data, count, MPI_DOUBLE, peer_rank,
                              comm_id * 100 + color, comm);
    if (ierr != 0) return std::unexpected(HidraFail("发网格实数", ierr));
    return {};
  };
  const int nlat = grid.Nlat();
  const int nlon = grid.Nlon();
  const int nlevp1 = grid.Nlevp1();
  if (auto ok = send_int(nlat, 1); !ok) return ok;
  if (auto ok = send_int(nlon, 2); !ok) return ok;
  if (auto ok = send_int(nlevp1, 3); !ok) return ok;
  const double p0mbar = p0 / 1000.0;
  if (auto ok = send_doubles(&p0mbar, 1, 4); !ok) return ok;
  std::vector<double> glat(static_cast<std::size_t>(nlat));
  for (int j = 1; j <= nlat; ++j)
    glat[static_cast<std::size_t>(j - 1)] = grid.Glat(j);
  if (auto ok = send_doubles(glat.data(), nlat, 5); !ok) return ok;
  std::vector<double> glon(static_cast<std::size_t>(nlon));
  for (int i = 1; i <= nlon; ++i)
    glon[static_cast<std::size_t>(i - 1)] = grid.Glon(i);
  if (auto ok = send_doubles(glon.data(), nlon, 6); !ok) return ok;
  std::vector<double> zpmid(static_cast<std::size_t>(nlevp1));
  for (int k = 1; k <= nlevp1; ++k)
    zpmid[static_cast<std::size_t>(k - 1)] = grid.Zpmid(k);
  if (auto ok = send_doubles(zpmid.data(), nlevp1, 7); !ok) return ok;
  return {};
}

std::expected<void, std::string> ExportHidra(MPI_Comm comm, int peer_rank,
                                             int comm_id, const State& state,
                                             int itp, const Grid& grid,
                                             const Domain& domain,
                                             int ntask_lon, int ntask_lat) {
  // Note: gather is collective over ModelComm and must not return early based
  // on whether comm is valid -- non-cpl members have comm == NULL yet still
  // contribute their slabs; only the send is restricted to rank 0. Callers
  // guarantee collective entry (hidra_live gate + peer<0 skip, synchronized
  // across ranks via broadcast).
  if (peer_rank < 0) {
    return {};
  }
  // Local interior slab (itp level, matching Fortran prep_export_hidra).
  const std::vector<double> slab = PackHidraSlab(state, itp, grid, domain);
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(ModelComm(), &rank);
  MPI_Comm_size(ModelComm(), &size);
  // Gather each rank's slab size first (decomposition can be asymmetric when
  // splitting with remainder).
  int local = static_cast<int>(slab.size());
  std::vector<int> counts(static_cast<std::size_t>(size), 0);
  MPI_Gather(&local, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, ModelComm());
  std::vector<int> displs(static_cast<std::size_t>(size), 0);
  int total = 0;
  if (rank == 0) {
    for (int r = 0; r < size; ++r) {
      displs[static_cast<std::size_t>(r)] = total;
      total += counts[static_cast<std::size_t>(r)];
    }
  }
  std::vector<double> gathered(static_cast<std::size_t>(rank == 0 ? total : 0));
  MPI_Gatherv(slab.data(), local, MPI_DOUBLE, gathered.data(), counts.data(),
              displs.data(), MPI_DOUBLE, 0, ModelComm());
  if (rank != 0) {
    return {};
  }
  // Rank 0 reassembles slabs into (nlevp1,nlon,nlat,9) by (rank_lon, rank_lat).
  // Each slab is [v][j][i][k] with k innermost; target hidra_out(k,i,j,v) has
  // k outermost. For simplicity, reconstruct each rank's domain via
  // Domain::Create.
  const int nlevp1 = grid.Nlevp1();
  const int nlon = grid.Nlon();
  const int nlat = grid.Nlat();
  std::vector<double> hidra_out(
      static_cast<std::size_t>(nlevp1) * nlon * nlat * kHidraNFields, 0.0);
  std::size_t offset = 0;
  for (int r = 0; r < size; ++r) {
    const int rank_lon = r % ntask_lon;
    const int rank_lat = r / ntask_lon;
    auto remote =
        Domain::Create(grid, ntask_lon, ntask_lat, rank_lon, rank_lat);
    if (!remote) {
      return std::unexpected("HIDRA 拼回：域创建失败");
    }
    // Match PackHidraSlab: copy interior only (ReadLon0/1); halos do not enter
    // hidra_out.
    const int rlon0 = remote->ReadLon0();
    const int rlon1 = remote->ReadLon1(grid.Nlonp4());
    const int rlat0 = remote->Lat0();
    const int rlat1 = remote->Lat1();
    const int rnlon = rlon1 - rlon0 + 1;
    const int rnlat = rlat1 - rlat0 + 1;
    for (int v = 0; v < kHidraNFields; ++v) {
      for (int j = rlat0; j <= rlat1; ++j) {
        for (int i = rlon0; i <= rlon1; ++i) {
          for (int k = 1; k <= nlevp1; ++k) {
            const std::size_t src = offset +
                                    ((static_cast<std::size_t>(v) * rnlat +
                                      static_cast<std::size_t>(j - rlat0)) *
                                         rnlon +
                                     static_cast<std::size_t>(i - rlon0)) *
                                        nlevp1 +
                                    static_cast<std::size_t>(k - 1);
            const std::size_t dst = ((static_cast<std::size_t>(v) * nlat +
                                      static_cast<std::size_t>(j - 1)) *
                                         nlon +
                                     // hidra 0-based lon = model 1-based i - 3
                                     // (Fortran's 3:nlon+2 strip).
                                     static_cast<std::size_t>(i - 3)) *
                                        nlevp1 +
                                    static_cast<std::size_t>(k - 1);
            hidra_out[dst] = gathered[src];
          }
        }
      }
    }
    offset += static_cast<std::size_t>(counts[static_cast<std::size_t>(r)]);
  }
  // TN sanity check (prep_export_hidra <1e-5/NaN warning; C++ counts without
  // printing per cell).
  std::size_t bad_tn = 0;
  for (int j = 0; j < nlat; ++j) {
    for (int i = 0; i < nlon; ++i) {
      for (int k = 0; k < nlevp1 - 1; ++k) {
        const double tn =
            hidra_out[((static_cast<std::size_t>(j) * nlon + i) * nlevp1) + k];
        if (!(tn >= 1e-5)) ++bad_tn;
      }
    }
  }
  (void)bad_tn;
  if (comm == MPI_COMM_NULL) {
    return std::unexpected("HIDRA 发送：0 号没有耦合通信器");
  }
  const int ierr =
      MPI_Send(hidra_out.data(), static_cast<int>(hidra_out.size()), MPI_DOUBLE,
               peer_rank, comm_id * 100, comm);
  if (ierr != 0) return std::unexpected(HidraFail("发 HIDRA 场", ierr));
  return {};
}

}  // namespace tiegcm
