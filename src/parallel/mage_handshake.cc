#include "mage_handshake.h"

#include <sstream>

#include "local_comm.h"

namespace tiegcm {
namespace {

std::string MpiFail(const char* what, int ierr) {
  std::ostringstream why;
  why << "REMIX 握手：" << what << " 失败 ierr=" << ierr;
  return why.str();
}

std::expected<void, std::string> SendInt(const RemixLink& link, int value,
                                         int tag) {
  const int ierr =
      MPI_Send(&value, 1, MPI_INT, link.remix_rank, tag, link.remix);
  if (ierr != 0) return std::unexpected(MpiFail("发送整数", ierr));
  return {};
}

std::expected<void, std::string> SendDoubles(const RemixLink& link,
                                             const double* data, int count,
                                             int tag) {
  const int ierr =
      MPI_Send(data, count, MPI_DOUBLE, link.remix_rank, tag, link.remix);
  if (ierr != 0) return std::unexpected(MpiFail("发送实数", ierr));
  return {};
}

}  // namespace

std::expected<ModelSplit, std::string> SplitModel(MPI_Comm world, int app_id) {
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized) return ModelSplit{};
  int world_rank = 0;
  MPI_Comm_rank(world, &world_rank);
  ModelSplit out;
  const int ierr = MPI_Comm_split(world, app_id, world_rank, &out.comm);
  if (ierr != 0) return std::unexpected(MpiFail("切开模型通信器", ierr));
  MPI_Comm_rank(out.comm, &out.rank);
  MPI_Comm_size(out.comm, &out.size);
  return out;
}

std::expected<RemixLink, std::string> JoinRemix(MPI_Comm world, int mytid,
                                                int self_id) {
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized) return RemixLink{};

  const int color = mytid == 0 ? kMageColor : MPI_UNDEFINED;
  int bcast_root = 0;
  MPI_Comm_rank(world, &bcast_root);
  MPI_Allreduce(MPI_IN_PLACE, &bcast_root, 1, MPI_INT, MPI_MAX, world);
  int color_copy = color;
  MPI_Bcast(&color_copy, 1, MPI_INT, bcast_root, world);
  if (mytid != 0) color_copy = MPI_UNDEFINED;

  RemixLink link;
  int ierr = MPI_Comm_split(world, color_copy, /*key=*/0, &link.remix);
  MPI_Comm exclusion = MPI_COMM_NULL;
  const int ierr_ex = MPI_Comm_split(world, self_id, 0, &exclusion);
  if (exclusion != MPI_COMM_NULL) MPI_Comm_free(&exclusion);
  if (ierr != 0 || ierr_ex != 0) {
    return std::unexpected(MpiFail("切分通信器", ierr != 0 ? ierr : ierr_ex));
  }
  if (link.remix == MPI_COMM_NULL) return link;

  int comm_size = 0;
  int comm_rank = 0;
  MPI_Comm_size(link.remix, &comm_size);
  MPI_Comm_rank(link.remix, &comm_rank);
  // Only one root (self): Fortran frees it and skips coupling.
  if (comm_size == 1) {
    MPI_Comm_free(&link.remix);
    link.remix = MPI_COMM_NULL;
    return link;
  }

  std::vector<int> iam(static_cast<std::size_t>(comm_size), 0);
  iam[static_cast<std::size_t>(comm_rank)] = self_id;
  for (int i = 0; i < comm_size; ++i) {
    ierr =
        MPI_Bcast(&iam[static_cast<std::size_t>(i)], 1, MPI_INT, i, link.remix);
    if (ierr != 0) return std::unexpected(MpiFail("交换应用号", ierr));
  }
  for (int i = 0; i < comm_size; ++i) {
    if (iam[static_cast<std::size_t>(i)] == kVoltId) link.remix_rank = i;
    if (iam[static_cast<std::size_t>(i)] == kHidraId) link.hidra_rank = i;
    if (iam[static_cast<std::size_t>(i)] == kHidraNId) link.hidra_n_rank = i;
    if (iam[static_cast<std::size_t>(i)] == kHidraSId) link.hidra_s_rank = i;
  }
  return link;
}

std::expected<void, std::string> SendRemixGrid(
    const RemixLink& link, std::span<const double> glat_deg,
    std::span<const double> glon_deg, std::span<const double> gmlat_deg,
    std::span<const double> gmlon_deg) {
  if (link.remix == MPI_COMM_NULL || link.remix_rank < 0) {
    return std::unexpected("REMIX 握手：没有对端");
  }
  const int nlat = static_cast<int>(glat_deg.size());
  const int nlon = static_cast<int>(glon_deg.size());
  const int nmlat = static_cast<int>(gmlat_deg.size());
  const int nmlonp1 = static_cast<int>(gmlon_deg.size());
  if (nlat < 1 || nlon < 1 || nmlat < 1 || nmlonp1 < 1) {
    return std::unexpected("REMIX 握手：网格为空");
  }
  std::vector<double> glatp2(static_cast<std::size_t>(nlat + 2));
  glatp2.front() = -90.0;
  for (int j = 0; j < nlat; ++j) {
    glatp2[static_cast<std::size_t>(j + 1)] =
        glat_deg[static_cast<std::size_t>(j)];
  }
  glatp2.back() = 90.0;
  std::vector<double> glonp1(static_cast<std::size_t>(nlon + 1));
  for (int i = 0; i < nlon; ++i) {
    glonp1[static_cast<std::size_t>(i)] = glon_deg[static_cast<std::size_t>(i)];
  }
  glonp1.back() = glon_deg.front() + 360.0;

  int tag = kRemixTag;
  if (auto sent = SendInt(link, nlat + 2, ++tag); !sent) return sent;
  if (auto sent = SendInt(link, nlon + 1, ++tag); !sent) return sent;
  if (auto sent = SendDoubles(link, glatp2.data(), nlat + 2, ++tag); !sent) {
    return sent;
  }
  if (auto sent = SendDoubles(link, glonp1.data(), nlon + 1, ++tag); !sent) {
    return sent;
  }
  if (auto sent = SendInt(link, nmlat, ++tag); !sent) return sent;
  if (auto sent = SendInt(link, nmlonp1, ++tag); !sent) return sent;
  if (auto sent = SendDoubles(link, gmlat_deg.data(), nmlat, ++tag); !sent) {
    return sent;
  }
  if (auto sent = SendDoubles(link, gmlon_deg.data(), nmlonp1, ++tag); !sent) {
    return sent;
  }
  return {};
}

std::expected<RemixBuffers, std::string> RecvRemix(const RemixLink& link,
                                                   int nlon, int nlat,
                                                   int nmlon, int nmlat) {
  if (link.remix == MPI_COMM_NULL || link.remix_rank < 0) {
    return std::unexpected("REMIX 握手：没有对端");
  }
  RemixBuffers out;
  const int nlatp2 = nlat + 2;
  const int nlonp1 = nlon + 1;
  const int nmlonp1 = nmlon + 1;
  out.gvar.assign(static_cast<std::size_t>(nlatp2) * nlonp1 * 2, 0.0);
  out.avar.assign(static_cast<std::size_t>(nmlat) * nmlonp1 * 2, 0.0);
  int ierr =
      MPI_Recv(out.gvar.data(), static_cast<int>(out.gvar.size()), MPI_DOUBLE,
               link.remix_rank, kRemixTag, link.remix, MPI_STATUS_IGNORE);
  if (ierr != 0) return std::unexpected(MpiFail("接收地理缓冲", ierr));
  ierr =
      MPI_Recv(out.avar.data(), static_cast<int>(out.avar.size()), MPI_DOUBLE,
               link.remix_rank, kRemixTag, link.remix, MPI_STATUS_IGNORE);
  if (ierr != 0) return std::unexpected(MpiFail("接收磁缓冲", ierr));
  return out;
}

std::expected<void, std::string> SendRemixConductance(
    const RemixLink& link, int nmlon, int nmlat, std::span<const double> zigm1,
    std::span<const double> zigm2) {
  if (link.remix == MPI_COMM_NULL || link.remix_rank < 0) {
    return std::unexpected("REMIX 握手：没有对端");
  }
  const int nmlonp1 = nmlon + 1;
  const std::size_t n = static_cast<std::size_t>(nmlonp1) * nmlat;
  if ((!zigm1.empty() && zigm1.size() != n) ||
      (!zigm2.empty() && zigm2.size() != n)) {
    return std::unexpected("REMIX 握手：电导尺寸不符");
  }
  // avar2d(nmlat, nmlonp1, 2), magnetic latitude fastest. Source is full magnetic grid, longitude fastest.
  std::vector<double> avar(n * 2, 0.2);
  const std::span<const double> fields[2] = {zigm1, zigm2};
  for (int v = 0; v < 2; ++v) {
    for (int j = 1; j <= nmlat; ++j) {
      for (int i = 1; i <= nmlonp1; ++i) {
        double value = 0.0;
        if (!fields[v].empty()) {
          value =
              fields[v][static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)];
        }
        if (value < 0.2) value = 0.2;
        const std::size_t at =
            (static_cast<std::size_t>(v) * nmlonp1 + (i - 1)) * nmlat + (j - 1);
        avar[at] = value;
      }
    }
  }
  const int ierr = MPI_Send(avar.data(), static_cast<int>(avar.size()),
                            MPI_DOUBLE, link.remix_rank, kRemixTag, link.remix);
  if (ierr != 0) return std::unexpected(MpiFail("发送电导", ierr));
  return {};
}

std::expected<RemixBuffers, std::string> ExchangeRemix(
    const RemixLink& link, int nlon, int nlat, int nmlon, int nmlat,
    std::span<const double> zigm1, std::span<const double> zigm2) {
  int rank = 0;
  MPI_Comm_rank(ModelComm(), &rank);
  RemixBuffers buffers;
  int rc = 0;
  std::string why;
  if (rank == 0) {
    auto got = RecvRemix(link, nlon, nlat, nmlon, nmlat);
    if (!got) {
      rc = 1;
      why = got.error();
    } else {
      buffers = std::move(*got);
    }
  }
  MPI_Bcast(&rc, 1, MPI_INT, 0, ModelComm());
  if (rc != 0) {
    return std::unexpected(rank == 0 ? why : "REMIX 握手：0 号秩接收失败");
  }
  int gvar_n = static_cast<int>(buffers.gvar.size());
  int avar_n = static_cast<int>(buffers.avar.size());
  MPI_Bcast(&gvar_n, 1, MPI_INT, 0, ModelComm());
  MPI_Bcast(&avar_n, 1, MPI_INT, 0, ModelComm());
  if (rank != 0) {
    buffers.gvar.assign(static_cast<std::size_t>(gvar_n), 0.0);
    buffers.avar.assign(static_cast<std::size_t>(avar_n), 0.0);
  }
  MPI_Bcast(buffers.gvar.data(), gvar_n, MPI_DOUBLE, 0, ModelComm());
  MPI_Bcast(buffers.avar.data(), avar_n, MPI_DOUBLE, 0, ModelComm());
  if (rank == 0) {
    auto sent = SendRemixConductance(link, nmlon, nmlat, zigm1, zigm2);
    if (!sent) {
      rc = 1;
      why = sent.error();
    }
  }
  MPI_Bcast(&rc, 1, MPI_INT, 0, ModelComm());
  if (rc != 0) {
    return std::unexpected(rank == 0 ? why : "REMIX 握手：0 号秩发送电导失败");
  }
  return buffers;
}

}  // namespace tiegcm
