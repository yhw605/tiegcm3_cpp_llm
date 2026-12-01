#ifndef TIEGCM_PARALLEL_MAGE_HANDSHAKE_H_
#define TIEGCM_PARALLEL_MAGE_HANDSHAKE_H_

#include <mpi.h>

#include <expected>
#include <span>
#include <string>
#include <vector>

namespace tiegcm {

// App IDs from mpi.F (sum of letter indices): TIEGCM=57, VOLTRON/REMIX=116, MAGE=26.
inline constexpr int kTiegcmAppId = 57;
inline constexpr int kVoltId = 116;
inline constexpr int kMageColor = 26;
inline constexpr int kHidraId = 40;
inline constexpr int kHidraNId = 54;
inline constexpr int kHidraSId = 59;
// (myAppId+voltId)*100; init adds 1..8 to this base tag.
inline constexpr int kRemixTag = (kTiegcmAppId + kVoltId) * 100;

// Peer ranks split by mp_coupling. remix is CplComm, entered only by mytid==0;
// when there is no second root, Fortran frees it and we keep MPI_COMM_NULL.
// remix_rank is voltId's rank in CplComm, or -1 if absent.
// hidra_*_rank are the ranks of the three HIDRA peers (40/54/59) in the same
// communicator (send-only), or -1 if absent (3 cases in initialize_coupling/export_mage).
struct RemixLink {
  MPI_Comm remix = MPI_COMM_NULL;
  int remix_rank = -1;
  int hidra_rank = -1;
  int hidra_n_rank = -1;
  int hidra_s_rank = -1;
};

// Model communicator split by app ID in mpi.F (mp_init). Key uses world rank,
// so in a standalone TIEGCM job, rank equals world rank.
struct ModelSplit {
  MPI_Comm comm = MPI_COMM_NULL;
  int rank = 0;
  int size = 1;
};

[[nodiscard]] std::expected<ModelSplit, std::string> SplitModel(MPI_Comm world,
                                                                int app_id);

struct RemixBuffers {
  // gvar2d(nlatp2, nlonp1, 2), latitude-fastest, before unit conversion.
  std::vector<double> gvar;
  // avar2d(nmlat, nmlonp1, 2), magnetic-latitude-fastest, potential still in kV.
  std::vector<double> avar;
};

// Collective across all ranks. mytid is the rank on the model communicator:
// only rank 0 splits with mageId; the rest pass MPI_UNDEFINED. self_id is our broadcast app ID.
[[nodiscard]] std::expected<RemixLink, std::string> JoinRemix(MPI_Comm world,
                                                              int mytid,
                                                              int self_id);

// init_mpi_remix. glat/glon are in degrees without poles or periodic longitude;
// this function appends -90/90 and glon(1)+360. gmlat/gmlon are in degrees; gmlon includes the periodic point.
[[nodiscard]] std::expected<void, std::string> SendRemixGrid(
    const RemixLink& link, std::span<const double> glat_deg,
    std::span<const double> glon_deg, std::span<const double> gmlat_deg,
    std::span<const double> gmlon_deg);

// import_remix. Receives both blocks with the same tag, geographic first then magnetic.
[[nodiscard]] std::expected<RemixBuffers, std::string> RecvRemix(
    const RemixLink& link, int nlon, int nlat, int nmlon, int nmlat);

// Magnetic part of export_remix. nmixoutgeo is 0 in source, so geographic is not sent.
// zigm is on the full magnetic grid (nmlonp1 x nmlat), longitude-fastest. Values < 0.2 are floored to 0.2.
// An empty span is treated as 0 and floored to 0.2, matching step 1 before azigm is written by pdynamo.
[[nodiscard]] std::expected<void, std::string> SendRemixConductance(
    const RemixLink& link, int nmlon, int nmlat, std::span<const double> zigm1,
    std::span<const double> zigm2);

// Collective on the model communicator. Rank 0 receives and broadcasts, then sends conductances back.
[[nodiscard]] std::expected<RemixBuffers, std::string> ExchangeRemix(
    const RemixLink& link, int nlon, int nlat, int nmlon, int nmlat,
    std::span<const double> zigm1, std::span<const double> zigm2);

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_MAGE_HANDSHAKE_H_
