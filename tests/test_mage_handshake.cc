#include <gtest/gtest.h>
#include <mpi.h>

#include <vector>

#include "local_comm.h"
#include "mage_handshake.h"
#include "mage_import.h"

namespace {

int WorldSize() {
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  return size;
}

int RecvInt(MPI_Comm comm, int source, int tag) {
  int value = 0;
  MPI_Recv(&value, 1, MPI_INT, source, tag, comm, MPI_STATUS_IGNORE);
  return value;
}

std::vector<double> RecvDoubles(MPI_Comm comm, int source, int tag, int count) {
  std::vector<double> value(static_cast<std::size_t>(count));
  MPI_Recv(value.data(), count, MPI_DOUBLE, source, tag, comm,
           MPI_STATUS_IGNORE);
  return value;
}

}  // namespace

TEST(RemixHandshake, AloneDoesNotKeepACouplingComm) {
  if (WorldSize() != 1) {
    GTEST_SKIP() << "单进程才走这条";
  }
  auto model = tiegcm::SplitModel(MPI_COMM_WORLD, tiegcm::kTiegcmAppId);
  ASSERT_TRUE(model.has_value()) << model.error();
  EXPECT_EQ(model->size, 1);
  auto link =
      tiegcm::JoinRemix(MPI_COMM_WORLD, /*mytid=*/0, tiegcm::kTiegcmAppId);
  ASSERT_TRUE(link.has_value()) << link.error();
  EXPECT_EQ(link->remix, MPI_COMM_NULL);
  EXPECT_EQ(link->remix_rank, -1);
  if (model->comm != MPI_COMM_NULL) MPI_Comm_free(&model->comm);
}

TEST(RemixHandshake, PeerFeedsImportAndReceivesConductance) {
  const int world = WorldSize();
  if (world != 3) {
    GTEST_SKIP() << "需要 1 个 REMIX 根和 2 个 TIEGCM 秩";
  }
  int world_rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  const bool peer = world_rank == 2;
  const int app = peer ? tiegcm::kVoltId : tiegcm::kTiegcmAppId;
  auto model = tiegcm::SplitModel(MPI_COMM_WORLD, app);
  ASSERT_TRUE(model.has_value()) << model.error();
  auto link = tiegcm::JoinRemix(MPI_COMM_WORLD, model->rank, app);
  ASSERT_TRUE(link.has_value()) << link.error();

  constexpr int kNlon = 4;
  constexpr int kNlat = 2;
  constexpr int kNmlon = 4;
  constexpr int kNmlat = 3;
  const std::vector<double> glat = {-45.0, 45.0};
  const std::vector<double> glon = {0.0, 90.0, 180.0, 270.0};
  const std::vector<double> gmlat = {-60.0, 0.0, 60.0};
  const std::vector<double> gmlon = {-180.0, -90.0, 0.0, 90.0, 180.0};

  if (peer) {
    ASSERT_NE(link->remix, MPI_COMM_NULL);
    int cpl_rank = 0;
    MPI_Comm_rank(link->remix, &cpl_rank);
    // The other root in the coupling communicator is TIEGCM. Hardcoding 0 causes
    // a deadlock (receiving from self) if this rank happens to be 0.
    const int tiegcm = 1 - cpl_rank;
    int tag = tiegcm::kRemixTag;
    EXPECT_EQ(RecvInt(link->remix, tiegcm, ++tag), kNlat + 2);
    EXPECT_EQ(RecvInt(link->remix, tiegcm, ++tag), kNlon + 1);
    const auto lat = RecvDoubles(link->remix, tiegcm, ++tag, kNlat + 2);
    const auto lon = RecvDoubles(link->remix, tiegcm, ++tag, kNlon + 1);
    EXPECT_EQ(RecvInt(link->remix, tiegcm, ++tag), kNmlat);
    EXPECT_EQ(RecvInt(link->remix, tiegcm, ++tag), kNmlon + 1);
    const auto mlat = RecvDoubles(link->remix, tiegcm, ++tag, kNmlat);
    const auto mlon = RecvDoubles(link->remix, tiegcm, ++tag, kNmlon + 1);
    EXPECT_DOUBLE_EQ(lat.front(), -90.0);
    EXPECT_DOUBLE_EQ(lat[1], -45.0);
    EXPECT_DOUBLE_EQ(lat.back(), 90.0);
    EXPECT_DOUBLE_EQ(lon.back(), 360.0);
    EXPECT_DOUBLE_EQ(mlat.back(), 60.0);
    EXPECT_DOUBLE_EQ(mlon.back(), 180.0);

    std::vector<double> gvar((kNlat + 2) * (kNlon + 1) * 2, 0.0);
    // v=1, i=1, j=2: latitude varies fastest.
    gvar[1] = 4.0;
    std::vector<double> avar(kNmlat * (kNmlon + 1) * 2, 0.0);
    avar[0] = 1.5;
    MPI_Send(gvar.data(), static_cast<int>(gvar.size()), MPI_DOUBLE, tiegcm,
             tiegcm::kRemixTag, link->remix);
    MPI_Send(avar.data(), static_cast<int>(avar.size()), MPI_DOUBLE, tiegcm,
             tiegcm::kRemixTag, link->remix);
    const auto back = RecvDoubles(link->remix, tiegcm, tiegcm::kRemixTag,
                                  kNmlat * (kNmlon + 1) * 2);
    for (double value : back) {
      if (value != 3.0) {
        EXPECT_DOUBLE_EQ(value, 0.2);
      }
    }
    // v=2, i=1, j=1.
    EXPECT_DOUBLE_EQ(back[static_cast<std::size_t>(kNmlon + 1) * kNmlat], 3.0);
  } else {
    tiegcm::SetModelComm(model->comm);
    if (model->rank == 0) {
      EXPECT_GE(link->remix_rank, 0);
      auto sent = tiegcm::SendRemixGrid(*link, glat, glon, gmlat, gmlon);
      ASSERT_TRUE(sent.has_value()) << sent.error();
    } else {
      EXPECT_EQ(link->remix, MPI_COMM_NULL);
    }
    std::vector<double> zigm2(static_cast<std::size_t>(kNmlon + 1) * kNmlat,
                              0.0);
    zigm2[0] = 3.0;
    auto exchanged = tiegcm::ExchangeRemix(*link, kNlon, kNlat, kNmlon, kNmlat,
                                           /*zigm1=*/{}, zigm2);
    EXPECT_TRUE(exchanged.has_value()) << exchanged.error();
    if (exchanged) {
      EXPECT_DOUBLE_EQ(exchanged->gvar[1], 4.0);
      EXPECT_DOUBLE_EQ(exchanged->avar[0], 1.5);
      auto imported =
          tiegcm::ImportMage(kNlon, kNlat, kNmlon, kNmlat, exchanged->gvar,
                             exchanged->avar, gmlat);
      EXPECT_TRUE(imported.has_value()) << imported.error();
      if (imported) {
        // geng(i=3, j=1), nlonp4 = 8. Energy 4 * 0.5.
        EXPECT_DOUBLE_EQ(imported->geng[2], 2.0);
        EXPECT_DOUBLE_EQ(imported->apotm[0], 1500.0);
      }
    }
    tiegcm::SetModelComm(MPI_COMM_WORLD);
  }

  MPI_Barrier(MPI_COMM_WORLD);
  if (model->comm != MPI_COMM_NULL) MPI_Comm_free(&model->comm);
  if (link->remix != MPI_COMM_NULL) MPI_Comm_free(&link->remix);
}
