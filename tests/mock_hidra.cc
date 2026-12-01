// Minimal mock HIDRA peer for validating TIEGCM's ExportHidra path.
// Usage (MPMD, mock LAST so it owns max world rank):
//   mpirun -np 16 tiegcm_cpp <config> : -np 1 mock_hidra --app-id 40
// Receives the 7 grid messages then one field frame per model step,
// validates sizes/tags, prints min/max per field. Exits after --frames N.
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int Fail(const char* what, int ierr) {
  std::fprintf(stderr, "mock_hidra: %s ierr=%d\n", what, ierr);
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int app_id = 40;
  int nframes = 1;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--app-id") == 0 && i + 1 < argc) {
      app_id = std::atoi(argv[++i]);
    }
    if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
      nframes = std::atoi(argv[++i]);
    }
  }
  int world_rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

  // Pair with the collective SplitModel call on the TIEGCM side (all world
  // ranks must enter). mock splits with its own app_id (producing a
  // single-rank comm, immediately freed) and must not join color 57.
  MPI_Comm modelpart = MPI_COMM_NULL;
  MPI_Comm_split(MPI_COMM_WORLD, app_id, 0, &modelpart);
  if (modelpart != MPI_COMM_NULL) MPI_Comm_free(&modelpart);
  // Mirror JoinRemix prologue: Allreduce MAX -> Bcast 26 from max rank.
  int bcast_root = world_rank;
  MPI_Allreduce(MPI_IN_PLACE, &bcast_root, 1, MPI_INT, MPI_MAX,
                MPI_COMM_WORLD);
  int color = (world_rank == bcast_root) ? 26 : MPI_UNDEFINED;
  int color_copy = color;
  MPI_Bcast(&color_copy, 1, MPI_INT, bcast_root, MPI_COMM_WORLD);
  MPI_Comm cpl = MPI_COMM_NULL;
  MPI_Comm_split(MPI_COMM_WORLD, color_copy, 0, &cpl);
  // Throwaway split (all ranks must call).
  MPI_Comm excl = MPI_COMM_NULL;
  MPI_Comm_split(MPI_COMM_WORLD, app_id, 0, &excl);
  if (excl != MPI_COMM_NULL) MPI_Comm_free(&excl);
  if (cpl == MPI_COMM_NULL) {
    std::fprintf(stderr, "mock_hidra: not in coupling comm\n");
    MPI_Finalize();
    return 1;
  }
  int csize = 0, crank = 0;
  MPI_Comm_size(cpl, &csize);
  MPI_Comm_rank(cpl, &crank);
  if (csize == 1) {
    MPI_Comm_free(&cpl);
    std::fprintf(stderr, "mock_hidra: alone in comm\n");
    MPI_Finalize();
    return 1;
  }
  // IAm exchange.
  std::vector<int> iam(csize, 0);
  iam[crank] = app_id;
  for (int i = 0; i < csize; ++i) {
    MPI_Bcast(iam.data() + i, 1, MPI_INT, i, cpl);
  }
  int tiegcm_rank = -1;
  for (int i = 0; i < csize; ++i) {
    if (iam[i] == 57) tiegcm_rank = i;
  }
  if (tiegcm_rank < 0) {
    std::fprintf(stderr, "mock_hidra: no TIEGCM peer\n");
    MPI_Finalize();
    return 1;
  }
  const int comm_id = 57 + app_id;
  std::printf("mock_hidra: app=%d comm_id=%d tiegcm_rank=%d\n", app_id, comm_id,
              tiegcm_rank);
  std::fflush(stdout);

  // Grid: 3 ints then p0 + 3 arrays.
  int nlat = 0, nlon = 0, nlevp1 = 0;
  MPI_Status st;
  MPI_Recv(&nlat, 1, MPI_INT, tiegcm_rank, comm_id * 100 + 1, cpl, &st);
  MPI_Recv(&nlon, 1, MPI_INT, tiegcm_rank, comm_id * 100 + 2, cpl, &st);
  MPI_Recv(&nlevp1, 1, MPI_INT, tiegcm_rank, comm_id * 100 + 3, cpl, &st);
  double p0mbar = 0;
  MPI_Recv(&p0mbar, 1, MPI_DOUBLE, tiegcm_rank, comm_id * 100 + 4, cpl, &st);
  std::vector<double> glat(nlat), glon(nlon), zpmid(nlevp1);
  MPI_Recv(glat.data(), nlat, MPI_DOUBLE, tiegcm_rank, comm_id * 100 + 5, cpl,
           &st);
  MPI_Recv(glon.data(), nlon, MPI_DOUBLE, tiegcm_rank, comm_id * 100 + 6, cpl,
           &st);
  MPI_Recv(zpmid.data(), nlevp1, MPI_DOUBLE, tiegcm_rank, comm_id * 100 + 7, cpl,
           &st);
  std::printf("mock_hidra: grid nlat=%d nlon=%d nlevp1=%d p0mbar=%.3f "
              "glat[0]=%.2f glon[0]=%.2f zpmid[0]=%.4f\n",
              nlat, nlon, nlevp1, p0mbar, glat[0], glon[0], zpmid[0]);
  std::fflush(stdout);

  // Field frames.
  const char* names[9] = {"TN", "UN", "VN", "HE", "O2",
                          "O1", "NO", "W",  "Z"};
  const std::size_t n = static_cast<std::size_t>(nlevp1) * nlon * nlat * 9;
  std::vector<double> buf(n);
  for (int f = 0; f < nframes; ++f) {
    MPI_Recv(buf.data(), static_cast<int>(n), MPI_DOUBLE, tiegcm_rank,
             comm_id * 100, cpl, &st);
    int count = 0;
    MPI_Get_count(&st, MPI_DOUBLE, &count);
    std::printf("mock_hidra: frame %d got %d doubles (expect %zu)\n", f, count,
                n);
    for (int v = 0; v < 9; ++v) {
      double mn = 1e99, mx = -1e99;
      bool bad = false;
      for (int j = 0; j < nlat; ++j) {
        for (int i = 0; i < nlon; ++i) {
          for (int k = 0; k < nlevp1; ++k) {
            const double x =
                buf[((static_cast<std::size_t>(v) * nlat + j) * nlon + i) *
                        nlevp1 +
                    k];
            if (!(x >= 1e-5) && v == 0 && k < nlevp1 - 1) bad = true;
            if (x < mn) mn = x;
            if (x > mx) mx = x;
          }
        }
      }
      std::printf("  %s min=%.6g max=%.6g%s\n", names[v], mn, mx,
                  bad ? " (TN CHECK FAIL)" : "");
    }
    std::fflush(stdout);
  }
  MPI_Comm_free(&cpl);
  MPI_Finalize();
  return 0;
}
