#ifndef TIEGCM_PARALLEL_LOCAL_COMM_H_
#define TIEGCM_PARALLEL_LOCAL_COMM_H_

#include <mpi.h>

namespace tiegcm {

// Communicator for model ranks. Defaults to MPI_COMM_WORLD at startup. When
// GAMERA and REMIX share MPI_COMM_WORLD, RunModel switches this to the split
// application communicator (TIEGCM_WORLD in mpi.F) so peer models stay out of
// halos and reductions. When unsplit, both are the same process group.
inline MPI_Comm& ModelCommStorage() {
  static MPI_Comm comm = MPI_COMM_WORLD;
  return comm;
}
inline MPI_Comm ModelComm() { return ModelCommStorage(); }
inline void SetModelComm(MPI_Comm comm) { ModelCommStorage() = comm; }

// Rank/size query for kernels using "rank-split work + single Allgatherv
// reassembly". Call sites without MPI (e.g., unit tests calling RunPdynamo or
// PrepareDynamoInputs directly to compare against serial code) are treated as
// single-rank: all work lands on rank 0, and reassembly already has a size==1
// branch. Calling MPI_Comm_size directly before MPI_INIT aborts, so check
// MPI_Initialized first.
inline void LocalComm(int* size, int* rank) {
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized) {
    *size = 1;
    *rank = 0;
    return;
  }
  MPI_Comm_size(ModelComm(), size);
  MPI_Comm_rank(ModelComm(), rank);
}

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_LOCAL_COMM_H_
