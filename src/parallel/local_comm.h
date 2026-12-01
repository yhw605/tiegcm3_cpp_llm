#ifndef TIEGCM_PARALLEL_LOCAL_COMM_H_
#define TIEGCM_PARALLEL_LOCAL_COMM_H_

#include <mpi.h>

namespace tiegcm {

// 模型进程用的通信器。默认就是启动时的世界通信器。GAMERA 和 REMIX 在同一个
// MPI_COMM_WORLD 里时，RunModel 把它换成按应用号切开的那一份（mpi.F 的
// TIEGCM_WORLD），对端不进晕区和归约。没切开时两者是同一组进程。
inline MPI_Comm& ModelCommStorage() {
  static MPI_Comm comm = MPI_COMM_WORLD;
  return comm;
}
inline MPI_Comm ModelComm() { return ModelCommStorage(); }
inline void SetModelComm(MPI_Comm comm) { ModelCommStorage() = comm; }

// 「按 rank 分工 + 一次 Allgatherv 拼回」那几段内核的取数入口。没起 MPI 的调用点
// ——单测直接调 RunPdynamo、PrepareDynamoInputs 这类生产函数与串行实现对拍——
// 当作单进程：分工落到一个 rank 上，拼回那一步本来就有 size==1 的分支。
// 直接问 MPI_Comm_size 会在 MPI_INIT 之前 abort，所以先问 MPI_Initialized。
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
