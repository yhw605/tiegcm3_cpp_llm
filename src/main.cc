#include <mpi.h>

#include <cstdio>
#include <string>

#include "input.h"
#include "local_comm.h"
#include "run_model.h"

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  MPI_Comm_rank(tiegcm::ModelComm(), &rank);

  if (argc != 2) {
    if (rank == 0) {
      std::fprintf(stderr, "用法：%s <config.json>\n", argv[0]);
    }
    MPI_Finalize();
    return 2;
  }

  auto input = tiegcm::Input::Load(argv[1]);
  if (!input) {
    if (rank == 0) {
      std::fprintf(stderr, "配置错误：%s\n", input.error().c_str());
    }
    MPI_Finalize();
    return 1;
  }
  if (rank == 0) {
    for (const std::string& warning : input->warnings) {
      std::fprintf(stderr, "警告：%s\n", warning.c_str());
    }
  }

  auto summary = tiegcm::RunModel(*input);
  if (!summary) {
    if (rank == 0) {
      std::fprintf(stderr, "运行失败：%s\n", summary.error().c_str());
    }
    MPI_Finalize();
    return 1;
  }
  if (rank == 0) {
    std::printf("完成：%lld 步，写出 %zu 帧（主/次历史合计）\n",
                static_cast<long long>(summary->steps), summary->frames);
  }
  MPI_Finalize();
  return 0;
}
