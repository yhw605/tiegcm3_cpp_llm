#ifndef TIEGCM_DRIVER_RUN_MODEL_H_
#define TIEGCM_DRIVER_RUN_MODEL_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>

#include "input.h"

namespace tiegcm {

struct RunSummary {
  std::int64_t steps = 0;
  std::size_t frames = 0;
};

// 按输入装配一次完整运行：分解、读源场、建磁场、建全部暂存、跑 RunTimeLoop。
// MPI 必须已经初始化。分解用模型通信器：纯 TIEGCM 作业就是启动时的
// 世界通信器；和 REMIX 同作业时是按应用号切开的那一份。单进程可省略 mpi。
// dynamo 仍会在第一步被 AdvanceDynamics 拒绝。calc_helium 为真时读 he_coefs
// 并做谱拉普拉斯；系数网格与模式网格不一致时拒绝。aurora 为真时用本步日下点
// 算极光电离。错误原样返回，不静默降级。
[[nodiscard]] std::expected<RunSummary, std::string> RunModel(
    const Input& input);

}  // namespace tiegcm

#endif  // TIEGCM_DRIVER_RUN_MODEL_H_
