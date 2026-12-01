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

// Set up and execute a full run from input: domain decomposition, reading source
// fields, building the magnetic field, allocating all workspaces, and running
// RunTimeLoop. MPI must already be initialized. Decomposition uses the model
// communicator: for a standalone TIEGCM job this is MPI_COMM_WORLD at startup;
// when coupled with REMIX it is the sub-communicator split by application ID.
// Single-process runs may omit mpi. dynamo will still be rejected by
// AdvanceDynamics on the first step. When calc_helium is true, reads he_coefs
// and computes the spectral Laplacian, rejecting if the coefficient grid
// mismatches the model grid. When aurora is true, computes auroral ionization
// using the subsolar point of the current step. Errors are returned verbatim
// without silent fallback.
[[nodiscard]] std::expected<RunSummary, std::string> RunModel(
    const Input& input);

}  // namespace tiegcm

#endif  // TIEGCM_DRIVER_RUN_MODEL_H_
