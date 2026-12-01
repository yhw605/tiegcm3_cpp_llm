#ifndef TIEGCM_IO_PRIMARY_H_
#define TIEGCM_IO_PRIMARY_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

#include "domain.h"
#include "history_meta.h"
#include "model_time.h"
#include "state.h"

namespace tiegcm {

// Write interior grid points at `time_level` from all ranks as one frame of the
// primary history: rank 0 creates/opens the file and gathers the full ring,
// while other ranks send their strips. **The frame index is not stored here**—it
// comes from the file's `time` dimension length, so calling this twice on the
// same file sequentially yields two frames.
//
// `time_level` must be supplied by the caller rather than chosen here. Per the
// original Fortran comment ([`advance.F:143-144`](../../../tiegcm/src/advance.F)):
// "Source was read into data(:,:,:,itp), and output always writes from
// data(:,:,:,itc)"—output always reads `itc`, and the source-field frame is
// arranged by swapping twice around the echo output (145-147 and 178-181).
// C++ skips that swap trick: `ReadSource` fills `itp`, so frame 0 reads `itp`
// and step frames read `itc`, each time reading its own level. Hardcoding
// either one breaks multi-step runs: reading `itp` shifts the entire history
// systematically late by one step, which is structurally invisible in
// single-step tests (where the only written frame is the echo frame).
//
// `new_series` corresponds to Fortran `newseries_prim`: if true, recreate the
// file and write coordinates/variable definitions; if false, open the existing
// file in write mode and append one frame (missing variable names are an
// error). The variable name list order must match across all ranks.
std::expected<void, std::string> WritePrimaryFrame(
    const std::filesystem::path& path, const Grid& grid, const Domain& domain,
    int ntask_lon, int ntask_lat, ModelTime when,
    const std::vector<std::string>& names, const State& state, int time_level,
    bool new_series, const HistoryNotes& notes = {},
    const LowerBoundaries* lower = nullptr);

}  // namespace tiegcm

#endif  // TIEGCM_IO_PRIMARY_H_
