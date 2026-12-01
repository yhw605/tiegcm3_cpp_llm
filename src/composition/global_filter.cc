#include "global_filter.h"

#include <cstddef>
#include <vector>

#include "global_lons.h"
#include "phase_timing.h"
#include "ringfilter.h"

namespace tiegcm {

// Three stages of global ring filtering (gather full ring / filter only on leftmost task / scatter back).
// `[oplus] filter` takes 0.027 s/step at np16, and only `rank_lon == 0` among the four longitude tasks
// computes. To decide whether distributing filtering by latitude across the four longitude tasks in the
// same latitude band (rejected in doc 20 §6.49, though based on a single-pair sample at load 24-43,
// right at the inconclusive magnitude noted in §6.76) is worth revisiting, we first need to know whether
// this 0.027 s is communication or synchronization.
PhaseProbe g_ring_probe("ring", {"gather", "filter", "scatter"});

GlobalRingFilter MakeGlobalRingFilter(const DerivedConstants& constants,
                                      const Grid& grid, const Domain& domain,
                                      const int ntask_lon) {
  EnsureGlobalLonsRowComm(domain, ntask_lon);
  std::vector<int> active_lats;
  for (int lat = domain.Lat0(); lat <= domain.Lat1(); ++lat) {
    if (constants.FilterChunks(lat) != 0) {
      active_lats.push_back(lat);
    }
  }
  if (active_lats.empty()) {
    return [](Field<3>*, int, RingFilterKind) {};
  }
  return [&constants, &grid, &domain, ntask_lon,
          active_lats = std::move(active_lats)](Field<3>* f, int order,
                                                RingFilterKind kind) {
    const int lev0 = f->Origin()[0];
    const int lev1 = lev0 + static_cast<int>(f->Extent()[0]) - 1;
    g_ring_probe.Restart();
    if (ntask_lon == 1) {
      g_ring_probe.Mark(0);
      for (int lat : active_lats) {
        RingFilterSlice(constants, grid,
                        f->LongitudeSlice(1, grid.Nlonp4(), lat).data(), lev0,
                        lev1, lat, order, kind);
      }
      g_ring_probe.Mark(1);
      g_ring_probe.Mark(2);
      g_ring_probe.Finish();
      return;
    }
    if (FilterActiveLonsShared(grid, domain, ntask_lon, lev0, lev1, active_lats,
                               f,
                               [&constants, &grid, lev0, lev1, order, kind](
                                   int lat, double* slice) {
                                 RingFilterSlice(constants, grid, slice, lev0,
                                                 lev1, lat, order, kind);
                               })) {
      g_ring_probe.Mark(0);
      g_ring_probe.Mark(1);
      g_ring_probe.Mark(2);
      g_ring_probe.Finish();
      return;
    }
    const auto [sub0, sub1] =
        GatherLonsToLatChunks(grid, domain, ntask_lon, lev0, lev1, f);
    g_ring_probe.Mark(0);
    if (sub1 >= sub0) {
      RingFilterAllLatitudes(constants, grid, f, lev0, lev1, sub0, sub1, order,
                             kind);
    }
    g_ring_probe.Mark(1);
    ScatterLonsFromLatChunks(grid, domain, ntask_lon, lev0, lev1, f);
    g_ring_probe.Mark(2);
    g_ring_probe.Finish();
  };
}

}  // namespace tiegcm
