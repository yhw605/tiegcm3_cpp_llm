#ifndef TIEGCM_PARALLEL_DIAG_HALO_H_
#define TIEGCM_PARALLEL_DIAG_HALO_H_

#include <initializer_list>

#include "domain.h"
#include "field.h"
#include "grid.h"
#include "surface.h"

namespace tiegcm {

// ±2 halo exchange for 3D diagnostic fields, corresponding to the paired
// mp_bndlats_f3d + mp_bndlons_f3d calls in mpi.F (hdif.F:101-102, hdif_bndlatlons,
// dynamics.F:322-323). Fields must be allocated as
// (1:nlev_max, lon0-2:lon1+2, lat0-2:lat1+2), matching ThermalWorkspace extents.
//
// Ordering matters: latitude exchange sends/receives only over interior longitudes
// lon0:lon1, while longitude exchange sends/receives over all lat0-2:lat1+2
// (including the freshly filled latitude halo rows), so the four corners are
// populated from the longitude pass. This matches Fortran and echoes the comment
// at dynamics.F:317 -- the polelats-only path does not define "outside corners"
// because no cross-derivatives are taken on them.
//
// In single-process runs, all four write-branch conditions (lat0/=1, lat1/=nlat,
// lon0/=1, lon1/=nlonp4) are false, making the whole call a no-op.
void ExchangeHalo3d(const Grid& grid, const Domain& domain, int ntask_lon,
                    int ntask_lat, std::initializer_list<Field<3>*> fields);

// Cross-polar filling of the outermost two latitude halo rows for 3D diagnostic
// fields, corresponding to mp_polelats_f3d at mpi.F:2278: j=0,-1 are taken from
// j=1,2 at opposite longitudes in the same latitude band, and j=nlat+1,nlat+2 from
// j=nlat,nlat-1. Exchange occurs only within a latitude row (the itask_table loop
// at mpi.F:2369 is restricted to the local latitude band), and only tasks with
// lat0==1 or lat1==nlat do work; remaining tasks return immediately.
//
// Write range covers only interior longitudes lon0:lon1, so corners are not
// defined here -- dynamics.F:316-318 notes that neither polelats nor
// bndlats/bndlons fills "outside corners" because n2 takes no cross-derivatives.
// Order matters: Fortran at dynamics.F:320-323 runs polelats, then bndlats, then
// bndlons so polar rows are settled first and corners are then copied from
// neighbors' polar rows during the longitude exchange.
//
// All 3D diagnostic fields use polesign=+1: n2 is a mass mixing ratio, and
// oplus.F:136/430/838 also passes (/1.,1./). 4D wind fields requiring -1 go
// through FillHalos in halo.cc.
//
// One intentional difference from Fortran: in serial runs both Fortran branches
// match mytidj==0==ntaskj-1, so only the north-pole two rows are filled
// (mpi.F:2438-2441 and 2500-2503; the serial mk_polelat branch at 2312-2319 is
// commented out). Here both poles are filled, consistent with FillHalos for
// prognostic fields so np=1 and np=16 remain comparable.
void ExchangePoleHalos3d(const Grid& grid, const Domain& domain, int ntask_lon,
                         int ntask_lat,
                         std::initializer_list<Field<3>*> fields);

// Single-field halo exchange for a width-1, corner-free 5-point cross stencil
// (including 1 polar row at north/south poles, ±1 lat rows, and ±1 lon columns).
// Within intra-node shared memory, polar, latitudinal, and longitudinal exchanges
// are coalesced into a single MPI_Waitall, avoiding two serial waits and cutting
// transfer volume to 1/4 of the full ±2 halo; across nodes it falls back to
// ExchangePoleHalos3d + ExchangeHalo3d.
void ExchangeCrossHaloWidth1_3d(const Grid& grid, const Domain& domain,
                                int ntask_lon, int ntask_lat, Field<3>* field);

// Coalesces polar-row fill and ±2 latitude halo exchange into one synchronization,
// followed by ±2 longitude halo exchange (including corners). Numerically bitwise
// identical to calling ExchangePoleHalos3d + ExchangeHalo3d back-to-back, while
// eliminating the separate polar-row barrier.
void ExchangePoleAndHalo3d(const Grid& grid, const Domain& domain,
                           int ntask_lon, int ntask_lat,
                           std::initializer_list<Field<3>*> fields);

// Performs only ±2 longitudinal halo exchange (covering interior latitude rows
// lat0..lat1 only), for longitudinal finite differences that do not read
// latitudinal halos.
void ExchangeLonsOnly3d(const Grid& grid, const Domain& domain, int ntask_lon,
                        int ntask_lat, std::initializer_list<Field<3>*> fields);

void PeriodicLons3dBatch(const Grid& grid, const Domain& domain, int ntask_lon,
                         int lev0, int lev1, int lat0, int lat1,
                         std::initializer_list<Field<3>*> fields);

// 3D diagnostic version of mp_periodic_f3d (mpi.F:2918): copies the first/last two
// interior columns into the four periodic columns --
// f(:,1:2,:)<-f(:,nlon+1:nlon+2,:) and f(:,nlonp4-1:nlonp4,:)<-f(:,3:4,:).
// For np=1, mpi.F:2940-2947 is those two in-place copies; for np>1, only the
// westernmost and easternmost tasks act (mpi.F:2954).
//
// Key range convention: Fortran passes a slice **without latitude halos** -- e.g.
// oplus.F:933 passes opout(:,lon0:lon1,lat0:lat1). Thus halo rows outside
// lat0..lat1 are untouched here and are handled by ExchangePoleHalos3d /
// ExchangeHalo3d. Callers therefore pass lon0..lon1 and lat0..lat1 explicitly
// rather than inferring them from the field's Origin/Extent (which include halos).
void PeriodicLons3d(const Grid& grid, const Domain& domain, int ntask_lon,
                    int lev0, int lev1, int lat0, int lat1, Field<3>* field);

// mp_periodic_f2d (mpi.F:3044): 2D version of the same operation, used by dvb
// (oplus.F:324-325). Surface already has shape (lon0:lon1, lat0:lat1) with no
// halos.
void PeriodicLons2d(const Grid& grid, const Domain& domain, int ntask_lon,
                    int lat0, int lat1, Surface* surface);

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_DIAG_HALO_H_
