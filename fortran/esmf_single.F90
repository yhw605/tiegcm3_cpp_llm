! Single-PET ESMF initialization. The C interface for dynamo regridding creates
! regular grids assuming the entire grid resides on the local PET; by default
! ESMF partitions grids across the current VM's PETs, so for np>1 local
! coordinates are not the full grid (FillCoords would fail). When MPI is
! already initialized, we initialize ESMF with a single-rank communicator so
! each rank holds a complete single-PET ESMF environment. When MPI is not
! initialized (unit tests without mpi_main), ESMF initializes MPI itself with
! one world process, which is also a single PET.
!
! "Single PET" does not automatically imply "bitwise-identical regrid results
! across ranks": some destination grid points fall outside the source coverage,
! and ESMF's route leaves them untouched, so those points retain leftover
! memory from previous field allocations and drift by 1-2 bits depending on
! rank and heap allocation patterns (measured in doc 20 §6.71). Bitwise
! identity is now ensured by zeroing the destination field before applying in
! esmf_regrid.cc Run(), rather than here.
subroutine esmf_single_init() bind(C,name="esmf_single_init")
  use ESMF
  use, intrinsic :: iso_c_binding
  implicit none
  integer :: rc, ierr
  logical :: mpi_on
  include 'mpif.h'
  ! ierr must be passed explicitly: the mpif.h interface treats it as an out
  ! parameter, so a single-argument call corrupts a garbage pointer (observed
  ! hitting 0xffffffc0 inside PMPI_Initialized_f).
  call MPI_Initialized(mpi_on, ierr)
  if (mpi_on) then
    call ESMF_Initialize(mpiCommunicator=MPI_COMM_SELF, &
         logkindflag=ESMF_LOGKIND_NONE, rc=rc)
  else
    call ESMF_Initialize(logkindflag=ESMF_LOGKIND_NONE, rc=rc)
  end if
  if (rc /= ESMF_SUCCESS) stop 'esmf_single_init: ESMF_Initialize failed'
end subroutine