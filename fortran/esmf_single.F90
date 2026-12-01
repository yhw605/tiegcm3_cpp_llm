! ESMF 的单 PET 初始化。dynamo 重网格的 C 接口在"整网格都在本 PET"的前提
! 下建规则网格；ESMF 默认按当前 VM 的 PET 切分网格，np>1 时本地坐标就不是整
! 网格（FillCoords 会失败）。这里在 MPI 已初始化时用一个只含本 rank 的
! communicator 初始化 ESMF，于是每个 rank 各自持有一份完整的单 PET ESMF 环境。
! 未初始化 MPI 时（无 mpi_main 的单测）交给 ESMF 自己开 MPI，此时世界只有一个
! 进程，同样是单 PET。
!
! 「单 PET」并不自动等于「各 rank 重网格结果逐位相同」：目的网格上有些点落在源
! 覆盖范围之外，ESMF 的路由对它们是「不写」，于是这些点拿到的是那块 field 内存的
! 上一次残留，随 rank、随堆的分配图案漂 1-2 位（20 号 §6.71 的实测）。逐位相同现
! 在靠 esmf_regrid.cc 的 Run() 在 apply 前把目的场清零来保证，不靠这里。
subroutine esmf_single_init() bind(C,name="esmf_single_init")
  use ESMF
  use, intrinsic :: iso_c_binding
  implicit none
  integer :: rc, ierr
  logical :: mpi_on
  include 'mpif.h'
  ! ierr 必须显式传：mpif.h 的接口把它当写出参数，单参调用会把垃圾指针写坏
  ! （实测在 PMPI_Initialized_f 里撞 0xffffffc0）。
  call MPI_Initialized(mpi_on, ierr)
  if (mpi_on) then
    call ESMF_Initialize(mpiCommunicator=MPI_COMM_SELF, &
         logkindflag=ESMF_LOGKIND_NONE, rc=rc)
  else
    call ESMF_Initialize(logkindflag=ESMF_LOGKIND_NONE, rc=rc)
  end if
  if (rc /= ESMF_SUCCESS) stop 'esmf_single_init: ESMF_Initialize failed'
end subroutine