! efield_ref.F90 — pdynamo 电场微分核的自足参考实现（验证 C++ 移植）。
!
! pthreed 的 2D 电场（pdynamo.F:2056-2196）与 pefield 的 3D 电场
! （pdynamo.F:2565-2673）逐行照抄，仅做两处替换：
!   1) 去掉模块/MPI 依赖，输入经 bind(C) 注入到同形状数组；
!   2) 串行化：mp_mag_halos/mp_magpole_2d/mp_magpole_3d/mp_magpoles/mp_mageq_jpm3
!      在全局数组上退化为直接索引 + 周期/跨极取数（下方显式晕点填充）。
! ESMF mag2geo_3d 与 ex/ey/ez 地理输出属对外耦合，不进电位解，故略去。
! 层索引原为 mlev0..mlev1，此处平移为 1..nmlev（纯索引平移，不改数学）。
!
! gfortran -fdefault-real-8 -fdefault-double-8：real 为 8 字节，与 real(c_double) 同 kind。
module efield_ref
  use, intrinsic :: iso_c_binding
  implicit none

contains

!-----------------------------------------------------------------------
! pthreed 2D 电场串行主体。
  subroutine efield2d_core(nmlat,nmlon,r0,phim2d,dt0dts,dt1dts,rcos0s, &
       ed1,ed2,ephi,elam)
    implicit none
    integer,intent(in) :: nmlat,nmlon
    real,intent(in) :: r0
    real,intent(in) :: phim2d(nmlon+1,nmlat)
    real,intent(in) :: dt0dts(nmlat),dt1dts(nmlat),rcos0s(nmlat)
    real,intent(out) :: ed1(nmlon+1,nmlat),ed2(nmlon+1,nmlat), &
       ephi(nmlon+1,nmlat),elam(nmlon+1,nmlat)
! Locals:
    integer :: nmlonp1,nmlath,i,j,ii,ip1,ip2,ip3
    real :: pi,dlatm,dlonm,csth0,r0m,dphi,eqd
    real :: ph(0:nmlon+2,0:nmlat+1)
    real :: fpole(nmlon+1,4,4)

    nmlonp1 = nmlon+1
    nmlath = (nmlat+1)/2
    pi = 3.14159265358979312
    dlatm = pi/float(nmlat-1)
    dlonm = 2.*pi/float(nmlon)
    r0m = r0*1.e-2

! 晕点填充：经度周期、纬度夹取（极行随后被极点块覆盖）。
    ph(1:nmlonp1,1:nmlat) = phim2d
    ph(0,1:nmlat) = phim2d(nmlon,:)
    ph(nmlonp1+1,1:nmlat) = phim2d(2,:)
    ph(:,0) = ph(:,1)
    ph(:,nmlat+1) = ph(:,nmlat)

    ed1=0.; ed2=0.; ephi=0.; elam=0.

! ed1 / ephi（zonal），j=2..nmlat-1：
    do j=2,nmlat-1
      csth0 = cos(-pi/2.+(j-1)*dlatm)
      do i=1,nmlonp1
        ed1(i,j) = -(ph(i+1,j)-ph(i-1,j))/(2.*dlonm*csth0)*rcos0s(j)/r0m
        ephi(i,j) = ed1(i,j)*r0m
      enddo
    enddo
! ed2 / elam（meridional），南半球 j<nmlath：
    do j=1,nmlath-1
      do i=1,nmlonp1
        dphi = ph(i,j+1)-ph(i,j-1)
        ed2(i,j) = -dphi/(2.*dlatm)*dt1dts(j)/r0m
        elam(i,j) = -dphi/(2.*dlatm)*dt0dts(j)
      enddo
    enddo
! 北半球 j>nmlath（ed2 变号）：
    do j=nmlath+1,nmlat
      do i=1,nmlonp1
        dphi = ph(i,j+1)-ph(i,j-1)
        ed2(i,j) = dphi/(2.*dlatm)*dt1dts(j)/r0m
        elam(i,j) = -dphi/(2.*dlatm)*dt0dts(j)
      enddo
    enddo
! 极点四邻平均（fpole 取 j=2 / nmlat-1 的 ed1/ed2/ephi/elam）：
    do i=1,nmlonp1
      fpole(i,1,1)=ed1(i,2);        fpole(i,1,2)=ed2(i,2)
      fpole(i,1,3)=ephi(i,2);       fpole(i,1,4)=elam(i,2)
      fpole(i,3,1)=ed1(i,nmlat-1);  fpole(i,3,2)=ed2(i,nmlat-1)
      fpole(i,3,3)=ephi(i,nmlat-1); fpole(i,3,4)=elam(i,nmlat-1)
    enddo
    do i=1,nmlonp1
      ip1 = i+nmlon/4;   if (ip1>nmlonp1) ip1 = ip1-nmlon
      ip2 = i+nmlon/2;   if (ip2>nmlonp1) ip2 = ip2-nmlon
      ip3 = i+3*nmlon/4; if (ip3>nmlonp1) ip3 = ip3-nmlon
      ! 南极（band 1 -> j=1）
      ed1(i,1) =.25*(fpole(i,1,1)-fpole(ip2,1,1)+fpole(ip1,1,2)-fpole(ip3,1,2))
      ed2(i,1) =.25*(fpole(i,1,2)-fpole(ip2,1,2)-fpole(ip1,1,1)+fpole(ip3,1,1))
      ephi(i,1)=.25*(fpole(i,1,3)-fpole(ip2,1,3)+fpole(ip1,1,4)-fpole(ip3,1,4))
      elam(i,1)=.25*(fpole(i,1,4)-fpole(ip2,1,4)-fpole(ip1,1,3)+fpole(ip3,1,3))
      ! 北极（band 3 -> j=nmlat）
      ed1(i,nmlat) =.25*(fpole(i,3,1)-fpole(ip2,3,1)+fpole(ip1,3,2)-fpole(ip3,3,2))
      ed2(i,nmlat) =.25*(fpole(i,3,2)-fpole(ip2,3,2)-fpole(ip1,3,1)+fpole(ip3,3,1))
      ephi(i,nmlat)=.25*(fpole(i,3,3)-fpole(ip2,3,3)+fpole(ip1,3,4)-fpole(ip3,3,4))
      elam(i,nmlat)=.25*(fpole(i,3,4)-fpole(ip2,3,4)-fpole(ip1,3,3)+fpole(ip3,3,3))
    enddo
! 赤道二次导数（feq_jpm3 = phim2d 在 eq-3..eq+3，周期列）：
    do i=1,nmlonp1
      ii = i; if (i==nmlonp1) ii = 1
      ed2(i,nmlath-1) = (4.*ph(ii,nmlath-2)-ph(ii,nmlath-3)- &
          3.*ph(ii,nmlath-1))/(2.*dlatm)*dt1dts(nmlath-1)/r0m
      eqd = (4.*ph(ii,nmlath+1)-ph(ii,nmlath+2)-3.*ph(ii,nmlath))/(2.*dlatm)
      ed2(i,nmlath) = eqd*dt1dts(nmlath)/r0m
      elam(i,nmlath) = eqd
      ed2(i,nmlath+1) = (4.*ph(ii,nmlath+2)-ph(ii,nmlath+3)- &
          3.*ph(ii,nmlath+1))/(2.*dlatm)*dt1dts(nmlath+1)/r0m
    enddo
  end subroutine efield2d_core

!-----------------------------------------------------------------------
! pefield 3D 电场串行主体。
  subroutine efield3d_core(nmlat,nmlon,nmlev,phim3d,dt0dts,rcos0s, &
       ephi3d,elam3d,emz3d)
    implicit none
    integer,intent(in) :: nmlat,nmlon,nmlev
    real,intent(in) :: phim3d(nmlon+1,nmlat,nmlev)
    real,intent(in) :: dt0dts(nmlat),rcos0s(nmlat)
    real,intent(out) :: ephi3d(nmlon+1,nmlat,nmlev), &
       elam3d(nmlon+1,nmlat,nmlev),emz3d(nmlon+1,nmlat,nmlev)
! Locals:
    integer :: nmlonp1,i,j,k,ii,is,ino
    real :: pi,dlatm,dlonm,csth0
    real :: phi3d(0:nmlon+2,0:nmlat+1,nmlev)

    nmlonp1 = nmlon+1
    pi = 3.14159265358979312
    dlatm = pi/float(nmlat-1)
    dlonm = 2.*pi/float(nmlon)

! 晕点填充：内部 + 经度周期 + 两极跨极纬度晕点。
    phi3d(1:nmlonp1,1:nmlat,:) = phim3d
    phi3d(0,1:nmlat,:) = phim3d(nmlon,:,:)
    phi3d(nmlonp1+1,1:nmlat,:) = phim3d(2,:,:)
    do i=1,nmlonp1
      ii = 1+mod(i-1+nmlon/2,nmlon)
      phi3d(i,0,:) = phim3d(ii,2,:)
      phi3d(i,nmlat+1,:) = phim3d(ii,nmlat-1,:)
    enddo

    ephi3d=0.; elam3d=0.; emz3d=0.

! elam3d（meridional），所有 j：
    do k=1,nmlev
      do j=1,nmlat
        do i=1,nmlonp1
          elam3d(i,j,k) = -(phi3d(i,j+1,k)-phi3d(i,j-1,k))/(2.*dlatm)*dt0dts(j)
        enddo
      enddo
    enddo
! ephi3d（zonal），j=2..nmlat-1：
    do j=2,nmlat-1
      csth0 = cos(-pi/2.+(j-1)*dlatm)
      do k=1,nmlev
        do i=1,nmlonp1
          ephi3d(i,j,k) = -(phi3d(i+1,j,k)-phi3d(i-1,j,k))/ &
              (2.*dlonm*csth0)*rcos0s(j)
        enddo
      enddo
    enddo
! ephi3d 极点（由 elam3d 极值跨经度取数）：
    do k=1,nmlev
      do i=1,nmlonp1
        is  = 1+mod(i-1+nmlon/4,nmlon)
        ino = 1+mod(i-1+(3*nmlon)/4,nmlon)
        ephi3d(i,1,k) = elam3d(is,1,k)
        ephi3d(i,nmlat,k) = elam3d(ino,nmlat,k)
      enddo
    enddo
! emz3d（vertical），k=2..nmlev-1：
    do k=2,nmlev-1
      do j=1,nmlat
        do i=1,nmlonp1
          emz3d(i,j,k) = -(phim3d(i,j,k+1)-phim3d(i,j,k-1))
        enddo
      enddo
    enddo
  end subroutine efield3d_core

!-----------------------------------------------------------------------
! bind(C) 包装：扁平缓冲（C++ 行主序）↔ 列主序转置。
  subroutine tiegcm_efield2d(cnmlat,cnmlon,cr0,cphim2d,cdt0dts,cdt1dts, &
       crcos0s,ced1,ced2,cephid,celamd) bind(C)
    integer(c_int),value,intent(in) :: cnmlat,cnmlon
    real(c_double),value,intent(in) :: cr0
    real(c_double),intent(in) :: cphim2d(*),cdt0dts(*),cdt1dts(*),crcos0s(*)
    real(c_double),intent(out) :: ced1(*),ced2(*),cephid(*),celamd(*)
    integer :: nmlat,nmlon,nmlonp1,i,j,ix
    real :: r0,phim2d(cnmlon+1,cnmlat),dt0dts(cnmlat),dt1dts(cnmlat), &
       rcos0s(cnmlat)
    real :: ed1(cnmlon+1,cnmlat),ed2(cnmlon+1,cnmlat), &
       ephi(cnmlon+1,cnmlat),elam(cnmlon+1,cnmlat)

    nmlat=cnmlat; nmlon=cnmlon; nmlonp1=cnmlon+1; r0=cr0
    do j=1,nmlat
      dt0dts(j)=cdt0dts(j); dt1dts(j)=cdt1dts(j); rcos0s(j)=crcos0s(j)
    enddo
    do j=1,nmlat
      do i=1,nmlonp1
        phim2d(i,j) = cphim2d((j-1)*nmlonp1+(i-1)+1)
      enddo
    enddo
    call efield2d_core(nmlat,nmlon,r0,phim2d,dt0dts,dt1dts,rcos0s, &
       ed1,ed2,ephi,elam)
    do j=1,nmlat
      do i=1,nmlonp1
        ix = (j-1)*nmlonp1+(i-1)+1
        ced1(ix)=ed1(i,j); ced2(ix)=ed2(i,j)
        cephid(ix)=ephi(i,j); celamd(ix)=elam(i,j)
      enddo
    enddo
  end subroutine tiegcm_efield2d

!-----------------------------------------------------------------------
  subroutine tiegcm_efield3d(cnmlat,cnmlon,cnmlev,cphim3d,cdt0dts,crcos0s, &
       cephi3d,celam3d,cemz3d) bind(C)
    integer(c_int),value,intent(in) :: cnmlat,cnmlon,cnmlev
    real(c_double),intent(in) :: cphim3d(*),cdt0dts(*),crcos0s(*)
    real(c_double),intent(out) :: cephi3d(*),celam3d(*),cemz3d(*)
    integer :: nmlat,nmlon,nmlev,nmlonp1,i,j,k,ix
    real :: phim3d(cnmlon+1,cnmlat,cnmlev),dt0dts(cnmlat),rcos0s(cnmlat)
    real :: ephi3d(cnmlon+1,cnmlat,cnmlev),elam3d(cnmlon+1,cnmlat,cnmlev), &
       emz3d(cnmlon+1,cnmlat,cnmlev)

    nmlat=cnmlat; nmlon=cnmlon; nmlev=cnmlev; nmlonp1=cnmlon+1
    do j=1,nmlat
      dt0dts(j)=cdt0dts(j); rcos0s(j)=crcos0s(j)
    enddo
    do k=1,nmlev
      do j=1,nmlat
        do i=1,nmlonp1
          phim3d(i,j,k) = cphim3d(((j-1)*nmlonp1+(i-1))*nmlev+(k-1)+1)
        enddo
      enddo
    enddo
    call efield3d_core(nmlat,nmlon,nmlev,phim3d,dt0dts,rcos0s, &
       ephi3d,elam3d,emz3d)
    do k=1,nmlev
      do j=1,nmlat
        do i=1,nmlonp1
          ix = ((j-1)*nmlonp1+(i-1))*nmlev+(k-1)+1
          cephi3d(ix)=ephi3d(i,j,k); celam3d(ix)=elam3d(i,j,k)
          cemz3d(ix)=emz3d(i,j,k)
        enddo
      enddo
    enddo
  end subroutine tiegcm_efield3d

end module efield_ref
