! efield_ref.F90 -- self-contained reference implementation of pdynamo electric-field differentiation kernels (verifies C++ port).
!
! Line-by-line copy of pthreed 2D electric field (pdynamo.F:2056-2196) and pefield 3D electric field
! (pdynamo.F:2565-2673), with only two substitutions:
!   1) Remove module/MPI dependencies; inputs are injected via bind(C) into matching-shape arrays;
!   2) Serialize: mp_mag_halos/mp_magpole_2d/mp_magpole_3d/mp_magpoles/mp_mageq_jpm3
!      reduce on global arrays to direct indexing + periodic/cross-pole reads (explicit halo fill below).
! ESMF mag2geo_3d and ex/ey/ez geographic outputs belong to external coupling and do not enter the potential solve, so they are omitted.
! Level indices originally mlev0..mlev1 are shifted to 1..nmlev here (pure index shift, math unchanged).
!
! gfortran -fdefault-real-8 -fdefault-double-8: real is 8 bytes, same kind as real(c_double).
module efield_ref
  use, intrinsic :: iso_c_binding
  implicit none

contains

!-----------------------------------------------------------------------
! Serial body of pthreed 2D electric field.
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

! Halo fill: periodic in longitude, clamped in latitude (polar rows overwritten by pole block below).
    ph(1:nmlonp1,1:nmlat) = phim2d
    ph(0,1:nmlat) = phim2d(nmlon,:)
    ph(nmlonp1+1,1:nmlat) = phim2d(2,:)
    ph(:,0) = ph(:,1)
    ph(:,nmlat+1) = ph(:,nmlat)

    ed1=0.; ed2=0.; ephi=0.; elam=0.

! ed1 / ephi (zonal), j=2..nmlat-1:
    do j=2,nmlat-1
      csth0 = cos(-pi/2.+(j-1)*dlatm)
      do i=1,nmlonp1
        ed1(i,j) = -(ph(i+1,j)-ph(i-1,j))/(2.*dlonm*csth0)*rcos0s(j)/r0m
        ephi(i,j) = ed1(i,j)*r0m
      enddo
    enddo
! ed2 / elam (meridional), Southern Hemisphere j<nmlath:
    do j=1,nmlath-1
      do i=1,nmlonp1
        dphi = ph(i,j+1)-ph(i,j-1)
        ed2(i,j) = -dphi/(2.*dlatm)*dt1dts(j)/r0m
        elam(i,j) = -dphi/(2.*dlatm)*dt0dts(j)
      enddo
    enddo
! Northern Hemisphere j>nmlath (ed2 sign flip):
    do j=nmlath+1,nmlat
      do i=1,nmlonp1
        dphi = ph(i,j+1)-ph(i,j-1)
        ed2(i,j) = dphi/(2.*dlatm)*dt1dts(j)/r0m
        elam(i,j) = -dphi/(2.*dlatm)*dt0dts(j)
      enddo
    enddo
! 4-neighbor polar average (fpole takes ed1/ed2/ephi/elam at j=2 / nmlat-1):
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
      ! South pole (band 1 -> j=1)
      ed1(i,1) =.25*(fpole(i,1,1)-fpole(ip2,1,1)+fpole(ip1,1,2)-fpole(ip3,1,2))
      ed2(i,1) =.25*(fpole(i,1,2)-fpole(ip2,1,2)-fpole(ip1,1,1)+fpole(ip3,1,1))
      ephi(i,1)=.25*(fpole(i,1,3)-fpole(ip2,1,3)+fpole(ip1,1,4)-fpole(ip3,1,4))
      elam(i,1)=.25*(fpole(i,1,4)-fpole(ip2,1,4)-fpole(ip1,1,3)+fpole(ip3,1,3))
      ! North pole (band 3 -> j=nmlat)
      ed1(i,nmlat) =.25*(fpole(i,3,1)-fpole(ip2,3,1)+fpole(ip1,3,2)-fpole(ip3,3,2))
      ed2(i,nmlat) =.25*(fpole(i,3,2)-fpole(ip2,3,2)-fpole(ip1,3,1)+fpole(ip3,3,1))
      ephi(i,nmlat)=.25*(fpole(i,3,3)-fpole(ip2,3,3)+fpole(ip1,3,4)-fpole(ip3,3,4))
      elam(i,nmlat)=.25*(fpole(i,3,4)-fpole(ip2,3,4)-fpole(ip1,3,3)+fpole(ip3,3,3))
    enddo
! Equatorial second-order derivative (feq_jpm3 = phim2d at eq-3..eq+3, periodic column):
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
! Serial body of pefield 3D electric field.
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

! Halo fill: interior + periodic longitude + cross-pole latitude halos at both poles.
    phi3d(1:nmlonp1,1:nmlat,:) = phim3d
    phi3d(0,1:nmlat,:) = phim3d(nmlon,:,:)
    phi3d(nmlonp1+1,1:nmlat,:) = phim3d(2,:,:)
    do i=1,nmlonp1
      ii = 1+mod(i-1+nmlon/2,nmlon)
      phi3d(i,0,:) = phim3d(ii,2,:)
      phi3d(i,nmlat+1,:) = phim3d(ii,nmlat-1,:)
    enddo

    ephi3d=0.; elam3d=0.; emz3d=0.

! elam3d (meridional), all j:
    do k=1,nmlev
      do j=1,nmlat
        do i=1,nmlonp1
          elam3d(i,j,k) = -(phi3d(i,j+1,k)-phi3d(i,j-1,k))/(2.*dlatm)*dt0dts(j)
        enddo
      enddo
    enddo
! ephi3d (zonal), j=2..nmlat-1:
    do j=2,nmlat-1
      csth0 = cos(-pi/2.+(j-1)*dlatm)
      do k=1,nmlev
        do i=1,nmlonp1
          ephi3d(i,j,k) = -(phi3d(i+1,j,k)-phi3d(i-1,j,k))/ &
              (2.*dlonm*csth0)*rcos0s(j)
        enddo
      enddo
    enddo
! ephi3d poles (cross-longitude reads from elam3d polar values):
    do k=1,nmlev
      do i=1,nmlonp1
        is  = 1+mod(i-1+nmlon/4,nmlon)
        ino = 1+mod(i-1+(3*nmlon)/4,nmlon)
        ephi3d(i,1,k) = elam3d(is,1,k)
        ephi3d(i,nmlat,k) = elam3d(ino,nmlat,k)
      enddo
    enddo
! emz3d (vertical), k=2..nmlev-1:
    do k=2,nmlev-1
      do j=1,nmlat
        do i=1,nmlonp1
          emz3d(i,j,k) = -(phim3d(i,j,k+1)-phim3d(i,j,k-1))
        enddo
      enddo
    enddo
  end subroutine efield3d_core

!-----------------------------------------------------------------------
! bind(C) wrappers: flat buffer (C++ row-major) <-> column-major transpose.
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
