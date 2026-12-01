! pthreed_ref.F90 -- self-contained reference implementation of pdynamo `pthreed`
! (field-line vertical interpolation) for validating the C++ port.
!
! Faithful serial/global copy of pthreed (pdynamo.F:1990-2529) with only these
! substitutions:
!   1) Strip module/MPI/ESMF dependencies; inject inputs via bind(C) into
!      same-shaped arrays;
!   2) Serialize: mp_mag_jslot (cross-subdomain latitude lookup) reduces to direct
!      indexing on global arrays (jslot in [1,nmlat-1], jslot+1 in [2,nmlat]
!      always in bounds); mp_magpoles/mp_mag_halos/mp_mag_periodic_f2d reduce to
!      direct pole/periodic lookups;
!   3) Reuse efield2d_core from efield_ref for the 2D electric field (same 8i-5
!      reference);
!   4) Build table(:,2) internally via the 7-iteration Newton loop from
!      cons.F:488-515 and export it for comparison.
! Original level indices mlev0..mlev1 are shifted to 1..nmlev (mlev0 reference
! bottom -> k=1).
!
! gfortran -fdefault-real-8 -fdefault-double-8: real is 8 bytes, same kind as
! real(c_double).
module pthreed_ref
  use, intrinsic :: iso_c_binding
  use efield_ref, only: efield2d_core
  implicit none

contains

!-----------------------------------------------------------------------
! table(:,2) from consdyn (cons.F:488-515). pi=4*atan(1) (consdyn convention).
  subroutine build_table(table2)
    implicit none
    real,intent(out) :: table2(91)
    real :: t1(91),tanT(91),pi,dtheta,r0,r1,alfa,x,t,t2,g,D
    integer :: i,n
    r0 = 6.37122e8+9.0e6
    r1 = 1.06e7
    alfa = 1.668
    pi = 4.*atan(1.)
    dtheta = pi/(2.*90.)
    t1(1) = 0.
    table2(1) = 0.
    do i=2,91
      t1(i) = t1(i-1)+dtheta
    enddo
    do i=2,90
      tanT(i) = tan(t1(i))
      table2(i) = t1(i)
    enddo
    table2(91) = t1(91)
    do n=1,7
      do i=2,90
        x = table2(i)
        t = tan(x)
        t2 = t*t
        g = sqrt(r1/r0*t+t**(2.*(1.+alfa))/(1.+t2)**alfa)
        D = r1/r0*(1.+t2)+2.*t**(2.*alfa+1.)*(1.+alfa+t2)/(1.+t2)**alfa
        table2(i) = x-(g-tanT(i))*2.*g/D
      enddo
    enddo
  end subroutine build_table

!-----------------------------------------------------------------------
! Serial body of pthreed.
  subroutine pthreed_core(nmlat,nmlon,nmlev,re,r0,phim2d,zpotm3d,ylatm, &
       dt0dts,dt1dts,rcos0s, phim3d,ed13d,ed23d,ephi3d,elam3d,emz3d, &
       ed1,ed2,ephi,elam, table2out)
    implicit none
    integer,intent(in) :: nmlat,nmlon,nmlev
    real,intent(in) :: re,r0
    real,intent(in) :: phim2d(nmlon+1,nmlat),zpotm3d(nmlon+1,nmlat,nmlev)
    real,intent(in) :: ylatm(nmlat),dt0dts(nmlat),dt1dts(nmlat),rcos0s(nmlat)
    real,intent(out) :: phim3d(nmlon+1,nmlat,nmlev),ed13d(nmlon+1,nmlat,nmlev), &
       ed23d(nmlon+1,nmlat,nmlev),ephi3d(nmlon+1,nmlat,nmlev), &
       elam3d(nmlon+1,nmlat,nmlev),emz3d(nmlon+1,nmlat,nmlev)
    real,intent(out) :: ed1(nmlon+1,nmlat),ed2(nmlon+1,nmlat), &
       ephi(nmlon+1,nmlat),elam(nmlon+1,nmlat)
    real,intent(out) :: table2out(91)
! Locals:
    integer :: nmlonp1,nmlath,i,j,k,islot,jslot
    real :: pi,dlatm,r0m,sym,cosltm,tanltm,zref,zk,thetam,fac_elam, &
       pslot,qslot,phims,phimn
    real :: table2(91)
    real,parameter :: eps=1.e-10

    nmlonp1 = nmlon+1
    nmlath = (nmlat+1)/2
    pi = 3.14159265358979312
    dlatm = pi/float(nmlat-1)
    r0m = r0*1.e-2

! 1) 2D electric field (reusing 8i-5 reference).
    call efield2d_core(nmlat,nmlon,r0,phim2d,dt0dts,dt1dts,rcos0s, &
       ed1,ed2,ephi,elam)

! table(:,2) (built internally and exported for comparison).
    call build_table(table2)
    table2out = table2

    phim3d=0.; ed13d=0.; ed23d=0.; ephi3d=0.; elam3d=0.; emz3d=0.

! 2) Field-line vertical interpolation (linear in latitude at fixed longitude),
!    j=2..nmlat-1, i=1..nmlon.
    do k=1,nmlev
      do j=2,nmlat-1
        sym = 1.
        if (j < nmlath) sym = -1.
        cosltm = cos(ylatm(j))
        tanltm = tan(ylatm(j))
        do i=1,nmlon
          zref = re+zpotm3d(i,j,1)
          zk   = re+zpotm3d(i,j,k)
          thetam = acos(sqrt(zref/zk)*cosltm*(1.-eps))
          fac_elam = tanltm/tan(thetam*sym)

          pslot = thetam*180./pi+1.
          islot = pslot
          pslot = pslot-float(islot)
          thetam = ((1.-pslot)*table2(islot)+pslot*table2(islot+1))*sym

          qslot = (thetam+pi/2.)/dlatm+1.
          jslot = qslot
          qslot = qslot-float(jslot)

          phim3d(i,j,k) = (1.-qslot)*phim2d(i,jslot)+qslot*phim2d(i,jslot+1)
          ed13d(i,j,k)  = (1.-qslot)*ed1(i,jslot)  +qslot*ed1(i,jslot+1)
          ed23d(i,j,k)  = (1.-qslot)*ed2(i,jslot)  +qslot*ed2(i,jslot+1)
          ephi3d(i,j,k) = (1.-qslot)*ephi(i,jslot) +qslot*ephi(i,jslot+1)
          elam3d(i,j,k) = ((1.-qslot)*elam(i,jslot)+qslot*elam(i,jslot+1))*fac_elam
        enddo
      enddo
    enddo

! 3) Poles: phim3d takes the zonal mean; others take 2D pole values;
!    elam3d is converted from ed2.
    phims = 0.; phimn = 0.
    do i=1,nmlon
      phims = phims+phim2d(i,1)
      phimn = phimn+phim2d(i,nmlat)
    enddo
    phims = phims/float(nmlon)
    phimn = phimn/float(nmlon)
    do k=1,nmlev
      do i=1,nmlon
        phim3d(i,1,k) = phims
        ed13d(i,1,k)  = ed1(i,1)
        ed23d(i,1,k)  = ed2(i,1)
        ephi3d(i,1,k) = ephi(i,1)
        elam3d(i,1,k) = ed2(i,1)*r0m

        phim3d(i,nmlat,k) = phimn
        ed13d(i,nmlat,k)  = ed1(i,nmlat)
        ed23d(i,nmlat,k)  = ed2(i,nmlat)
        ephi3d(i,nmlat,k) = ephi(i,nmlat)
        elam3d(i,nmlat,k) = -ed2(i,nmlat)*r0m
      enddo
    enddo

! 4) emz3d = -(phim3d(k+1)-phim3d(k-1)) for k=2..nmlev-1; copy adjacent level at
!    top/bottom.
    do k=2,nmlev-1
      do j=1,nmlat
        do i=1,nmlon
          emz3d(i,j,k) = -(phim3d(i,j,k+1)-phim3d(i,j,k-1))
        enddo
      enddo
    enddo
    do j=1,nmlat
      do i=1,nmlon
        emz3d(i,j,nmlev) = emz3d(i,j,nmlev-1)
        emz3d(i,j,1)     = emz3d(i,j,2)
      enddo
    enddo

! 5) Longitude periodicity: column nmlonp1 = column 1 (all lats, all levels).
    do k=1,nmlev
      do j=1,nmlat
        phim3d(nmlonp1,j,k) = phim3d(1,j,k)
        ed13d(nmlonp1,j,k)  = ed13d(1,j,k)
        ed23d(nmlonp1,j,k)  = ed23d(1,j,k)
        ephi3d(nmlonp1,j,k) = ephi3d(1,j,k)
        elam3d(nmlonp1,j,k) = elam3d(1,j,k)
        emz3d(nmlonp1,j,k)  = emz3d(1,j,k)
      enddo
    enddo
  end subroutine pthreed_core

!-----------------------------------------------------------------------
! bind(C) wrapper: flat buffer (C++ row-major) <-> column-major transpose.
  subroutine tiegcm_pthreed(cnmlat,cnmlon,cnmlev,cre,cr0,cphim2d,czpotm3d, &
       cylatm,cdt0dts,cdt1dts,crcos0s, cphim3d,ced13d,ced23d,cephid3d, &
       celamd3d,cemz3d, ced1,ced2,cephi,celam, ctable2) bind(C)
    integer(c_int),value,intent(in) :: cnmlat,cnmlon,cnmlev
    real(c_double),value,intent(in) :: cre,cr0
    real(c_double),intent(in) :: cphim2d(*),czpotm3d(*),cylatm(*), &
       cdt0dts(*),cdt1dts(*),crcos0s(*)
    real(c_double),intent(out) :: cphim3d(*),ced13d(*),ced23d(*),cephid3d(*), &
       celamd3d(*),cemz3d(*), ced1(*),ced2(*),cephi(*),celam(*),ctable2(*)
    integer :: nmlat,nmlon,nmlev,nmlonp1,i,j,k,ix
    real :: re,r0
    real :: phim2d(cnmlon+1,cnmlat),zpotm3d(cnmlon+1,cnmlat,cnmlev)
    real :: ylatm(cnmlat),dt0dts(cnmlat),dt1dts(cnmlat),rcos0s(cnmlat)
    real :: phim3d(cnmlon+1,cnmlat,cnmlev),ed13d(cnmlon+1,cnmlat,cnmlev), &
       ed23d(cnmlon+1,cnmlat,cnmlev),ephi3d(cnmlon+1,cnmlat,cnmlev), &
       elam3d(cnmlon+1,cnmlat,cnmlev),emz3d(cnmlon+1,cnmlat,cnmlev)
    real :: ed1(cnmlon+1,cnmlat),ed2(cnmlon+1,cnmlat), &
       ephi(cnmlon+1,cnmlat),elam(cnmlon+1,cnmlat)
    real :: table2(91)

    nmlat=cnmlat; nmlon=cnmlon; nmlev=cnmlev; nmlonp1=cnmlon+1
    re=cre; r0=cr0
    do j=1,nmlat
      ylatm(j)=cylatm(j); dt0dts(j)=cdt0dts(j); dt1dts(j)=cdt1dts(j)
      rcos0s(j)=crcos0s(j)
    enddo
    do j=1,nmlat
      do i=1,nmlonp1
        phim2d(i,j) = cphim2d((j-1)*nmlonp1+(i-1)+1)
      enddo
    enddo
    do k=1,nmlev
      do j=1,nmlat
        do i=1,nmlonp1
          zpotm3d(i,j,k) = czpotm3d(((j-1)*nmlonp1+(i-1))*nmlev+(k-1)+1)
        enddo
      enddo
    enddo

    call pthreed_core(nmlat,nmlon,nmlev,re,r0,phim2d,zpotm3d,ylatm, &
       dt0dts,dt1dts,rcos0s, phim3d,ed13d,ed23d,ephi3d,elam3d,emz3d, &
       ed1,ed2,ephi,elam, table2)

    do k=1,nmlev
      do j=1,nmlat
        do i=1,nmlonp1
          ix = ((j-1)*nmlonp1+(i-1))*nmlev+(k-1)+1
          cphim3d(ix)=phim3d(i,j,k); ced13d(ix)=ed13d(i,j,k)
          ced23d(ix)=ed23d(i,j,k);   cephid3d(ix)=ephi3d(i,j,k)
          celamd3d(ix)=elam3d(i,j,k); cemz3d(ix)=emz3d(i,j,k)
        enddo
      enddo
    enddo
    do j=1,nmlat
      do i=1,nmlonp1
        ix = (j-1)*nmlonp1+(i-1)+1
        ced1(ix)=ed1(i,j); ced2(ix)=ed2(i,j)
        cephi(ix)=ephi(i,j); celam(ix)=elam(i,j)
      enddo
    enddo
    do i=1,91
      ctable2(i)=table2(i)
    enddo
  end subroutine tiegcm_pthreed

end module pthreed_ref
