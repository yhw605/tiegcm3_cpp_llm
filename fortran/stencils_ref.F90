! stencils_ref.F90 -- Standalone reference implementation of the pdynamo
! stencil assembly chain (for validating the C++ port).
!
! The math is taken line-by-line from stencils/htrpex/cnmmod/edges/divide/stenmd
! in tiegcm/src/pdynamo.F and tiegcm/src/colath.F, removing
! pdynamo_module/cons_module/aurora_module/mpi dependencies: all inputs
! (zigm*_glb, rhs_glb, phihm, ylatm/ylonm, auroral oval parameters, grid
! constants) are injected via bind(C) from C++ into arrays matching the original
! module shapes. Only the **finest-grid** unmodified stencil `cofum` and RHS
! `c0(:,:,10)` are assembled (coarse multigrid `cee` levels are skipped because
! C++ replaces mudpack with a direct solver). Column-major array shapes match the
! original, ensuring numerical equivalence.
!
! Compiled with gfortran -fdefault-real-8 -fdefault-double-8: real is 8 bytes,
! matching C++ double / real(c_double).
module stencils_ref
  use, intrinsic :: iso_c_binding
  implicit none

contains

!-----------------------------------------------------------------------
! colath.F verbatim (non-GAMERA branch), outputs pfrac(nmlonp1,nmlat0).
  subroutine colath_core(ylatm,ylonm,nmlat,nmlonp1,nmlat0, &
       theta0,offc,dskofc,sunlon,rtd,dtr,pfrac)
    implicit none
    integer,intent(in) :: nmlat,nmlonp1,nmlat0
    real,intent(in) :: ylatm(nmlat),ylonm(nmlonp1)
    real,intent(in) :: theta0(2),offc(2),dskofc(2)
    real,intent(in) :: sunlon,rtd,dtr
    real,intent(out) :: pfrac(nmlonp1,nmlat0)
    integer :: i,j
    real :: sinlat,coslat,aslonc,ofdc,cosofc,sinofc,crit1deg,crit(2)
    real,dimension(nmlonp1,nmlat0) :: colatc

    crit1deg = max(15.,0.5*(theta0(1)+theta0(2))*rtd + 5.)
    crit1deg = min(30.,crit1deg)
    crit(1) = crit1deg/rtd
    crit(2) = crit(1) + 15./rtd

    ofdc = sqrt((0.5*(offc(1)+offc(2)))**2 + (0.5*(dskofc(1)+dskofc(2)))**2)
    cosofc = cos(ofdc)
    sinofc = sin(ofdc)
    aslonc = asin(0.5*(dskofc(1)+dskofc(2))/ofdc)

    do j=1,nmlat0
      sinlat = sin(abs(ylatm(j+nmlat0-1)))
      coslat = cos(    ylatm(j+nmlat0-1))
      do i=1,nmlonp1
        colatc(i,j) = cos(ylonm(i)-sunlon+aslonc)
        colatc(i,j) = acos(cosofc*sinlat-sinofc*coslat*colatc(i,j))
      enddo
      do i=1,nmlonp1
        pfrac(i,j) = (colatc(i,j)-crit(1))/(crit(2)-crit(1))
        if (pfrac(i,j) < 0.) pfrac(i,j) = 0.
        if (pfrac(i,j) >= 1.) pfrac(i,j) = 1.
      enddo
    enddo
  end subroutine colath_core

!-----------------------------------------------------------------------
! htrpex verbatim (pdynamo.F:3327-3356), nres_grid=5 -> +/-16 extension.
  subroutine htrpex_ref(coeff,nmlon0,nmlat0,sym,wkarray)
    implicit none
    integer,intent(in) :: nmlon0,nmlat0
    real,intent(in) :: coeff(nmlon0,nmlat0),sym
    real,intent(out) :: wkarray(-16:nmlon0+16,nmlat0)
    integer :: i,j,jj
    do j=1,nmlat0
      jj = nmlat0-j+1
      do i=1,nmlon0
        wkarray(i,j) = sym*coeff(i,jj)
      enddo
    enddo
    do i=1,16
      do j=1,nmlat0
        wkarray(1-i,j) = wkarray(nmlon0-i,j)
        wkarray(nmlon0+i,j) = wkarray(1+i,j)
      enddo
    enddo
  end subroutine htrpex_ref

!-----------------------------------------------------------------------
! cnmmod verbatim (pdynamo.F:3501-3690), finest grid nlon=nmlon0, nlat=nmlat0.
! Accumulates both modified stencil `c` and unmodified stencil `cofum`.
  subroutine cnmmod_ref(nmlon0,nlon,nlat,c,ncoef,wkarray,cofum)
    implicit none
    integer,intent(in) :: nmlon0,nlon,nlat,ncoef
    real,intent(in) :: wkarray(-16:nmlon0+16,*)
    real,intent(inout) :: c(nlon,nlat,*),cofum(nmlon0,nlat,9)
    integer :: i,j,nint,i0,j0
    real :: wk(nlon,3)

    nint = (nmlon0-1)/(nlon-1)
    i0 = 1-nint
    j0 = 1-nint

    if (ncoef==1) then
      do j = 1,nlat-1
        do i = 1,nlon
          c(i,j,1) = c(i,j,1)+.5*(wkarray(i0+i*nint,j0+j*nint)+ &
              wkarray(i0+(i+1)*nint,j0+j*nint))
          c(i,j,5) = c(i,j,5)+.5*(wkarray(i0+i*nint,j0+j*nint)+ &
              wkarray(i0+(i-1)*nint,j0+j*nint))
          c(i,j,9) = c(i,j,9)-.5*(wkarray(i0+(i+1)*nint,j0+j*nint)+ &
              2.*wkarray(i0+i*nint,j0+j*nint)+ &
              wkarray(i0+(i-1)*nint,j0+j*nint))
          cofum(i,j,1) = cofum(i,j,1)+.5*(wkarray(i0+i*nint,j0+j*nint) &
              +wkarray(i0+(i+1)*nint,j0+j*nint))
          cofum(i,j,5) = cofum(i,j,5)+.5*(wkarray(i0+i*nint,j0+j*nint) &
              +wkarray(i0+(i-1)*nint,j0+j*nint))
          cofum(i,j,9) = cofum(i,j,9)- &
              .5*(wkarray(i0+(i+1)*nint,j0+j*nint)+ &
               2.*wkarray(i0+i*nint,j0+j*nint)+ &
              wkarray(i0+(i-1)*nint,j0+j*nint))
        enddo
      enddo

    elseif (ncoef==2) then
      do j = 2,nlat-1
        do i = 1,nlon
          c(i,j,2) = c(i,j,2)+.5*(wkarray(i0+i*nint,j0+j*nint)+ &
              wkarray(i0+(i+1)*nint,j0+j*nint))
          c(i,j,4) = c(i,j,4)-.5*(wkarray(i0+i*nint,j0+j*nint)+ &
              wkarray(i0+(i-1)*nint,j0+j*nint))
          c(i,j,6) = c(i,j,6)+.5*(wkarray(i0+i*nint,j0+j*nint)+ &
              wkarray(i0+(i-1)*nint,j0+j*nint))
          c(i,j,8) = c(i,j,8)-.5*(wkarray(i0+i*nint,j0+j*nint)+ &
              wkarray(i0+(i+1)*nint,j0+j*nint))
          wk(i,1) = .5*(wkarray(i0+(i+1)*nint,j0+j*nint)- &
              wkarray(i0+(i-1)*nint,j0+j*nint))
          cofum(i,j,2) = c(i,j,2)
          cofum(i,j,4) = c(i,j,4)
          cofum(i,j,6) = c(i,j,6)
          cofum(i,j,8) = c(i,j,8)
          cofum(i,j,3) = cofum(i,j,3)+wk(i,1)
          cofum(i,j,7) = cofum(i,j,7)-wk(i,1)
          wk(i,2) = (c(i,j,3)+wk(i,1))*(c(i,j,7)-wk(i,1))
          wk(i,3) = sign(wk(i,1),c(i,j,3)+c(i,j,7))
          if (wk(i,2) >= 0.) wk(i,3) = 0.
          c(i,j,3) = c(i,j,3)+wk(i,1)+wk(i,3)
          c(i,j,7) = c(i,j,7)-wk(i,1)+wk(i,3)
          c(i,j,9) = c(i,j,9)-2.*wk(i,3)
        enddo
      enddo

    elseif (ncoef==3) then
      do j = 2,nlat-1
        do i = 1,nlon
          c(i,j,2) = c(i,j,2)+.5*(wkarray(i0+i*nint,j0+j*nint)+ &
              wkarray(i0+i*nint,j0+(j+1)*nint))
          c(i,j,4) = c(i,j,4)-.5*(wkarray(i0+i*nint,j0+j*nint)+ &
              wkarray(i0+i*nint,j0+(j+1)*nint))
          c(i,j,6) = c(i,j,6)+.5*(wkarray(i0+i*nint,j0+j*nint)+ &
              wkarray(i0+i*nint,j0+(j-1)*nint))
          c(i,j,8) = c(i,j,8)-.5*(wkarray(i0+i*nint,j0+j*nint)+ &
              wkarray(i0+i*nint,j0+(j-1)*nint))
          wk(i,1) = .5*(wkarray(i0+i*nint,j0+(j+1)*nint)- &
              wkarray(i0+i*nint,j0+(j-1)*nint))
          cofum(i,j,2) = c(i,j,2)
          cofum(i,j,4) = c(i,j,4)
          cofum(i,j,6) = c(i,j,6)
          cofum(i,j,8) = c(i,j,8)
          cofum(i,j,1) = cofum(i,j,1)+wk(i,1)
          cofum(i,j,5) = cofum(i,j,5)-wk(i,1)
          wk(i,2) = (c(i,j,1)+wk(i,1))*(c(i,j,5)-wk(i,1))
          wk(i,3) = sign(wk(i,1),c(i,j,1)+c(i,j,5))
          if (wk(i,2) >= 0.) wk(i,3) = 0.
          c(i,j,1) = c(i,j,1)+wk(i,1)+wk(i,3)
          c(i,j,5) = c(i,j,5)-wk(i,1)+wk(i,3)
          c(i,j,9) = c(i,j,9)-2.*wk(i,3)
        enddo
      enddo
! Low latitude boundary condition:
      j = 1
      do i=1,nlon
        c(i,j,2) = c(i,j,2)+.5*(wkarray(i0+i*nint,j0+j*nint)+ &
            wkarray(i0+i*nint,j0+(j+1)*nint))
        c(i,j,4) = c(i,j,4)-.5*(wkarray(i0+i*nint,j0+j*nint)+ &
            wkarray(i0+i*nint,j0+(j+1)*nint))
        wk(i,1) = .5*(wkarray(i0+i*nint,j0+j*nint)+ &
            wkarray(i0+i*nint,j0+(j+1)*nint))
        cofum(i,j,2) = c(i,j,2)
        cofum(i,j,4) = c(i,j,4)
        cofum(i,j,1) = cofum(i,j,1)+wk(i,1)
        cofum(i,j,5) = cofum(i,j,5)-wk(i,1)
        wk(i,2) = (c(i,j,1)+wk(i,1))*(c(i,j,5)-wk(i,1))
        wk(i,3) = sign(wk(i,1),c(i,j,1)+c(i,j,5))
        if (wk(i,2) >= 0.) wk(i,3) = 0.
        c(i,j,1) = c(i,j,1)+wk(i,1)+wk(i,3)
        c(i,j,5) = c(i,j,5)-wk(i,1)+wk(i,3)
        c(i,j,9) = c(i,j,9)-2.*wk(i,3)
      enddo

    elseif (ncoef==4) then
      do j = 2,nlat-1
        do i = 1,nlon
          c(i,j,3) = c(i,j,3)+.5*(wkarray(i0+i*nint,j0+j*nint) &
              +wkarray(i0+i*nint,j0+(j+1)*nint))
          c(i,j,7) = c(i,j,7)+.5*(wkarray(i0+i*nint,j0+j*nint) &
              +wkarray(i0+i*nint,j0+(j-1)*nint))
          c(i,j,9) = c(i,j,9)-.5*(wkarray(i0+i*nint,j0+(j-1)*nint) &
              +2.*wkarray(i0+i*nint,j0+j*nint) &
              +wkarray(i0+i*nint,j0+(j+1)*nint))
          cofum(i,j,3) = cofum(i,j,3)+.5*(wkarray(i0+i*nint,j0+j*nint) &
              +wkarray(i0+i*nint,j0+(j+1)*nint))
          cofum(i,j,7) = cofum(i,j,7)+.5*(wkarray(i0+i*nint,j0+j*nint) &
              +wkarray(i0+i*nint,j0+(j-1)*nint))
          cofum(i,j,9) = cofum(i,j,9)-.5*(wkarray(i0+i*nint,j0+(j-1)* &
              nint)+2.*wkarray(i0+i*nint,j0+j*nint)+ &
              wkarray(i0+i*nint,j0+(j+1)*nint))
        enddo
      enddo
! Low latitude boundary condition:
      j = 1
      do i=1,nlon
        c(i,j,3) = c(i,j,3)+.5*(wkarray(i0+i*nint,j0+j*nint) &
            +wkarray(i0+i*nint,j0+(j+1)*nint))
        c(i,j,9) = c(i,j,9)-.5*(wkarray(i0+i*nint,j0+j*nint)+ &
                              wkarray(i0+i*nint,j0+(j+1)*nint))
        cofum(i,j,3) = cofum(i,j,3)+.5*(wkarray(i0+i*nint,j0+j*nint)+ &
                              wkarray(i0+i*nint,j0+(j+1)*nint))
        cofum(i,j,9) = cofum(i,j,9)-.5*(wkarray(i0+i*nint,j0+j*nint)+ &
                              wkarray(i0+i*nint,j0+(j+1)*nint))
      enddo
    endif
  end subroutine cnmmod_ref

!-----------------------------------------------------------------------
! edges verbatim (pdynamo.F:3712-3731).
  subroutine edges_ref(c,nlon,nlat)
    implicit none
    integer,intent(in) :: nlon,nlat
    real,intent(out) :: c(nlon,nlat,*)
    integer :: n,i
    do n=1,8
      do i=1,nlon
        c(i,nlat,n) = 0.
      enddo
    enddo
    do i=1,nlon
      c(i,nlat,9) = 1.
    enddo
  end subroutine edges_ref

!-----------------------------------------------------------------------
! divide verbatim (pdynamo.F:3733-3763).
  subroutine divide_ref(c,nlon,nlat,nlon0,cs)
    implicit none
    integer,intent(in) :: nlon,nlat,nlon0
    real,intent(in) :: cs(*)
    real,intent(out) :: c(nlon,nlat,*)
    integer :: nint,j0,n,j,i
    nint = (nlon0-1)/(nlon-1)
    j0 = 1-nint
    do n = 1,9
      do j = 1,nlat-1
        do i = 1,nlon
          c(i,j,n) = c(i,j,n)/(cs(j0+j*nint)*nint**2)
        enddo
      enddo
    enddo
  end subroutine divide_ref

!-----------------------------------------------------------------------
! stenmd verbatim (pdynamo.F:3765-3832), nint=1 (finest grid).
  subroutine stenmd_ref(inlon,inlat,c,cofum,phihm,pfrac,nmlon0,dlatm,dtr)
    implicit none
    integer,intent(in) :: inlon,inlat,nmlon0
    real,intent(in) :: dlatm,dtr
    real,intent(inout) :: c(inlon,inlat,*)
    real,intent(inout) :: cofum(nmlon0,inlat,9)
    real,intent(in) :: phihm(nmlon0,inlat),pfrac(nmlon0,inlat)
    integer :: nint,i0,j0,i,j,n,jj

    nint = (nmlon0-1)/(inlon-1)
    i0 = 1-nint
    j0 = 1-nint

    if (nint==1) then
      do j=1,inlat
        do i=1,inlon
          c(i,j,10) = pfrac(i,j)*c(i,j,10)+(1.-pfrac(i,j))*c(i,j,9)* &
              (dlatm/(10.*dtr))**2*phihm(i,j)
        enddo
      enddo
    endif

    if (nint==1) then
      do j=1,inlat
        jj = j0+j*nint
        do n = 1,8
          do i = 1,inlon
            c(i,j,n) = c(i,j,n)*pfrac(i0+i*nint,jj)
            cofum(i,j,n) = cofum(i,j,n)*pfrac(i0+i*nint,jj)
          enddo
        enddo
        do i = 1,inlon
          c(i,j,9) = c(i,j,9)*pfrac(i0+i*nint,jj)+ &
              (1.-pfrac(i0+i*nint,jj))*c(i,j,9)* &
              (dlatm*float(nint)/(10.*dtr))**2
          cofum(i,j,9) =cofum(i,j,9)*pfrac(i0+i*nint,jj)+ &
              (1.-pfrac(i0+i*nint,jj))*cofum(i,j,9)* &
              (dlatm*float(nint)/(10.*dtr))**2
        enddo
      enddo
    endif
  end subroutine stenmd_ref

!-----------------------------------------------------------------------
! Main body of stencils (finest-grid portion) verbatim (pdynamo.F:2999-3240, without multigrid cee).
  subroutine stencils_core(zigm11_glb,zigm22_glb,zigmc_glb,zigm2_glb,rhs_glb, &
       phihm_glb,pfrac,nmlonp1,nmlat,nmlon0,nmlat0,nmlath,dlatm,dlonm,dtr, &
       pi_dyn,cofum,c0rhs)
    implicit none
    integer,intent(in) :: nmlonp1,nmlat,nmlon0,nmlat0,nmlath
    real,intent(in) :: dlatm,dlonm,dtr,pi_dyn
    real,intent(inout) :: zigm11_glb(nmlonp1,nmlat),zigm22_glb(nmlonp1,nmlat), &
       zigmc_glb(nmlonp1,nmlat),zigm2_glb(nmlonp1,nmlat)
    real,intent(in) :: rhs_glb(nmlonp1,nmlat)
    real,intent(in) :: phihm_glb(nmlonp1,nmlat)
    real,intent(in) :: pfrac(nmlonp1,nmlat0)
    real,intent(out) :: cofum(nmlon0,nmlat0,9),c0rhs(nmlon0,nmlat0)
! Locals:
    integer :: i,j,jj,jjj,j0,n
    real :: sym
    real :: cs(nmlat0)
    real :: c0(nmlon0,nmlat0,10)
    real :: wkarray(-16:nmlon0+16,nmlat0)
    real :: zslice(nmlon0,nmlat0)
    real :: phihm_sl(nmlon0,nmlat0)

    do j=1,nmlat0
      cs(j) = cos(pi_dyn/2.-(nmlat0-j)*dlatm)
    enddo

    j0 = nmlat0-nmlath
    do j=1,nmlath
      jj = nmlath+j-1
      jjj = nmlath-j+1
      do i=1,nmlonp1
        zigmc_glb(i,jj)   = (zigmc_glb(i,jj) +zigm2_glb(i,jj))/ &
            (4.*dlatm*dlonm)
        zigm2_glb(i,jj)   = zigmc_glb(i,jj)-2.*zigm2_glb(i,jj)/ &
            (4.*dlatm*dlonm)
        zigm22_glb(i,jj)  = zigm22_glb(i,jj)*cs(j0+j)/dlatm**2
        zigmc_glb(i,jjj)  = -zigmc_glb(i,jj)
        zigm2_glb(i,jjj)  = -zigm2_glb(i,jj)
        zigm22_glb(i,jjj) = zigm22_glb(i,jj)
      enddo
      if (j /= nmlath) then
        do i = 1,nmlonp1
          zigm11_glb(i,jj)  = zigm11_glb(i,jj)/(cs(j0+j)*dlonm**2)
          zigm11_glb(i,jjj) = zigm11_glb(i,jj)
        enddo
      endif
    enddo

    do i = 1,nmlonp1
      zigm11_glb(i,1) = 0.0
      zigm11_glb(i,nmlat) = 0.0
    enddo

    c0 = 0.
    cofum = 0.

! ncoef=1: zigm11 (sym=1)
    sym = 1.
    zslice(1:nmlon0,1:nmlat0) = zigm11_glb(1:nmlon0,1:nmlat0)
    call htrpex_ref(zslice,nmlon0,nmlat0,sym,wkarray)
    call cnmmod_ref(nmlon0,nmlon0,nmlat0,c0,1,wkarray,cofum)
! ncoef=4: zigm22 (sym=1)
    sym = 1.
    zslice(1:nmlon0,1:nmlat0) = zigm22_glb(1:nmlon0,1:nmlat0)
    call htrpex_ref(zslice,nmlon0,nmlat0,sym,wkarray)
    call cnmmod_ref(nmlon0,nmlon0,nmlat0,c0,4,wkarray,cofum)
! ncoef=2: zigmc (sym=-1)
    sym = -1.
    zslice(1:nmlon0,1:nmlat0) = zigmc_glb(1:nmlon0,1:nmlat0)
    call htrpex_ref(zslice,nmlon0,nmlat0,sym,wkarray)
    call cnmmod_ref(nmlon0,nmlon0,nmlat0,c0,2,wkarray,cofum)
! ncoef=3: zigm2 (sym=-1)
    sym = -1.
    zslice(1:nmlon0,1:nmlat0) = zigm2_glb(1:nmlon0,1:nmlat0)
    call htrpex_ref(zslice,nmlon0,nmlat0,sym,wkarray)
    call cnmmod_ref(nmlon0,nmlon0,nmlat0,c0,3,wkarray,cofum)

! RHS (stencils:3106-3112)
    do j = 1,nmlat0
      jj = nmlath-nmlat0+j
      do i = 1,nmlon0
        c0(i,j,10) = rhs_glb(i,jj)
      enddo
    enddo
    c0(nmlonp1,1,10) = c0(1,1,10)

    call edges_ref(c0,nmlon0,nmlat0)
    call edges_ref(cofum,nmlon0,nmlat0)

    call divide_ref(c0,nmlon0,nmlat0,nmlon0,cs)
    call divide_ref(cofum,nmlon0,nmlat0,nmlon0,cs)

    do i=1,nmlon0
      c0(i,nmlat0,10) = 1.
    enddo

! phihm(1,nmlat0) sequential association -> rows nmlat0..nmlat (equator -> north pole)
    do j=1,nmlat0
      do i=1,nmlon0
        phihm_sl(i,j) = phihm_glb(i,nmlat0-1+j)
      enddo
    enddo

    call stenmd_ref(nmlon0,nmlat0,c0,cofum,phihm_sl,pfrac,nmlon0,dlatm,dtr)

    do j=1,nmlat0
      do i=1,nmlon0
        c0rhs(i,j) = c0(i,j,10)
      enddo
    enddo
  end subroutine stencils_core

!-----------------------------------------------------------------------
! bind(C) wrapper: transposes flat buffers (C++ row-major) <-> column-major Fortran arrays.
  subroutine tiegcm_stencils_colath(cylatm,cylonm,cnmlat,cnmlonp1,cnmlat0, &
       ctheta0,coffc,cdskofc,csunlon,crtd,cdtr,cpfrac) bind(C)
    integer(c_int),value,intent(in) :: cnmlat,cnmlonp1,cnmlat0
    real(c_double),intent(in) :: cylatm(cnmlat),cylonm(cnmlonp1)
    real(c_double),intent(in) :: ctheta0(2),coffc(2),cdskofc(2)
    real(c_double),value,intent(in) :: csunlon,crtd,cdtr
    real(c_double),intent(out) :: cpfrac(*)   ! row-major [(j-1)*cnmlonp1+(i-1)]
    real :: ylatm(cnmlat),ylonm(cnmlonp1),theta0(2),offc(2),dskofc(2)
    real :: pfrac(cnmlonp1,cnmlat0)
    integer :: i,j
    ylatm = cylatm
    ylonm = cylonm
    theta0 = ctheta0
    offc = coffc
    dskofc = cdskofc
    call colath_core(ylatm,ylonm,cnmlat,cnmlonp1,cnmlat0, &
       theta0,offc,dskofc,csunlon,crtd,cdtr,pfrac)
    do j=1,cnmlat0
      do i=1,cnmlonp1
        cpfrac((j-1)*cnmlonp1 + (i-1) + 1) = pfrac(i,j)
      enddo
    enddo
  end subroutine tiegcm_stencils_colath

  subroutine tiegcm_stencils_assemble(czigm11,czigm22,czigmc,czigm2,crhs, &
       cphihm,cpfrac,cnmlonp1,cnmlat,cnmlon0,cnmlat0,cnmlath, &
       cdlatm,cdlonm,cdtr,pi_dyn,ccofum,cc0rhs) bind(C)
    integer(c_int),value,intent(in) :: cnmlonp1,cnmlat,cnmlon0,cnmlat0,cnmlath
    real(c_double),intent(in) :: czigm11(*),czigm22(*),czigmc(*),czigm2(*), &
       crhs(*),cphihm(*),cpfrac(*)   ! all row-major [(jj-1)*cnmlonp1+(i-1)]
    real(c_double),value,intent(in) :: cdlatm,cdlonm,cdtr,pi_dyn
    real(c_double),intent(out) :: ccofum(*),cc0rhs(*)  ! row-major
    real :: z11(cnmlonp1,cnmlat),z22(cnmlonp1,cnmlat),zc(cnmlonp1,cnmlat), &
       z2(cnmlonp1,cnmlat),rhs(cnmlonp1,cnmlat),phihm(cnmlonp1,cnmlat)
    real :: pfrac(cnmlonp1,cnmlat0)
    real :: cofum(cnmlon0,cnmlat0,9),c0rhs(cnmlon0,cnmlat0)
    integer :: i,j,n,ix
    do j=1,cnmlat
      do i=1,cnmlonp1
        ix = (j-1)*cnmlonp1 + (i-1) + 1
        z11(i,j)  = czigm11(ix)
        z22(i,j)  = czigm22(ix)
        zc(i,j)   = czigmc(ix)
        z2(i,j)   = czigm2(ix)
        rhs(i,j)  = crhs(ix)
        phihm(i,j)= cphihm(ix)
      enddo
    enddo
    do j=1,cnmlat0
      do i=1,cnmlonp1
        pfrac(i,j) = cpfrac((j-1)*cnmlonp1 + (i-1) + 1)
      enddo
    enddo
    call stencils_core(z11,z22,zc,z2,rhs,phihm,pfrac,cnmlonp1,cnmlat, &
       cnmlon0,cnmlat0,cnmlath,cdlatm,cdlonm,cdtr,pi_dyn,cofum,c0rhs)
    do j=1,cnmlat0
      do i=1,cnmlon0
        do n=1,9
          ccofum(((j-1)*cnmlon0 + (i-1))*9 + (n-1) + 1) = cofum(i,j,n)
        enddo
        cc0rhs((j-1)*cnmlon0 + (i-1) + 1) = c0rhs(i,j)
      enddo
    enddo
  end subroutine tiegcm_stencils_assemble

end module stencils_ref
