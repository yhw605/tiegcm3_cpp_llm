! wei05sc_ref.F90 — Self-contained reference implementation of the Weimer 2005
! core (used to validate the C++ port).
!
! The mathematical routines are taken line-by-line from tiegcm/src/wei05sc.F
! (the contains section of module wei05sc), with dependencies on
! params_module/mpi_module/hist_module/nchist_module removed: instead of reading
! coefficients from NetCDF, C++ injects already-read raw bytes via bind(C) init
! into Fortran arrays with the same shapes as the original module. The
! column-major + file row-major mapping matches nf_get_var_double exactly, so
! this reference is numerically equivalent to the original wei05sc.
!
! Compile with gfortran -fdefault-real-8 -fdefault-double-8: real is 8 bytes,
! matching the C++ double / real(c_double) kind for direct interoperability.
module wei05sc_ref
  use, intrinsic :: iso_c_binding
  implicit none

  integer, parameter :: na=6, nb=7, nex=2, n1_scha=19, n2_scha=7, n3_scha=68, &
                        csize=28, n_schfits=15
  integer :: maxk_scha, maxm_scha, maxl_pot, maxm_pot
  real :: bndya(na), bndyb(nb), ex_bndy(nex), ex_epot(nex), ex_bpot(nex)
  real :: th0s(n3_scha), allnkm(n1_scha,n2_scha,n3_scha)
  integer :: ab(csize), ls(csize), ms(csize)
  real :: bpot_schfits(n_schfits,csize), epot_schfits(n_schfits,csize)

  real :: rad2deg, deg2rad
  real :: bndyfitr
  real :: esphc(csize), bsphc(csize)
  real :: tmat(3,3), ttmat(3,3)
  integer, parameter :: mxtablesize=500
  real :: plmtable(mxtablesize,csize), colattable(mxtablesize)
  real :: nlms(csize)

contains
!-----------------------------------------------------------------------
      subroutine setmodel(angle,bt,tilt,swvel,swden,model)
      implicit none
      real,intent(in) :: angle,bt,tilt,swvel,swden
      character(len=*),intent(in) :: model
      integer :: i,j
      real :: pi,stilt,stilt2,sw,swp,swe,c0,rang,cosa,sina,cos2a,sin2a
      real :: a(n_schfits)

      pi = 4.*atan(1.)
      rad2deg = 180./pi
      deg2rad = pi/180.
      call setboundary(angle,bt,tilt,swvel,swden)
      stilt = sin(tilt*deg2rad)
      stilt2 = stilt**2
      sw = bt*swvel/1000.
      if (trim(model) == 'epot') then
        swe = (1.-exp(-sw*ex_epot(2)))*sw**ex_epot(1)
      else
        swe = (1.-exp(-sw*ex_bpot(2)))*sw**ex_bpot(1)
      endif
      c0 = 1.
      swp = swvel**2 * swden*1.6726e-6
      rang = angle*deg2rad
      cosa = cos(rang)
      sina = sin(rang)
      cos2a = cos(2.*rang)
      sin2a = sin(2.*rang)
      if (bt < 1.) then
        cosa = -1.+bt*(cosa+1.)
        cos2a = 1.+bt*(cos2a-1.)
        sina = bt*sina
        sin2a = bt*sin2a
      endif
      a = (/c0, swe, stilt, stilt2, swp, &
            swe*cosa, stilt*cosa, stilt2*cosa, swp*cosa, &
            swe*sina, stilt*sina, stilt2*sina, swp*sina, &
            swe*cos2a, swe*sin2a/)
      if (trim(model) == 'epot') then
        esphc(:) = 0.
        do j=1,csize
          do i=1,n_schfits
            esphc(j) = esphc(j)+epot_schfits(i,j)*a(i)
          enddo
        enddo
      else
        bsphc(:) = 0.
        do j=1,csize
          do i=1,n_schfits
            bsphc(j) = bsphc(j)+bpot_schfits(i,j)*a(i)
          enddo
        enddo
      endif
      end subroutine setmodel
!-----------------------------------------------------------------------
      subroutine setboundary(angle,bt,tilt,swvel,swden)
      implicit none
      real,intent(in) :: angle,bt,tilt,swvel,swden
      integer :: i
      real :: swp,xc,theta,ct,st,tilt2,cosa,btx,x(na),c(na)

      xc = 4.2
      theta = xc*(deg2rad)
      ct = cos(theta)
      st = sin(theta)
      tmat(1,:) = (/ ct, 0., st/)
      tmat(2,:) = (/ 0., 1., 0./)
      tmat(3,:) = (/-st, 0., ct/)
      ttmat(1,:) = (/ct, 0.,-st/)
      ttmat(2,:) = (/ 0.,1., 0./)
      ttmat(3,:) = (/st, 0., ct/)
      swp = swden*swvel**2*1.6726e-6
      tilt2 = tilt**2
      cosa = cos(angle*deg2rad)
      btx = 1.-exp(-bt*ex_bndy(1))
      if (bt > 1.) then
        btx = btx*bt**ex_bndy(2)
      else
        cosa = 1.+bt*(cosa-1.)
      endif
      x = (/1., cosa, btx, btx*cosa, swvel, swp/)
      c = bndya
      bndyfitr = 0.
      do i=1,na
        bndyfitr = bndyfitr+x(i)*c(i)
      enddo
      end subroutine setboundary
!-----------------------------------------------------------------------
      subroutine epotval(lat,mlt,fill,epot)
      implicit none
      real,intent(in) :: lat,mlt,fill
      real,intent(out) :: epot
      integer :: inside,j,m,skip
      real :: z,phir,plm,colat,nlm
      real :: phim(2),cospm(2),sinpm(2)

      call checkinputs(lat,mlt,inside,phir,colat)
      if (inside == 0) then
        epot = fill
        return
      endif
      phim(1) = phir
      phim(2) = phir*2.
      cospm(:) = cos(phim(:))
      sinpm(:) = sin(phim(:))
      z = 0.
      skip = 0
      do j=1,csize
        if (skip == 1) then
          skip = 0
          cycle
        endif
        m = ms(j)
        if (ab(j)==1) then
          plm = scplm(j,colat,nlm)
          skip = 0
          if (m == 0) then
            z = z+plm*esphc(j)
          else
            z = z+plm*(esphc(j)*cospm(m)+esphc(j+1)*sinpm(m))
            skip = 1
          endif
        endif
      enddo
      epot = z
      end subroutine epotval
!-----------------------------------------------------------------------
      subroutine mpfac(lat,mlt,fill,fac)
      implicit none
      real,intent(in) :: lat,mlt,fill
      real,intent(out) :: fac
      integer :: j,m,inside,skip
      real :: phim(2),cospm(2),sinpm(2),cfactor
      real :: re,z,phir,plm,colat,nlm,pi

      re = 6371.2 + 110.
      call checkinputs(lat,mlt,inside,phir,colat)
      if (inside == 0) then
        fac = fill
        return
      endif
      phim(1) = phir
      phim(2) = phir*2.
      cospm(:) = cos(phim(:))
      sinpm(:) = sin(phim(:))
      z = 0.
      skip = 0
      jloop: do j=1,csize
        if (skip == 1) then
          skip = 0
          cycle
        endif
        if (ls(j) >= 11) exit jloop
        m = ms(j)
        if (ab(j) == 1) then
          plm = scplm(j,colat,nlm)
          plm = plm*(nlm*(nlm+1.))
          if (m==0) then
            z = z-plm*bsphc(j)
          else
            z = z-(plm*(bsphc(j)*cospm(m)+bsphc(j+1)*sinpm(m)))
            skip = 1
          endif
        endif
      enddo jloop
      pi = 4.*atan(1.)
      cfactor = -1.e5/(4.*pi*re**2)
      z = z*cfactor
      fac = z
      end subroutine mpfac
!-----------------------------------------------------------------------
      real function scplm(index,colat,nlm)
      implicit none
      integer,intent(in) :: index
      real,intent(in) :: colat
      real,intent(out) :: nlm
      integer :: i,j,l,m,skip
      real :: th0,out(1),colata(1)
      real :: cth(mxtablesize)
      real,save :: prevth0=1.e36
      integer,save :: tablesize

      scplm = 0.
      skip = 0
      th0 = bndyfitr
      if (prevth0 /= th0) then
        tablesize = 3*nint(th0)
        if (tablesize > mxtablesize) tablesize = mxtablesize
        do i=1,tablesize
          colattable(i) = real(i-1)*(th0/real(tablesize-1))
          cth(i) = cos(colattable(i)*deg2rad)
        enddo
        prevth0 = th0
        nlms = 0.
        do j=1,csize
          if (skip == 1) then
            skip = 0
            cycle
          endif
          l = ls(j)
          m = ms(j)
          nlms(j) = nkmlookup(l,m,th0)
          call pm_n(m,nlms(j),cth,plmtable(1:tablesize,j),tablesize)
          skip = 0
          if (m /= 0 .and. ab(j) > 0) then
            plmtable(1,j+1) = plmtable(1,j)
            nlms(j+1) = nlms(j)
            skip = 1
          endif
        enddo
      endif
      nlm = nlms(index)
      colata(1) = colat
      call interpol_quad(plmtable(1:tablesize,index), &
                         colattable(1:tablesize),colata,out)
      scplm = out(1)
      end function scplm
!-----------------------------------------------------------------------
      subroutine pm_n(m,r,cth,plmtable,tablesize)
      implicit none
      integer,intent(in) :: m,tablesize
      real,intent(in) :: r
      real,intent(in) :: cth(tablesize)
      real,intent(out) :: plmtable(tablesize)
      integer :: i,k
      real :: rm,rk,div,ans,xn
      real,dimension(tablesize) :: a,x,tmp,table

      if (m == 0) then
        a = 1.
      else
        do i=1,tablesize
          a(i) = sqrt(1.-cth(i)**2)**m
        enddo
      endif
      xn = r*(r+1.)
      x(:) = (1.-cth(:))/2.
      table = a
      k = 1
      pmn_loop: do
        do i=1,tablesize
          rm = real(m)
          rk = real(k)
          a(i) = a(i)*(x(i)*((rk+rm-1.)*(rk+rm)-xn)/(rk*(rk+rm)))
          table(i) = table(i)+a(i)
        enddo
        k = k+1
        do i=1,tablesize
          div = abs(table(i))
          if (div <= 1.e-6) div = 1.e-6
          tmp(i) = abs(a(i)) / div
        enddo
        if (maxval(tmp) < 1.e-6) exit pmn_loop
      enddo pmn_loop
      ans = km_n(m,r)
      plmtable(:) = table(:)*ans
      end subroutine pm_n
!-----------------------------------------------------------------------
      real function km_n(m,rn)
      implicit none
      integer,intent(in) :: m
      real,intent(in) :: rn
      real :: rm

      if (m == 0) then
        km_n = 1.
        return
      endif
      rm = real(m)
      km_n = sqrt(2.*exp(lngamma(rn+rm+1.)-lngamma(rn-rm+1.))) / &
             (2.**m*factorial(m))
      end function km_n
!-----------------------------------------------------------------------
      real function nkmlookup(k,m,th0)
      implicit none
      integer,intent(in) :: k,m
      real,intent(in) :: th0
      integer :: kk,mm
      real :: th0a(1),out(1)

      if (th0 == 90.) then
        nkmlookup = real(k)
        return
      endif
      th0a(1) = th0
      kk = k+1
      mm = m+1
      if (kk > maxk_scha) then
        call interpol_quad(allnkm(maxk_scha,mm,:),th0s,th0a,out)
      endif
      if (mm > maxm_scha) then
        call interpol_quad(allnkm(kk,maxm_scha,:),th0s,th0a,out)
      endif
      call interpol_quad(allnkm(kk,mm,:),th0s,th0a,out)
      nkmlookup = out(1)
      end function nkmlookup
!-----------------------------------------------------------------------
      subroutine checkinputs(lat,mlt,inside,phir,colat)
      implicit none
      real,intent(in) :: lat,mlt
      integer,intent(out) :: inside
      real,intent(out) :: phir,colat
      real :: lon,tlat,tlon,radii

      lon = mlt*15.
      call dorotation(lat,lon,tlat,tlon)
      radii = 90.-tlat
      inside = 0
      if (radii <= bndyfitr) inside = 1
      phir = tlon*deg2rad
      colat = radii
      end subroutine checkinputs
!-----------------------------------------------------------------------
      subroutine dorotation(latin,lonin,latout,lonout)
      implicit none
      real,intent(in) :: latin,lonin
      real,intent(out) :: latout,lonout
      real :: latr,lonr,stc,ctc,sf,cf,a,b,pos(3)
      integer :: i

      latr = latin*deg2rad
      lonr = lonin*deg2rad
      stc = sin(latr)
      ctc = cos(latr)
      sf = sin(lonr)
      cf = cos(lonr)
      a = ctc*cf
      b = ctc*sf
      do i=1,3
        pos(i) = tmat(1,i)*a + tmat(2,i)*b + tmat(3,i)*stc
      enddo
      latout = asin(pos(3))*rad2deg
      lonout = atan2(pos(2),pos(1))*rad2deg
      end subroutine dorotation
!-----------------------------------------------------------------------
      subroutine interpol_quad(v,x,u,p)
      implicit none
      real,intent(in) :: v(:),x(:),u(:)
      real,intent(out) :: p(:)
      integer :: nv,nx,nu,i,ix
      real :: x0,x1,x2

      nv = size(v)
      nx = size(x)
      nu = size(u)
      if (nx /= nv) then
        p(:) = 0.
        return
      endif
      do i=1,nu
        ix = value_locate(x,u(i))
        if (ix <=1) ix = 2
        if (ix >=nx) ix = nx-1
        x1 = x(ix)
        x0 = x(ix-1)
        x2 = x(ix+1)
        p(i) = v(ix-1) * (u(i)-x1) * (u(i)-x2) / ((x0-x1) * (x0-x2)) + &
               v(ix)   * (u(i)-x0) * (u(i)-x2) / ((x1-x0) * (x1-x2)) + &
               v(ix+1) * (u(i)-x0) * (u(i)-x1) / ((x2-x0) * (x2-x1))
      enddo
      end subroutine interpol_quad
!-----------------------------------------------------------------------
      integer function value_locate(vec,val)
      implicit none
      real,intent(in) :: vec(:),val
      integer :: n,i

      value_locate = 0
      n = size(vec)
      if (val < vec(1)) return
      if (val > vec(n)) then
        value_locate = n
        return
      endif
      do i=1,n-1
        if (val >= vec(i) .and. val <= vec(i+1)) then
          value_locate = i
          return
        endif
      enddo
      end function value_locate
!-----------------------------------------------------------------------
      real function lngamma(xx)
      implicit none
      real,intent(in) :: xx
      real :: x,y,tmp,ser
      real :: cof(6) = (/76.18009172947146, -86.50532032941677, &
                         24.01409824083091, -1.231739572450155, &
                         0.1208650973866179e-2, -0.5395239384953e-5/)
      integer :: j

      y = xx
      x = xx
      tmp = x+5.5
      tmp = tmp-(x+0.5)*log(tmp)
      ser = 1.000000000190015
      do j=1,5
        y = y+1
        ser = ser+cof(j)/y
      enddo
      lngamma = -tmp+log(2.5066282746310005*ser/x)
      end function lngamma
!-----------------------------------------------------------------------
      real function factorial(n)
      implicit none
      integer,intent(in) :: n
      integer :: m
      if (n <= 0) then
        factorial = 0.
        return
      endif
      if (n == 1) then
        factorial = 1.
        return
      endif
      factorial = real(n)
      do m = n-1,1,-1
        factorial = factorial * real(m)
      enddo
      end function factorial
!-----------------------------------------------------------------------
      real FUNCTION GET_TILT (YEAR,MONTH,DAY,HOUR)
      implicit none
      integer :: IYR,JD,MJD,I,J
      integer :: YEAR,MONTH,DAY
      real :: HOUR
      integer, parameter :: GSEGEO=1, GEOMAG=2, GSEMAG=3, GSEGEI=7, GEIGEO=8
      real :: UT,T0,GMSTD,ECLIP,MA,LAMD,SUNLON
      real :: TH0,PH0
      real :: CX(9),ST(6),CT(6),AM(3,3,11)
      TH0 = 11.19
      PH0 = -70.76
      IYR=YEAR
      IF(YEAR.LT.1900) IYR=1900+YEAR
      UT=HOUR
      JD=JULDAY(MONTH,DAY,IYR)
      MJD=JD-2400001
      T0=(real(MJD)-51544.5)/36525.0
      GMSTD=100.4606184 + 36000.770*T0 + 3.87933E-4*T0*T0 + 15.0410686*UT
      CALL ADJUST(GMSTD)
      ECLIP=23.439 - 0.013*T0
      MA=357.528 + 35999.050*T0 + 0.041066678*UT
      CALL ADJUST(MA)
      LAMD=280.460 + 36000.772*T0 + 0.041068642*UT
      CALL ADJUST(LAMD)
      SUNLON=LAMD + (1.915-0.0048*T0)*SIND(MA) + 0.020*SIND(2.*MA)
      CALL ADJUST(SUNLON)
      CX(1)= GMSTD
      CX(2) = ECLIP
      CX(3) = SUNLON
      CX(4) = TH0
      CX(5) = PH0
      DO I=1,5
        ST(I) = SIND(CX(I))
        CT(I) = COSD(CX(I))
      ENDDO
      AM(1,1,GSEGEI) = CT(3)
      AM(1,2,GSEGEI) = -ST(3)
      AM(1,3,GSEGEI) = 0.
      AM(2,1,GSEGEI) = ST(3)*CT(2)
      AM(2,2,GSEGEI) = CT(3)*CT(2)
      AM(2,3,GSEGEI) = -ST(2)
      AM(3,1,GSEGEI) = ST(3)*ST(2)
      AM(3,2,GSEGEI) = CT(3)*ST(2)
      AM(3,3,GSEGEI) = CT(2)
      AM(1,1,GEIGEO) = CT(1)
      AM(1,2,GEIGEO) = ST(1)
      AM(1,3,GEIGEO) = 0.
      AM(2,1,GEIGEO) = -ST(1)
      AM(2,2,GEIGEO) = CT(1)
      AM(2,3,GEIGEO) = 0.
      AM(3,1,GEIGEO) = 0.
      AM(3,2,GEIGEO) = 0.
      AM(3,3,GEIGEO) = 1.
      DO I=1,3
      DO J=1,3
        AM(I,J,GSEGEO) = AM(I,1,GEIGEO)*AM(1,J,GSEGEI) + &
                         AM(I,2,GEIGEO)*AM(2,J,GSEGEI) + &
                         AM(I,3,GEIGEO)*AM(3,J,GSEGEI)
      ENDDO
      ENDDO
      AM(1,1,GEOMAG) = CT(4)*CT(5)
      AM(1,2,GEOMAG) = CT(4)*ST(5)
      AM(1,3,GEOMAG) =-ST(4)
      AM(2,1,GEOMAG) =-ST(5)
      AM(2,2,GEOMAG) = CT(5)
      AM(2,3,GEOMAG) = 0.
      AM(3,1,GEOMAG) = ST(4)*CT(5)
      AM(3,2,GEOMAG) = ST(4)*ST(5)
      AM(3,3,GEOMAG) = CT(4)
      DO I=1,3
      DO J=1,3
       AM(I,J,GSEMAG) = AM(I,1,GEOMAG)*AM(1,J,GSEGEO) + &
                        AM(I,2,GEOMAG)*AM(2,J,GSEGEO) + &
                        AM(I,3,GEOMAG)*AM(3,J,GSEGEO)
      ENDDO
      ENDDO
      ST(6) = AM(3,1,GSEMAG)
      CT(6) = SQRT(1.-ST(6)*ST(6))
      CX(6) = ASIND(ST(6))
      GET_TILT = CX(6)
      RETURN
      end function get_tilt
!-----------------------------------------------------------------------
      SUBROUTINE ADJUST(ANGLE)
      implicit none
      real :: angle
      DO WHILE (ANGLE.LT.0.)
        ANGLE=ANGLE+360.
      ENDDO
      DO WHILE (ANGLE.GE.360.)
        ANGLE=ANGLE-360.
      ENDDO
      RETURN
      end subroutine adjust
!-----------------------------------------------------------------------
      integer FUNCTION JULDAY(MM,ID,IYYY)
      implicit none
      integer :: igreg, iyyy, mm, id, jy, jm, ja
      PARAMETER (IGREG=15+31*(10+12*1582))
      IF (IYYY.LT.0) IYYY=IYYY+1
      IF (MM.GT.2) THEN
        JY=IYYY
        JM=MM+1
      ELSE
        JY=IYYY-1
        JM=MM+13
      ENDIF
      JULDAY=INT(365.25*JY)+INT(30.6001*JM)+ID+1720995
      IF (ID+31*(MM+12*IYYY).GE.IGREG) THEN
        JA=INT(0.01*JY)
        JULDAY=JULDAY+2-JA+INT(0.25*JA)
      ENDIF
      RETURN
      end function julday
!-----------------------------------------------------------------------
      SUBROUTINE CVT2MD(MSGUN,IYEAR,NDA,MON,DAY)
      implicit none
      integer :: msgun,iyear,nda,mon,miss,numd,i,mmdd
      INTEGER DAY
      INTEGER LMON(12)
      PARAMETER (MISS=-32767)
      DATA LMON/31,28,31,30,31,30,31,31,30,31,30,31/
      LMON(2)=28
      IF(MOD(IYEAR,4) .EQ. 0)LMON(2)=29
      NUMD=0
      mon = MISS
      day = MISS
      DO I=1,12
        IF(NDA.GT.NUMD .AND. NDA.LE.NUMD+LMON(I)) THEN
          MON=I
          DAY=NDA-NUMD
          MMDD = MON*100 + DAY
          RETURN
        ENDIF
        NUMD=NUMD+LMON(I)
      ENDDO
      MMDD = MISS
      RETURN
      end subroutine cvt2md
!-----------------------------------------------------------------------
      real FUNCTION SIND (DEG)
      implicit none
      real :: d2r,deg
      PARAMETER ( D2R =  0.0174532925199432957692369076847)
      SIND = SIN (DEG * D2R)
      RETURN
      end function sind

      real FUNCTION COSD (DEG)
      implicit none
      real :: d2r,deg
      PARAMETER ( D2R =  0.0174532925199432957692369076847)
      COSD = COS (DEG * D2R)
      RETURN
      end function cosd

      real FUNCTION ASIND (RNUM)
      implicit none
      real :: r2d,rnum
      PARAMETER ( R2D = 57.2957795130823208767981548147)
      ASIND = R2D * ASIN (RNUM)
      RETURN
      end function asind

      real FUNCTION ATAN2D (RNUM1,RNUM2)
      implicit none
      real :: r2d,rnum1,rnum2
      PARAMETER ( R2D = 57.2957795130823208767981548147)
      ATAN2D = R2D * ATAN2 (RNUM1,RNUM2)
      RETURN
      end function atan2d
!-----------------------------------------------------------------------
! bind(C) wrappers: coefficient injection + evaluation entry points.
!-----------------------------------------------------------------------
      subroutine c_wei_init(cbndya, cex_bndy, cex_epot, cex_bpot, cth0s, &
                            callnkm, cab, cls, cms, cepot_schfits, &
                            cbpot_schfits, cmaxk, cmaxm, cmaxl, cmaxmpot) &
                            bind(C, name="tiegcm_wei_init")
        ! The passed-in flat buffers match nf_get_var_double byte order (file
        ! row-major); reshaping directly into column-major Fortran arrays
        ! reproduces the original wei05sc layout.
        real(c_double), intent(in) :: cbndya(na), cex_bndy(nex), cex_epot(nex), &
                                      cex_bpot(nex), cth0s(n3_scha)
        real(c_double), intent(in) :: callnkm(n1_scha*n2_scha*n3_scha)
        integer(c_int), intent(in) :: cab(csize), cls(csize), cms(csize)
        real(c_double), intent(in) :: cepot_schfits(n_schfits*csize), &
                                      cbpot_schfits(n_schfits*csize)
        integer(c_int), value, intent(in) :: cmaxk, cmaxm, cmaxl, cmaxmpot
        bndya = cbndya
        ex_bndy = cex_bndy
        ex_epot = cex_epot
        ex_bpot = cex_bpot
        th0s = cth0s
        allnkm = reshape(callnkm, (/n1_scha,n2_scha,n3_scha/))
        ab = cab
        ls = cls
        ms = cms
        epot_schfits = reshape(cepot_schfits, (/n_schfits,csize/))
        bpot_schfits = reshape(cbpot_schfits, (/n_schfits,csize/))
        maxk_scha = cmaxk
        maxm_scha = cmaxm
        maxl_pot = cmaxl
        maxm_pot = cmaxmpot
      end subroutine c_wei_init

      subroutine c_wei_setmodel(angle, bt, tilt, swvel, swden, use_bpot) &
                            bind(C, name="tiegcm_wei_setmodel")
        real(c_double), value, intent(in) :: angle, bt, tilt, swvel, swden
        integer(c_int), value, intent(in) :: use_bpot
        if (use_bpot == 0) then
          call setmodel(angle,bt,tilt,swvel,swden,'epot')
        else
          call setmodel(angle,bt,tilt,swvel,swden,'bpot')
        endif
      end subroutine c_wei_setmodel

      subroutine c_wei_epotval(lat, mlt, epot) bind(C, name="tiegcm_wei_epotval")
        real(c_double), value, intent(in) :: lat, mlt
        real(c_double), intent(out) :: epot
        real :: e
        call epotval(lat,mlt,0.,e)
        epot = e
      end subroutine c_wei_epotval

      subroutine c_wei_mpfac(lat, mlt, fac) bind(C, name="tiegcm_wei_mpfac")
        real(c_double), value, intent(in) :: lat, mlt
        real(c_double), intent(out) :: fac
        real :: f
        call mpfac(lat,mlt,0.,f)
        fac = f
      end subroutine c_wei_mpfac

      subroutine c_wei_bndyfitr(val) bind(C, name="tiegcm_wei_bndyfitr")
        real(c_double), intent(out) :: val
        val = bndyfitr
      end subroutine c_wei_bndyfitr

      subroutine c_wei_tilt(iyr, imo, ida, ut, tilt) bind(C, name="tiegcm_wei_tilt")
        integer(c_int), value, intent(in) :: iyr, imo, ida
        real(c_double), value, intent(in) :: ut
        real(c_double), intent(out) :: tilt
        tilt = get_tilt(iyr,imo,ida,ut)
      end subroutine c_wei_tilt

      subroutine c_wei_cvt2md(iyear, nda, mon, day) bind(C, name="tiegcm_wei_cvt2md")
        integer(c_int), value, intent(in) :: iyear, nda
        integer(c_int), intent(out) :: mon, day
        integer :: m0, d0
        call cvt2md(6,iyear,nda,m0,d0)
        mon = m0
        day = d0
      end subroutine c_wei_cvt2md

end module wei05sc_ref
