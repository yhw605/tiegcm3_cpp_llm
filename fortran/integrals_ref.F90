! integrals_ref.F90 — pdynamo 场线积分链的自足参考实现（验证 C++ 移植）。
!
! fieldline_integrals（pdynamo.F:861-1080）与 complete_integrals
! （pdynamo.F:1246-1670）逐行照抄，仅做两处替换：
!   1) 去掉模块/MPI 依赖，所有输入经 bind(C) 注入到同形状数组；
!   2) 串行化：mp_mageq_jpm1/mp_magpole_2d/mp_mag_foldhem/mp_mag_periodic_f2d
!      在全局数组上退化为直接索引（下方 *_serial 子程序）。
! ESMF 的 mag2geo_2d、mage_ucurrent、gather_pdyn/nosocoef 属对外耦合，不进电位解，
! 故略去。层索引原为 mlev0..mlev1，此处平移为 1..nmlev（纯索引平移，不改数学）。
!
! gfortran -fdefault-real-8 -fdefault-double-8：real 为 8 字节，与 real(c_double) 同 kind。
module integrals_ref
  use, intrinsic :: iso_c_binding
  implicit none

contains

!-----------------------------------------------------------------------
! 串行等价：feq(1)=f(eq+1), feq(2)=f(eq-1)，并置周期列 nmlonp1=1。
  subroutine eq_jpm1_serial(f,nmlonp1,nmlat,nmlath,feq)
    implicit none
    integer,intent(in) :: nmlonp1,nmlat,nmlath
    real,intent(in) :: f(nmlonp1,nmlat)
    real,intent(out) :: feq(nmlonp1,2)
    integer :: i
    do i=1,nmlonp1
      feq(i,1) = f(i,nmlath+1)
      feq(i,2) = f(i,nmlath-1)
    enddo
    feq(nmlonp1,1) = feq(1,1)
    feq(nmlonp1,2) = feq(1,2)
  end subroutine eq_jpm1_serial

!-----------------------------------------------------------------------
! 串行等价：fpole(1)=f(2), fpole(2)=f(3), fpole(3)=f(nmlat-1), fpole(4)=f(nmlat-2)。
  subroutine magpole_serial(f,nmlonp1,nmlat,fpole)
    implicit none
    integer,intent(in) :: nmlonp1,nmlat
    real,intent(in) :: f(nmlonp1,nmlat)
    real,intent(out) :: fpole(nmlonp1,4)
    integer :: i
    do i=1,nmlonp1
      fpole(i,1) = f(i,2)
      fpole(i,2) = f(i,3)
      fpole(i,3) = f(i,nmlat-1)
      fpole(i,4) = f(i,nmlat-2)
    enddo
  end subroutine magpole_serial

!-----------------------------------------------------------------------
! fieldline_integrals + complete_integrals 串行主体。
  subroutine integrals_core(nmlat,nmlon,nmlev,r0,re,current_pg,ylatm, &
       ped_mag,hal_mag,adotv1_mag,adotv2_mag,zpot_mag,je1pg_mag,je2pg_mag, &
       sini_mag,adota1_mag,adota2_mag,a1dta2_mag,be3_mag, &
       ped_meq,hal_meq,adotv1_meq,adotv2_meq,je1pg_meq,je2pg_meq, &
       rcos0s,dt1dts, &
       zigm11,zigm22,zigmc,zigm2,rim1,rim2,zigm1,feqall,fpoleall)
    implicit none
    integer,intent(in) :: nmlat,nmlon,nmlev
    real,intent(in) :: r0,re
    integer,intent(in) :: current_pg
    real,intent(in) :: ylatm(nmlat)
    real,intent(in) :: ped_mag(nmlon+1,nmlat,nmlev),hal_mag(nmlon+1,nmlat,nmlev), &
       adotv1_mag(nmlon+1,nmlat,nmlev),adotv2_mag(nmlon+1,nmlat,nmlev), &
       zpot_mag(nmlon+1,nmlat,nmlev),je1pg_mag(nmlon+1,nmlat,nmlev), &
       je2pg_mag(nmlon+1,nmlat,nmlev)
    real,intent(in) :: sini_mag(nmlon+1,nmlat),adota1_mag(nmlon+1,nmlat), &
       adota2_mag(nmlon+1,nmlat),a1dta2_mag(nmlon+1,nmlat),be3_mag(nmlon+1,nmlat)
    real,intent(in) :: ped_meq(nmlon+1,nmlev),hal_meq(nmlon+1,nmlev), &
       adotv1_meq(nmlon+1,nmlev),adotv2_meq(nmlon+1,nmlev), &
       je1pg_meq(nmlon+1,nmlev),je2pg_meq(nmlon+1,nmlev)
    real,intent(in) :: rcos0s(nmlat),dt1dts(nmlat)
    real,intent(out) :: zigm11(nmlon+1,nmlat),zigm22(nmlon+1,nmlat), &
       zigmc(nmlon+1,nmlat),zigm2(nmlon+1,nmlat),rim1(nmlon+1,nmlat), &
       rim2(nmlon+1,nmlat),zigm1(nmlon+1,nmlat)
    real,intent(out) :: feqall(nmlon+1,2,7),fpoleall(nmlon+1,4,7)
! Locals:
    integer :: nmlonp1,nmlath,i,j,k,ii,jp
    real :: sinlm,clm2,ra,sqomrra,sqrra,afac,htfac
    real :: rora,del,omdel,sig1,sig2,ue1,ue2,fac,je1pg,je2pg
    real :: corfac
    real :: aam(nmlon+1)
    real :: rrm(nmlev),rtramrm(nmlev),htfunc(nmlev),htfunc2(nmlev)
    real :: feq(nmlon+1,2),fpole(nmlon+1,4)
    real :: s1,s2,val

    nmlonp1 = nmlon+1
    nmlath = (nmlat+1)/2

    zigm11 = 0. ; zigm22 = 0. ; zigm2 = 0. ; zigmc = 0.
    rim1 = 0. ; rim2 = 0. ; zigm1 = 0.
    feqall = 0. ; fpoleall = 0.

! ---------------- fieldline_integrals ----------------
    do j=1,nmlat
      if (j==1 .or. j==nmlat .or. j==nmlath) cycle
      sinlm   = sin(ylatm(j))
      clm2    = 1. - sinlm*sinlm
      ra      = r0/clm2
      sqomrra = sqrt(1.-r0/ra)
      sqrra   = sqrt(r0/ra)
      afac    = 2.*sqrt(ra-r0)
      htfac   = sqrt(ra-.75*r0)
      do i=1,nmlonp1
        aam(i) = afac/abs(sini_mag(i,j))
      enddo
! 半径与 sqrt(ra-r)：
      do i=1,nmlonp1
        do k=1,nmlev
          rrm(k) = re+zpot_mag(i,j,k)
          rtramrm(k) = max(0.,ra-rrm(k))
          rtramrm(k) = sqrt(rtramrm(k))
        enddo
! 中点插值：
        do k=1,nmlev-1
          rrm(k)     = .5*(rrm(k)+rrm(k+1))
          rtramrm(k) = rtramrm(k)-rtramrm(k+1)
          htfunc(k)  = sqrt(ra-.75*rrm(k))/htfac
          htfunc2(k) = htfunc(k)**2
        enddo
! 积分（注意 rrm(k) 已被中点覆盖，故先存原始再改；此处按 Fortran 原序：
! 原 pdynamo 分两趟 k 循环，第一趟只改 k 不读改过的 k+1，等价于此就地写法）：
        do k=1,nmlev-1
          rora = min(1.,rrm(k)/ra)
          del = (sqomrra*sqrt(rora)-sqrra*sqrt(1.-rora))/abs(ylatm(j))
          omdel = 1. - del
          sig1 = omdel*ped_mag(i,j,k) + del*ped_meq(i,k)
          sig2 = omdel*hal_mag(i,j,k) + del*hal_meq(i,k)
          ue1  = omdel*adotv1_mag(i,j,k) + del*adotv1_meq(i,k)
          ue2  = omdel*adotv2_mag(i,j,k) + del*adotv2_meq(i,k)
          zigm11(i,j) = zigm11(i,j) + sig1*rtramrm(k)
          zigm22(i,j) = zigm22(i,j) + sig1*rtramrm(k)*htfunc2(k)
          zigmc(i,j)  = zigmc(i,j) + sig1*rtramrm(k)*htfunc(k)
          zigm2(i,j)  = zigm2(i,j) + sig2*rtramrm(k)*htfunc(k)
          zigm1(i,j)  = zigm1(i,j) + sig1*rtramrm(k)*htfunc(k)
          rim1(i,j) = rim1(i,j) + (sig1*adota1_mag(i,j)*ue2 + &
             (sig2 - sig1*a1dta2_mag(i,j))*htfunc(k)*ue1)*rtramrm(k)
          rim2(i,j) = rim2(i,j) + (sig1*adota2_mag(i,j)*htfunc2(k)* &
             ue1 - (sig2 + sig1*a1dta2_mag(i,j))*htfunc(k)*ue2)*rtramrm(k)
          if (current_pg > 0) then
            fac = be3_mag(i,j)
            fac = rtramrm(k)*htfunc(k)/fac
            je1pg = omdel*je1pg_mag(i,j,k) + del*je1pg_meq(i,k)
            je2pg = omdel*je2pg_mag(i,j,k) + del*je2pg_meq(i,k)
            rim1(i,j) = rim1(i,j)+ 1.e4*je1pg*fac
            rim2(i,j) = rim2(i,j)+ 1.e4*je2pg*fac
          endif
        enddo ! k
      enddo ! i
      do i=1,nmlonp1
        zigm11(i,j) = 1.e-2*zigm11(i,j)*aam(i)*adota1_mag(i,j)
        zigm22(i,j) = 1.e-2*zigm22(i,j)*aam(i)*adota2_mag(i,j)
        zigmc(i,j)  = 1.e-2*zigmc (i,j)*aam(i)*a1dta2_mag(i,j)
        zigm2(i,j)  = 1.e-2*zigm2 (i,j)*aam(i)
        zigm1(i,j)  = 1.e-2*zigm1 (i,j)*aam(i)
        rim1(i,j)   = 1.e-2*rim1(i,j)*aam(i)*be3_mag(i,j)
        rim2(i,j)   = 1.e-2*rim2(i,j)*aam(i)*be3_mag(i,j)
      enddo
    enddo ! j

! ---------------- complete_integrals ----------------
! 缓存 feq_jpm1（fieldline 原值 eq±1，供 rhspde 复用）：
    call eq_jpm1_serial(zigm11,nmlonp1,nmlat,nmlath,feq) ; feqall(:,:,1) = feq
    call eq_jpm1_serial(zigm22,nmlonp1,nmlat,nmlath,feq) ; feqall(:,:,2) = feq
    call eq_jpm1_serial(zigmc ,nmlonp1,nmlat,nmlath,feq) ; feqall(:,:,3) = feq
    call eq_jpm1_serial(zigm2 ,nmlonp1,nmlat,nmlath,feq) ; feqall(:,:,4) = feq
    call eq_jpm1_serial(rim1  ,nmlonp1,nmlat,nmlath,feq) ; feqall(:,:,5) = feq
    call eq_jpm1_serial(rim2  ,nmlonp1,nmlat,nmlath,feq) ; feqall(:,:,6) = feq
    call eq_jpm1_serial(zigm1 ,nmlonp1,nmlat,nmlath,feq) ; feqall(:,:,7) = feq
! 赤道边值（feq 取自 fieldline 原值 eq±1）：
    call eq_jpm1_serial(zigm11,nmlonp1,nmlat,nmlath,feq)
    zigm11(:,nmlath) = .125*(feq(:,1)+feq(:,2))
    call eq_jpm1_serial(zigm22,nmlonp1,nmlat,nmlath,feq)
    zigm22(:,nmlath) = .125*(feq(:,1)+feq(:,2))
    call eq_jpm1_serial(zigmc,nmlonp1,nmlat,nmlath,feq)
    zigmc(:,nmlath) = .125*(feq(:,1)+feq(:,2))
    call eq_jpm1_serial(zigm2,nmlonp1,nmlat,nmlath,feq)
    zigm2(:,nmlath) = .060*(feq(:,1)+feq(:,2))
    call eq_jpm1_serial(rim1,nmlonp1,nmlat,nmlath,feq)
    rim1(:,nmlath) = .060*(feq(:,1)+feq(:,2))
    call eq_jpm1_serial(rim2,nmlonp1,nmlat,nmlath,feq)
    rim2(:,nmlath) = .060*(feq(:,1)+feq(:,2))
    call eq_jpm1_serial(zigm1,nmlonp1,nmlat,nmlath,feq)
    zigm1(:,nmlath) = .060*(feq(:,1)+feq(:,2))
! Cowling 边界条件：
    do i=1,nmlonp1
      zigm11(i,nmlath) = zigm11(i,nmlath)+(zigm2(i,nmlath)-zigmc(i,nmlath))* &
          (zigm2(i,nmlath)+zigmc(i,nmlath))/zigm22(i,nmlath)
      rim1(i,nmlath) = rim1(i,nmlath) - (zigm2(i,nmlath)-zigmc(i,nmlath))/ &
          zigm22(i,nmlath)*rim2(i,nmlath)
    enddo
! corfac 缩放（跳过两极）：
    do j=2,nmlat-1
      corfac = rcos0s(j)/dt1dts(j)
      do i=1,nmlonp1
        zigm11(i,j) = zigm11(i,j)*corfac
        zigm22(i,j) = zigm22(i,j)/corfac
        rim1(i,j) = rim1(i,j)/dt1dts(j)
        rim2(i,j) = rim2(i,j)/rcos0s(j)
      enddo
    enddo
! 极值（4 阶外推；fpole 取 corfac 之后的场）：
! 缓存 fpole_jpm2（corfac 之后、极值设置之前，供 rhspde 复用）：
    call magpole_serial(zigm11,nmlonp1,nmlat,fpole) ; fpoleall(:,:,1) = fpole
    call magpole_serial(zigm22,nmlonp1,nmlat,fpole) ; fpoleall(:,:,2) = fpole
    call magpole_serial(zigmc ,nmlonp1,nmlat,fpole) ; fpoleall(:,:,3) = fpole
    call magpole_serial(zigm2 ,nmlonp1,nmlat,fpole) ; fpoleall(:,:,4) = fpole
    call magpole_serial(rim1  ,nmlonp1,nmlat,fpole) ; fpoleall(:,:,5) = fpole
    call magpole_serial(rim2  ,nmlonp1,nmlat,fpole) ; fpoleall(:,:,6) = fpole
    call magpole_serial(zigm1 ,nmlonp1,nmlat,fpole) ; fpoleall(:,:,7) = fpole
    do jp=1,2   ! jp=1 南极, jp=2 北极
      if (jp==1) then
        call magpole_serial(zigm11,nmlonp1,nmlat,fpole)
        val = (4.*sum(fpole(1:nmlon,1))-sum(fpole(1:nmlon,2)))/(3.*float(nmlon))
        zigm11(1:nmlonp1,1) = val
        call magpole_serial(zigm22,nmlonp1,nmlat,fpole)
        val = (4.*sum(fpole(1:nmlon,1))-sum(fpole(1:nmlon,2)))/(3.*float(nmlon))
        zigm22(1:nmlonp1,1) = val
        call magpole_serial(zigmc,nmlonp1,nmlat,fpole)
        val = (4.*sum(fpole(1:nmlon,1))-sum(fpole(1:nmlon,2)))/(3.*float(nmlon))
        zigmc(1:nmlonp1,1) = val
        call magpole_serial(zigm2,nmlonp1,nmlat,fpole)
        val = (4.*sum(fpole(1:nmlon,1))-sum(fpole(1:nmlon,2)))/(3.*float(nmlon))
        zigm2(1:nmlonp1,1) = val
        call magpole_serial(zigm1,nmlonp1,nmlat,fpole)
        val = (4.*sum(fpole(1:nmlon,1))-sum(fpole(1:nmlon,2)))/(3.*float(nmlon))
        zigm1(1:nmlonp1,1) = val
        call magpole_serial(rim1,nmlonp1,nmlat,fpole)
        do i=1,nmlon
          ii = 1+mod(i-1+nmlon/2,nmlon)
          rim1(i,1) = 0.5*(fpole(i,1)-fpole(ii,1))
        enddo
        call magpole_serial(rim2,nmlonp1,nmlat,fpole)
        do i=1,nmlon
          ii = 1+mod(i-1+nmlon/2,nmlon)
          rim2(i,1) = 0.5*(fpole(i,1)-fpole(ii,1))
        enddo
      else
        call magpole_serial(zigm11,nmlonp1,nmlat,fpole)
        val = (4.*sum(fpole(1:nmlon,3))-sum(fpole(1:nmlon,4)))/(3.*float(nmlon))
        zigm11(1:nmlonp1,nmlat) = val
        call magpole_serial(zigm22,nmlonp1,nmlat,fpole)
        val = (4.*sum(fpole(1:nmlon,3))-sum(fpole(1:nmlon,4)))/(3.*float(nmlon))
        zigm22(1:nmlonp1,nmlat) = val
        call magpole_serial(zigmc,nmlonp1,nmlat,fpole)
        val = (4.*sum(fpole(1:nmlon,3))-sum(fpole(1:nmlon,4)))/(3.*float(nmlon))
        zigmc(1:nmlonp1,nmlat) = val
        call magpole_serial(zigm2,nmlonp1,nmlat,fpole)
        val = (4.*sum(fpole(1:nmlon,3))-sum(fpole(1:nmlon,4)))/(3.*float(nmlon))
        zigm2(1:nmlonp1,nmlat) = val
        call magpole_serial(zigm1,nmlonp1,nmlat,fpole)
        val = (4.*sum(fpole(1:nmlon,3))-sum(fpole(1:nmlon,4)))/(3.*float(nmlon))
        zigm1(1:nmlonp1,nmlat) = val
        call magpole_serial(rim1,nmlonp1,nmlat,fpole)
        do i=1,nmlon
          ii = 1+mod(i-1+nmlon/2,nmlon)
          rim1(i,nmlat) = 0.5*(fpole(i,3)-fpole(ii,3))
        enddo
        call magpole_serial(rim2,nmlonp1,nmlat,fpole)
        do i=1,nmlon
          ii = 1+mod(i-1+nmlon/2,nmlon)
          rim2(i,nmlat) = 0.5*(fpole(i,3)-fpole(ii,3))
        enddo
      endif
    enddo ! jp
! 折叠南半球到北半球（north += south-conjugate，含赤道 ×2）：
    do j=nmlath,nmlat
      zigm11(:,j) = zigm11(:,j)+zigm11(:,nmlat+1-j)
      zigm22(:,j) = zigm22(:,j)+zigm22(:,nmlat+1-j)
      zigmc(:,j)  = zigmc(:,j) +zigmc(:,nmlat+1-j)
      zigm2(:,j)  = zigm2(:,j) +zigm2(:,nmlat+1-j)
      rim1(:,j)   = rim1(:,j)  +rim1(:,nmlat+1-j)
      rim2(:,j)   = rim2(:,j)  +rim2(:,nmlat+1-j)
      zigm1(:,j)  = zigm1(:,j) +zigm1(:,nmlat+1-j)
    enddo
! 经度周期列：
    zigm11(nmlonp1,:) = zigm11(1,:)
    zigm22(nmlonp1,:) = zigm22(1,:)
    zigmc(nmlonp1,:)  = zigmc(1,:)
    zigm2(nmlonp1,:)  = zigm2(1,:)
    rim1(nmlonp1,:)   = rim1(1,:)
    rim2(nmlonp1,:)   = rim2(1,:)
    zigm1(nmlonp1,:)  = zigm1(1,:)
! 北半球 zigmc 变号：
    do j=nmlath,nmlat
      zigmc(:,j) = -zigmc(:,j)
    enddo
  end subroutine integrals_core

!-----------------------------------------------------------------------
! rhspde（pdynamo.F:1672-1819）串行等价。rim1 经度晕点周期化：
!   i=0 -> col nmlon；i=nmlonp1+1 -> col 2。feq/fpole 取自 complete_integrals。
  subroutine rhspde_core(nmlat,nmlon,r0,rim1,rim2,feq,fpole, &
       rcos0s,dt1dts,rhs)
    implicit none
    integer,intent(in) :: nmlat,nmlon
    real,intent(in) :: r0
    real,intent(in) :: rim1(nmlon+1,nmlat),rim2(nmlon+1,nmlat)
    real,intent(in) :: feq(nmlon+1,2,7),fpole(nmlon+1,4,7)
    real,intent(in) :: rcos0s(nmlat),dt1dts(nmlat)
    real,intent(out) :: rhs(nmlon+1,nmlat)
! Locals:
    integer :: nmlonp1,jlateq,i,j
    real :: pi,dlatm,dlonm,s
    real :: tint1(nmlat)
    real :: rim2_npm1(nmlon+1),rim2_eqp1(nmlon+1),rim2_meq(nmlon+1), &
            rim2_tmp(nmlon+1),rim1_meq(nmlon+1),zigm2_meq(nmlon+1), &
            zigmc_meq(nmlon+1),zigm22_meq(nmlon+1)
    real :: rim1_ip1,rim1_im1

    nmlonp1 = nmlon+1
    jlateq = (nmlat+1)/2
    pi = 3.14159265358979312
    dlatm = pi/float(nmlat-1)
    dlonm = 2.*pi/float(nmlon)
    do j=1,nmlat
      tint1(j) = cos(-pi/2.+(j-1)*dlatm)
    enddo
    rhs = 0.
    rim2_npm1(:) = fpole(:,3,6)+fpole(:,1,6)
    rim2_meq(:) = .060*(feq(:,1,6)+feq(:,2,6))
    rim2_meq(:) = rim2_meq(:)/rcos0s(jlateq)
    rim2_meq(:) = rim2_meq(:)*2. ! fold eq on itself

    do j=1,nmlat
      if (j==nmlat) then       ! north pole
        s = sum(rim2_npm1(1:nmlon))
        do i=1,nmlonp1
          rhs(i,j) = -2./float(nmlon)*s/tint1(nmlat-1)
        enddo
      elseif (j==jlateq) then  ! mag equator
        rim2_eqp1(:) = feq(:,2,6)/rcos0s(j-1)+feq(:,1,6)/rcos0s(j+1)
        zigm22_meq(:) = .125*(feq(:,1,2)+feq(:,2,2))
        zigmc_meq (:) = .125*(feq(:,1,3)+feq(:,2,3))
        zigm2_meq (:) = .060*(feq(:,1,4)+feq(:,2,4))
        rim1_meq  (:) = .060*(feq(:,1,5)+feq(:,2,5))
        rim2_tmp  (:) = .060*(feq(:,1,6)+feq(:,2,6))
        do i=1,nmlonp1
          rim1_meq(i) = rim1_meq(i) - (zigm2_meq(i)-zigmc_meq(i))/ &
              zigm22_meq(i)*rim2_tmp(i)
        enddo
        rim1_meq(:) = rim1_meq(:)/dt1dts(j)
        rim1_meq(:) = rim1_meq(:)*2. ! fold eq on itself
        do i=1,nmlonp1
          if (i==1) then
            rhs(i,j) = 0.5/dlonm*(rim1(i+1,j)-rim1_meq(nmlon))
          elseif (i==nmlonp1) then
            rhs(i,j) = 0.5/dlonm*(rim1_meq(1)-rim1(i-1,j))
          else
            rhs(i,j) = 0.5/dlonm*(rim1(i+1,j)-rim1(i-1,j))
          endif
          rhs(i,j) = rhs(i,j)+1./dlatm*(tint1(j)*rim2(i,j)+ &
              tint1(j+1)*rim2_eqp1(i))
        enddo
      elseif (j>jlateq) then ! north hem only (excluding npole)
        do i=1,nmlonp1
          if (i+1==nmlonp1+1) then
            rim1_ip1 = rim1(2,j)
          else
            rim1_ip1 = rim1(i+1,j)
          endif
          if (i-1==0) then
            rim1_im1 = rim1(nmlon,j)
          else
            rim1_im1 = rim1(i-1,j)
          endif
          rhs(i,j) = 1./(dlonm*tint1(j))*0.5*(rim1_ip1-rim1_im1)
          if (j==jlateq+1) then
            rhs(i,j) = rhs(i,j)+1./(dlatm*tint1(j))* &
                0.5*(rim2(i,j+1)*tint1(j+1)-rim2_meq(i)*tint1(j-1))
          else
            rhs(i,j) = rhs(i,j)+1./(dlatm*tint1(j))* &
                0.5*(rim2(i,j+1)*tint1(j+1)-rim2(i,j-1)*tint1(j-1))
          endif
        enddo
      endif
    enddo ! j
! 乘地球半径的米数。Fortran 源是 rhs*r0*1.e-2，r0 为 cm。
! 本参考与 C++ 一样把 r0 放在 km，同一米数是 r0*1.e3。
    do j=1,nmlat
      do i=1,nmlonp1
        rhs(i,j) = rhs(i,j)*r0*1.e3
      enddo
    enddo
  end subroutine rhspde_core

!-----------------------------------------------------------------------
! bind(C) 包装：扁平缓冲（C++ 行主序）↔ 列主序转置。
! 3D 场行主序 [(j-1)*nmlonp1+(i-1)]*nmlev+(k-1)；2D [(j-1)*nmlonp1+(i-1)]；
! 赤道 [(i-1)*nmlev+(k-1)]；1D [j-1]。
  subroutine tiegcm_integrals_run(cnmlat,cnmlon,cnmlev,cr0,cre,current_pg, &
       cylatm, &
       cped,cper,cadotv1,cadotv2,czpot,cje1,cje2, &
       csini,cadota1,cadota2,ca1dta2,cbe3, &
       cpedeq,chaleq,cadotv1eq,cadotv2eq,cje1eq,cje2eq, &
       crcos0s,cdt1dts, &
       czigm11,czigm22,czigmc,czigm2,crim1,crim2,czigm1, &
       cfeq,cfpole) bind(C)
    integer(c_int),value,intent(in) :: cnmlat,cnmlon,cnmlev,current_pg
    real(c_double),value,intent(in) :: cr0,cre
    real(c_double),intent(in) :: cylatm(*),crcos0s(*),cdt1dts(*)
    real(c_double),intent(in) :: cped(*),cper(*),cadotv1(*),cadotv2(*), &
       czpot(*),cje1(*),cje2(*)
    real(c_double),intent(in) :: csini(*),cadota1(*),cadota2(*),ca1dta2(*),cbe3(*)
    real(c_double),intent(in) :: cpedeq(*),chaleq(*),cadotv1eq(*), &
       cadotv2eq(*),cje1eq(*),cje2eq(*)
    real(c_double),intent(out) :: czigm11(*),czigm22(*),czigmc(*),czigm2(*), &
       crim1(*),crim2(*),czigm1(*),cfeq(*),cfpole(*)
! Locals (column-major):
    integer :: nmlat,nmlon,nmlev,nmlonp1,i,j,k,ix,b,n
    real :: ylatm(cnmlat),rcos0s(cnmlat),dt1dts(cnmlat)
    real :: ped(cnmlon+1,cnmlat,cnmlev),hal(cnmlon+1,cnmlat,cnmlev), &
       adotv1(cnmlon+1,cnmlat,cnmlev),adotv2(cnmlon+1,cnmlat,cnmlev), &
       zpot(cnmlon+1,cnmlat,cnmlev),je1(cnmlon+1,cnmlat,cnmlev), &
       je2(cnmlon+1,cnmlat,cnmlev)
    real :: sini(cnmlon+1,cnmlat),adota1(cnmlon+1,cnmlat), &
       adota2(cnmlon+1,cnmlat),a1dta2(cnmlon+1,cnmlat),be3(cnmlon+1,cnmlat)
    real :: pedeq(cnmlon+1,cnmlev),haleq(cnmlon+1,cnmlev), &
       adotv1eq(cnmlon+1,cnmlev),adotv2eq(cnmlon+1,cnmlev), &
       je1eq(cnmlon+1,cnmlev),je2eq(cnmlon+1,cnmlev)
    real :: zigm11(cnmlon+1,cnmlat),zigm22(cnmlon+1,cnmlat), &
       zigmc(cnmlon+1,cnmlat),zigm2(cnmlon+1,cnmlat), &
       rim1(cnmlon+1,cnmlat),rim2(cnmlon+1,cnmlat),zigm1(cnmlon+1,cnmlat)
    real :: feqall(cnmlon+1,2,7),fpoleall(cnmlon+1,4,7)

    nmlat = cnmlat ; nmlon = cnmlon ; nmlev = cnmlev ; nmlonp1 = cnmlon+1

    do j=1,nmlat
      ylatm(j) = cylatm(j)
      rcos0s(j) = crcos0s(j)
      dt1dts(j) = cdt1dts(j)
    enddo
    do k=1,nmlev
      do j=1,nmlat
        do i=1,nmlonp1
          ix = ((j-1)*nmlonp1+(i-1))*nmlev + (k-1) + 1
          ped(i,j,k)    = cped(ix)
          hal(i,j,k)    = cper(ix)
          adotv1(i,j,k) = cadotv1(ix)
          adotv2(i,j,k) = cadotv2(ix)
          zpot(i,j,k)   = czpot(ix)
          je1(i,j,k)    = cje1(ix)
          je2(i,j,k)    = cje2(ix)
        enddo
      enddo
    enddo
    do j=1,nmlat
      do i=1,nmlonp1
        ix = (j-1)*nmlonp1+(i-1)+1
        sini(i,j)   = csini(ix)
        adota1(i,j) = cadota1(ix)
        adota2(i,j) = cadota2(ix)
        a1dta2(i,j) = ca1dta2(ix)
        be3(i,j)    = cbe3(ix)
      enddo
    enddo
    do k=1,nmlev
      do i=1,nmlonp1
        ix = (i-1)*nmlev+(k-1)+1
        pedeq(i,k)    = cpedeq(ix)
        haleq(i,k)    = chaleq(ix)
        adotv1eq(i,k) = cadotv1eq(ix)
        adotv2eq(i,k) = cadotv2eq(ix)
        je1eq(i,k)    = cje1eq(ix)
        je2eq(i,k)    = cje2eq(ix)
      enddo
    enddo

    call integrals_core(nmlat,nmlon,nmlev,cr0,cre,current_pg,ylatm, &
       ped,hal,adotv1,adotv2,zpot,je1,je2, &
       sini,adota1,adota2,a1dta2,be3, &
       pedeq,haleq,adotv1eq,adotv2eq,je1eq,je2eq, &
       rcos0s,dt1dts, &
       zigm11,zigm22,zigmc,zigm2,rim1,rim2,zigm1,feqall,fpoleall)

    do j=1,nmlat
      do i=1,nmlonp1
        ix = (j-1)*nmlonp1+(i-1)+1
        czigm11(ix) = zigm11(i,j)
        czigm22(ix) = zigm22(i,j)
        czigmc(ix)  = zigmc(i,j)
        czigm2(ix)  = zigm2(i,j)
        crim1(ix)   = rim1(i,j)
        crim2(ix)   = rim2(i,j)
        czigm1(ix)  = zigm1(i,j)
      enddo
    enddo
! feq_jpm1：[((i-1)*2+(b-1))*7+(f-1)]；fpole_jpm2：[((i-1)*4+(b-1))*7+(f-1)]
    do n=1,7
      do b=1,2
        do i=1,nmlonp1
          cfeq(((i-1)*2+(b-1))*7+(n-1)+1) = feqall(i,b,n)
        enddo
      enddo
      do b=1,4
        do i=1,nmlonp1
          cfpole(((i-1)*4+(b-1))*7+(n-1)+1) = fpoleall(i,b,n)
        enddo
      enddo
    enddo
  end subroutine tiegcm_integrals_run

!-----------------------------------------------------------------------
! bind(C)：rhspde + gather_pdyn 的 rhs_glb 重排。
! rim1/rim2/feq/fpole 行主序扁平输入，crhs_nhem/crhs_glb 行主序输出。
  subroutine tiegcm_rhspde(cnmlat,cnmlon,cr0,crim1,crim2,cfeq,cfpole, &
       crcos0s,cdt1dts,crhs_nhem,crhs_glb) bind(C)
    integer(c_int),value,intent(in) :: cnmlat,cnmlon
    real(c_double),value,intent(in) :: cr0
    real(c_double),intent(in) :: crim1(*),crim2(*),cfeq(*),cfpole(*), &
       crcos0s(*),cdt1dts(*)
    real(c_double),intent(out) :: crhs_nhem(*),crhs_glb(*)
! Locals:
    integer :: nmlat,nmlon,nmlonp1,jlateq,i,j,jj,ix,b,n
    real :: rcos0s(cnmlat),dt1dts(cnmlat)
    real :: rim1(cnmlon+1,cnmlat),rim2(cnmlon+1,cnmlat)
    real :: feq(cnmlon+1,2,7),fpole(cnmlon+1,4,7)
    real :: rhs(cnmlon+1,cnmlat)

    nmlat = cnmlat ; nmlon = cnmlon ; nmlonp1 = cnmlon+1
    jlateq = (nmlat+1)/2
    do j=1,nmlat
      rcos0s(j) = crcos0s(j)
      dt1dts(j) = cdt1dts(j)
    enddo
    do j=1,nmlat
      do i=1,nmlonp1
        ix = (j-1)*nmlonp1+(i-1)+1
        rim1(i,j) = crim1(ix)
        rim2(i,j) = crim2(ix)
      enddo
    enddo
    do n=1,7
      do b=1,2
        do i=1,nmlonp1
          feq(i,b,n) = cfeq(((i-1)*2+(b-1))*7+(n-1)+1)
        enddo
      enddo
      do b=1,4
        do i=1,nmlonp1
          fpole(i,b,n) = cfpole(((i-1)*4+(b-1))*7+(n-1)+1)
        enddo
      enddo
    enddo

    call rhspde_core(nmlat,nmlon,cr0,rim1,rim2,feq,fpole, &
       rcos0s,dt1dts,rhs)

! rhs_nhem 输出（行主序）：
    do j=1,nmlat
      do i=1,nmlonp1
        crhs_nhem((j-1)*nmlonp1+(i-1)+1) = rhs(i,j)
      enddo
    enddo
! gather_pdyn 重排到 rhs_glb（装配网格序）：
    crhs_glb(1:nmlonp1*nmlat) = 0.
    do j=1,nmlat
      if (j==nmlat) then
        do i=1,nmlonp1
          crhs_glb((jlateq-1)*nmlonp1+(i-1)+1) = rhs(i,j)
        enddo
      elseif (j==jlateq) then
        do i=1,nmlonp1
          crhs_glb((1-1)*nmlonp1+(i-1)+1) = rhs(i,j)
        enddo
      elseif (j>jlateq) then
        jj = j-jlateq+1
        do i=1,nmlonp1
          crhs_glb((jj-1)*nmlonp1+(i-1)+1) = rhs(i,j)
        enddo
      endif
    enddo
  end subroutine tiegcm_rhspde

end module integrals_ref
