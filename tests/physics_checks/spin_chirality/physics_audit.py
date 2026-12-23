#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""spin_chirality P1–P45 物理自检与专项核对（已从算子本体剥离）。

算子本体位于 `hybrid_moa_vl_operator_suite/spin_chirality/operator.py`；
本模块与 14 个格点/QFT 验证子模块均独立存放在 `tests/physics_checks/spin_chirality/`。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.spin_chirality import operator as operator

# 同步核心代数常量与运行函数（动态依赖如 HAS_TORCH / HAS_TRITON / torch / triton 均通过 operator.* 读取）
I2 = operator.I2
S1 = operator.S1
S2 = operator.S2
S3 = operator.S3
Z2 = operator.Z2
SIG = operator.SIG
GAMMA0 = operator.GAMMA0
GAMMA = operator.GAMMA
GAMMA5 = operator.GAMMA5
BETA = operator.BETA
ETA = operator.ETA
ID4 = operator.ID4
PL = operator.PL
PR = operator.PR
ALPHA = operator.ALPHA

su2 = operator.su2
apply_su2_spinor = operator.apply_su2_spinor
su2_exp = operator.su2_exp
su2_generator = operator.su2_generator
larmor_unitary = operator.larmor_unitary
spin_expectation_numpy = operator.spin_expectation_numpy
dirac_hamiltonian = operator.dirac_hamiltonian
SpinChiralityConfig = operator.SpinChiralityConfig
spin_chirality_numpy_forward = operator.spin_chirality_numpy_forward
real_spin_chirality_numpy_forward = operator.real_spin_chirality_numpy_forward
_inv_softplus_np = operator._inv_softplus_np
_pack_real_spinor_np = operator._pack_real_spinor_np
_unpack_real_spinor_np = operator._unpack_real_spinor_np
fit_chiral_procrustes = operator.fit_chiral_procrustes
fit_su2_procrustes = operator.fit_su2_procrustes
propagator_numpy = operator.propagator_numpy
propagator_sequence_numpy = operator.propagator_sequence_numpy
sequence_numpy_forward = operator.sequence_numpy_forward
sequence_scan_numpy = operator.sequence_scan_numpy
su2_quat = operator.su2_quat
quat_conj = operator.quat_conj
quat_apply = operator.quat_apply
quat_mul = operator.quat_mul
gauge_link = operator.gauge_link
gauge_links = operator.gauge_links
ff_from_eb = operator.ff_from_eb
anomaly_axial_charge_step = operator.anomaly_axial_charge_step



def _check_clifford ()->dict :
    worst =0.0 
    for a in range (4 ):
        for b in range (4 ):
            worst =max (worst ,np .max (np .abs (GAMMA [a ]@GAMMA [b ]+GAMMA [b ]@GAMMA [a ]-2 *ETA [a ,b ]*ID4 )))
    g5 =1j *GAMMA [0 ]@GAMMA [1 ]@GAMMA [2 ]@GAMMA [3 ]
    return dict (
    anticommutator =float (worst ),
    gamma5_trace =float (abs (np .trace (GAMMA5 ))),
    gamma5_square =float (np .max (np .abs (GAMMA5 @GAMMA5 -ID4 ))),
    gamma5_anticommute =float (max (np .max (np .abs (GAMMA5 @gm +gm @GAMMA5 ))for gm in GAMMA )),
    )


def _check_projectors ()->dict :
    n =lambda a :float (np .max (np .abs (a )))
    return dict (
    pl_idem =n (PL @PL -PL ),pr_idem =n (PR @PR -PR ),orth =n (PL @PR ),
    complete =n (PL +PR -ID4 ),trace =float (abs (np .trace (PL )-2 )+abs (np .trace (PR )-2 )),
    eigen =n (GAMMA5 @PL +PL )+n (GAMMA5 @PR -PR ),
    )


def _check_su2 ()->dict :
    rng =np .random .default_rng (0 )
    unit =det =group =lie =0.0 
    for _ in range (20 ):
        a =rng .normal (size =3 )
        t1 ,t2 =rng .uniform (0 ,2 *np .pi ),rng .uniform (0 ,2 *np .pi )
        U =su2 (a ,t1 )
        unit =max (unit ,float (np .max (np .abs (U .conj ().T @U -I2 ))))
        det =max (det ,abs (np .linalg .det (U )-1 ))
        group =max (group ,float (np .max (np .abs (su2 (a ,t1 )@su2 (a ,t2 )-su2 (a ,t1 +t2 )))))
    eps =np .zeros ((3 ,3 ,3 ))
    eps [0 ,1 ,2 ]=eps [1 ,2 ,0 ]=eps [2 ,0 ,1 ]=1 
    eps [1 ,0 ,2 ]=eps [2 ,1 ,0 ]=eps [0 ,2 ,1 ]=-1 
    for i in range (3 ):
        for j in range (3 ):
            comm =0.25 *(SIG [i ]@SIG [j ]-SIG [j ]@SIG [i ])
            target =1j *sum (eps [i ,j ,k ]*0.5 *SIG [k ]for k in range (3 ))
            lie =max (lie ,float (np .max (np .abs (comm -target ))))
    return dict (unitarity =unit ,det =det ,group_law =group ,lie_algebra =lie )


def _check_larmor ()->dict :
    rng =np .random .default_rng (1 )
    B =np .array ([0.3 ,-0.4 ,1.0 ])
    mu ,dt =1.7 ,0.37 
    worst =0.0 
    U =su2 (B ,-mu *np .linalg .norm (B )*dt )# H = -mu B·Sigma
    for _ in range (10 ):
        psi =rng .normal (size =2 )+1j *rng .normal (size =2 )
        psi /=np .linalg .norm (psi )
        out =U @psi 
        s0 =np .array ([float (np .real (psi .conj ()@S @psi ))for S in SIG ])
        st =np .array ([float (np .real (out .conj ()@S @out ))for S in SIG ])
        # 经典进动：绕 B̂ 转 ω dt
        n =B /np .linalg .norm (B )
        # Rodrigues 公式
        K =np .array ([[0 ,-n [2 ],n [1 ]],[n [2 ],0 ,-n [0 ]],[-n [1 ],n [0 ],0 ]])
        ang =-mu *np .linalg .norm (B )*dt 
        R =np .eye (3 )+np .sin (ang )*K +(1 -np .cos (ang ))*(K @K )
        worst =max (worst ,float (np .max (np .abs (st -R @s0 ))))
    return dict (expectation_vs_classical =worst )



def _check_chirality ()->dict :
# 纯左手初态：(1,0,0,0)
    psi =np .zeros (4 ,dtype =complex )
    psi [0 ]=1.0 
    # m = 0：手性守恒（β 项为零）
    H0 =GAMMA [0 ]@GAMMA [1 ]*0.7 
    U0 =_expm (-1j *H0 *2.3 )
    g5_0 =float (np .real ((U0 @psi ).conj ()@GAMMA5 @(U0 @psi )))
    # m > 0, p = 0：⟨γ5⟩(t) = −cos(2mt)
    m ,t =0.31 ,1.9 
    Um =np .cos (m *t )*ID4 -1j *np .sin (m *t )*BETA 
    g5_m =float (np .real ((Um @psi ).conj ()@GAMMA5 @(Um @psi )))
    return dict (chirality_massless =abs (g5_0 +1.0 ),chirality_massive =abs (g5_m +np .cos (2 *m *t )))


def _expm (A :np .ndarray )->np .ndarray :
    w ,v =np .linalg .eig (A )
    return v @np .diag (np .exp (w ))@np .linalg .inv (v )


def _check_ward ()->dict :
    """双模叠加态上 ∂_μ j^μ_5 = 2 i m ψ̄γ5ψ。"""
    rng =np .random .default_rng (2 )
    m =0.42 
    moms =[np .array ([0.9 ,-0.3 ,0.5 ]),np .array ([-0.4 ,0.8 ,0.2 ])]
    us ,ubs ,p4 =[],[],[]
    for p3 in moms :
        p0 =np .sqrt (p3 @p3 +m *m )
        pslash =p0 *GAMMA [0 ]-sum (p3 [i ]*GAMMA [i +1 ]for i in range (3 ))
        u0 =rng .normal (size =4 )+1j *rng .normal (size =4 )
        u =(pslash +m *ID4 )@u0 
        us .append (u /np .linalg .norm (u ))
        ubs .append (us [-1 ].conj ()@GAMMA [0 ])
        p4 .append (np .array ([p0 ,-p3 [0 ],-p3 [1 ],-p3 [2 ]]))# 协变分量
    lhs =0j 
    rhs =0j 
    for a in range (2 ):
        for b in range (2 ):
            dp =p4 [b ]-p4 [a ]
            lhs +=1j *sum (dp [mu ]*(ubs [b ]@GAMMA [mu ]@GAMMA5 @us [a ])for mu in range (4 ))
            rhs +=2j *m *(ubs [b ]@GAMMA5 @us [a ])
    return dict (ward_residual =float (abs (lhs -rhs )/max (abs (lhs ),abs (rhs ),1e-12 )),
    lhs_magnitude =float (abs (lhs )))


def _check_unitarity ()->dict :
    rng =np .random .default_rng (3 )
    G =3 
    x =(rng .normal (size =(2 ,4 ,4 *G ))+1j *rng .normal (size =(2 ,4 ,4 *G )))
    params =dict (
    theta_L =rng .uniform (-1 ,1 ,G ),axis_L =rng .normal (size =(3 ,G )),
    theta_R =rng .uniform (-1 ,1 ,G ),axis_R =rng .normal (size =(3 ,G )),
    B =rng .normal (size =(3 ,G )),mu =rng .uniform (0.5 ,2 ,G ),
    mass =rng .uniform (0 ,0.5 ,G ),gamma =np .zeros (G ),
    )
    dt =0.13 
    y0 =spin_chirality_numpy_forward (x ,params ,dt ,absorption =False )
    # Γ = 0 时严格等范；Γ > 0 时按 e^{−Γdt} 衰减
    err_unit =float (np .max (np .abs (np .linalg .norm (y0 .reshape (-1 ,4 *G ),axis =-1 )-
    np .linalg .norm (x .reshape (-1 ,4 *G ),axis =-1 ))))
    params2 =dict (params )
    params2 ["gamma"]=np .full (G ,0.7 )
    y1 =spin_chirality_numpy_forward (x ,params2 ,dt ,absorption =True )
    expected =np .exp (-0.7 *dt )*np .linalg .norm (x .reshape (-1 ,4 *G ),axis =-1 )
    err_abs =float (np .max (np .abs (np .linalg .norm (y1 .reshape (-1 ,4 *G ),axis =-1 )-expected )))
    return dict (unitarity =err_unit ,absorption_law =err_abs )


def _check_gradcheck ()->dict :
    if not operator.HAS_TORCH :
        return {"skipped_no_torch":0.0 }
    operator.torch .manual_seed (0 )
    G =2 
    op =operator.SpinChiralityOperator (SpinChiralityConfig (dim =4 *G ,dt =0.1 ),dtype =operator.torch .complex128 )
    x =(operator.torch .randn (2 ,3 ,4 *G ,dtype =operator.torch .float64 )+
    1j *operator.torch .randn (2 ,3 ,4 *G ,dtype =operator.torch .float64 )).requires_grad_ (True )

    def loss (t :operator.torch .Tensor )->operator.torch .Tensor :
        y =op (t )
        return (y .real **2 +y .imag **2 *0.5 ).sum ()

        # 复输入的有限差分：分别扰动实部与虚部
    eps =1e-6 
    base =loss (x ).item ()
    xr =x .detach ().clone ()
    gx =operator.torch .autograd .grad (loss (x ),x )[0 ]
    worst =0.0 
    for idx in [(0 ,0 ,0 ),(1 ,2 ,3 ),(0 ,1 ,4 *G -1 )]:
        for part in ("real","imag"):
            xp ,xm =xr .clone (),xr .clone ()
            if part =="real":
                xp [idx ]+=eps ;xm [idx ]-=eps 
            else :
                xp [idx ]+=1j *eps ;xm [idx ]-=1j *eps 
            fd =(loss (xp ).item ()-loss (xm ).item ())/(2 *eps )
            if part =="real":
                ana =float (gx [idx ].real )
            else :
                ana =float (gx [idx ].imag )
            worst =max (worst ,abs (fd -ana )/max (abs (fd ),abs (ana ),1e-8 ))
    return dict (gradcheck_rel =worst )


def _check_exact_free_evolution ()->dict :
    """自由演化精确性：[Σ_i,β]=0，故 e^{-i(-μB·Σ+mβ)dt} = e^{-imβdt} e^{+iμB·Σdt}。"""
    Sig =[(0.5 *np .block ([[S ,np .zeros ((2 ,2 ))],[np .zeros ((2 ,2 )),S ]]))for S in SIG ]
    comm =max (float (np .max (np .abs (Sg @BETA -BETA @Sg )))for Sg in Sig )
    rng =np .random .default_rng (4 )
    mu ,mass ,dt =1.3 ,0.42 ,0.37 
    B =np .array ([0.3 ,-0.4 ,1.0 ])
    H =-mu *sum (B [i ]*Sig [i ]for i in range (3 ))+mass *BETA 
    U_exact =_expm (-1j *H *dt )
    # 模块的前向（关掉手性旋转）
    psi =rng .normal (size =4 )+1j *rng .normal (size =4 )
    params =dict (theta_L =np .zeros (1 ),axis_L =np .zeros ((3 ,1 )),
    theta_R =np .zeros (1 ),axis_R =np .zeros ((3 ,1 )),
    B =B .reshape (3 ,1 ),mu =np .array ([mu ]),mass =np .array ([mass ]),
    gamma =np .zeros (1 ))
    y =spin_chirality_numpy_forward (psi .reshape (1 ,1 ,4 ),params ,dt ,absorption =False ).reshape (4 )
    return dict (commutator =comm ,exact_free_evolution =float (np .max (np .abs (y -U_exact @psi ))))


_G5_2D =1j *S1 @S2 # 1+1D：γ⁵ = iγ₁γ₂ = −σ₃


def _wilson_2d_kernel (L :int ,nflux :int ,m :float =0.0 ,r :float =1.0 )->np .ndarray :
    """L×L 环面上带总磁通 2π·nflux 的 Wilson–Dirac 核算符 A = D_W − 1。

    规范由磁通量子化定出：θ = 2πn/L²，U₁(x,y) = e^{−iθy}，U₂ 只在 y = L−1 一行带
    e^{2πinx/L}，于是每个 plaquette 相位都是 θ、总磁通 = 2πn。反向跃迁必须用**源点**
    链接的共轭，否则 γ⁵-Hermiticity 被破坏。
    """
    th =2.0 *np .pi *nflux /L **2 
    site =lambda x ,y :(y %L )*L +(x %L )
    A =np .zeros ((2 *L *L ,2 *L *L ),dtype =complex )
    for y in range (L ):
        for x in range (L ):
            b =slice (2 *site (x ,y ),2 *site (x ,y )+2 )
            A [b ,b ]+=(m +2 *r )*I2 
            U1 =np .exp (-1j *th *y )# +x 链接
            b2 =slice (2 *site (x +1 ,y ),2 *site (x +1 ,y )+2 )
            A [b ,b2 ]+=(S1 /2 -r /2 *I2 )*U1 
            b2 =slice (2 *site (x -1 ,y ),2 *site (x -1 ,y )+2 )
            A [b ,b2 ]+=(-S1 /2 -r /2 *I2 )*np .conj (U1 )
            U2 =np .exp (1j *2.0 *np .pi *nflux *x /L )if y ==L -1 else 1.0 # +y 链接（Dirac 弦在缝上）
            b2 =slice (2 *site (x ,y +1 ),2 *site (x ,y +1 )+2 )
            A [b ,b2 ]+=(S2 /2 -r /2 *I2 )*U2 
            U2_back =np .conj (np .exp (1j *2.0 *np .pi *nflux *x /L ))if y ==0 else 1.0 
            b2 =slice (2 *site (x ,y -1 ),2 *site (x ,y -1 )+2 )
            A [b ,b2 ]+=(-S2 /2 -r /2 *I2 )*U2_back 
    return A -np .eye (2 *L *L )


def _index_at (L :int ,nflux :float ):
    """给定磁通（可为小数）读一次指标：返回 (净手性, 惯性, GW 残差, H 的本征谱)。"""
    G =np .kron (np .eye (L *L ),_G5_2D )
    dim =2 *L *L 
    H =G @_wilson_2d_kernel (L ,nflux )
    w ,v =np .linalg .eigh (H )
    D =0.5 *(np .eye (dim )+G @(v @np .diag (np .sign (w ))@v .conj ().T ))
    gw =float (np .max (np .abs (D @G +G @D -2.0 *D @G @D )))
    _ ,s ,vt =np .linalg .svd (D )
    ker =vt .conj ().T [:,s <1e-8 ]
    idx_chir =float (sum (np .real (np .vdot (ker [:,i ],G @ker [:,i ]))for i in range (ker .shape [1 ])))
    idx_inertia =float (np .sum (w <0 ))-0.5 *dim 
    return idx_chir ,idx_inertia ,gw ,w 


def check_flux_index (L :int =8 ,fluxes =(0 ,1 ,-1 ,2 ))->dict :
    """指标定理的直接检验：1+1D 环面上 index(D_ov) = 磁通量子数 n。

    对每个磁通量子数建核算符 A，取 H = γ⁵A 的本征分解做 sign(H)，组装
    overlap D_ov = ½(1 + γ⁵ sign(γ⁵A))（满足 Ginsparg–Wilson），再用两种独立算法
    读指标：

        净手性   index = Tr(γ⁵ P_ker)，P_ker 为 D_ov 零空间的投影
        惯性     index = n_neg(H) − dim/2（Sylvester 惯性）

    两者必须相等，且都等于 n。返回三项最大残差（全为 0 即通过）。
    """
    e_idx =e_agree =e_gw =0.0 
    for n in fluxes :
        idx_chir ,idx_inertia ,gw ,_ =_index_at (L ,n )
        e_gw =max (e_gw ,gw )
        e_idx =max (e_idx ,abs (idx_chir -n ),abs (idx_inertia -n ))
        e_agree =max (e_agree ,abs (idx_chir -idx_inertia ))
    return {"index_vs_flux":e_idx ,"inertia_vs_chirality":e_agree ,"gw_residual":e_gw }


def _track_levels (L :int ,nflux :float ,steps :int ):
    """沿磁通 0 → nflux 绝热演化，跟踪"负本征值个数"这个整型计数。

    为什么不按本征矢贴标签：谱是简并的（L=8 时 −2.798 四重、−2.613 三重），简并子
    空间里的基由 eigh 任取，相邻步的重叠只有约 0.5，标签会随机跳。能级连续性真正
    可靠的体现是这个整数本身——它只在某条能级**真的穿过零**时才改变，跳变的方向
    就是穿越的方向、跳变的大小就是同时穿越的条数。于是逐格点量它、记录每次跳变。

    返回 (净穿越, 事件列表 [(磁通, 跳变)], 最大单次跳变)。
    """
    def n_neg (phi :float )->int :
        w =np .linalg .eigvalsh (np .kron (np .eye (L *L ),_G5_2D )@_wilson_2d_kernel (L ,phi ))
        return int (np .sum (w <0 ))

    prev =n_neg (0.0 )
    events =[]
    for k in range (1 ,steps +1 ):
        flux =nflux *k /steps 
        cur =n_neg (flux )
        if cur !=prev :
            events .append ((float (flux ),int (cur -prev )))
        prev =cur 
    flow =float (sum (d for _ ,d in events ))
    jump =float (max ((abs (d )for _ ,d in events ),default =0 ))
    return flow ,events ,jump 


def check_spectral_flow (L :int =8 ,fluxes =(1 ,2 ,-1 ),steps :int =40 )->dict :
    """谱流计数：沿磁通绝热演化跟踪能级穿越，净穿越 = 指标 = 磁通量子数。

    这是与 check_flux_index 相互独立的一条路径：后者在固定磁通下直接读 overlap 算符
    的指标（零空间净手性 / 惯性），前者让磁通从 0 连续变到 n，逐步跟踪负本征值个数，
    每次跳变记一次能级穿越（方向即跳变正负）。

    「跟踪连续性」的正确形式是跟踪这个整数而不是逐条本征矢：谱有简并（L=8 时
    −2.798 四重、−2.613 三重），简并基的选取是任意的，按矢量贴标签必然乱；而整数
    计数只在能级真的穿过零时改变，既连续又与基无关。

    返回三项残差（全为 0 即通过）：谱流 vs 磁通量子数、谱流 vs 固定磁通指标、
    最大单次跳变（> 1 表示步长太粗、多条能级同时穿越）。
    """
    e_flux =e_index =0.0 
    jump =0.0 
    for n in fluxes :
        flow ,_ ,j =_track_levels (L ,float (n ),steps )
        idx_chir ,_ ,_ ,_ =_index_at (L ,n )
        e_flux =max (e_flux ,abs (flow -n ))
        e_index =max (e_index ,abs (flow -idx_chir ))
        jump =max (jump ,j )
    return {"flow_vs_flux":e_flux ,"flow_vs_index":e_index ,"max_jump":jump }


def _set_nonz_axes (op :"SpinChiralityOperator")->None :
    """为测试构造含 y 分量（σ₂）的非对称一般 3D 规范/磁场轴。"""
    G =op .config .n_groups 
    with operator.torch .no_grad ():
        for g in range (G ):
            op .axis_L [g ].copy_ (operator.torch .tensor ([0.3 +0.2 *g ,1.1 -0.3 *g ,-0.5 ],dtype =op .axis_L .dtype ,device =op .axis_L .device ))
            op .axis_R [g ].copy_ (operator.torch .tensor ([-0.7 ,0.9 +0.1 *g ,0.4 -0.2 *g ],dtype =op .axis_R .dtype ,device =op .axis_R .device ))
            op .B [g ].copy_ (operator.torch .tensor ([0.4 ,-0.8 +0.2 *g ,1.1 ],dtype =op .B .dtype ,device =op .B .device ))

def _check_sequence_grad ()->dict :
    """序列模式：非 z 轴一般传播子上自定义反向 vs autograd，及有限差分抽查。"""
    operator.torch .manual_seed (0 )
    G ,L ,B =2 ,6 ,2 
    op =operator.SpinChiralityOperator (SpinChiralityConfig (dim =4 *G ,dt =0.1 ))
    _set_nonz_axes (op )
    M =operator.propagator_torch (op ).detach ().requires_grad_ (True )
    u =(operator.torch .randn (B ,L ,4 *G ,dtype =operator.torch .float64 )
    +1j *operator.torch .randn (B ,L ,4 *G ,dtype =operator.torch .float64 )).requires_grad_ (True )
    c =operator.torch .tensor (0.7 ,dtype =operator.torch .float64 ,requires_grad =True )
    go =(operator.torch .randn (B ,L ,4 *G ,dtype =operator.torch .float64 )
    +1j *operator.torch .randn (B ,L ,4 *G ,dtype =operator.torch .float64 ))

    y =operator.SequenceFunction .apply (u ,M ,c )
    g_custom =operator.torch .autograd .grad (y ,[u ,M ,c ],go )
    y2 =operator.sequence_sequential_torch (u ,M ,c )
    g_auto =operator.torch .autograd .grad (y2 ,[u ,M ,c ],go )
    err =max (float ((a -b ).abs ().max ())for a ,b in zip (g_custom ,g_auto ))

    def loss_of (uu ):
        yy =operator.sequence_sequential_torch (uu ,M ,c )
        return (go .conj ()*yy ).real .sum ()

    eps =1e-6 
    idx =(0 ,0 ,0 )
    up =u .detach ().clone ();um =u .detach ().clone ()
    up [idx ]+=eps ;um [idx ]-=eps 
    fd =float (((loss_of (up )-loss_of (um ))/(2 *eps )).detach ())
    ana =float (g_custom [0 ][idx ].real )
    return dict (custom_vs_autograd =err ,fd_vs_analytic =abs (fd -ana )/max (abs (fd ),abs (ana ),1e-8 ))


def _check_sequence_triton ()->dict :
    """三重对齐：NumPy 黄金 vs torch 扫描 vs Triton 核；非 z 轴反向对比实表示 autograd。"""
    if not operator.torch .cuda .is_available ():
        return {"skipped_no_cuda":0.0 }
    operator.torch .manual_seed (0 )
    G ,L ,B =3 ,10 ,4 
    op =operator.SpinChiralityOperator (SpinChiralityConfig (dim =4 *G ,dt =0.1 ))
    _set_nonz_axes (op )
    M =operator.propagator_torch (op ).detach ()
    u =(operator.torch .randn (B ,L ,4 *G ,dtype =operator.torch .float64 ,device ="cuda")
    +1j *operator.torch .randn (B ,L ,4 *G ,dtype =operator.torch .float64 ,device ="cuda"))
    c =0.7 
    y_torch =operator.sequence_scan_torch (u ,M .to ("cuda"),c )
    y_tri =operator.sequence_triton_forward (u ,M .to ("cuda"),c )
    y_np =operator.torch .tensor (sequence_numpy_forward (u .cpu ().numpy (),M .cpu ().numpy (),c ),device ="cuda")
    err =lambda a ,b :float ((a -b ).abs ().max ())
    e1 =err (y_np ,y_torch )
    e2 =err (y_np ,y_tri )

    # 反向：同一上游梯度，实表示 autograd vs Triton
    go =operator.torch .randn_like (u )
    Mr =operator._c2r_mat (M .to ("cuda")).detach ().requires_grad_ (True )
    ur =operator._c2r_vec (u ).detach ().requires_grad_ (True )
    cr =operator.torch .tensor ([c ],device ="cuda",dtype =operator.torch .float64 ,requires_grad =True )
    s =operator.torch .zeros (B ,G ,8 ,device ="cuda",dtype =operator.torch .float64 )
    outs =[]
    for n in range (L ):
        s =operator.torch .einsum ("gij,bgj->bgi",Mr ,s )+cr [0 ]*ur [:,n ].view (B ,G ,8 )
        outs .append (s .reshape (B ,8 *G ))
    y_ref =operator.torch .stack (outs ,1 )
    g_ur ,g_Mr ,g_cr =operator.torch .autograd .grad (y_ref ,[ur ,Mr ,cr ],operator._c2r_vec (go ))
    dUr ,dMr ,dC =operator.sequence_triton_backward (go ,u ,y_tri .detach (),M .to ("cuda"),c )
    return dict (numpy_vs_torch =e1 ,numpy_vs_triton =e2 ,
    bwd_du =err (dUr ,g_ur ),bwd_dm =err (dMr ,g_Mr ),bwd_dc =err (dC ,g_cr ))


def _check_analytic_adjoint ()->dict :
    """P13：非 z 轴一般传播子上解析伴随 Function vs 重计算 Function（同一上游梯度）。"""
    operator.torch .manual_seed (0 )
    G ,L ,B =2 ,8 ,2 
    op =operator.SpinChiralityOperator (SpinChiralityConfig (dim =4 *G ,dt =0.1 ))
    _set_nonz_axes (op )
    M =operator.propagator_torch (op ).detach ().requires_grad_ (True )
    u =(operator.torch .randn (B ,L ,4 *G ,dtype =operator.torch .float64 )
    +1j *operator.torch .randn (B ,L ,4 *G ,dtype =operator.torch .float64 )).requires_grad_ (True )
    c =operator.torch .tensor (0.7 ,dtype =operator.torch .float64 ,requires_grad =True )
    go =(operator.torch .randn (B ,L ,4 *G ,dtype =operator.torch .float64 )
    +1j *operator.torch .randn (B ,L ,4 *G ,dtype =operator.torch .float64 ))
    y1 =operator.AnalyticSequenceFunction .apply (u ,M ,c )
    g1 =operator.torch .autograd .grad (y1 ,[u ,M ,c ],go )
    y2 =operator.SequenceFunction .apply (u ,M ,c )
    g2 =operator.torch .autograd .grad (y2 ,[u ,M ,c ],go )
    e_u =float ((g1 [0 ]-g2 [0 ]).abs ().max ())
    e_m =float ((g1 [1 ]-g2 [1 ]).abs ().max ())
    e_c =float ((g1 [2 ]-g2 [2 ]).abs ().max ())
    # 同时给出对 y 的前向一致性
    e_y =float ((y1 -y2 ).detach ().abs ().max ())
    return dict (analytic_vs_recompute_u =e_u ,analytic_vs_recompute_M =e_m ,
    analytic_vs_recompute_c =e_c ,fwd =e_y )



def _check_chirality_conservation ()->dict :
    """物理判据：非 z 轴下 m=0 时手性荷沿序列守恒；m>0 时以 2m 频率振荡。"""
    if not operator.HAS_TRITON :
        return {"skipped_no_triton":0.0 }
    if not operator.torch .cuda .is_available ():
        return {"skipped_no_cuda":0.0 }
    operator.torch .manual_seed (0 )
    G ,L ,B =2 ,64 ,4 
    op =operator.SpinChiralityOperator (SpinChiralityConfig (dim =4 *G ,dt =0.1 ))
    _set_nonz_axes (op )
    with operator.torch .no_grad ():
        op .mass .zero_ ()
        op .gamma .fill_ (-20.0 )# 关掉吸收：e^{-Γdt} ≈ 1
    M0 =operator.propagator_torch (op ).detach ()
    # 齐次演化：只有第 0 步有源（给定初始态），之后无源
    u =operator.torch .zeros (B ,L ,4 *G ,dtype =operator.torch .complex128 ,device ="cuda")
    u [:,0 ]=(operator.torch .randn (B ,4 *G ,dtype =operator.torch .float64 ,device ="cuda")
    +1j *operator.torch .randn (B ,4 *G ,dtype =operator.torch .float64 ,device ="cuda"))
    y =operator.sequence_triton_forward (u ,M0 .to ("cuda"),0.7 )
    q5 =operator.sequence_axial_charge (y )
    scale =float (q5 .abs ().max ())+1e-30 
    drift =float ((q5 -q5 [:,:1 ]).abs ().max ())/scale 
    # m>0：数值上应与 −cos(2mt) 型振荡一致（相对单调变化）
    with operator.torch .no_grad ():
        op .mass .fill_ (0.3 )
    Mm =operator.propagator_torch (op ).detach ()
    y2 =operator.sequence_triton_forward (u ,Mm .to ("cuda"),0.7 )
    q52 =operator.sequence_axial_charge (y2 )
    osc =float ((q52 .max ()-q52 .min ())/(q52 .abs ().max ()+1e-30 ))
    return dict (m0_relative_drift =drift ,m_gt0_swing_magnitude =osc )


def _check_index_4d ()->dict :
    """P17：3+1D 指标——FLSG 单瞬子背景下的 overlap 指标应为 −1、反瞬子为 +1。

    计算在 `lattice4d` 里（FFT-Schur 惯性法，8N⁴ 维稀疏算符，核心维与 N 无关）；
    这里只负责调用与归一。缺 scipy 或模块不可用时记为跳过（不算失败）。
    """
    if __package__ :
        from .import lattice4d 
    else :
        try :
            import lattice4d 
        except ModuleNotFoundError as exc :
            if exc .name !="lattice4d":
                raise 
            return {"skipped_no_lattice":0.0 }
    if not getattr (lattice4d ,"HAS_SCIPY",False ):
        return {"skipped_no_scipy":0.0 }
    return lattice4d .check_index_4d (N =8 ,R =2.5 )


def _check_sequence ()->dict :
    """序列模式：序贯 vs 扫描 vs 黄金，及与一步物理的一致性。"""
    rng =np .random .default_rng (7 )
    G ,dt ,L ,B =4 ,0.1 ,12 ,3 
    params =dict (theta_L =rng .uniform (-1 ,1 ,G ),axis_L =rng .normal (size =(3 ,G )),
    theta_R =rng .uniform (-1 ,1 ,G ),axis_R =rng .normal (size =(3 ,G )),
    B =rng .normal (size =(3 ,G )),mu =rng .uniform (0.5 ,2 ,G ),
    mass =rng .uniform (0 ,0.5 ,G ),gamma =np .full (G ,0.3 ))
    M =propagator_numpy (params ,dt ,absorption =True ,n_groups =G )
    u =rng .normal (size =(B ,L ,4 *G ))+1j *rng .normal (size =(B ,L ,4 *G ))
    c =0.7 
    y_seq =sequence_numpy_forward (u ,M ,c )
    y_scan =sequence_scan_numpy (u ,M ,c )
    err =float (np .max (np .abs (y_seq -y_scan )))
    # 一步一致性：M 作用一次 = 模块的一步前向
    x =u [:,0 ]
    y_step =spin_chirality_numpy_forward (x .reshape (B ,1 ,4 *G ),params ,dt ).reshape (B ,4 *G )
    y_mat =np .einsum ("gij,bgj->bgi",M ,x .reshape (B ,G ,4 )).reshape (B ,4 *G )
    return dict (scan_vs_seq =err ,step_vs_propagator =float (np .max (np .abs (y_step -y_mat ))))


def _check_quaternion_su2 ()->dict :
    """P15：四元数原语 vs 2×2 复矩阵（作用 / 共轭 / 复合 / 酉性）。"""
    rng =np .random .default_rng (0 )
    e_apply =e_conj =e_comp =e_unit =0.0 
    for _ in range (20 ):
        ax1 ,ax2 =rng .normal (size =3 ),rng .normal (size =3 )
        t1 ,t2 =rng .uniform (-2 ,2 ),rng .uniform (-2 ,2 )
        z =rng .normal (size =2 )+1j *rng .normal (size =2 )
        q1 ,q2 =su2_quat (ax1 ,t1 ),su2_quat (ax2 ,t2 )
        U1 ,U2 =su2 (ax1 ,t1 ),su2 (ax2 ,t2 )
        e_apply =max (e_apply ,float (np .max (np .abs (quat_apply (q1 ,z )-U1 @z ))))
        e_conj =max (e_conj ,float (np .max (np .abs (quat_apply (quat_conj (q1 ),z )-U1 .conj ().T @z ))))
        e_comp =max (e_comp ,float (np .max (np .abs (quat_apply (quat_mul (q2 ,q1 ),z )-U1 @(U2 @z )))))
        e_unit =max (e_unit ,abs (float (np .linalg .norm (q1 ))-1.0 ))
    return dict (apply =e_apply ,conj_is_Rdag =e_conj ,composition =e_comp ,unit_norm =e_unit )


def _check_anomaly_bookkeeping ()->dict :
    """P16：反常记账与格点指标的归一化一致性。

    格点上验证过：一个 SU(2) 瞬子的 overlap 指标 = 1（index_4d_instanton.py），
    对应 ∫F^a F̃^a d⁴x = 32π²/g²。代入 ΔQ5 = (g²/16π²)∫F F̃ 应得 ΔQ5 = 2·index，
    并且**与 g 无关**——这是系数约定自洽的非平凡判据（g² 必须被 1/g² 抵消）。
    """
    index =1.0 # 格点实测值
    out ={}
    for g in (0.3 ,1.0 ,2.5 ):
        int_ff =32.0 *np .pi **2 /(g *g )# 单瞬子的 ∫F F̃
        dq5 =anomaly_axial_charge_step (0.0 ,int_ff ,g ,1.0 )
        out [f"ΔQ5(g={g }) vs 2·index"]=abs (dq5 -2.0 *index )
    E =np .array ([1.0 ,0.0 ,0.0 ])
    B =np .array ([0.0 ,2.0 ,0.0 ])
    out ["ff 约定 4E·B"]=abs (ff_from_eb (E ,B )-4.0 *float (E @B ))
    out ["正交时 ff 为零"]=abs (ff_from_eb (np .array ([1.0 ,0.0 ,0.0 ]),np .array ([0.0 ,1.0 ,0.0 ])))
    return out 



def _check_fujikawa_coefficient ()->dict :
    """P18：反常系数 g²/16π² 的热核（Fujikawa）推导与数值校验。

    欧氏约定：{γ_μ,γ_ν}=2δ_{μν}，γ5=γ0γ1γ2γ3，tr(γ5γ0γ1γ2γ3)=+4，
    σ_{μν}=(i/2)[γ_μ,γ_ν]。把 D̸² 写成 D²+X，X=−(i/2)σ_{μν}F_{μν}，则在平面波基下

        A = lim_{M→∞} tr[γ5 e^{D̸²/M²}]
          = ∫d⁴p/(2π)⁴ e^{−p²/M²}·tr[γ5X²]/(2M⁴)     （trγ5 与 trγ5X 皆为零）
          = tr[γ5X²]/(32π²) = ε^{μνρσ}F_{μν}F_{ρσ}/(32π²) = F F̃/(16π²)

    即 ∂_μ j^5_μ = (g²/16π²)F^a_{μν}F̃^{aμν}（g 已含在 F 里），正是 P16/abnormal
    记账里用的那个系数——P18 把它从"约定"变成"算出来的"。

    逐项校验：γ 约定、tr[γ5σ_{μν}σ_{ρσ}]=−4ε^{μνρσ}、tr[γ5X²]=ε^{μνρσ}F_{μν}F_{ρσ}、
    高斯积分因子 ∫d⁴p/(2π)⁴e^{−p²/M²}=M⁴/(16π²)、以及最终系数与 ff_from_eb 的 E·B 链。
    """
    s1 =np .array ([[0 ,1 ],[1 ,0 ]],dtype =complex )
    s2 =np .array ([[0 ,-1j ],[1j ,0 ]],dtype =complex )
    s3 =np .array ([[1 ,0 ],[0 ,-1 ]],dtype =complex )
    i2 ,z2 =np .eye (2 ,dtype =complex ),np .zeros ((2 ,2 ),dtype =complex )

    def gam_of (s ):
        return np .block ([[z2 ,-1j *s ],[1j *s ,z2 ]])

    gam =(gam_of (s1 ),gam_of (s2 ),gam_of (s3 ),np .block ([[i2 ,z2 ],[z2 ,-i2 ]]))
    g5 =gam [0 ]@gam [1 ]@gam [2 ]@gam [3 ]

    sig =np .zeros ((4 ,4 ,4 ,4 ),dtype =complex )
    for m in range (4 ):
        for n in range (4 ):
            sig [m ,n ]=0.5j *(gam [m ]@gam [n ]-gam [n ]@gam [m ])

    eps =np .zeros ((4 ,4 ,4 ,4 ))
    for a in range (4 ):
        for b in range (4 ):
            for c in range (4 ):
                for d in range (4 ):
                    t =(a ,b ,c ,d )
                    if sorted (t )!=[0 ,1 ,2 ,3 ]:
                        continue 
                    sgn =1 
                    for i in range (4 ):
                        for j in range (i +1 ,4 ):
                            if t [i ]>t [j ]:
                                sgn =-sgn 
                    eps [a ,b ,c ,d ]=sgn 

                    # 1) γ 约定
    e_gamma =abs (np .trace (g5 @gam [0 ]@gam [1 ]@gam [2 ]@gam [3 ]).real -4.0 )

    # 2a) tr[γ5] = 0 与 tr[γ5σ_{μν}] = 0：展开里的一阶项为零
    e_first =abs (np .trace (g5 ))
    for m in range (4 ):
        for n in range (4 ):
            e_first =max (e_first ,float (abs (np .trace (g5 @sig [m ,n ]))))

            # 2b) tr[γ5σ_{μν}σ_{ρσ}] = −4ε^{μνρσ}
    e_sigma =0.0 
    for m in range (4 ):
        for n in range (4 ):
            for r in range (4 ):
                for s in range (4 ):
                    v =np .trace (g5 @sig [m ,n ]@sig [r ,s ])
                    e_sigma =max (e_sigma ,float (abs (v +4.0 *eps [m ,n ,r ,s ])))

                    # 3) 常数场 F 上 tr[γ5X²] = ε^{μνρσ}F_{μν}F_{ρσ}
    rng =np .random .default_rng (7 )
    F =rng .normal (size =(4 ,4 ))
    F =F -F .T 
    sF =np .einsum ("mnab,mn->ab",sig ,F )
    X =-0.5j *sF 
    tr5x2 =np .trace (g5 @X @X )
    eps_ff =float (np .einsum ("abcd,ab,cd->",eps ,F ,F ))
    e_x2 =abs (tr5x2 -eps_ff )

    # 4) 系数：A/(εFF) 应为 1/(32π²)，即 F F̃/(16π²)
    coef =tr5x2 /(32.0 *np .pi **2 )
    e_coef =abs (coef /eps_ff -1.0 /(32.0 *np .pi **2 ))

    # 5) 高斯积分因子 ∫d⁴p/(2π)⁴ e^{−p²/M²} = M⁴/(16π²)：无量纲化为 ∫u e^{−u}du = 1
    uu ,ww =np .polynomial .legendre .leggauss (200 )
    big =40.0 
    u =0.5 *big *(uu +1.0 )
    w =0.5 *big *ww 
    gauss =float (np .sum (w *u *np .exp (-u ))/(1.0 -(big +1.0 )*np .exp (-big )))
    e_gauss =abs (gauss -1.0 )

    # 6) 落到 E·B：ΔQ5 = (g²/16π²)F F̃ = (g²/4π²)E·B
    E =np .array ([0.7 ,0.0 ,0.0 ])
    B =np .array ([0.0 ,0.4 ,0.0 ])
    g ,dt =1.3 ,1.0 
    dq5 =anomaly_axial_charge_step (0.0 ,ff_from_eb (E ,B ),g ,dt )-anomaly_axial_charge_step (
    0.0 ,ff_from_eb (E ,B ),g ,0.0 )
    e_eb =abs (dq5 /dt -(g *g /(4.0 *np .pi **2 ))*float (np .dot (E ,B )))

    return {
    "γ5 归一 tr(γ5γ0γ1γ2γ3)=4":e_gamma ,
    "tr[γ5] = tr[γ5σ] = 0":e_first ,
    "tr[γ5σ σ] = −4ε":e_sigma ,
    "tr[γ5X²] = εFF":e_x2 ,
    "A/(εFF) = 1/32π²":e_coef ,
    "高斯 M⁴/16π²":e_gauss ,
    "ΔQ5/dt = g²E·B/4π²":e_eb ,
    }



def _spin4 ()->tuple :
    """Σ_i = diag(σ_i/2, σ_i/2)：两个手性共用同一个 SU(2) 表示（本基下与 β 对易）。"""
    return tuple (np .block ([[s /2.0 ,Z2 ],[Z2 ,s /2.0 ]])for s in SIG )


def _check_micro_spectrum ()->dict :
    """P19：单步生成元 H = −μB·Σ + mβ 的微观谱与算符代数。

    在 (L↑, L↓, R↑, R↓) 基下 H = diag(−μB/2+m, +μB/2+m, −μB/2−m, +μB/2−m)，
    四个能级 {±(m ± μB/2)} ⇒ 对 E → −E（粒子–空穴）对称。简并结构看极限：
    m=0 时能级 ±μB/2，各自对手性 L/R 二重简并；B=0 时能级 ±m，各自对自旋 ↑/↓ 二重简并；
    两者都不为零时四个能级互不相同（质量把每个自旋能级劈成手性混合的两支）。

    算符代数（决定了这个算符"能做什么"）：
      [Σ_i,Σ_j] = iε_ijk Σ_k   — 自旋是 SU(2) 的生成元，两手性同表示（矢量耦合）
      [Σ_i,β] = 0              — 自旋与手性可交换 ⇒ 质量项不改变自旋、只翻转手性
      {γ5,β} = 0               — 质量项就是手性翻转子，频率 2m（P5）
      [γ5,Σ_i] = 0             — 手性荷与自旋荷是两个独立量子数
      [γ5,α_i] = 0             — α=γ⁰γⁱ 含两个 γ，两次反交换后对易（速度不翻转手性）
    """
    mu ,B ,m =0.7 ,1.3 ,0.42 
    spin =_spin4 ()
    Bv =np .array ([0.0 ,0.0 ,B ])
    H =-mu *sum (Bv [i ]*spin [i ]for i in range (3 ))+m *BETA 

    analytic =np .sort ([m -mu *B /2.0 ,m +mu *B /2.0 ,
    -m -mu *B /2.0 ,-m +mu *B /2.0 ])
    numeric =np .sort (np .linalg .eigvalsh (H ))
    e_spec =float (np .max (np .abs (numeric -analytic )))
    e_ph =float (np .max (np .abs (np .sort (-numeric )-numeric )))

    eps3 =np .zeros ((3 ,3 ,3 ))
    eps3 [0 ,1 ,2 ]=eps3 [1 ,2 ,0 ]=eps3 [2 ,0 ,1 ]=1.0 
    eps3 [0 ,2 ,1 ]=eps3 [2 ,1 ,0 ]=eps3 [1 ,0 ,2 ]=-1.0 
    e_su2 =0.0 
    for i in range (3 ):
        for j in range (3 ):
            lhs =spin [i ]@spin [j ]-spin [j ]@spin [i ]
            rhs =1j *sum (eps3 [i ,j ,k ]*spin [k ]for k in range (3 ))
            e_su2 =max (e_su2 ,float (np .abs (lhs -rhs ).max ()))
    e_beta =max (float (np .abs (spin [i ]@BETA -BETA @spin [i ]).max ())for i in range (3 ))

    # 本征态的手性纯度：质量项不改变对角，故每个本征态都是等权手性叠加，⟨γ5⟩ = 0
    _w ,_v =np .linalg .eigh (H )
    e_pure =max (abs (complex (_v [:,k ].conj ()@GAMMA5 @_v [:,k ]))for k in range (4 ))
    # 本征矢的完整结构：每支有确定自旋 ±1/2，且 L/R 权重各 1/2
    e_spin =0.0 
    e_weight =0.0 
    for _k in range (4 ):
        _sp =complex (_v [:,_k ].conj ()@spin [2 ]@_v [:,_k ]).real 
        e_spin =max (e_spin ,min (abs (_sp -0.5 ),abs (_sp +0.5 )))
        _wl =float (np .sum (np .abs (_v [0 :2 ,_k ])**2 ))
        _wr =float (np .sum (np .abs (_v [2 :4 ,_k ])**2 ))
        e_weight =max (e_weight ,abs (_wl -0.5 ),abs (_wr -0.5 ))

        # 迹/行列式恒等式：tr H = 0，tr H² = 4(m²+(μB/2)²)，det H = (m²−(μB/2)²)²
    _c =mu *B /2.0 
    e_tr =abs (np .trace (H ).real )
    e_tr2 =abs (np .trace (H @H ).real -4.0 *(m *m +_c *_c ))
    e_det =abs (np .linalg .det (H ).real -(m *m -_c *_c )**2 )
    e_spin_comm =float (np .abs (H @spin [2 ]-spin [2 ]@H ).max ())

    e_g5b =float (np .abs (GAMMA5 @BETA +BETA @GAMMA5 ).max ())
    e_g5s =max (float (np .abs (GAMMA5 @spin [i ]-spin [i ]@GAMMA5 ).max ())for i in range (3 ))
    e_g5a =max (float (np .abs (GAMMA5 @ALPHA [i ]-ALPHA [i ]@GAMMA5 ).max ())for i in range (3 ))

    return {
    "四能级 ±(m±μB/2)":e_spec ,
    "粒子–空穴 spec(H)=−spec(H)":e_ph ,
    "[Σ_i,Σ_j]=iεΣ_k":e_su2 ,
    "[Σ_i,β]=0":e_beta ,
    "{γ5,β}=0":e_g5b ,
    "[γ5,Σ_i]=0":e_g5s ,
    "[γ5,α_i]=0":e_g5a ,
    "本征态 ⟨γ5⟩=0（等权手性）":e_pure ,
    "本征矢自旋 ±1/2":e_spin ,
    "本征矢 L/R 权重各 1/2":e_weight ,
    "tr H = 0":e_tr ,
    "tr H² = 4(m²+c²)":e_tr2 ,
    "det H = (m²−c²)²":e_det ,
    "[H,Σ_z]=0（自旋投影守恒）":e_spin_comm ,
    }


def _check_zitterbewegung ()->dict :
    """P20：自由 Dirac 的速度算符与 Zitterbewegung（精确闭式，非微扰）。

    v = α 的本征值恰为 ±1（光速，与 m 无关）；而 [H,α] ≠ 0，故在质量本征态上
    ⟨α⟩ 不守恒。海森堡方程 dα/dt = i[H,α] = 2i(p − αH) 的精确解是

        α(t) = p/H + (α(0) − p/H)·e^{−2iHt}

    振荡频率 2E（NR 极限 2m），振幅 (α(0) − p/H) 就是 Zitterbewegung。
    这条闭式直接核，不需要小参数展开。
    """
    m ,pz =0.35 ,1.7 
    p =np .array ([0.0 ,0.0 ,pz ])
    H =dirac_hamiltonian (p ,m )
    w ,v =np .linalg .eigh (H )

    def u (t ):# e^{−iHt}
        return (v *np .exp (-1j *w *t ))@v .conj ().T 

    def Hinv ():
        return (v *(1.0 /w ))@v .conj ().T 

    e_vel =float (np .max (np .abs (np .sort (np .linalg .eigvalsh (ALPHA [2 ]).real )
    -np .array ([-1.0 ,-1.0 ,1.0 ,1.0 ]))))

    pinv =pz *Hinv ()
    e_zb =0.0 
    for t in (0.3 ,1.1 ,2.7 ):
        lhs =u (t ).conj ().T @ALPHA [2 ]@u (t )# e^{iHt} α e^{−iHt}
        rhs =pinv +(ALPHA [2 ]-pinv )@u (2.0 *t )# 闭式，e^{−2iHt} = u(2t)
        e_zb =max (e_zb ,float (np .abs (lhs -rhs ).max ()))

    E =float (np .sqrt (p @p +m *m ))
    rng =np .random .default_rng (5 )
    psi =rng .normal (size =4 )+1j *rng .normal (size =4 )
    psi /=np .linalg .norm (psi )

    def expval (t ):
        z =u (t )@psi 
        return complex (z .conj ()@ALPHA [2 ]@z )

    e_per =abs (expval (0.4 )-expval (0.4 +np .pi /E ))

    # ZBW 振幅的 2-范数：m → 0 时精确为零（α_z = H/E，闭式的振荡项消失），随 m 单调增
    def _amp (mm ):
        _w ,_v =np .linalg .eigh (dirac_hamiltonian (p ,mm ))
        _hi =(_v *(1.0 /_w ))@_v .conj ().T 
        return float (np .linalg .norm (ALPHA [2 ]-pz *_hi ,2 ))

    e_amp0 =_amp (0.0 )
    e_mono =max (0.0 ,_amp (m )-_amp (1.5 ))

    # 周期平均的 ⟨α_z⟩ 等于 p_z/H（群速度）：把振荡项积掉只剩漂移项
    _ts =np .linspace (0.0 ,np .pi /E ,2000 ,endpoint =False )
    _vals =np .empty (_ts .size )
    for _i ,_t in enumerate (_ts ):
        _z =u (_t )@psi 
        _vals [_i ]=complex (_z .conj ()@ALPHA [2 ]@_z ).real 
    e_mean =abs (float (np .mean (_vals ))-float (np .real (psi .conj ()@pinv @psi )))

    return {
    "α 本征值 = ±1":e_vel ,
    "α(t)=p/H+(α−p/H)e^{−2iHt}":e_zb ,
    "⟨α_z⟩ 周期 π/E":e_per ,
    "m=0 时 ZBW 振幅为 0":e_amp0 ,
    "ZBW 振幅随 m 单调增":e_mono ,
    "周期平均 ⟨α_z⟩ = p_z/H":e_mean ,
    }


_DANGEROUS_CALLS ={"open","exec","eval","compile","system","popen","urlopen",
"remove","rmdir","unlink"}

# 公开 API 的归属：`__all__` 里每个可调用名必须指向某个审计项；不在 P1–P21 内的显式标"专项"
_PUBLIC_COVERAGE ={
"SpinChiralityConfig":"P10 序列扫描",
"SpinChiralityOperator":"P8 可微性",
"spin_chirality_numpy_forward":"P10 序列扫描",
"su2":"P3 SU(2)",
"su2_exp":"P43 零轴光滑性与构造边界",
"su2_generator":"P21 自包含与完整性",
"su2_quat":"P15 四元数 SU(2)",
"apply_su2_spinor":"P10 序列扫描",
"quat_apply":"P15 四元数 SU(2)",
"quat_conj":"P15 四元数 SU(2)",
"quat_mul":"P15 四元数 SU(2)",
"propagator_numpy":"P10 序列扫描",
"propagator_sequence_numpy":"P44 时变规范与对称分裂二阶收敛",
"sequence_numpy_forward":"P10 序列扫描",
"sequence_scan_numpy":"P10 序列扫描",
"ff_from_eb":"P16 反常记账",
"anomaly_axial_charge_step":"P16 反常记账",
"dirac_hamiltonian":"P6 轴矢 Ward",
"larmor_unitary":"P21 自包含与完整性",
"spin_expectation_numpy":"P21 自包含与完整性",
"gauge_link":"P24 规范步离散阶",
"gauge_links":"P24 规范步离散阶",
"RealSpinChiralityOperator":"P45 实数等变包装与手性传感反演",
"real_spin_chirality_numpy_forward":"P45 实数等变包装与手性传感反演",
"fit_chiral_procrustes":"P45 实数等变包装与手性传感反演",
"fit_su2_procrustes":"P45 实数等变包装与手性传感反演",
}

# 硬依赖白名单：标准库 + numpy（torch / triton / scipy 必须包在 try 里）
_HARD_IMPORT_ALLOWED ={"__future__","numpy","itertools","sys","ast","io","os","json"}


def _fn_span (tree ,name ):
    """函数在源码里的 (起始行, 结束行)：用于把扫描器自己的 open 排除掉。"""
    for node in ast .walk (tree ):
        if isinstance (node ,(ast .FunctionDef ,ast .AsyncFunctionDef ))and node .name ==name :
            return node .lineno ,getattr (node ,"end_lineno",node .lineno )
    return 0 ,0 


def _scan_package_sources ():
    """扫包内 .py：返回 (硬依赖, 可选依赖, 危险调用, 文件数)。

    硬依赖 = 不在 try 里的 import（必须装）；可选依赖 = 包在 try 里的 import。
    """
    import os as _os 

    here =_os .path .dirname (_os .path .abspath (operator .__file__ ))
    files =sorted (f for f in _os .listdir (here )if f .endswith (".py"))
    hard ,soft ,bad =set (),set (),[]
    for fname in files :
        with open (_os .path .join (here ,fname ),encoding ="utf-8")as fh :
            tree =ast .parse (fh .read ())
        spans =(_fn_span (tree ,"_scan_package_sources"),_fn_span (tree ,"_check_self_contained"))

        def walk (node ,in_try ):
            for ch in ast .iter_child_nodes (node ):
                if isinstance (ch ,ast .Try ):
                    walk (ch ,True )
                    continue 
                if isinstance (ch ,(ast .Import ,ast .ImportFrom )):
                    if isinstance (ch ,ast .Import ):
                        names =[a .name for a in ch .names ]
                    else :
                        names =[ch .module ]if (ch .module and ch .level ==0 )else []
                    for nm in names :
                        (soft if in_try else hard ).add (nm .split (".")[0 ])
                    continue 
                if isinstance (ch ,ast .Call ):
                    fn =ch .func 
                    nm =(fn .id if isinstance (fn ,ast .Name )
                    else (fn .attr if isinstance (fn ,ast .Attribute )else ""))
                    own =any (lo <=ch .lineno <=hi for lo ,hi in spans )
                    if nm in _DANGEROUS_CALLS and not own :
                        bad .append (f"{fname }:{ch .lineno }:{nm }")
                walk (ch ,in_try )

        walk (tree ,False )
    return hard ,soft ,bad ,len (files )


def _check_self_contained ()->dict :
    """P21：独立性（依赖、外部 I/O）与完整性（公开 API 覆盖、无孤儿导出）。

    独立性：只 import numpy（标准库之外），torch / triton / scipy 全在 try 里；
            包内源码没有任何文件/网络/子进程调用，装一个 numpy 就能跑。
    完整性：`__all__` 每个名字都可解析；每个公开可调用对象在 `_PUBLIC_COVERAGE`
            里有归属（审计项或显式"专项"）；并把此前无人调用的三个公开小工具
            （su2_generator / larmor_unitary / spin_expectation_numpy）真的跑一遍。
    """
    import sys as _sys 

    import hybrid_moa_vl_operator_suite .spin_chirality as pkg 
    allnames =list (getattr (pkg ,"__all__",[]))
    # __version__ 之外的所有公开导出（含子模块）都必须进入 _PUBLIC_COVERAGE
    public =[n for n in allnames if n !="__version__"]

    e_all =float (sum (0 if hasattr (pkg ,n )else 1 for n in allnames ))

    hard ,_soft ,bad ,_n_files =_scan_package_sources ()
    e_dep =float (len (hard -_HARD_IMPORT_ALLOWED ))
    e_io =float (len (bad ))

    item_names ={n for n ,_ in _AUDIT_CHECKS }
    e_cov =float (len (set (public )-set (_PUBLIC_COVERAGE )))
    for v in _PUBLIC_COVERAGE .values ():
        if not v .startswith ("专项")and v not in item_names :
            e_cov +=1.0 

    n_hat =np .array ([0.3 ,-0.7 ,0.64 ],dtype =float )
    n_hat =n_hat /np .linalg .norm (n_hat )
    s =su2_generator (n_hat )
    # exp(−θ·su2_generator(n̂)) == exp(−iθ n̂·σ/2) == su2(n̂, θ)
    eps_g =1e-3 
    t_gen =I2 -eps_g *s +0.5 *(eps_g **2 )*(s @s )-(eps_g **3 /6.0 )*(s @s @s )
    e_gen =max (float (np .abs (s +s .conj ().T ).max ()),
    abs (complex (np .trace (s ))),
    float (np .abs (su2_exp (eps_g *n_hat )-t_gen ).max ()))

    B_vec =np .array ([0.3 ,-1.1 ,1.3 ])
    U =larmor_unitary (B_vec ,0.7 ,0.9 )
    e_uni =max (
    float (np .abs (U .conj ().T @U -np .eye (2 )).max ()),
    float (np .abs (U -su2 (B_vec ,-0.7 *float (np .linalg .norm (B_vec ))*0.9 )).max ()),
    float (np .abs (larmor_unitary (np .zeros (3 ),0.7 ,0.9 )-np .eye (2 )).max ()),
    )

    rng =np .random .default_rng (13 )
    z =rng .normal (size =2 )+1j *rng .normal (size =2 )
    z /=np .linalg .norm (z )
    e_spin =float (np .abs (spin_expectation_numpy (z )
    -np .array ([complex (z .conj ()@SIG [i ]@z )for i in range (3 )])).max ())

    return {
    "__all__ 全解析":e_all ,
    "硬依赖 ⊆ 标准库+numpy":e_dep ,
    "无外部 I/O":e_io ,
    "公开 API 覆盖表完整":e_cov ,
    "su2_generator 反厄米无迹":e_gen ,
    "larmor_unitary 酉":e_uni ,
    "spin_expectation_numpy vs ψ†σψ":e_spin ,
    }



def _lattice1d ():
    """取 lattice1d 模块（包内形态或单文件同目录形态），拿不到就返回 None。"""
    if __package__ :
        from .import lattice1d 
    else :
        try :
            import lattice1d 
        except ModuleNotFoundError as exc :
            if exc .name !="lattice1d":
                raise 
            return None 
    return lattice1d 


def _check_lattice_1d ()->dict :
    """P22：1+1D 色散关系与费米子倍增。

    这一项是「把空间维度补上」的第一块：给内部演化加一条真的空间方向（最近邻跃迁）。
    naive 离散（r=0）在 k=0 与 k=π 各有一个同质量狄拉克点（倍增）；Wilson 项（r=1）
    把 k=π 那支的质量抬到 m+2r，倍增消失。数值谱与 E(k)=±√(sin²k+(m+r(1−cos k))²) 对拍。
    """
    mod =_lattice1d ()
    if mod is None :
        return {"skipped_no_lattice1d":0.0 }
    return mod .check_dispersion ()


def _check_domain_wall_1d ()->dict :
    """P23：畴壁零模（Jackiw–Rebbi）——Wilson 下一个壁锁一个零模，naive 下因倍增翻倍。

    环上放 kink–antikink 对（m 在两处变号），查 |E| 极小模的个数与定域性：
      r=1：2 个零模（每个壁一个）   r=0：4 个（倍增没消掉）
    """
    mod =_lattice1d ()
    if mod is None :
        return {"skipped_no_lattice1d":0.0 }
    return mod .check_domain_wall ()


def _check_time_evolution ()->dict :
    """P25：1+1D 时间演化（把静态谱变成真的动力学）。

    两套独立实现互相核对：k 空间 FFT（常数质量）与本征分解 V e^{−iΛdt} V†。
    判据：幺正性、动量本征态的色散相位 e^{−iE(k)t}、两套实现一致；
    另报群速度（波包中心位移 vs v_g·t，作 _magnitude 不进残差）。
    """
    mod =_lattice1d ()
    if mod is None :
        return {"skipped_no_lattice1d":0.0 }
    return mod .check_evolution ()


def _check_gauge_1d ()->dict :
    """P26：1+1D 的 U(1) 规范场——纯规范不变性、Aharonov–Bohm 周期、Klein 隧穿。

    `lattice1d.build` 现在支持每键 Peierls 相位 theta 与每格点标量势 V。
    判据：纯规范变换(theta_x = φ_{x+1}−φ_x)下谱不变；环上均匀磁通加 2π/N 后谱不变（AB 周期）；
    m=0 时阶跃势透射率恰为 1（1+1D 的 Klein 隧穿），有质量时明显小于 1（只作 _magnitude）。
    """
    mod =_lattice1d ()
    if mod is None :
        return {"skipped_no_lattice1d":0.0 }
    return mod .check_gauge ()


def _check_gauge_midpoint ()->dict :
    """P24：规范步的离散化阶——中点采样把 O(dt) 降到 O(dt²)。

    场：轴在 x–y 面内以 ω=5 转动、幅度 2（不同时刻的转动不对易，误差才暴露）。
    参考值：中点法则 + 极细细分（dt = T/20000）。比较同一网格上端点 / 中点两种采样。
    """
    def field (t ):
        w =5.0 
        return 2.0 *np .array ([np .cos (w *t ),np .sin (w *t ),0.0 ])

    def prop (dt ,n ,midpoint ):
        P =np .eye (2 ,dtype =complex )
        for k in range (n ):
            th ,ax =gauge_link (field ,k *dt ,dt ,midpoint )
            P =su2 (ax ,th )@P 
        return P 

    T ,dt =2.0 ,0.05 
    n =int (round (T /dt ))
    ref =prop (T /20000.0 ,20000 ,True )
    e_end =float (np .abs (prop (dt ,n ,False )-ref ).max ())
    e_mid =float (np .abs (prop (dt ,n ,True )-ref ).max ())
    return {
    "中点误差 ≤ 端点/5":max (0.0 ,e_mid -e_end /5.0 ),
    "端点误差_magnitude":e_end ,
    "中点误差_magnitude":e_mid ,
    "改善倍数_magnitude":e_end /max (e_mid ,1e-300 ),
    }



def _fock ():
    """取 fock 模块（包内形态或同目录形态），拿不到返回 None。"""
    if __package__ :
        from .import fock 
    else :
        try :
            import fock 
        except ModuleNotFoundError as exc :
            if exc .name !="fock":
                raise 
            return None 
    return fock 


def _check_fock_space ()->dict :
    """P27：二次量子化的最小实现——Fock 空间。

    判定三件事，都是精确关系：
      · 正则反对易 {c_i, c†_j} = δ_ij、{c,c} = {c†,c†} = 0
      · Pauli 排斥：(c†)² = 0、n_i 本征值 ∈ {0,1}、重复占据被禁止
      · 多体演化 = 单粒子演化的 Slater 行列式（⟨n_i⟩ 逐模式对拍）+ 粒子数守恒
    """
    mod =_fock ()
    if mod is None :
        return {"skipped_no_fock":0.0 }
    out ={}
    out .update (mod .check_canonical (5 ))
    out .update (mod .check_pauli (5 ))
    out .update (mod .check_slater (6 ))
    return out 


def _check_sea_chiral_1d ()->dict :
    """P28：二次量子化的手征荷在磁通下不流——反常不是海的性质。

    把负能级填满（Dirac 海），Q5 = Σ_{E<0}⟨γ5⟩。磁通 θ 扫满 0→2π，Q5(θ) 精确为零
    （粒子–空穴 + 手征对称让正负能级成对抵消）。所以「填满的海」给不出反常：
    反常是正规化子/测度效应——与 P18 的三维结论同源。本项把该事实钉成判据。
    """
    mod =_lattice1d ()
    if mod is None :
        return {"skipped_no_lattice1d":0.0 }
    return mod .check_sea_chiral ()


def _check_fujikawa_1d ()->dict :
    """P29：1+1D 的 Fujikawa 热核——同一个方法，展开阶数差一阶。

    2 维里 tr(γ5) = 0 但 **tr(γ5σ_{μν}) ∝ ε_{μν} ≠ 0**，所以反常来自展开的**一阶**：

        A = lim tr[γ5 e^{D̸²/M²}] = ∫d²p/(2π)² e^{−p²/M²} · tr[γ5X]/M²
          = (M²/4π)·tr[γ5X]/M² = tr[γ5X]/(4π) = ε^{μν}F_{μν}/(4π)

    即 ∂·j5 = ε^{μν}F_{μν}/(4π) = F₀₁/(2π)——Schwinger 系数。
    对照 3 维（P18）：那里的第一阶恰好为零，必须跑到二阶 X²，系数 1/(32π²)。
    """
    sx =np .array ([[0.0 ,1.0 ],[1.0 ,0.0 ]],dtype =complex )
    sy =np .array ([[0.0 ,-1j ],[1j ,0.0 ]],dtype =complex )
    g0 ,g1 =sx ,1j *sy # γ⁰ = σ_x, γ¹ = iσ_y（都厄米）
    g5 =g0 @g1 # = −σ_z
    sig01 =0.5j *(g0 @g1 -g1 @g0 )
    sig10 =0.5j *(g1 @g0 -g0 @g1 )

    F01 =0.7 
    sF =sig01 *F01 +sig10 *(-F01 )# σ_{μν}F_{μν}，F 反对称
    X =-0.5j *sF 
    tr5x =complex (np .trace (g5 @X ))
    epsF =2.0 *F01 # ε^{μν}F_{μν}
    A =tr5x /(4.0 *np .pi )
    return {
    "γ5 厄米且平方为 1":max (float (np .abs (g5 -g5 .conj ().T ).max ()),
    float (np .abs (g5 @g5 -np .eye (2 )).max ())),
    "tr[γ5] = 0（二阶项才会非零的前提）":abs (complex (np .trace (g5 ))),
    "tr[γ5X] = ε^{μν}F_{μν}":abs (tr5x -epsF ),
    "A/(εF) = 1/(4π)":abs (A /epsF -1.0 /(4.0 *np .pi )),
    }


def _check_pair_production_1d ()->dict :
    """P30：反常的动力学面——磁通匀速扫过时的对产生（Landau–Zener）。

    均匀磁通下动量守恒，每个 k 是独立二能级问题 H(q)=σ_z sin q + σ_x m，q=θ/N=ωτ。
    扫过一个交叉点后处于激发态的概率应满足 P = exp(−πm²/ω)：这是 1+1D 反常的直接
    动力学后果——真空在电场下不稳定，对产生率指数依赖于 m²/eE，时间尺度由 ω 给出。
    """
    mod =_lattice1d ()
    if mod is None :
        return {"skipped_no_lattice1d":0.0 }
    return mod .check_pair_production ()


def _schwinger ():
    """取 schwinger 模块（包内形态或同目录形态），拿不到返回 None。"""
    if __package__ :
        from .import schwinger 
    else :
        try :
            import schwinger 
        except ModuleNotFoundError as exc :
            if exc .name !="schwinger":
                raise 
            return None 
    return schwinger 


def _check_gauge_backreaction ()->dict :
    """P31：规范场反作用（半经典）——等离子频率与电荷屏蔽都等于 e/√π。

    Schwinger 模型里无质量费米子的一圈诱导电流是精确的：j¹ = −(e/π)A₁。
    喂回麦克斯韦方程 ∂_tE = −j¹（E = −∂_tA₁）得 ω_p = e/√π（光子获得质量）；
    静态情形 (∂_x² − m_γ²)A₀ = −ρ 给出屏蔽长度 1/m_γ = √π/e。
    判据：两者都对该解析值，外加耦合系统的能量守恒。
    """
    mod =_schwinger ()
    if mod is None :
        return {"skipped_no_schwinger":0.0 }
    return mod .check_backreaction ()


def _check_massive_backreaction ()->dict :
    """P32：有质量的反作用——真空极化 Π(q²) 与色散方程 ω² = e²Π(ω²)。

    1+1D 单圈真空极化 Π(q²) = (1/π)[1 + ∫dx x(1−x)q²/(m²−x(1−x)q²)]，三个解析极限：
    Π(0) = 1/π（**与 m 无关**——反常不可重整化）、Π(∞) = 0、q²→4m²⁻ 对数发散（对产生阈值）。
    有质量的光子质量取自 ω² = e²Π(ω²)，随 m 增大从上方趋于 e/√π。
    """
    mod =_schwinger ()
    if mod is None :
        return {"skipped_no_schwinger":0.0 }
    return mod .check_massive ()


def _kogut_susskind ():
    """取 kogut_susskind 模块，拿不到返回 None。"""
    if __package__ :
        from .import kogut_susskind 
    else :
        try :
            import kogut_susskind 
        except ModuleNotFoundError as exc :
            if exc .name !="kogut_susskind":
                raise 
            return None 
    return kogut_susskind 


def _check_confinement_1d ()->dict :
    """P33：1+1D 的禁闭——高斯定律直接给出线性势，弦张力 σ = g²/2。

    电荷 ±1 相距 d，环上高斯定律把电场解成 `E_x = c + 累计电荷`（c 是真空角标签），
    静态势 V(d) = min_c (g²/2)ΣE²；对 d < N/2 最小值在 c=0，V(d) = (g²/2)d。
    这是 1+1D 强耦合下的精确结果，不需要任何截断。
    """
    mod =_kogut_susskind ()
    if mod is None :
        return {"skipped_no_kogut_susskind":0.0 }
    return mod .check_confinement ()


def _ks_ed ():
    """取 ks_ed 模块，拿不到返回 None。"""
    if __package__ :
        from .import ks_ed 
    else :
        try :
            import ks_ed 
        except ModuleNotFoundError as exc :
            if exc .name !="ks_ed":
                raise 
            return None 
    return ks_ed 


def _check_ks_ed ()->dict :
    """P34：1+1D Kogut–Susskind 精确对角化（含高斯定律投影与 E 谱截断）。

    结构性判据（全部精确）：H 厄米、高斯定律在**每个**基矢上成立、E 谱截断饱和（Emax=3 与 2 维数
    相同）、最低本征值在 Emax 2→3 下不再变化。
    ⚠ 物理上，质量隙在 N ≤ 14 时**没有**收敛到 e/√π（1.96/0.75/1.32/0.91/1.13 振荡），
    连续极限（N 推到 24、Emax 2/3/4、以 e 为单位）由 **P35 / ks_lanczos.py** 接手。
    要拿到连续极限还需要 N、截断、物理单位三重外推——本项只保证机器正确，不声称已到连续极限。
    """
    mod =_ks_ed ()
    if mod is None :
        return {"skipped_no_ks_ed":0.0 }
    return mod .check_ks ()



def _ks_lanczos ():
    """取 ks_lanczos 模块，拿不到返回 None。"""
    if __package__ :
        from .import ks_lanczos 
    else :
        try :
            import ks_lanczos 
        except ModuleNotFoundError as exc :
            if exc .name !="ks_lanczos":
                raise 
            return None 
    return ks_lanczos 


def _check_ks_continuum ()->dict :
    """P35：Kogut–Susskind 质量隙的连续极限（矩阵自由 Lanczos，N 到 24）。

    P34 的稠密 ED 只到 N ≤ 14，gap(N) 在 1.96/0.75/1.32/0.91/1.13 上振荡，三项外推
    一项都没做。本项把三件事分开做完，判据全部落在 `ks_lanczos.py` 里：

      ① 引擎：不物化矩阵，matvec = 对角项 + N 条键的 gather/scatter。与 `ks_ed.py`
         的稠密 H 逐元素一致（3.6e-15），最低两能级与稠密 ED 一致（1.8e-14）。
         N=24 时维数 2.2e6、单次 matvec 1.6 s，200 步 Lanczos 313 s。
      ② 归一化（两把独立的尺）：强耦合极限 gap/(g²/2) → 1（g=6 时 1.0016）、自由极限
         E0 = Σ 最低 N/2 个 ±2t|cos(k/2)|（PBC，1e-15）。两者一起把 H 钉成
         「跳跃 t、电场 g²/2」，于是 e² = 2g²t、x = ea = g/√(2t)、连续极限是 e/√π。
      ③ 外推：Emax = 2/3/4 的截断差 ≤ 1e-4（已收敛），N 用振荡模型 a + b(−1)^{N/2}e^{−κN}
         外推，x 用 G(x) = G0 + A·x^p 外推（只取 x ≥ 0.5：x ≤ 0.4 的零模振荡在 N ≤ 24
         下已到 ±25%，不可控）。G0、偏差、不确定度都是 `_magnitude`，
         判据只有两条定性/防回归的：G(x) 随 x 单调下降、G0 落在 e/√π 的 [0.95,1.25]
         窗口内（精度声明与负结果见 OPERATOR_STATUS.md §6terdecies）。
    """
    mod =_ks_lanczos ()
    if mod is None :
        return {"skipped_no_ks_lanczos":0.0 }
    return mod .check_ks_continuum ()

def _ks_mps ():
    """取 ks_mps 模块，拿不到返回 None。"""
    if __package__ :
        from .import ks_mps 
    else :
        try :
            import ks_mps 
        except ModuleNotFoundError as exc :
            if exc .name !="ks_mps":
                raise 
            return None 
    return ks_mps 


def _check_ks_mps ()->dict :
    """P36：Kogut–Susskind 质量隙的连续极限（MPS/DMRG，N 到 60、x 到 0.15）。

    P35 的矩阵自由 Lanczos 到 N = 24、三重外推给 G(0) = 0.594 ± 0.073（比 1/√π
    高 5.2%）；要判定这 5%，按 m_γL ≥ 5 需要 N ≈ 57，稠密基矢 4^57 不可能。
    本项换成 MPS/DMRG：代价随 N 线性、随键维三次，与基矢维数无关。判据全部落在
    `ks_mps.py` 里（结构 ①–⑧，见那里的文档）；这里只负责转交与汇总。
    """
    mod =_ks_mps ()
    if mod is None :
        return {"skipped_no_ks_mps":0.0 }
    return mod .check_ks_mps ()


def _ks_photon ():
    """取 ks_photon 模块，拿不到返回 None。"""
    if __package__ :
        from .import ks_photon 
    else :
        try :
            import ks_photon 
        except ModuleNotFoundError as exc :
            if exc .name !="ks_photon":
                raise 
            return None 
    return ks_photon 


def _check_ks_photon ()->dict :
    """P37：磁通分辨光子/弦态 + 逐点减除的电场关联（`ks_photon.py`）。

    P36 留下的两个未决问题：小 x 的 gap 不饱和（怀疑是弦态）、电场关联给不出 m_γ
    （ξ 落到边界）。本项给环加磁通 φ（扭曲边界，`mpo_ks(..., phi=φ)`）测 gap(φ)：
    离域粒子应 gap² = m² + q²(φ/N)²，局域弦态应对 φ 不敏感（~e^{−N/ℓ}）；
    再把 ⟨E_x⟩ 逐点减掉、用全部 N² 个 ⟨ρ_aρ_b⟩ 累成连通关联取 ξ。判据与实测值
    都写在 `ks_photon.check_ks_photon` 里，这里只转交与汇总。
    """
    mod =_ks_photon ()
    if mod is None :
        return {"skipped_no_ks_photon":0.0 }
    return mod .check_ks_photon ()


def _ks_photon_weight ():
    """取 ks_photon_weight 模块，拿不到返回 None。"""
    if __package__ :
        from .import ks_photon_weight 
    else :
        try :
            import ks_photon_weight 
        except ModuleNotFoundError as exc :
            if exc .name !="ks_photon_weight":
                raise 
            return None 
    return ks_photon_weight 


def _check_ks_photon_weight ()->dict :
    """P38：电场矩阵元、谱权重与动量分解（`ks_photon_weight.py`）。

    P37 的结论是"主导激发是离域粒子型，但既不是自由光子、也不是纯弦"——那是从
    **能谱**（gap(φ) 的二次系数）间接推出来的。P38 直接量**算符**：
    ⟨1|E_x|0⟩（规范场量子与电场耦合的定义性判据）、⟨1|ρ_x|0⟩（= ∂_x⟨1|E_x|0⟩，
    与切口约定无关的那一半）、⟨1|j_x|0⟩（用 i[H,E_x] = j_{N−1} − j_x 与前者绑定），
    再对 x 做傅里叶看动量分布，并用求和规则 Σ_n|⟨n|E_x|0⟩|² = ⟨0|δE_x²|0⟩ 给出
    "最低那一根本征态占电场谱权重多少"（f₁）。判据与实测值都写在
    `ks_photon_weight.check_ks_photon_weight` 里，这里只转交与汇总。
    """
    mod =_ks_photon_weight ()
    if mod is None :
        return {"skipped_no_ks_photon_weight":0.0 }
    return mod .check_ks_photon_weight ()


def _ks_photon_mass ():
    """取 ks_photon_mass 模块，拿不到返回 None。"""
    if __package__ :
        from .import ks_photon_mass 
    else :
        try :
            import ks_photon_mass 
        except ModuleNotFoundError as exc :
            if exc .name !="ks_photon_mass":
                raise 
            return None 
    return ks_photon_mass 


def _check_ks_photon_mass ()->dict :
    """P39：把光子从激发谱里挑出来，用它的能量定义 m_γ（`ks_photon_mass.py`）。

    P38 说"最低激发是中性 2k_F 模式，所以 P35/P36 的 0.581 测的不是 m_γ"。那句话是
    从**一个矩阵元 + 一个求和规则比值**推出来的。本项把它变成可判定问题：稠密 ED 的
    **全谱**里哪一个本征态最像光子？判据是电场**零模**的份额

        κ(n) = |⟨n|Ê|0⟩|² / ⟨0|δÊ²|0⟩,   Ê = Σ_x E_x,   Σ_{n≠0} κ(n) = 1

    理由：1+1D 的规范场没有横向极化，唯一规范不变的场强就是 E_x，光子（Schwinger
    玻色子）的插值算符就是它；而 ρ 通道的 k = 0 分量恒为零（q = 0 里 ⟨n|Q|0⟩ ≡ 0），
    所以"动量分布 k = 0 为主"这条判据只能落在 E 通道上。认定的态用正交 DMRG 跟到
    N = 32 得 m_γ(x,N) = (E_n − E_0)/e，再做 x→0、N→∞ 双外推。判据与实测值都写在
    `ks_photon_mass.check_ks_photon_mass` 里，这里只转交与汇总。
    """
    mod =_ks_photon_mass ()
    if mod is None :
        return {"skipped_no_ks_photon_mass":0.0 }
    return mod .check_ks_photon_mass ()



def _ks_dispersion ():
    """取 ks_dispersion 模块，拿不到返回 None。"""
    if __package__ :
        from .import ks_dispersion 
    else :
        try :
            import ks_dispersion 
        except ModuleNotFoundError as exc :
            if exc .name !="ks_dispersion":
                raise 
            return None 
    return ks_dispersion 


def _check_ks_dispersion ()->dict :
    """P40：色散截距法——用 ω²(k) = m_γ² + Z k² 的**截距**定 m_γ、**斜率** Z 当自检读数
    （`ks_dispersion.py`）。

    P39 的不确定度 11.9% 里，主要的一块不是统计误差而是**外推形式的散布**；CLOSURE_DESIGN.md
    的诊断是"有限体积与态识别都已解决，剩下的是外推形式与 O(a) 伪影本身"。本项换观测量：
    光子是粒子，必须满足 ω² = m_γ² + Z k²（连续极限 Z = 1），于是给环加磁通 φ，用 k = φ/N
    在**同一个 x** 上扫 5 个动量点，拟合截距当 m_γ。

    这样做的三个收益：有限体积误差主要进斜率；密度波式的伪模式在大 k 处弯曲、能从**拟合残差**
    上看见；Z 与 1 的偏差本身就是 O(a) 伪影的直接读数，不必另设观测量。

    一条容易错的约定写在模块文档里：φ 的周期是 2π，所以 (j, φ) ≡ (j+1, φ−2π)，
    k = (2πj + φ_red)/N 且 φ_red ∈ (−π, π]——φ = 3π/2 对应 k = −π/(2N) 而不是 +3π/(2N)。

    判据与实测值都写在 `ks_dispersion.check_ks_dispersion` 里，这里只转交与汇总。
    """
    mod =_ks_dispersion ()
    if mod is None :
        return {"skipped_no_ks_dispersion":0.0 }
    return mod .check_ks_dispersion ()


def _ks_basis ():
    """取 ks_basis 模块（包内形态或单文件同目录形态），拿不到返回 None。"""
    if __package__ :
        from .import ks_basis 
    else :
        try :
            import ks_basis 
        except ModuleNotFoundError as exc :
            if exc .name !="ks_basis":
                raise 
            return None 
    return ks_basis 

def _check_ks_basis ()->dict :
    """P41：1+1D Kogut–Susskind 的**平移**与动量扇区（`ks_basis.py`）。

    前情：按 k 分扇区要求 T 与 H 严格对易，而旧基里不是——`ks_ed.py` 的 q=0 切片、
    以及 `ks_basis.py` 前几轮的 `(mask, c)` 写法，实测 ‖[H,T]‖ 最好 0.64（g=0.4）、
    矩阵元错配 73 条且**全部**落在绕圈键 (0,7)。三项根因在这里拆开，都有数字：

      ① 电场位移错了链接。跳跃 χ†_a U_x χ_b 只改**链接 x** 上的电场（E_x → E_x ± 1）；
         旧写法按 a < b 决定抬还是降，绕圈键上 a = N−1 > b = 0 方向反了 ⇒ 合法的跳跃被
         截断丢掉、反向那一半留下，‖H − Hᵀ‖ = 0.5（66 对不对称，全在绕圈键）。
      ② `c` 折账不协变。E = c + Σ_{y≤x}ρ_y 把接缝折进标签，而平移会挪接缝 ⇒
         c' = c − (ρ_{N−2}+ρ_{N−1})，绕圈键还要 c → c ± 1。现在 E 直接存成整数向量，
         跳跃只改一个分量、平移只 roll，没有任何 c 要算。
      ③ 绕圈键的 JW 串 (−1)^{N_f−n_0−n_{N−1}} 不是平移不变量：留着它 ‖[H,T]‖ = 1.0、
         292 条矩阵元对不上，去掉以后 0。这不改物理——两个 H 只差一个对角 ±1 的态重定义
         （实测 ‖H_jw − D·H_uniform·D‖ = 0、谱逐点相同），而 Susskind 的自旋-1/2 表示里
         （偶格点物质 σ^z、奇格点规范 τ^z、跳跃 σ⁺τ⁺σ⁻）本来就没有 JW 串。

    于是 T 就是 (mask, E) → (roll₂ mask, roll₂ E) 的**纯置换**：幺正、T^{N/2} = T^N = 1、
    [H,T] = 0 精确（不是 1e-16 量级）。判据全部进残差：三个 g 的 ‖[H,T]‖、H 厄米、
    Gauss 逐态、错配条数、i[H,E_x] = j_x（离散 Maxwell）、T 的群性质、U†HU 的跨扇区矩阵元。
    实测值在同名函数的返回里，也在 OPERATOR_STATUS.md §6undevicies。

    为什么必须 2 格：交错费米子按 x 的绝对奇偶定义 ρ，1 格平移把交错结构翻过来
    （257/257 个态的 1 格像都不在基里）。平移的单位胞是 2 格，T 的阶 = N/2。
    """
    mod =_ks_basis ()
    if mod is None :
        return {"skipped_no_ks_basis":0.0 }
    return mod .check_basis ()

def _ks_omega ():
    """取 ks_omega 模块（包内形态或单文件同目录形态），拿不到返回 None。"""
    if __package__ :
        from .import ks_omega 
    else :
        try :
            import ks_omega 
        except ModuleNotFoundError as exc :
            if exc .name !="ks_omega":
                raise 
            return None 
    return ks_omega 


def _check_ks_omega ()->dict :
    """P42：动量分辨的光子色散 ω(k)（`ks_omega.py`）。

    前情：P40 想用 ω² = m_γ² + Z k² 判"那个低能激发是不是光子"，结论是 Z ≈ 0。那不是物理，
    是基的问题——`dispersion_point(..., j)` 的 j 只换投影权重，五个 j 给出同一个 ω；平移算符
    在 g ≠ 0 也不与 H 对易。P41 把基重写成 (mask, E)、让 T 成纯置换、[H,T] = 0 精确以后，
    按 k 分扇区才第一次可做。本项就是补上那一步。

    做法：H 存成 (row, col, val) 三元组（与 `ks_basis.build_h` 逐项一致，只是不物化 dim²），
    扇区基是轨道上的 Fourier 组合 Q，matvec 走 Q†HQ，走 `np.bincount`，纯 numpy；
    每个扇区用复数 Lanczos（两遍全重正交）取最低 1–2 个 Ritz 值，ω(k) = E₁(k) − E₀
    （k = 0 的扇区里最低态就是基态，取第二个）。

    判据（全部进残差）：扇区谱 vs 稠密 ED 两条独立实现一致、有限尺寸 ω(π/2) 在 N=8 与 N=12 上
    一致、BZ 折叠 E(k) = E(π−k)、电场求和规则 Σ_n|<n|E_x|0>|² = <E_x²>、k = 0 的最低激发是
    E 权重最大的那个、`OMEGA_SCAN` 表(6 个耦合 × 5 个 k)当场复现，以及两条物理判据：
    Z_loc 随 x → 0 单调趋 1（x = 0.2 时 0.973，三形式外推 0.988）、G(0) = ω(0)/x 外推到
    0.5567（对 1/√π = 0.56419 差 1.3%）。另有 (x, N) 二维部分（`GAP_2D`，42 点）：表复现、
    六种联合拟合 G(x,N) = A0 + a·x + [x²] + [1/N² 或 e^{−xN/√π}]：x² 项在两种有限尺寸处理下
    变号（−0.0329±0.0086 vs +0.0318±0.0058）⇒ 不是物理项，剔除后只剩三种，
    A0 = 0.55389/0.56322/0.56310，**散布 1.67% < 2% ⇒ P40 判据 ② 过**，均值 0.56007（对 1/√π 差 0.73%）。
    两个读数（六种 5.3%、三种 1.67%）都在 `model_selection()` 里，别只引一个。

    边界（写进 `ks_omega.py` 的模块文档）：最小可及动量 k₁ = 2π/N = 0.3927 在 x = 0.2 时
    是 k/m = 3.3，所以 Z_loc 是"最小可及动量上的平方斜率"，不是 k→0 的严格斜率；大 k 处最轻态
    与两光子阈值重叠，那里"是不是光子"没有意义。N ≤ 18、Emax = 2、m = 0。
    """
    mod =_ks_omega ()
    if mod is None :
        return {"skipped_no_ks_omega":0.0 }
    return mod .check_omega ()


def _check_axis_smoothness ()->dict :
    """P43：零轴/零场 SU(2) 指数光滑性与构造边界（`su2_exp`、Taylor 边界、复 dtype 与非 z 传播子）。"""
    e_exp_zero =float (np .max (np .abs (su2_exp (np .zeros (3 ))-I2 )))
    n_dir =np .array ([0.3 ,-0.7 ,0.64 ],dtype =float )
    n_hat =n_dir /np .linalg .norm (n_dir )
    e_exp_su2 =0.0 
    for phi in (0.0 ,1e-12 ,9.9e-5 ,1.01e-4 ,1.3 ):
        U =su2_exp (phi *n_hat )
        e_exp_su2 =max (
        e_exp_su2 ,
        float (np .max (np .abs (U -su2 (n_hat ,phi )))),
        float (np .max (np .abs (U .conj ().T @U -I2 ))),
        )
    e_quat_zero =float (np .max (np .abs (su2_quat (np .zeros (3 ),1.5 )-np .array ([1.0 ,0.0 ,0.0 ,0.0 ]))))

    rng =np .random .default_rng (43 )
    G ,B_sz =2 ,3 
    p0 =dict (
    theta_L =np .array ([1.5 ,-0.8 ]),axis_L =np .zeros ((3 ,G )),
    theta_R =np .array ([-0.9 ,1.1 ]),axis_R =np .zeros ((3 ,G )),
    B =np .zeros ((3 ,G )),mu =np .array ([1.2 ,0.5 ]),
    mass =np .array ([0.4 ,-0.2 ]),gamma =np .zeros (G ),
    )
    x0 =rng .normal (size =(B_sz ,2 ,4 *G ))+1j *rng .normal (size =(B_sz ,2 ,4 *G ))
    y0 =spin_chirality_numpy_forward (x0 ,p0 ,0.1 ,absorption =False )
    nx =np .linalg .norm (x0 ,axis =-1 )
    ny =np .linalg .norm (y0 ,axis =-1 )
    e_np_unit =float (np .max (np .abs (ny -nx )/nx ))

    out ={
    "su2_exp_zero_id":e_exp_zero ,
    "su2_exp_smooth_unitary":e_exp_su2 ,
    "su2_quat_zero_id":e_quat_zero ,
    "numpy_zero_axis_unitary":e_np_unit ,
    }
    if not operator.HAS_TORCH :
        out ["skipped_no_torch"]=0.0 
        return out 

    bad_dtype =0.0 
    for bad in (float ,operator.torch .float32 ,operator.torch .float64 ):
        try :
            operator.SpinChiralityOperator (SpinChiralityConfig (4 ),dtype =bad )
            bad_dtype +=1.0 
        except TypeError :
            pass 
    op_tmp =operator.SpinChiralityOperator (SpinChiralityConfig (4 ))
    try :
        op_tmp (operator.torch .randn (1 ,1 ,4 ,dtype =operator.torch .float32 ))
        bad_dtype +=1.0 
    except TypeError :
        pass 
    out ["reject_real_dtype"]=bad_dtype 

    e_prop =0.0 
    for qflag in (True ,False ):
        op_nz =operator.SpinChiralityOperator (
        SpinChiralityConfig (dim =8 ,dt =0.1 ,absorption =True ,quaternion =qflag ),
        dtype =operator.torch .complex128 ,
        )
        _set_nonz_axes (op_nz )
        with operator.torch .no_grad ():
            op_nz .theta_L .copy_ (operator.torch .tensor ([0.8 ,-0.5 ],dtype =operator.torch .float64 ))
            op_nz .theta_R .copy_ (operator.torch .tensor ([-0.4 ,0.9 ],dtype =operator.torch .float64 ))
            op_nz .mass .copy_ (operator.torch .tensor ([0.3 ,-0.2 ],dtype =operator.torch .float64 ))
            op_nz .gamma .copy_ (operator.torch .tensor ([-0.5 ,0.2 ],dtype =operator.torch .float64 ))
        p_nz =dict (
        theta_L =op_nz .theta_L .detach ().numpy (),
        axis_L =op_nz .axis_L .detach ().numpy ().T ,
        theta_R =op_nz .theta_R .detach ().numpy (),
        axis_R =op_nz .axis_R .detach ().numpy ().T ,
        B =op_nz .B .detach ().numpy ().T ,
        mu =op_nz .mu .detach ().numpy (),
        mass =op_nz .mass .detach ().numpy (),
        gamma =operator.torch .nn .functional .softplus (op_nz .gamma ).detach ().numpy (),
        )
        M_np_nz =propagator_numpy (p_nz ,0.1 ,absorption =True ,n_groups =2 )
        M_th_nz =operator.propagator_torch (op_nz ).detach ().numpy ()
        e_prop =max (e_prop ,float (np .max (np .abs (M_th_nz -M_np_nz ))))
    out ["propagator_nonz_parity"]=e_prop 

    bad_grad =0.0 
    for dt_c ,r_dt in ((operator.torch .complex64 ,operator.torch .float32 ),(operator.torch .complex128 ,operator.torch .float64 )):
        operator.torch .manual_seed (43 )
        op_z =operator.SpinChiralityOperator (SpinChiralityConfig (dim =8 ,dt =0.1 ,absorption =False ),dtype =dt_c )
        with operator.torch .no_grad ():
            op_z .axis_L .zero_ ()
            op_z .axis_R .zero_ ()
            op_z .B .zero_ ()
            op_z .theta_L .fill_ (1.5 )
            op_z .theta_R .fill_ (-0.9 )
            op_z .mu .fill_ (1.2 )
            op_z .mass .fill_ (0.4 )
        xz =(operator.torch .randn (2 ,3 ,8 ,dtype =r_dt )+1j *operator.torch .randn (2 ,3 ,8 ,dtype =r_dt )).requires_grad_ (True )
        yz =op_z (xz )
        drift =float ((yz .detach ().norm (dim =-1 )-xz .detach ().norm (dim =-1 )).abs ().max ()/xz .detach ().norm (dim =-1 ).max ())
        out [f"zero_axis_unit_{'c64'if dt_c ==operator.torch .complex64 else 'c128'}"]=drift 
        yz .real .sum ().backward ()
        if xz .grad is None or not bool (operator.torch .isfinite (xz .grad ).all ()):
            bad_grad +=1.0 
        for pname ,p in op_z .named_parameters ():
            if pname =="gamma":
                continue 
            if p .grad is None or not bool (operator.torch .isfinite (p .grad ).all ())or float (p .grad .abs ().max ())>=1e4 :
                bad_grad +=1.0 
    out ["zero_axis_finite_grad"]=bad_grad 

    e_fd_b0 =0.0 
    for qflag in (True ,False ):
        operator.torch .manual_seed (44 )
        op_fd =operator.SpinChiralityOperator (
        SpinChiralityConfig (dim =8 ,dt =0.1 ,absorption =False ,quaternion =qflag ),
        dtype =operator.torch .complex128 ,
        )
        _set_nonz_axes (op_fd )
        with operator.torch .no_grad ():
            op_fd .B .zero_ ()
        x_fd =operator.torch .randn (2 ,2 ,8 ,dtype =operator.torch .float64 )+1j *operator.torch .randn (2 ,2 ,8 ,dtype =operator.torch .float64 )
        go_fd =operator.torch .randn (2 ,2 ,8 ,dtype =operator.torch .float64 )+1j *operator.torch .randn (2 ,2 ,8 ,dtype =operator.torch .float64 )
        loss0 =(go_fd .conj ()*op_fd (x_fd )).real .sum ()
        gB =operator.torch .autograd .grad (loss0 ,op_fd .B )[0 ]
        ana =float (gB [0 ,1 ])
        eps =1e-6 
        with operator.torch .no_grad ():
            op_fd .B [0 ,1 ]=eps 
            lp =float ((go_fd .conj ()*op_fd (x_fd )).real .sum ())
            op_fd .B [0 ,1 ]=-eps 
            lm =float ((go_fd .conj ()*op_fd (x_fd )).real .sum ())
            op_fd .B [0 ,1 ]=0.0 
        fd =(lp -lm )/(2.0 *eps )
        e_fd_b0 =max (e_fd_b0 ,abs (fd -ana ))
    out ["zero_B_autograd_vs_fd"]=e_fd_b0 
    return out 


def _check_strang_time_dependent ()->dict :
    """P44：对称 Strang 二阶分裂 O(dt²) 收敛与时变 M_seq(L,G,4,4) 全栈传播/伴随。"""
    p_strang =dict (
    theta_L =np .array ([1.7 ]),
    axis_L =np .array ([[0.6 ],[1.1 ],[-0.4 ]]),
    theta_R =np .array ([-1.3 ]),
    axis_R =np .array ([[-0.5 ],[0.8 ],[0.7 ]]),
    B =np .array ([[0.9 ],[-0.3 ],[1.2 ]]),
    mu =np .array ([1.4 ]),
    mass =np .array ([0.8 ]),
    gamma =np .zeros (1 ),
    )
    nL =p_strang ["axis_L"][:,0 ]/np .linalg .norm (p_strang ["axis_L"][:,0 ])
    nR =p_strang ["axis_R"][:,0 ]/np .linalg .norm (p_strang ["axis_R"][:,0 ])
    HL =0.5 *p_strang ["theta_L"][0 ]*sum (nL [i ]*SIG [i ]for i in range (3 ))
    HR =-0.5 *p_strang ["theta_R"][0 ]*sum (nR [i ]*SIG [i ]for i in range (3 ))
    HB =-0.5 *p_strang ["mu"][0 ]*sum (p_strang ["B"][i ,0 ]*SIG [i ]for i in range (3 ))
    H4 =p_strang ["mass"][0 ]*BETA .copy ()
    H4 [:2 ,:2 ]+=HL +HB 
    H4 [2 :,2 :]+=HR +HB 
    evals ,evecs =np .linalg .eigh (H4 )
    T_tot ,N1 ,N2 =0.4 ,16 ,32 
    U_exact =evecs @np .diag (np .exp (-1j *evals *T_tot ))@evecs .conj ().T 

    M1_1 =propagator_numpy (p_strang ,T_tot /N1 ,absorption =False ,n_groups =1 ,
    gauge_mode ="generator",splitting_order =1 )[0 ]
    M2_1 =propagator_numpy (p_strang ,T_tot /N1 ,absorption =False ,n_groups =1 ,
    gauge_mode ="generator",splitting_order =2 )[0 ]
    M2_2 =propagator_numpy (p_strang ,T_tot /N2 ,absorption =False ,n_groups =1 ,
    gauge_mode ="generator",splitting_order =2 )[0 ]
    e1_1 =float (np .max (np .abs (np .linalg .matrix_power (M1_1 ,N1 )-U_exact )))
    e2_1 =float (np .max (np .abs (np .linalg .matrix_power (M2_1 ,N1 )-U_exact )))
    e2_2 =float (np .max (np .abs (np .linalg .matrix_power (M2_2 ,N2 )-U_exact )))
    ratio2 =e2_2 /max (e2_1 ,1e-30 )
    strang_gate =max (0.0 ,ratio2 -0.27 )+max (0.0 ,0.22 -ratio2 )+max (0.0 ,e2_1 /max (e1_1 ,1e-30 )-0.05 )

    rng =np .random .default_rng (44 )
    G_tv ,L_tv ,B_tv ,dt_tv ,c_tv =2 ,10 ,3 ,0.05 ,0.65 
    p_seq =dict (
    theta_L =rng .uniform (-1.5 ,1.5 ,size =(L_tv ,G_tv )),
    axis_L =rng .normal (size =(L_tv ,3 ,G_tv )),
    theta_R =rng .uniform (-1.5 ,1.5 ,size =(L_tv ,G_tv )),
    axis_R =rng .normal (size =(L_tv ,3 ,G_tv )),
    B =rng .normal (size =(L_tv ,3 ,G_tv )),
    mu =rng .uniform (0.4 ,1.6 ,size =(L_tv ,G_tv )),
    mass =rng .uniform (0.1 ,0.8 ,size =(L_tv ,G_tv )),
    gamma =rng .uniform (0.0 ,0.2 ,size =(L_tv ,G_tv )),
    )
    M_seq =propagator_sequence_numpy (
    p_seq ,dt_tv ,absorption =True ,n_groups =G_tv ,gauge_mode ="generator",splitting_order =2 ,
    )
    p_list =[{k :v [n ]for k ,v in p_seq .items ()}for n in range (L_tv )]
    M_seq_list =propagator_sequence_numpy (
    p_list ,dt_tv ,absorption =True ,n_groups =G_tv ,gauge_mode ="generator",splitting_order =2 ,
    )
    e_mseq_fmt =float (np .max (np .abs (M_seq -M_seq_list )))

    # 回归（B1）：L=3, G=3 时静态 (3,3) 轴向量不应误当成 (L,3) 时变切片
    p_lg3 =dict (
    theta_L =rng .uniform (-1.0 ,1.0 ,size =(3 ,3 )),
    axis_L =rng .normal (size =(3 ,3 )),
    theta_R =rng .uniform (-1.0 ,1.0 ,size =(3 ,3 )),
    axis_R =rng .normal (size =(3 ,3 )),
    B =rng .normal (size =(3 ,3 )),
    mu =rng .uniform (0.5 ,1.5 ,size =3 ),
    mass =rng .uniform (0.1 ,0.5 ,size =3 ),
    gamma =np .zeros (3 ),
    )
    M_lg3 =propagator_sequence_numpy (p_lg3 ,dt_tv ,absorption =False ,n_groups =3 ,gauge_mode ="generator")
    for n in range (3 ):
        p_n =dict (p_lg3 ,theta_L =p_lg3 ["theta_L"][n ],theta_R =p_lg3 ["theta_R"][n ])
        e_mseq_fmt =max (
        e_mseq_fmt ,
        float (np .max (np .abs (M_lg3 [n ]-propagator_numpy (p_n ,dt_tv ,absorption =False ,n_groups =3 ,gauge_mode ="generator")))),
        )

    u_tv =rng .normal (size =(B_tv ,L_tv ,4 *G_tv ))+1j *rng .normal (size =(B_tv ,L_tv ,4 *G_tv ))
    y_tv_seq =sequence_numpy_forward (u_tv ,M_seq ,c_tv )
    y_tv_scan =sequence_scan_numpy (u_tv ,M_seq ,c_tv )
    e_tv_np =float (np .max (np .abs (y_tv_seq -y_tv_scan )))

    # 独立逐步推进核对 M_seq[n]
    s_ref =np .zeros ((B_tv ,1 ,4 *G_tv ),dtype =np .complex128 )
    e_step_tv =0.0 
    for n in range (L_tv ):
        s_prop =spin_chirality_numpy_forward (
        s_ref ,p_list [n ],dt_tv ,absorption =True ,gauge_mode ="generator",splitting_order =2 ,
        )
        s_ref =s_prop +c_tv *u_tv [:,n :n +1 ]
        e_step_tv =max (e_step_tv ,float (np .max (np .abs (s_ref [:,0 ]-y_tv_seq [:,n ]))))

    out ={
    "strang_order1_err_magnitude":e1_1 ,
    "strang_order2_err_magnitude":e2_1 ,
    "strang_order2_ratio_magnitude":ratio2 ,
    "strang_order2_gate":strang_gate ,
    "mseq_dict_vs_list":e_mseq_fmt ,
    "tv_numpy_scan_vs_seq":e_tv_np ,
    "tv_step_vs_forward":e_step_tv ,
    }
    if not operator.HAS_TORCH :
        out ["skipped_no_torch"]=0.0 
        return out 

    op_gen =operator.SpinChiralityOperator (
    SpinChiralityConfig (dim =4 ,dt =T_tot /N1 ,absorption =False ,gauge_mode ="generator",splitting_order =2 ),
    dtype =operator.torch .complex128 ,
    )
    with operator.torch .no_grad ():
        op_gen .theta_L .copy_ (operator.torch .tensor (p_strang ["theta_L"],dtype =operator.torch .float64 ))
        op_gen .axis_L .copy_ (operator.torch .tensor (p_strang ["axis_L"].T ,dtype =operator.torch .float64 ))
        op_gen .theta_R .copy_ (operator.torch .tensor (p_strang ["theta_R"],dtype =operator.torch .float64 ))
        op_gen .axis_R .copy_ (operator.torch .tensor (p_strang ["axis_R"].T ,dtype =operator.torch .float64 ))
        op_gen .B .copy_ (operator.torch .tensor (p_strang ["B"].T ,dtype =operator.torch .float64 ))
        op_gen .mu .copy_ (operator.torch .tensor (p_strang ["mu"],dtype =operator.torch .float64 ))
        op_gen .mass .copy_ (operator.torch .tensor (p_strang ["mass"],dtype =operator.torch .float64 ))
    out ["strang_torch_vs_numpy"]=float (np .max (np .abs (operator.propagator_torch (op_gen ).detach ().numpy ()[0 ]-M2_1 )))

    operator.torch .manual_seed (45 )
    op_tv =operator.SpinChiralityOperator (
    SpinChiralityConfig (dim =4 *G_tv ,dt =dt_tv ,gauge_mode ="generator",splitting_order =2 ),
    dtype =operator.torch .complex128 ,
    )
    u_t =operator.torch .tensor (u_tv ,dtype =operator.torch .complex128 ,requires_grad =True )
    M_t =operator.torch .tensor (M_seq ,dtype =operator.torch .complex128 ,requires_grad =True )
    c_t =operator.torch .tensor (c_tv ,dtype =operator.torch .float64 ,requires_grad =True )
    go_t =operator.torch .randn (B_tv ,L_tv ,4 *G_tv ,dtype =operator.torch .float64 )+1j *operator.torch .randn (B_tv ,L_tv ,4 *G_tv ,dtype =operator.torch .float64 )

    y_scan_t =op_tv .forward_sequence (u_t ,c_t ,M_seq =M_t ,analytic =False )
    y_ana_t =op_tv .forward_sequence (u_t ,c_t ,M_seq =M_t ,analytic =True )
    y_ref_t =operator.sequence_sequential_torch (u_t ,M_t ,c_t )
    g_scan =operator.torch .autograd .grad (y_scan_t ,[u_t ,M_t ,c_t ],go_t )
    g_ana =operator.torch .autograd .grad (y_ana_t ,[u_t ,M_t ,c_t ],go_t )
    g_ref =operator.torch .autograd .grad (y_ref_t ,[u_t ,M_t ,c_t ],go_t )

    out ["tv_torch_vs_numpy"]=float (np .max (np .abs (y_scan_t .detach ().numpy ()-y_tv_seq )))
    out ["tv_analytic_fwd"]=float ((y_ana_t -y_ref_t ).detach ().abs ().max ())
    out ["tv_grad_scan_vs_ref"]=max (float ((a -b ).abs ().max ())for a ,b in zip (g_scan ,g_ref ))
    out ["tv_grad_analytic_vs_ref"]=max (float ((a -b ).abs ().max ())for a ,b in zip (g_ana ,g_ref ))

    if operator.HAS_TRITON and operator.torch .cuda .is_available ():
        u_cu =operator.torch .tensor (u_tv ,dtype =operator.torch .complex128 ,device ="cuda")
        M_cu =operator.torch .tensor (M_seq ,dtype =operator.torch .complex128 ,device ="cuda")
        y_tri =operator.sequence_triton_forward (u_cu ,M_cu ,c_tv )
        out ["tv_triton_vs_numpy"]=float ((y_tri .cpu ()-operator.torch .tensor (y_tv_seq )).abs ().max ())

        go_cu =go_t .to ("cuda")
        Mr =operator._c2r_mat (M_cu ).detach ().requires_grad_ (True )
        ur =operator._c2r_vec (u_cu ).detach ().requires_grad_ (True )
        cr =operator.torch .tensor ([c_tv ],device ="cuda",dtype =operator.torch .float64 ,requires_grad =True )
        s =operator.torch .zeros (B_tv ,G_tv ,8 ,device ="cuda",dtype =operator.torch .float64 )
        outs =[]
        for n in range (L_tv ):
            s =operator.torch .einsum ("gij,bgj->bgi",Mr [n ],s )+cr [0 ]*ur [:,n ].view (B_tv ,G_tv ,8 )
            outs .append (s .reshape (B_tv ,8 *G_tv ))
        y_ref_cu =operator.torch .stack (outs ,1 )
        g_ur ,g_Mr ,g_cr =operator.torch .autograd .grad (y_ref_cu ,[ur ,Mr ,cr ],operator._c2r_vec (go_cu ))
        dUr ,dMr ,dC =operator.sequence_triton_backward (go_cu ,u_cu ,y_tri .detach (),M_cu ,c_tv )
        out ["tv_triton_bwd"]=max (
        float ((dUr -g_ur ).abs ().max ()),
        float ((dMr -g_Mr ).abs ().max ()),
        float ((dC -g_cr ).abs ().max ()),
        )
    else :
        out ["skipped_no_cuda"if operator.HAS_TRITON else "skipped_no_triton"]=0.0 
    return out 


def _check_real_wrapper_procrustes ()->dict :
    """P45：实数等变包装（dirac8 / chiral4 / su2_quat4）与闭式 Procrustes 手性/SU(2) 反演。"""
    rng =np .random .default_rng (45 )
    dt =0.25 
    G =2 

    # 1. NumPy 三种实数表示的同构一致性与无吸收保范
    p =dict (
    theta_L =np .array ([1.2 ,-0.7 ]),
    axis_L =np .array ([[0.4 ,-0.5 ],[0.8 ,0.3 ],[-0.45 ,0.8 ]]),
    theta_R =np .array ([-0.9 ,1.4 ]),
    axis_R =np .array ([[-0.6 ,0.7 ],[0.5 ,-0.4 ],[0.62 ,0.58 ]]),
    B =np .array ([[0.8 ,-0.3 ],[-0.4 ,1.1 ],[0.5 ,-0.6 ]]),
    mu =np .array ([1.1 ,0.7 ]),
    mass =np .array ([0.6 ,-0.35 ]),
    gamma =np .array ([0.3 ,0.9 ]),
    )
    e_np =0.0 
    e_norm =0.0 
    for rep ,dim_r in (("dirac8",8 *G ),("chiral4",4 *G ),("su2_quat4",4 *G )):
        xr =rng .normal (size =(3 ,4 ,dim_r ))
        yr_u =real_spin_chirality_numpy_forward (
        xr ,p ,dt ,representation =rep ,absorption =False ,gauge_mode ="generator",splitting_order =2 
        )
        e_norm =max (e_norm ,float (np .max (np .abs (np .linalg .norm (yr_u ,axis =-1 )-np .linalg .norm (xr ,axis =-1 )))))
        xc ,_ =_pack_real_spinor_np (xr ,rep )
        p_cmp =dict (p )
        if rep =="chiral4":
            ez =np .zeros ((3 ,G ))
            ez [2 ,:]=1.0 
            p_cmp ["axis_L"],p_cmp ["axis_R"]=ez ,ez 
            p_cmp ["B"]=np .vstack ([np .zeros ((2 ,G )),p ["B"][2 :3 ]])
        elif rep =="su2_quat4":
            p_cmp ["mass"]=np .zeros (G )
            p_cmp ["theta_R"]=np .zeros (G )
        yc =spin_chirality_numpy_forward (xc ,p_cmp ,dt ,absorption =False ,gauge_mode ="generator",splitting_order =2 )
        yr_ref =_unpack_real_spinor_np (yc ,rep ,G )
        e_np =max (e_np ,float (np .max (np .abs (yr_u -yr_ref ))))

        # 门禁拒收检查（NumPy 实数包装拒收复数）
    e_gate =0.0 
    try :
        real_spin_chirality_numpy_forward (np .ones ((2 ,8 ),dtype =np .complex128 ),p ,dt ,representation ="dirac8")
        e_gate =1.0 
    except TypeError :
        pass 

        # 2. 闭式手性 Procrustes 反演（含 ±π 边界角与独立/轴矢混合验证）
    xc_pair =rng .normal (size =(24 ,4 *G ))
    p_ch ={
    "theta_L":np .array ([2.95 ,-3.05 ]),
    "axis_L":np .array ([[0.0 ,0.0 ],[0.0 ,0.0 ],[1.0 ,1.0 ]]),
    "theta_R":np .array ([-2.8 ,1.7 ]),
    "axis_R":np .array ([[0.0 ,0.0 ],[0.0 ,0.0 ],[1.0 ,1.0 ]]),
    "B":np .zeros ((3 ,G )),
    "mu":np .zeros (G ),
    "mass":np .zeros (G ),
    "gamma":np .array ([0.4 ,1.1 ]),
    }
    yc_pair =real_spin_chirality_numpy_forward (xc_pair ,p_ch ,dt ,representation ="chiral4",absorption =True )
    res_ch =fit_chiral_procrustes (xc_pair ,yc_pair ,dt =dt )
    p_rec =dict (p_ch ,theta_L =res_ch ["theta_L"],theta_R =res_ch ["theta_R"],gamma =res_ch ["gamma"])
    yc_rec =real_spin_chirality_numpy_forward (xc_pair ,p_rec ,dt ,representation ="chiral4",absorption =True )
    e_chiral_fit =float (np .max (np .abs (yc_rec -yc_pair )))

    # 纯轴矢 θ_L = θ_R = θ 下，不等 L/R 模长仍能精确恢复 axial_angle = θ/2
    x_unbal =rng .normal (size =(20 ,4 *G ))
    x_unbal [:,0 ::4 ]*=3.0 
    x_unbal [:,1 ::4 ]*=3.0 
    theta_ax =np .array ([1.4 ,-2.1 ])
    p_ax =dict (p_ch ,theta_L =theta_ax ,theta_R =theta_ax ,gamma =np .array ([0.2 ,0.6 ]))
    y_ax =real_spin_chirality_numpy_forward (x_unbal ,p_ax ,dt ,representation ="chiral4",absorption =True )
    res_ax =fit_chiral_procrustes (x_unbal ,y_ax ,dt =dt )
    e_axial =float (np .max (np .abs (np .exp (1j *res_ax ["axial_angle"])-np .exp (0.5j *theta_ax ))))

    # 3. 闭式 SU(2) Procrustes（覆盖小角、普通角、θ>π 即 q0<0 大角，以及 G=1 与 G=2）
    e_su2_fit =0.0 
    for n_g ,omegas ,sc_true in (
    (1 ,[np .array ([1e-5 ,-1e-5 ,5e-6 ])],np .array ([0.73 ])),
    (1 ,[4.1 *np .array ([0.3 ,-0.8 ,0.52 ])/np .linalg .norm ([0.3 ,-0.8 ,0.52 ])],np .array ([0.61 ])),
    (2 ,[np .array ([1.2 ,-0.7 ,0.9 ]),3.8 *np .array ([-0.5 ,0.6 ,0.62 ])],np .array ([0.84 ,0.52 ])),
    ):
        xq =rng .normal (size =(18 ,4 *n_g ))
        yq =np .empty_like (xq )
        U_trues =[]
        for g_idx in range (n_g ):
            Ug =su2_exp (omegas [g_idx ])
            U_trues .append (Ug )
            phi_x =xq [:,4 *g_idx :4 *g_idx +4 ].reshape (-1 ,2 ,2 )
            cx =phi_x [...,0 ]+1j *phi_x [...,1 ]
            cy =sc_true [g_idx ]*(cx @Ug .T )
            yq [:,4 *g_idx ]=cy .real [:,0 ]
            yq [:,4 *g_idx +1 ]=cy .imag [:,0 ]
            yq [:,4 *g_idx +2 ]=cy .real [:,1 ]
            yq [:,4 *g_idx +3 ]=cy .imag [:,1 ]
        _ ,sc_fit ,U_fit =fit_su2_procrustes (xq ,yq )
        U_ref =U_trues [0 ]if n_g ==1 else np .stack (U_trues ,axis =0 )
        sc_ref =float (sc_true [0 ])if n_g ==1 else sc_true 
        e_su2_fit =max (e_su2_fit ,float (np .max (np .abs (U_fit -U_ref ))),float (np .max (np .abs (sc_fit -sc_ref ))))

    out ={
    "numpy_rep_equiv":e_np ,
    "numpy_unitary_norm":e_norm ,
    "dtype_gate_reject":e_gate ,
    "procrustes_chiral":e_chiral_fit ,
    "procrustes_axial":e_axial ,
    "procrustes_su2":e_su2_fit ,
    }
    if not operator.HAS_TORCH :
        out ["skipped_no_torch"]=0.0 
        return out 

        # 4. PyTorch RealSpinChiralityOperator 合同门禁、精度、梯度与序列传播
    op_cplx =operator.SpinChiralityOperator (SpinChiralityConfig (dim =8 ),dtype =operator.torch .complex64 )
    try :
        op_cplx (operator.torch .randn (2 ,3 ,8 ,dtype =operator.torch .float32 ))
        e_gate =1.0 
    except TypeError :
        pass 

    e_torch =0.0 
    e_grad =0.0 
    for rep ,dim_r in (("dirac8",8 *G ),("chiral4",4 *G ),("su2_quat4",4 *G )):
        operator.torch .manual_seed (45 )
        cfg =SpinChiralityConfig (
        dim =dim_r ,dt =dt ,absorption =True ,gauge_mode ="generator",splitting_order =2 
        )
        op_r =operator.RealSpinChiralityOperator (cfg ,representation =rep ,dtype =operator.torch .float64 )
        if op_r .config .n_groups !=op_r .n_groups :
            e_gate =1.0 
        try :
            op_r (operator.torch .randn (2 ,3 ,dim_r ,dtype =operator.torch .float64 )+1j )
            e_gate =1.0 
        except TypeError :
            pass 
        with operator.torch .no_grad ():
            op_r .theta_L .copy_ (operator.torch .tensor (p ["theta_L"],dtype =operator.torch .float64 ))
            op_r .mu .copy_ (operator.torch .tensor (p ["mu"],dtype =operator.torch .float64 ))
            op_r .gamma .copy_ (operator.torch .tensor (_inv_softplus_np (p ["gamma"]),dtype =operator.torch .float64 ))
            if rep !="chiral4":
                op_r .axis_L .copy_ (operator.torch .tensor (p ["axis_L"].T ,dtype =operator.torch .float64 ))
                op_r .B .copy_ (operator.torch .tensor (p ["B"].T ,dtype =operator.torch .float64 ))
            if rep =="dirac8":
                op_r .axis_R .copy_ (operator.torch .tensor (p ["axis_R"].T ,dtype =operator.torch .float64 ))
                op_r .theta_R .copy_ (operator.torch .tensor (p ["theta_R"],dtype =operator.torch .float64 ))
                op_r .mass .copy_ (operator.torch .tensor (p ["mass"],dtype =operator.torch .float64 ))
            elif rep =="chiral4":
                op_r .theta_R .copy_ (operator.torch .tensor (p ["theta_R"],dtype =operator.torch .float64 ))
                op_r .mass .copy_ (operator.torch .tensor (p ["mass"],dtype =operator.torch .float64 ))
        xr =rng .normal (size =(2 ,3 ,dim_r ))
        xt =operator.torch .tensor (xr ,dtype =operator.torch .float64 ,requires_grad =True )
        yt =op_r (xt )
        p_tref =dict (p )
        if rep =="chiral4":
            p_tref ["B"]=np .zeros ((3 ,G ))
        elif rep =="su2_quat4":
            p_tref ["mass"]=np .zeros (G )
            p_tref ["theta_R"]=np .zeros (G )
        ynp =real_spin_chirality_numpy_forward (
        xr ,p_tref ,dt ,representation =rep ,absorption =True ,gauge_mode ="generator",splitting_order =2 
        )
        e_torch =max (e_torch ,float (np .max (np .abs (yt .detach ().numpy ()-ynp ))))

        # 梯度核对（输入 x 与可微参数 theta_L）
        go =operator.torch .randn_like (yt )
        g_x ,g_th =operator.torch .autograd .grad ((go *yt ).sum (),[xt ,op_r .theta_L ])
        eps =1e-6 
        with operator.torch .no_grad ():
            xt_p =xt .detach ().clone ()
            xt_m =xt .detach ().clone ()
            xt_p [0 ,1 ,2 ]+=eps 
            xt_m [0 ,1 ,2 ]-=eps 
            fd_x =float (((op_r (xt_p )-op_r (xt_m ))*go ).sum ()/(2.0 *eps ))
            op_r .theta_L [0 ]+=eps 
            lp =float ((op_r (xt .detach ())*go ).sum ())
            op_r .theta_L [0 ]-=2.0 *eps 
            lm =float ((op_r (xt .detach ())*go ).sum ())
            op_r .theta_L [0 ]+=eps 
            fd_th =(lp -lm )/(2.0 *eps )
        e_grad =max (e_grad ,abs (float (g_x [0 ,1 ,2 ])-fd_x ),abs (float (g_th [0 ])-fd_th ))

        # forward_sequence 与打包解包一致性（dirac8 + chiral4，含解析伴随）
    u_seq =operator.torch .randn (2 ,6 ,8 *G ,dtype =operator.torch .float64 ,requires_grad =True )
    op_seq =operator.RealSpinChiralityOperator (
    SpinChiralityConfig (dim =8 *G ,dt =0.1 ,gauge_mode ="generator",splitting_order =2 ),
    representation ="dirac8",
    dtype =operator.torch .float64 ,
    )
    y_scan =op_seq .forward_sequence (u_seq ,coupling =0.6 ,analytic =False )
    y_ana =op_seq .forward_sequence (u_seq ,coupling =0.6 ,analytic =True )
    e_seq =float ((y_scan -y_ana ).detach ().abs ().max ())
    g_seq_s =operator.torch .autograd .grad (y_scan .sum (),[u_seq ,op_seq .theta_L ],retain_graph =True )
    g_seq_a =operator.torch .autograd .grad (y_ana .sum (),[u_seq ,op_seq .theta_L ])
    e_seq =max (e_seq ,max (float ((a -b ).abs ().max ())for a ,b in zip (g_seq_s ,g_seq_a )))

    # fit_procrustes 写回零迭代一步拟合（chiral4 protocol/generator + su2_quat4）
    e_module_fit =0.0 
    for gm in ("protocol","generator"):
        op_fit =operator.RealSpinChiralityOperator (
        SpinChiralityConfig (dim =4 *G ,dt =dt ,absorption =True ,gauge_mode =gm ),
        representation ="chiral4",
        dtype =operator.torch .float64 ,
        )
        op_fit .fit_procrustes (operator.torch .tensor (xc_pair ),operator.torch .tensor (yc_pair ),update =True )
        e_module_fit =max (e_module_fit ,float ((op_fit (operator.torch .tensor (xc_pair ))-operator.torch .tensor (yc_pair )).detach ().abs ().max ()))

    xq2 =rng .normal (size =(18 ,4 *G ))
    yq2 =np .empty_like (xq2 )
    for g_idx ,om in enumerate ((np .array ([1.1 ,-0.6 ,0.8 ]),np .array ([-0.5 ,1.3 ,0.4 ]))):
        Ug =su2_exp (om )
        cx =xq2 [:,4 *g_idx :4 *g_idx +4 ].reshape (-1 ,2 ,2 )
        cx =cx [...,0 ]+1j *cx [...,1 ]
        cy =(0.75 if g_idx ==0 else 0.55 )*(cx @Ug .T )
        yq2 [:,4 *g_idx ],yq2 [:,4 *g_idx +1 ]=cy .real [:,0 ],cy .imag [:,0 ]
        yq2 [:,4 *g_idx +2 ],yq2 [:,4 *g_idx +3 ]=cy .real [:,1 ],cy .imag [:,1 ]
    op_qfit =operator.RealSpinChiralityOperator (
    SpinChiralityConfig (dim =4 *G ,dt =dt ,absorption =True ,gauge_mode ="protocol"),
    representation ="su2_quat4",
    dtype =operator.torch .float64 ,
    )
    op_qfit .fit_procrustes (operator.torch .tensor (xq2 ),operator.torch .tensor (yq2 ),update =True )
    e_module_fit =max (e_module_fit ,float ((op_qfit (operator.torch .tensor (xq2 ))-operator.torch .tensor (yq2 )).detach ().abs ().max ()))

    # 回归（A2 / A3）：.double() 同步 .dtype/.complex_dtype；默认 chiral4 初始 mass=0 可被 Procrustes 精确拟合
    op_sync =operator.RealSpinChiralityOperator (SpinChiralityConfig (dim =8 ),representation ="dirac8",dtype =operator.torch .float32 )
    op_sync .double ()
    if op_sync .dtype !=operator.torch .float64 or op_sync .complex_dtype !=operator.torch .complex128 :
        e_gate =1.0 
    xd_sync =operator.torch .randn (2 ,8 ,dtype =operator.torch .float64 )
    if op_sync (xd_sync ).dtype !=operator.torch .float64 :
        e_gate =1.0 

    op_ch_t =operator.RealSpinChiralityOperator (SpinChiralityConfig (dim =8 ,dt =1.0 ),representation ="chiral4",dtype =operator.torch .float64 )
    with operator.torch .no_grad ():
        op_ch_t .theta_L .copy_ (operator.torch .tensor ([1.1 ,-0.8 ],dtype =operator.torch .float64 ))
        op_ch_t .theta_R .copy_ (operator.torch .tensor ([-0.6 ,1.3 ],dtype =operator.torch .float64 ))
        op_ch_t .gamma .copy_ (operator.torch .tensor ([-2.0 ,-1.0 ],dtype =operator.torch .float64 ))
        x_ch_t =operator.torch .randn (16 ,8 ,dtype =operator.torch .float64 )
        y_ch_t =op_ch_t (x_ch_t )
    op_ch_s =operator.RealSpinChiralityOperator (SpinChiralityConfig (dim =8 ,dt =1.0 ),representation ="chiral4",dtype =operator.torch .float64 )
    op_ch_s .fit_procrustes (x_ch_t ,y_ch_t ,update =True )
    e_module_fit =max (e_module_fit ,float ((op_ch_s (x_ch_t )-y_ch_t ).detach ().abs ().max ()))

    out ["dtype_gate_reject"]=e_gate 
    out ["torch_vs_numpy"]=e_torch 
    out ["autograd_vs_fd"]=e_grad 
    out ["real_seq_vs_analytic"]=e_seq 
    out ["module_fit_procrustes"]=e_module_fit 
    return out 


    # 审计项清单：函数名用字符串，缺可选依赖时对应函数根本不存在，也能如实标"跳过"而不是崩
_AUDIT_CHECKS =(
("P1 Clifford","_check_clifford"),
("P2 手性投影","_check_projectors"),
("P3 SU(2)","_check_su2"),
("P4 Larmor 进动","_check_larmor"),
("P5 手性动力学","_check_chirality"),
("P6 轴矢 Ward","_check_ward"),
("P7 幺正性/吸收","_check_unitarity"),
("P8 可微性","_check_gradcheck"),
("P9 自由演化精确","_check_exact_free_evolution"),
("P10 序列扫描","_check_sequence"),
("P11 序列梯度","_check_sequence_grad"),
("P12 Triton 三重对齐","_check_sequence_triton"),
("P13 解析伴随","_check_analytic_adjoint"),
("P14 手性守恒","_check_chirality_conservation"),
("P15 四元数 SU(2)","_check_quaternion_su2"),
("P16 反常记账","_check_anomaly_bookkeeping"),
("P17 3+1D 指标","_check_index_4d"),
("P18 反常系数(Fujikawa)","_check_fujikawa_coefficient"),
("P19 微观谱与代数","_check_micro_spectrum"),
("P20 速度算符/ZBW","_check_zitterbewegung"),
("P21 自包含与完整性","_check_self_contained"),
("P22 1+1D 色散/倍增","_check_lattice_1d"),
("P23 畴壁零模","_check_domain_wall_1d"),
("P24 规范步离散阶","_check_gauge_midpoint"),
("P25 1+1D 时间演化","_check_time_evolution"),
("P26 1+1D 规范场","_check_gauge_1d"),
("P27 Fock 空间","_check_fock_space"),
("P28 海的手征荷","_check_sea_chiral_1d"),
("P29 1+1D 热核","_check_fujikawa_1d"),
("P30 对产生(LZ)","_check_pair_production_1d"),
("P31 规范场反作用","_check_gauge_backreaction"),
("P32 有质量反作用","_check_massive_backreaction"),
("P33 禁闭(弦张力)","_check_confinement_1d"),
("P34 Kogut–Susskind ED","_check_ks_ed"),
("P35 Kogut–Susskind 连续极限","_check_ks_continuum"),
("P36 Kogut–Susskind MPS/DMRG","_check_ks_mps"),
("P37 光子/弦态与电场关联","_check_ks_photon"),
("P38 电场矩阵元与谱权重","_check_ks_photon_weight"),
("P39 光子谱定位与 m_γ","_check_ks_photon_mass"),
("P40 光子色散截距","_check_ks_dispersion"),
("P41 平移与动量扇区","_check_ks_basis"),
("P42 光子色散 ω(k)","_check_ks_omega"),
("P43 零轴光滑性与构造边界","_check_axis_smoothness"),
("P44 时变规范与对称分裂二阶收敛","_check_strang_time_dependent"),
("P45 实数等变包装与手性传感反演","_check_real_wrapper_procrustes"),
)

_OPTIONAL_CHECKS ={
"_check_sequence_grad":("torch",),
"_check_sequence_triton":("torch","triton"),
"_check_analytic_adjoint":("torch",),
"_check_chirality_conservation":("torch",),
}

# 缺失项只按明确的检查项目和依赖名称豁免。内部导入或编译失败仍是失败。
_OPTIONAL_PARTS ={
"_check_gradcheck":{"torch"},
"_check_sequence_triton":{"cuda"},
"_check_chirality_conservation":{"cuda","triton"},
"_check_index_4d":{"scipy","lattice"},
"_check_lattice_1d":{"lattice1d"},
"_check_domain_wall_1d":{"lattice1d"},
"_check_time_evolution":{"lattice1d"},
"_check_gauge_1d":{"lattice1d"},
"_check_fock_space":{"fock"},
"_check_sea_chiral_1d":{"lattice1d"},
"_check_pair_production_1d":{"lattice1d"},
"_check_gauge_backreaction":{"schwinger"},
"_check_massive_backreaction":{"schwinger"},
"_check_confinement_1d":{"kogut_susskind"},
"_check_ks_continuum":{"ks_lanczos"},
"_check_ks_omega":{"ks_omega","ks_lanczos"},
"_check_axis_smoothness":{"torch"},
"_check_strang_time_dependent":{"torch","cuda","triton"},
"_check_real_wrapper_procrustes":{"torch"},
}
for _module in ("ks_ed","ks_mps","ks_photon","ks_photon_weight","ks_photon_mass",
"ks_dispersion","ks_basis"):
    _OPTIONAL_PARTS [f"_check_{_module }"]={_module }


def _audit_worst (detail :dict )->float :
    """逐项检查残差。只有明确跳过的检查可以不产生任何残差。"""
    worst =None 
    for key ,value in detail .items ():
        if key .startswith ("skipped")or key .endswith ("_magnitude"):
            continue 
        if isinstance (value ,bool )or not isinstance (value ,(int ,float ,np .integer ,np .floating )):
            raise ValueError (f"{key } 缺少数值残差")
        error =abs (float (value ))
        if not np .isfinite (error ):
            return float ("inf")
        worst =error if worst is None else max (worst ,error )
    if worst is not None :
        return worst 
    if any (k .startswith ("skipped")for k in detail ):
        return 0.0 
    raise ValueError ("缺少有效残差")


def run_physics_audit (verbose :bool =True )->dict :
    """跑 P1–P45 全项物理自检。

    缺已知可选依赖时标注跳过，已执行的指标仍计入最大残差。
    非有限残差、内部异常及未知跳过原因均令 worst=inf。
    """
    report ={}
    if verbose :
        print ("="*96 )
    for name ,fn_name in _AUDIT_CHECKS :
        fn =globals ().get (fn_name )
        try :
            available ={"torch":operator .HAS_TORCH ,"triton":operator .HAS_TRITON }
            missing =[dep for dep in _OPTIONAL_CHECKS .get (fn_name ,())if not available [dep ]]
            if fn is None :
                if not missing :
                    raise RuntimeError (f"未注册检查函数 {fn_name }")
                r ={f"skipped_no_{dep }":0.0 for dep in missing }
            elif missing :
                r ={f"skipped_no_{dep }":0.0 for dep in missing }
            else :
                r =fn ()
                allowed ={f"skipped_no_{dep }"for dep in _OPTIONAL_PARTS .get (fn_name ,())}
                unknown =[k for k in r if k .startswith ("skipped")and k not in allowed ]
                if unknown :
                    raise ValueError (f"未授权的跳过项 {unknown }")
            worst =_audit_worst (r )
        except Exception as exc :
            kind =type (exc ).__name__ 
            report [name ]={"detail":{},"worst":float ("inf"),
            "skipped":False ,"exception":f"{kind }: {exc }"}
            if verbose :
                print (f"{name :<16} 失败：{kind }: {exc }")
            continue 
        skipped =any (k .startswith ("skipped")for k in r )
        report [name ]={"detail":r ,"worst":worst ,"skipped":skipped }
        if verbose :
            detail =", ".join (f"{k }={v :.2e}"for k ,v in r .items ())
            print (f"{name :<16} worst = {worst :.2e}   [{detail }]")
    if verbose :
        print ("="*96 )
        print ("注：P7 覆盖经典幺正性；ABJ 反常的量子系数由 P18（Fujikawa 热核）给出，"
        "系数与 P16 的记账、P17 的格点指标闭合。")
    return report 



if __name__ =="__main__":
    run_physics_audit ()
