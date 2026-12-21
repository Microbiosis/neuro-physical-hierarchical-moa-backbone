# 52 个实现模块逐项记录

基线为提交 `9f011b898ce207fb0384a1b474b3422ebca1c367`。所有条目均通过包内导入及屏蔽 PyTorch、Triton 和 SciPy 的包内导入。下表“隔离”取自补齐清单后的独立进程。原命令只完成前 46 项。族内文件按族复制。仅导入的条目即使另有联合测试，也不计入独立自检。

“定义”包含内核和辅助函数。“提交”统计本次有显式启动记录的不同内核数，不是总调用次数。详细行号和次数见[内核表](kernels.tsv)。审查方向是所选测试覆盖的内容，反例和证据边界见[主报告](../PRODUCTION_REVIEW.md)与[实测数据](observations.json)。

| 包内源码 | 行数 | 隔离 | 定义 | 提交 | 审查方向 |
|---|---:|---|---:|---:|---|
| [adaptive_checkpointed_adjoint_megakernels.py](../../hybrid_moa_vl_operator_suite/adaptive_checkpointed_adjoint_megakernels/adaptive_checkpointed_adjoint_megakernels.py) | 3049 | 单文件自检 | 12 | 8 | 检查点与三个自适应算子，非连续输入与解析缓存，见 R06 |
| [baryogenesis_parity_operators.py](../../hybrid_moa_vl_operator_suite/baryogenesis_parity_operators/baryogenesis_parity_operators.py) | 2353 | 单文件自检 | 4 | 4 | 手征，两段续算与时钟偏移对照、方向导数，见 R05、R10 |
| [corticospinal_chaotic_operators.py](../../hybrid_moa_vl_operator_suite/corticospinal_chaotic_operators/corticospinal_chaotic_operators.py) | 2431 | 单文件自检 | 4 | 4 | 时滞反馈，整段与分块、关闭反馈对照、方向导数，见 R05、R10 |
| [cpu_gpu_self_bootstrapping_operators.py](../../hybrid_moa_vl_operator_suite/cpu_gpu_self_bootstrapping_operators/cpu_gpu_self_bootstrapping_operators.py) | 3406 | 单文件自检 | 8 | 4 | 隐式不动点，方向导数和跨设备梯度，分析量不当作设备吞吐 |
| [deepspeed_megatron_physics_plugin.py](../../hybrid_moa_vl_operator_suite/deepspeed_megatron_physics_plugin/deepspeed_megatron_physics_plugin.py) | 2505 | 单文件自检 | 8 | 8 | 两进程分片、只读前向、缺失梯度、序列边界、检查点，见 R01、R02 |
| [dissociative_trauma_neuro_operators.py](../../hybrid_moa_vl_operator_suite/dissociative_trauma_neuro_operators/dissociative_trauma_neuro_operators.py) | 1995 | 单文件自检 | 9 | 4 | 双稳态记忆，方向导数、单批对照、跨设备梯度 |
| [distributed_sequence_parallel_adjoint.py](../../hybrid_moa_vl_operator_suite/distributed_sequence_parallel_adjoint/distributed_sequence_parallel_adjoint.py) | 2150 | 单文件自检 | 8 | 4 | 独立序列并行，整段与 4+4、3+4 后段损失对照，解析缓存见 R06 |
| [high_order_pde_ode_megakernels.py](../../hybrid_moa_vl_operator_suite/high_order_pde_ode_megakernels/high_order_pde_ode_megakernels.py) | 3181 | 单文件自检 | 12 | 8 | 四个高阶方程包装类，整块梯度及缓冲区复用，见 R06 |
| [llm_hierarchy_operators.py](../../hybrid_moa_vl_operator_suite/llm_hierarchy_operators/llm_hierarchy_operators.py) | 3198 | 单文件自检 | 14 | 11 | 动态与静态缓存、变长掩码、首位生成、显存，见 R07、R08 |
| [local_self_modifying_operators.py](../../hybrid_moa_vl_operator_suite/local_self_modifying_operators/local_self_modifying_operators.py) | 2324 | 单文件自检 | 4 | 4 | 局部快权重，五段与整段、末端损失对早期输入的梯度 |
| [moa_operators.py](../../hybrid_moa_vl_operator_suite/moa_operators/moa_operators.py) | 2395 | 单文件自检 | 5 | 5 | 混合注意力与图文融合。分块前向、输入梯度、因果扰动、填充、缓存增长，见 R07、R08 |
| [moa_triton_kernels.py](../../hybrid_moa_vl_operator_suite/moa_triton_kernels/moa_triton_kernels.py) | 800 | 单文件自检 | 4 | 4 | 双线性与稀疏路由，运行仓库张量对照和原模拟器 |
| [nbsc_omega_operator.py](../../hybrid_moa_vl_operator_suite/nbsc_omega_operator/nbsc_omega_operator.py) | 534 | 单文件自检 | 0 | 0 | 显式状态、无驱动与连续驱动及类型拒绝等 8 项验收 |
| [neuro_nonlinear_operators.py](../../hybrid_moa_vl_operator_suite/neuro_nonlinear_operators/neuro_nonlinear_operators.py) | 2132 | 单文件自检 | 8 | 4 | 树突双室模型，分区、方向导数及跨设备梯度 |
| [payload/payload_core.py](../../hybrid_moa_vl_operator_suite/payload/payload_core.py) | 166 | 整族仅导入 | 0 | 0 | 模型载荷辅助函数，随族导入，未单列独立行为判据 |
| [payload/payload_survival.py](../../hybrid_moa_vl_operator_suite/payload/payload_survival.py) | 204 | 整族自检 | 0 | 0 | 模型存续组，7 套合成判据之一 |
| [payload/viral_channels.py](../../hybrid_moa_vl_operator_suite/payload/viral_channels.py) | 116 | 整族自检 | 0 | 0 | 模型通道组，7 套合成判据之一 |
| [payload/viral_ecology.py](../../hybrid_moa_vl_operator_suite/payload/viral_ecology.py) | 221 | 整族自检 | 0 | 0 | 模型生态组，7 套合成判据之一 |
| [payload/viral_host_operator.py](../../hybrid_moa_vl_operator_suite/payload/viral_host_operator.py) | 219 | 整族自检 | 0 | 0 | 模型宿主组，7 套合成判据之一 |
| [payload/viral_lineage.py](../../hybrid_moa_vl_operator_suite/payload/viral_lineage.py) | 244 | 整族自检 | 0 | 0 | 模型谱系组，7 套合成判据之一 |
| [payload/viral_operator.py](../../hybrid_moa_vl_operator_suite/payload/viral_operator.py) | 361 | 整族仅导入 | 0 | 0 | 模型载荷基础算子，随族导入，另有投影不动点回归 |
| [payload/viral_recombination.py](../../hybrid_moa_vl_operator_suite/payload/viral_recombination.py) | 233 | 整族自检 | 0 | 0 | 模型重组组，7 套合成判据之一 |
| [payload/viral_spatial.py](../../hybrid_moa_vl_operator_suite/payload/viral_spatial.py) | 251 | 整族自检 | 0 | 0 | 模型空间组，7 套合成判据之一 |
| [physical_wave_dynamics_operators.py](../../hybrid_moa_vl_operator_suite/physical_wave_dynamics_operators/physical_wave_dynamics_operators.py) | 3001 | 单文件自检 | 12 | 8 | 物理波动四个分支，缓存复用及门梯度，见 R06、R11 |
| [quantum_resource_phasing_operators.py](../../hybrid_moa_vl_operator_suite/quantum_resource_phasing_operators/quantum_resource_phasing_operators.py) | 2344 | 单文件自检 | 13 | 4 | 资源相位与耗散，前反向、零轴和梯度回归 |
| [quantum_tidal_operators.py](../../hybrid_moa_vl_operator_suite/quantum_tidal_operators/quantum_tidal_operators.py) | 2413 | 单文件自检 | 6 | 6 | 分步波动，方向导数及输入、输出归一化对照，见 R10 |
| [schrodinger_wpdu_operators/compositional_synergy_operator.py](../../hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/compositional_synergy_operator.py) | 1182 | 整族自检 | 0 | 0 | 通道完备性、密度矩阵、混合与向量投影边界 |
| [schrodinger_wpdu_operators/cross_modal_semigroup.py](../../hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/cross_modal_semigroup.py) | 434 | 整族自检 | 0 | 0 | 新增闭包，6 项单测、参数、形状、秩、精度与梯度，见 R03、R04、R09、R13 |
| [schrodinger_wpdu_operators/hybrid_interleaved_operator.py](../../hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/hybrid_interleaved_operator.py) | 538 | 整族自检 | 0 | 0 | 前缀稀疏选择、因果扰动及非整块尾部 |
| [schrodinger_wpdu_operators/riemannian_msa_diagnostics.py](../../hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/riemannian_msa_diagnostics.py) | 651 | 整族自检 | 0 | 0 | 公共支撑、谱比和复数拉回，秩的调用方解释见 R09 |
| [schrodinger_wpdu_operators.py](../../hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/schrodinger_wpdu_operators.py) | 1178 | 整族自检 | 0 | 0 | 分步演化、布局、耗散、轨迹及多层状态 |
| [schrodinger_wpdu_operators/snn_lnn_hybrid_operator.py](../../hybrid_moa_vl_operator_suite/schrodinger_wpdu_operators/snn_lnn_hybrid_operator.py) | 664 | 整族自检 | 0 | 0 | 能量界、静默旁路、液态步与参考结果 |
| [sleep_subconscious_neuro_operators.py](../../hybrid_moa_vl_operator_suite/sleep_subconscious_neuro_operators/sleep_subconscious_neuro_operators.py) | 2324 | 单文件自检 | 4 | 4 | 睡眠与整合，主前向、清醒更新和下调分别运行 |
| [spin_chirality/fock.py](../../hybrid_moa_vl_operator_suite/spin_chirality/fock.py) | 138 | 整族自检 | 0 | 0 | 联合检查与 3 组隔离输出 |
| [spin_chirality/kogut_susskind.py](../../hybrid_moa_vl_operator_suite/spin_chirality/kogut_susskind.py) | 80 | 整族自检 | 0 | 0 | 格点表象，联合入口及隔离检查 |
| [spin_chirality/ks_basis.py](../../hybrid_moa_vl_operator_suite/spin_chirality/ks_basis.py) | 346 | 整族自检 | 0 | 0 | P41 动量分区 |
| [spin_chirality/ks_dispersion.py](../../hybrid_moa_vl_operator_suite/spin_chirality/ks_dispersion.py) | 825 | 整族仅导入 | 0 | 0 | P40 色散截距 |
| [spin_chirality/ks_ed.py](../../hybrid_moa_vl_operator_suite/spin_chirality/ks_ed.py) | 137 | 整族自检 | 0 | 0 | P34 精确对角化 |
| [spin_chirality/ks_lanczos.py](../../hybrid_moa_vl_operator_suite/spin_chirality/ks_lanczos.py) | 449 | 整族仅导入 | 0 | 0 | P35、P42 联合求解 |
| [spin_chirality/ks_mps.py](../../hybrid_moa_vl_operator_suite/spin_chirality/ks_mps.py) | 966 | 整族仅导入 | 0 | 0 | P36 张量网络 |
| [spin_chirality/ks_omega.py](../../hybrid_moa_vl_operator_suite/spin_chirality/ks_omega.py) | 602 | 整族仅导入 | 0 | 0 | P42 色散与全表复算，30 个色散值、42 个能隙值 |
| [spin_chirality/ks_photon.py](../../hybrid_moa_vl_operator_suite/spin_chirality/ks_photon.py) | 399 | 整族仅导入 | 0 | 0 | P37 电场关联 |
| [spin_chirality/ks_photon_mass.py](../../hybrid_moa_vl_operator_suite/spin_chirality/ks_photon_mass.py) | 776 | 整族仅导入 | 0 | 0 | P39 质量定位 |
| [spin_chirality/ks_photon_weight.py](../../hybrid_moa_vl_operator_suite/spin_chirality/ks_photon_weight.py) | 895 | 整族仅导入 | 0 | 0 | P38 谱权重 |
| [spin_chirality/lattice1d.py](../../hybrid_moa_vl_operator_suite/spin_chirality/lattice1d.py) | 404 | 整族自检 | 0 | 0 | 一维格点，联合检查与 6 组隔离输出 |
| [spin_chirality/lattice4d.py](../../hybrid_moa_vl_operator_suite/spin_chirality/lattice4d.py) | 409 | 整族自检 | 0 | 0 | 四维格点，P17 及隔离索引探针 |
| [spin_chirality/operator.py](../../hybrid_moa_vl_operator_suite/spin_chirality/operator.py) | 3886 | 整族自检 | 5 | 4 | P1–P45 联合入口，另查实际显卡前反向与时变序列 |
| [spin_chirality/schwinger.py](../../hybrid_moa_vl_operator_suite/spin_chirality/schwinger.py) | 191 | 整族自检 | 0 | 0 | 联合检查与 2 组隔离输出 |
| [spinal_cord_pathway_operators.py](../../hybrid_moa_vl_operator_suite/spinal_cord_pathway_operators/spinal_cord_pathway_operators.py) | 2218 | 单文件自检 | 9 | 4 | 反射与节律动力学，方向导数、单批对照、跨设备梯度 |
| [supermembrane_spacetime_operators.py](../../hybrid_moa_vl_operator_suite/supermembrane_spacetime_operators/supermembrane_spacetime_operators.py) | 2473 | 单文件自检 | 6 | 6 | 相对论膜，方向导数及双端归一化，见 R10 |
| [tulpa_neuro_operators.py](../../hybrid_moa_vl_operator_suite/tulpa_neuro_operators/tulpa_neuro_operators.py) | 1977 | 单文件自检 | 9 | 4 | 主动推断，方向导数、单批对照、跨设备梯度 |
| [vacuum_zpe_fluctuation_operators.py](../../hybrid_moa_vl_operator_suite/vacuum_zpe_fluctuation_operators/vacuum_zpe_fluctuation_operators.py) | 2728 | 单文件自检 | 4 | 4 | 光学通道与偏振，方向导数、半精度回退，见 R10 |

52 个模块按 22 个单文件、15 个自旋模块、9 个模型载荷模块和 6 个波粒对偶模块划分。无 Triton 定义的模块不要求有此类提交记录。包内另有 27 个初始化文件、1 个命令行入口和 1 个五维审计脚本。
