# 插件验收测试

验收 `hybrid_moa_vl_operator_suite/deepspeed_megatron_physics_plugin/deepspeed_megatron_physics_plugin.py` 的两个分布式能力：
ZeRO-3 参数分片/归约，以及 Megatron 序列并行的前向/反向 P2P。

两项均可用 CPU 和 Gloo 进行数值对照。跨卡验证需要两张显卡和支持 NCCL 的 PyTorch。

## 1. ZeRO-3 参数分片、梯度求和与连续更新

```bash
python3 tests/plugin_acceptance/worker_zero3_gloo.py
```

脚本自行用 `FileStore` 拉起 2 个进程，不依赖 `torchrun` 的 libuv rendezvous。
旧的 `torchrun` / `USE_LIBUV` 启动方式已停用：当前部分 PyTorch 构建的
`TCPStore` 默认 `use_libuv=True`，而 `torchrun` 的静态 rendezvous 未显式关闭它，
设置环境变量也无法改变该调用路径。

期望输出（rank 0）：

```
[r0] 1.SHRINK 60 -> 32 (53.3%) status=['PARTITIONED']
[r0] 2.TRAIN OK ngrads=14
[r0] 3.REDUCE_SCATTER 14 shards worst=0.000e+00 OK
  4.SUM shards=-2.67072926 grads=-2.67072926 diff=1.332e-15
[r0] SGD step=1 worst=1.735e-18
[r0] SGD step=2 worst=1.735e-18
```

### 历史记录（2026-12-09，覆盖归约前四项）

- 命令：`python tests/plugin_acceptance/worker_zero3_gloo.py`
- 后台任务：`bg_11d91084-9221-4aa2-8b55-03833a76ab86`
- 状态：`succeeded`，退出码 `0`
- 结果：`SHRINK 60 -> 32 (53.3%)`；`TRAIN OK ngrads=14`；`REDUCE_SCATTER worst=0.000e+00`；`ratio=-1.00000000`

### 当前验收条件

| 项 | 验证内容 | 判定 |
|---|---|---|
| `1.SHRINK` | `p.data` 被换成 1/N 分片，实际存储下降 | 60 → 32 元素 |
| `2.TRAIN` | 分片后仍能前向+反向，全部参数拿到梯度 | `ngrads=14` |
| `3.REDUCE_SCATTER` | 本地分片 == 各 rank 梯度之和的对应切片 | `worst = 0.000e+00` |
| `4.SUM` | 分片总和与完整梯度总和同号同值 | 绝对和相对容差均为 `1e-12` |
| `SGD step=1/2` | 两轮随机梯度下降后逐个参数对照全量模型 | 每轮最大绝对差不超过 `1e-12`，补齐位均为零 |

两进程使用不同输入。每轮在全量模型上用 `all_reduce(SUM)` 求和作为参照，分片模型在 `reduce_scatter_gradients()` 后直接调用标准优化器的 `step()`。两边学习率均为 `0.01`，无动量和权重衰减。每轮更新前两进程共同调用 NumPy 前向读取权重，检查输出与分片梯度状态。分片读取含集合通信，所有进程应以相同顺序调用。

旧记录的比值使用绝对值作分母，当前直接比较带符号的和并输出绝对差。末位可能随归约顺序变化。

## 2. 序列并行与完整序列逐项对照

在仓库根目录运行双进程 CPU 检查。

```bash
python -B tests/plugin_acceptance/check_sequence_parallel.py
```

使用两张显卡时运行同一脚本，显式选择 NCCL。

```bash
python -B tests/plugin_acceptance/check_sequence_parallel.py --backend nccl
```

两个进程使用同一完整样本的不同区间。脚本对照完整序列的输出、边界位置与动量、输入梯度和模型参数梯度，要求数值有限且绝对差不超过 `1e-10`。四种切分为 `4+4`、`3+4`、`0+7`、`7+0`。`3+4` 只对后段施加损失，前段应收到非零梯度。任一进程的断言失败都会使脚本非零退出。

本次 CPU 最大绝对差为 `8.88e-16`。当前只有一张显卡，跨卡对照尚未运行。

### 原有跨卡诊断命令

```bash
python3 -m torch.distributed.run --nproc_per_node 2 --master_port 29513 \
        tests/plugin_acceptance/worker_sequence_parallel.py
```

期望输出：

```
[r0] FWD ok y=(2, 16, 8) q[0,:2]=[...]
[r1] FWD ok y=(2, 16, 8) q[0,:2]=[...]
[r0] BWD ok |dx|=...
[r1] BWD ok |dx|=...
```

原脚本会捕获并打印部分异常，进程可能正常退出。警告文本、边界不同或梯度范数非零都不能单独证明数值一致。验收请使用上面的完整序列对照。

## 已知边界

- 本次 Gloo 测试使用 CPU，GPU 上的 NCCL 路径需另测。
- 这些脚本验证通信和数值一致性，不测内核性能。
- 单进程模式下 `DeepSpeedZeROCompatibleWrapper` 用 `_all_rank_shards` 本地拼接模拟多 rank，
  与真实多进程路径共用同一套 `all_gather` / `reduce_scatter` 逻辑分支。
