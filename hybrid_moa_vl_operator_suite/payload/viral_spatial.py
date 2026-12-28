#!/usr/bin/env python3
"""空间：同样的宿主数、同样的平均度，只换拓扑，看传播与重组的差别。

前一层（`viral_recombination.py`）默认环形拓扑；这一层把拓扑变成变量：

    ring          环（每个宿主两个邻居，均匀）
    random        Erdős–Rényi（同平均度，但长程边多）
    smallworld    Watts–Strogatz（局部 + 少量长程）
    scalefree     Barabási–Albert（少数枢纽、多数叶子）
    community     两个团 + 两条桥（局部密集、全局稀疏）

三件要验证的事：

    ① 同样的平均度，拓扑不同则爆发规模不同（长程边让人群"变小"）；
    ② 重组次数与拓扑有关——重组要求两条谱系**在同一宿主里**碰上；
    ③ 隔离枢纽比随机隔离更有效。

    python3 viral_spatial.py            # 五种拓扑
    python3 viral_spatial.py --check
"""

from __future__ import annotations

import argparse

import numpy as np

if __package__:
    from . import payload_core as core
    from . import viral_recombination as R
else:
    import payload_core as core
    import viral_recombination as R

HOSTS = 32
MEAN_DEGREE = 4
TRANSMISSION = 0.06
# 协同复制：宿主内的载荷低于 ALLEE 时净增长为负（剂量不足就死）。
# 没有这一项，任何一点投递都会点亮一个宿主，阈值不存在，拓扑也就无所谓。
ALLEE = 0.06
# 每条边给多少：share = 把出站量按边数均分（度数越高、单边越少）；
# broadcast = 每条边都给全量（度数越高、总量越大）。
MODE = "share"


def build_graph(kind, hosts=HOSTS, k=MEAN_DEGREE, seed=0):
    """拓扑交给 payload_core；参数按本层原来那张表的定义给，不能顺手改。

    ring 两个邻居、random 平均度 4、smallworld 在 ring 上加 hosts/4 条边、
    scalefree 每个新节点 4 条边、community 两团 0.35 + 两条桥。
    """
    if kind == "ring":
        return core.ring(hosts, 1)
    if kind == "random":
        return core.random_graph(hosts, mean_degree=k, seed=seed)
    if kind == "smallworld":
        return core.smallworld(hosts, mean_degree=2, rewire=0.25, seed=seed)
    if kind == "scalefree":
        return core.scalefree(hosts, m=k, seed=seed)
    if kind == "community":
        return core.community(hosts, intra=0.35, bridges=2, seed=seed)
    raise ValueError(kind)


def _validate_adjacency(adjacency) -> np.ndarray:
    arr = np.asarray(adjacency)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"adjacency must be a non-empty square 2D matrix, got shape {arr.shape}")
    return arr


def _validate_mode(mode: str) -> str:
    if mode not in ("share", "broadcast"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'share' or 'broadcast'.")
    return mode


def initial_world(adjacency=None, guard=0.20, seed=0):
    world = R.initial_world(guard=guard, seed=seed)
    # 宿主数跟随传入邻接矩阵尺寸；未传矩阵时沿用默认 HOSTS=32。
    adj = core.ring(HOSTS, 1) if adjacency is None else _validate_adjacency(adjacency)
    hosts = int(adj.shape[0])
    world["payload"] = np.zeros((hosts, R.SLOTS))
    world["guard"] = np.full(hosts, guard)
    world["output"] = np.zeros((hosts, R.SLOTS))
    world["payload"][0, 0] = 0.20
    world["payload"][0, 1] = 0.20
    world["adjacency"] = adj
    return world


def step(world, dt=1.0, allow_recombination=True, mode=None, transmission=None, guard_strength=None):
    dt_val = float(dt)
    if not np.isfinite(dt_val) or dt_val < 0.0:
        raise ValueError(f"dt must be finite and non-negative, got {dt}")
    if dt_val == 0.0:
        return world
    effective_mode = _validate_mode(MODE if mode is None else mode)
    adjacency = _validate_adjacency(world["adjacency"])
    effective_transmission = TRANSMISSION if transmission is None else transmission
    effective_guard_strength = R.GUARD_STRENGTH if guard_strength is None else guard_strength
    pool, p = world["pool"], world["payload"]
    hosts = int(p.shape[0])
    if adjacency.shape[0] != hosts:
        raise ValueError(
            f"adjacency shape {adjacency.shape} does not match payload host count {hosts}"
        )
    gain, stealth = R.traits(pool.alleles)
    guard = world["guard"]
    room = np.clip(1.0 - p.sum(axis=1, keepdims=True), 0.0, None)
    cooperative = p / (ALLEE + p)                      # Allee 项：低剂量时复制不起来
    rep = 0.9 * p * cooperative * room / (1.0 + effective_guard_strength * guard[:, None] * stealth[None, :])
    rep = np.where(pool.alive[None, :], rep, 0.0)
    delta = (gain[None, :] - 1.0) * rep - 0.25 * p
    world["output"] += 0.30 * p - 0.50 * world["output"]

    events = rep.sum(axis=0)
    for slot in range(R.SLOTS):
        if not pool.alive[slot]:
            continue
        if world["rng"].random() < min(1.0, events[slot] * R.MUTATION):
            child = pool._add(pool.alleles[slot].copy(), parents=(slot,))
            if child is not None:
                locus = world["rng"].integers(R.LOCI)
                pool.alleles[child, locus] = np.clip(
                    pool.alleles[slot, locus] + world["rng"].normal(0, 0.15), 0, 1)
                moved = 0.10 * p[:, slot]
                p[:, slot] -= moved
                p[:, child] += moved

    if allow_recombination:
        for host in range(hosts):
            present = np.nonzero(p[host] > 0.02)[0]
            if present.size < 2 or world["rng"].random() > R.RECOMBINATION:
                continue
            a, b = world["rng"].choice(present, 2, replace=False)
            cut = world["rng"].integers(1, R.LOCI)
            child_alleles = np.concatenate([pool.alleles[a][:cut], pool.alleles[b][cut:]])
            child = pool._add(child_alleles, parents=(int(a), int(b)), recombinant=True)
            if child is not None:
                moved = 0.10 * p[host, [a, b]]
                p[host, [a, b]] -= moved
                p[host, child] += moved.sum()

    matrix = core.normalise(adjacency) if effective_mode == "share" else adjacency
    delta += effective_transmission * (matrix @ world["output"])
    world["payload"] = np.maximum(p + dt * delta, 0.0)
    extinct = world["payload"].sum(axis=0) < 1e-5
    pool.alive[extinct] = False
    world["payload"][:, extinct] = 0.0
    world["output"][:, extinct] = 0.0
    return world


def simulate(adjacency, steps=400, allow_recombination=True, guard=0.20,
             mode=None, transmission=None, guard_strength=None):
    world = initial_world(adjacency=adjacency, guard=guard)
    for _ in range(steps):
        step(world, allow_recombination=allow_recombination,
             mode=mode, transmission=transmission, guard_strength=guard_strength)
    return world


def summary(world):
    state = R.summary(world)
    state["outbreak"] = int((world["payload"].sum(axis=1) > 0.02).sum())
    state["peak_host_share"] = float(world["payload"].sum(axis=1).max())
    return state


def outbreak_curve(kind, transmissions, steps=200, seed=0, mode=None, guard_strength=None):
    """在一组投递强度上测"最终有多少宿主被点亮"。"""
    adjacency = build_graph(kind, seed=seed)
    curve = []
    for tx in transmissions:
        world = simulate(adjacency, steps=steps, mode=mode, transmission=tx,
                         guard_strength=guard_strength)
        curve.append((tx, int((world["payload"].sum(axis=1) > 0.02).sum())))
    return curve


def critical_transmission(kind, low=0.002, high=0.12, steps=200, target=0.2,
                          mode=None, guard_strength=None):
    """二分找"越过 target 宿主比例"的临界投递强度（二分交给 payload_core）。"""
    adjacency = build_graph(kind)

    def outbreak(rate):
        world = simulate(adjacency, steps=steps, mode=mode, transmission=rate,
                         guard_strength=guard_strength)
        return (world["payload"].sum(axis=1) > 0.02).sum() / adjacency.shape[0]

    return core.bisect(outbreak, low, high, target)


def isolate(adjacency, nodes):
    reduced = adjacency.copy()
    reduced[nodes, :] = 0.0
    reduced[:, nodes] = 0.0
    return reduced




__all__ = [
    "build_graph",
    "outbreak_curve",
    "critical_transmission",
    "isolate",
]
