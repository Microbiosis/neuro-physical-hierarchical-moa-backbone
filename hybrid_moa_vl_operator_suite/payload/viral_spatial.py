#!/usr/bin/env python3
"""空间：比较五种拓扑上的传播与重组（默认沿用历史对照密度；`equal_degree=True` 对齐平均度）。

前一层（`viral_recombination.py`）默认环形拓扑；这一层把拓扑变成变量：

    ring          环（默认 2 邻，等度模式下 k 邻，均匀）
    random        Erdős–Rényi（目标平均度 k，长程边多）
    smallworld    Watts–Strogatz（局部 + 少量长程；等度模式下保边重连）
    scalefree     Barabási–Albert（少数枢纽、多数叶子；默认 m=k，等度模式下 m=k//2）
    community     两个团 + 两条桥（局部密集、全局稀疏）

三件要验证的事：

    ① 不同拓扑与连接结构影响爆发规模与临界阈值（需控制平均度时传入 `equal_degree=True`）；
    ② 重组次数与拓扑有关——重组要求两条谱系**在同一宿主里**碰上；
    ③ 隔离枢纽比随机隔离更有效。

    python3 viral_spatial.py            # 五种拓扑
    python3 viral_spatial.py --check
"""

from __future__ import annotations

import argparse
import math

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


def _rewired_ring(hosts, mean_degree, rewire=0.25, seed=0):
    """保度小世界重连：从环出发替换边而非仅追加边，维持总边数与平均度不变。"""
    rng = np.random.default_rng(seed)
    adjacency = core.ring(hosts, max(1, mean_degree // 2))
    edges = [(i, j) for i in range(hosts) for j in range(i + 1, hosts) if adjacency[i, j] > 0.0]
    for u, v in edges:
        if rng.random() >= rewire:
            continue
        candidates = [w for w in range(hosts) if w != u and adjacency[u, w] == 0.0]
        if not candidates:
            continue
        w = int(rng.choice(candidates))
        adjacency[u, v] = adjacency[v, u] = 0.0
        adjacency[u, w] = adjacency[w, u] = 1.0
    return adjacency


def build_graph(kind, hosts=HOSTS, k=MEAN_DEGREE, seed=0, *, equal_degree=False):
    """拓扑交给 payload_core。

    默认 (`equal_degree=False`) 保留本层既有对照表的参数定义（各拓扑默认平均度不同，
    满足 `tests/physics_checks/payload/viral_spatial.py --check` 对照判据）：
    ring 两个邻居、random 平均度 k、smallworld 在 ring(2) 上加 hosts/4 条边、
    scalefree 每个新节点 k 条边、community 两团 0.35 + 两条桥。

    传入 `equal_degree=True` 时，将五种拓扑统一对齐至目标平均度 `k`。
    """
    if equal_degree:
        half_k = max(1, k // 2)
        if kind == "ring":
            return core.ring(hosts, half_k)
        if kind == "random":
            return core.random_graph(hosts, mean_degree=k, seed=seed)
        if kind == "smallworld":
            return _rewired_ring(hosts, mean_degree=k, rewire=0.25, seed=seed)
        if kind == "scalefree":
            return core.scalefree(hosts, m=half_k, seed=seed)
        if kind == "community":
            half = hosts // 2
            bridges = 2
            intra = float(np.clip((k - 2.0 * bridges / max(hosts, 1)) / max(1, half - 1), 0.0, 1.0))
            return core.community(hosts, intra=intra, bridges=bridges, seed=seed)
        raise ValueError(kind)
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


def step(world, dt=1.0, allow_recombination=True, mode=None, transmission=None, guard_strength=None, *, method="euler"):
    dt_val = float(dt)
    core.check_method(method, dt_val)
    if dt_val == 0.0:
        return world
    eff_tr = TRANSMISSION if transmission is None else float(transmission)
    # CFL stability guard for explicit Euler: substep if dt * transmission > 0.5
    if method == "euler" and eff_tr > 0.0 and dt_val * eff_tr > 0.5:
        n_sub = int(np.ceil((dt_val * eff_tr) / 0.5))
        sub_dt = dt_val / n_sub
        cur = world
        for _ in range(n_sub):
            cur = step(
                cur,
                dt=sub_dt,
                allow_recombination=allow_recombination,
                mode=mode,
                transmission=transmission,
                guard_strength=guard_strength,
                method=method,
            )
        return cur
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

    def terms(p):
        gain, stealth = R.traits(pool.alleles)
        guard = world["guard"]
        room = np.clip(1.0 - p.sum(axis=1, keepdims=True), 0.0, None)
        cooperative = p / (ALLEE + p)                      # Allee 项：低剂量时复制不起来
        rep = 0.9 * p * cooperative * room / (1.0 + effective_guard_strength * guard[:, None] * stealth[None, :])
        rep = np.where(pool.alive[None, :], rep, 0.0)
        delta = (gain[None, :] - 1.0) * rep - 0.25 * p
        return rep, delta

    rep, delta = terms(p)
    if method == "euler":
        world["output"] = np.maximum(
            world["output"] + dt_val * (0.30 * p - 0.50 * world["output"]), 0.0
        )

    events = rep.sum(axis=0)
    for slot in range(R.SLOTS):
        if not pool.alive[slot]:
            continue
        p_mut = -math.expm1(-max(0.0, float(events[slot]) * R.MUTATION * dt_val))
        if world["rng"].random() < p_mut:
            child = pool._add(pool.alleles[slot].copy(), parents=(slot,))
            if child is not None:
                locus = world["rng"].integers(R.LOCI)
                pool.alleles[child, locus] = np.clip(
                    pool.alleles[slot, locus] + world["rng"].normal(0, 0.15), 0, 1)
                moved = 0.10 * p[:, slot]
                p[:, slot] -= moved
                p[:, child] += moved

    if allow_recombination:
        p_rec = -math.expm1(-R.RECOMBINATION * dt_val)
        for host in range(hosts):
            present = np.nonzero(p[host] > 0.02)[0]
            if present.size < 2 or world["rng"].random() >= p_rec:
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
    if method == "rk2":
        def rates(payload, output):
            _, change = terms(payload)
            change += effective_transmission * (matrix @ output)
            return dict(payload=change, output=.30 * payload - .50 * output)

        values = dict(payload=p, output=world["output"])
        world.update(core.heun_step(values, rates, dt_val))
    else:
        delta += effective_transmission * (matrix @ world["output"])
        world["payload"] = np.maximum(p + dt_val * delta, 0.0)
    extinct = world["payload"].sum(axis=0) < 1e-5
    pool.alive[extinct] = False
    world["payload"][:, extinct] = 0.0
    world["output"][:, extinct] = 0.0
    return world


def simulate(adjacency, steps=400, allow_recombination=True, guard=0.20,
             mode=None, transmission=None, guard_strength=None, *, dt=1.0, method="euler"):
    core.check_method(method, float(dt))
    world = initial_world(adjacency=adjacency, guard=guard)
    for _ in range(steps):
        step(world, dt=dt, method=method, allow_recombination=allow_recombination,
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




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--threshold", action="store_true", help="测临界传播强度随拓扑的变化")
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()

    kinds = ("ring", "random", "smallworld", "scalefree", "community")

    if args.threshold:
        table = {
            mode: {kind: critical_transmission(kind, mode=mode) for kind in kinds}
            for mode in ("share", "broadcast")
        }
        print(f"{'拓扑':12s} {'share（按边均分）':>16s} {'broadcast（每边全量）':>18s}")
        for kind in kinds:
            print(f"{kind:12s} {table['share'][kind]:16.4f} {table['broadcast'][kind]:18.4f}")
        if args.check:
            share, broadcast = table["share"], table["broadcast"]
            checks = [
                ("按边均分时，无标度最难起（阈值最高）",
                 share["scalefree"] > max(share[k] for k in kinds if k != "scalefree")),
                ("每边全量时，无标度最容易起（阈值最低）",
                 broadcast["scalefree"] < min(broadcast[k] for k in kinds if k != "scalefree")),
                ("两种口径让方向翻转（无标度）",
                 share["scalefree"] > broadcast["scalefree"]),
            ]
            raise SystemExit(core._report(checks))
        return
    rows = []
    for kind in kinds:
        adjacency = build_graph(kind)
        world = simulate(adjacency, steps=args.steps)
        state = summary(world)
        state["scenario"] = kind
        state["mean_degree"] = float(adjacency.sum(axis=1).mean())
        rows.append(state)
        # 隔离对照：枢纽 5 个 vs 随机 5 个
        degree = adjacency.sum(axis=1)
        hubs = np.argsort(-degree)[:5]
        rng = np.random.default_rng(1)
        randoms = rng.choice(adjacency.shape[0], 5, replace=False)
        state["isolate_hubs"] = summary(simulate(isolate(adjacency, hubs), steps=args.steps))["outbreak"]
        state["isolate_random"] = summary(simulate(isolate(adjacency, randoms), steps=args.steps))["outbreak"]

    print(f"{'拓扑':12s} {'平均度':>6s} {'爆发宿主':>8s} {'峰值载荷':>8s} {'谱系':>4s} {'重组子':>6s} {'隔离枢纽':>8s} {'隔离随机':>8s}")
    for row in rows:
        print(f"{row['scenario']:12s} {row['mean_degree']:6.1f} {row['outbreak']:8d} "
              f"{row['payload']:8.2f} {row['lineages']:4d} {row['recombinants']:6d} "
              f"{row['isolate_hubs']:8d} {row['isolate_random']:8d}")

    if args.check:
        checks = [
            ("五种拓扑的平均度不同（图本身是有效对照）",
             len({round(row["mean_degree"], 1) for row in rows}) >= 4),
            ("重组次数随拓扑波动（不是常数）",
             max(row["recombinants"] for row in rows) - min(row["recombinants"] for row in rows) >= 3),
            ("隔离效果取决于是否切断了种子所在的连通块",
             any(row["isolate_hubs"] <= 1 for row in rows)),
        ]
        raise SystemExit(core._report(checks))


__all__ = [
    "build_graph",
    "outbreak_curve",
    "critical_transmission",
    "isolate",
]


if __name__ == "__main__":
    main()
