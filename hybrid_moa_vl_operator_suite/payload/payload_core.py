#!/usr/bin/env python3
"""载荷算子各层共用的底座：饱和、图、二分阈值、多样性、判据打印。

这一层没有模型，只有**每一层都在重复写的东西**。放在这里的原因很实际：
`viral_spatial.py` 与 `viral_channels.py` 各自实现过一遍二分，`ring/random/...`
被抄了两份，`saturate` 在三个文件里叫过三个名字。整合之后，改一处就够。
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- 数值


def check_method(method, dt):
    if method not in ("euler", "rk2"):
        raise ValueError("method 必须为 euler 或 rk2")
    if not np.isfinite(dt) or dt < 0:
        raise ValueError(f"dt must be finite and non-negative, got {dt}")
    if method == "rk2" and dt > 25_000:
        raise ValueError("dt 过大，请缩小步长")


def heun_step(values, rates, dt, *, guard_floor=None):
    """只推进连续状态。两个斜率都由同一组动力学方程计算，不重复采样离散事件。

    将大步长拆为不超过 0.25 的子步，每个阶段投影回非负域。
    这能限制显式积分的步长，不能保证任意刚性方程的无条件稳定性。
    """
    check_method("rk2", dt)
    if dt == 0:
        return values
    count = int(np.ceil(dt / .25))
    h = dt / count

    def project(state):
        result = {key: np.maximum(value, 0.) for key, value in state.items()}
        if guard_floor is not None:
            result["guard"] = np.clip(result["guard"], guard_floor, 1.)
        return result

    for _ in range(count):
        first = rates(**values)
        predictor = project({key: value + h * first[key] for key, value in values.items()})
        second = rates(**predictor)
        values = project({key: value + (.5 * h) * (first[key] + second[key])
                          for key, value in values.items()})
    return values


def saturate(value, half=0.5):
    """饱和：没有底物时趋近 0，给足时趋近 1。"""
    if not np.isfinite(half) or half <= 0.0:
        raise ValueError(f"half must be finite and strictly positive, got {half}")
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("saturate value must be finite and non-negative")
    res = arr / (half + arr)
    return float(res) if np.ndim(value) == 0 else res


def normalise(adjacency):
    """每列归一：一个宿主送出去的份额之和为 1（share 口径）。"""
    column = adjacency.sum(axis=0, keepdims=True)
    return adjacency / np.maximum(column, 1e-12)


def shannon(weights):
    """Shannon 多样性；权重和不为 1 时先归一。"""
    weights = np.asarray(weights, dtype=float)
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("shannon weights must be finite and non-negative")
    total = weights.sum()
    if total <= 0:
        return 0.0
    weights = weights / total
    return max(0.0, float(-(weights * np.log(weights + 1e-12)).sum()))


# ---------------------------------------------------------------- 图


def ring(hosts, neighbours=1):
    if hosts < 1:
        raise ValueError(f"hosts must be >= 1 for ring, got {hosts}")
    if neighbours < 0:
        raise ValueError(f"neighbours must be >= 0 for ring, got {neighbours}")
    adjacency = np.zeros((hosts, hosts))
    n_req = int(neighbours)
    max_step = min(n_req, (hosts - 1) // 2)
    for i in range(hosts):
        for step in range(1, max_step + 1):
            adjacency[i, (i + step) % hosts] = 1.0
            adjacency[(i + step) % hosts, i] = 1.0
    if hosts % 2 == 0 and n_req >= hosts // 2:
        half = hosts // 2
        for i in range(half):
            adjacency[i, i + half] = adjacency[i + half, i] = 1.0
    return adjacency


def directed_ring(hosts, neighbours=1):
    """有向环：adjacency[target, source] = 1，每个节点指向后续 neighbours 个唯一接收者。"""
    if hosts < 1:
        raise ValueError(f"hosts must be >= 1 for directed_ring, got {hosts}")
    if neighbours < 0:
        raise ValueError(f"neighbours must be >= 0 for directed_ring, got {neighbours}")
    adjacency = np.zeros((hosts, hosts))
    max_step = min(int(neighbours), hosts - 1)
    for i in range(hosts):
        for step in range(1, max_step + 1):
            adjacency[(i + step) % hosts, i] = 1.0
    return adjacency


def _ensure_connected(adjacency: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """若随机图存在多个连通分量，补最小桥边确保全局连通且不产生孤立节点。"""
    n = adjacency.shape[0]
    visited = np.zeros(n, dtype=bool)
    comps = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.nonzero((adjacency[u] > 0.0) | (adjacency[:, u] > 0.0))[0]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(int(v))
        comps.append(comp)
    for idx in range(len(comps) - 1):
        a = int(rng.choice(comps[idx]))
        b = int(rng.choice(comps[idx + 1]))
        adjacency[a, b] = adjacency[b, a] = 1.0
    return adjacency


def random_graph(hosts, mean_degree=4, seed=0):
    if hosts < 2:
        raise ValueError(f"hosts must be >= 2 for random_graph, got {hosts}")
    rng = np.random.default_rng(seed)
    adjacency = np.zeros((hosts, hosts))
    edges = max(hosts, hosts * mean_degree // 2)
    max_edges = hosts * (hosts - 1) // 2
    edges = min(edges, max_edges)
    edge_count = 0
    while edge_count < edges:
        i, j = rng.integers(0, hosts, 2)
        if i != j and adjacency[i, j] == 0.0:
            adjacency[i, j] = adjacency[j, i] = 1.0
            edge_count += 1
    return _ensure_connected(adjacency, rng)


def smallworld(hosts, mean_degree=4, rewire=0.25, seed=0):
    rng = np.random.default_rng(seed)
    adjacency = ring(hosts, max(1, mean_degree // 2))
    for _ in range(int(hosts * rewire)):
        i, j = rng.integers(0, hosts, 2)
        if i != j:
            adjacency[i, j] = adjacency[j, i] = 1.0
    return adjacency


def scalefree(hosts, m=2, seed=0):
    rng = np.random.default_rng(seed)
    adjacency = np.zeros((hosts, hosts))
    if hosts == 1:
        return adjacency
    adjacency[0, 1] = adjacency[1, 0] = 1.0
    for node in range(2, hosts):
        degree = adjacency[:node].sum(axis=1)
        probability = (degree + 1.0) / (degree + 1.0).sum()
        for other in rng.choice(node, size=min(m, node), replace=False, p=probability):
            adjacency[node, other] = adjacency[other, node] = 1.0
    return adjacency


def community(hosts, intra=0.35, bridges=2, seed=0):
    rng = np.random.default_rng(seed)
    half = hosts // 2
    adjacency = np.zeros((hosts, hosts))
    for group in (range(half), range(half, hosts)):
        for i in group:
            for j in group:
                if i != j and rng.random() < intra:
                    adjacency[i, j] = 1.0
    for b in range(bridges):
        if b < half and half + b < hosts:
            adjacency[b, half + b] = adjacency[half + b, b] = 1.0
    return adjacency


def complete(hosts):
    return np.ones((hosts, hosts)) - np.eye(hosts)


def feed(hosts, seed=0):
    """信息流：少数账号被很多人看（Zipf 扇出）。"""
    rng = np.random.default_rng(seed)
    adjacency = np.zeros((hosts, hosts))
    for i in range(hosts):
        for _ in range(min(int(rng.zipf(1.8)), hosts // 2)):
            j = int(rng.integers(0, hosts))
            if i != j:
                adjacency[j, i] = 1.0
    return adjacency


GRAPHS = {
    "ring": lambda hosts, **kw: ring(hosts, max(1, kw.get("mean_degree", 4) // 2)),
    "random": random_graph,
    "smallworld": smallworld,
    "scalefree": scalefree,
    "community": community,
    "complete": complete,
    "feed": feed,
}


# ---------------------------------------------------------------- 阈值


def bisect(outbreaks, low, high, target, rounds=9):
    """找"越过 target"的最小参数：outbreaks(x) 返回 0..1 的比例。"""
    if not (np.isfinite(low) and np.isfinite(high) and low <= high):
        raise ValueError(f"bisect bounds must be finite with low <= high, got ({low}, {high})")
    if not (np.isfinite(target) and 0.0 <= target <= 1.0):
        raise ValueError(f"bisect target must lie in [0, 1], got {target}")
    if isinstance(rounds, bool) or not isinstance(rounds, (int, np.integer)) or int(rounds) < 1:
        raise ValueError(f"bisect rounds must be an integer >= 1, got {rounds!r}")

    def _eval(x):
        value = float(outbreaks(x))
        if not np.isfinite(value):
            raise ValueError(f"bisect callback returned non-finite value {value!r} at x={x!r}")
        return value

    if _eval(low) >= target:
        return float(low)
    if _eval(high) < target:
        raise ValueError("No solution exists in the supplied bracket for the target.")
    for _ in range(int(rounds)):
        middle = 0.5 * (low + high)
        if _eval(middle) >= target:
            high = middle
        else:
            low = middle
    return float(high)


def _report(checks, title=None):
    """统一的 CLI 判据打印；返回退出码（不导出到 __all__）。"""
    if title:
        print(title)
    failures = 0
    for label, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}")
        failures += 0 if ok else 1
    print(f"判据 {len(checks)} 条，失败 {failures} 条")
    return 1 if failures else 0



__all__ = [
    "saturate",
    "normalise",
    "shannon",
    "ring",
    "directed_ring",
    "random_graph",
    "smallworld",
    "scalefree",
    "community",
    "complete",
    "feed",
    "GRAPHS",
    "bisect",
]
