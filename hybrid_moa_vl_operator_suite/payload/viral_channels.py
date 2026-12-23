#!/usr/bin/env python3
"""投递语义 → 阈值：把"真实通道"翻译成两个可测的量。

上一层的结论是"阈值方向由投递语义决定"。这一层把投递语义写成可测参数：

    fan-out      一条消息平均发给多少人（1 = 私信，8 = 群聊，N = 广播）
    per-recipient  每个接收者拿到全量（broadcast）还是 1/fan-out（share）
    success      单次投递让接收方"开始复制"的概率（这是可测的：注入成功率）

于是问题变成一句可回答的话：
    **一个 fan-out 为 k 的通道，注入成功率要多少，载荷才起得来？**

要验证的 4 件事：

    ① 全量投递比份额投递更容易起；
    ② 同口径下扇出越大越容易起；
    ③ 广播需要最低成功率；
    ④ 信息流比群聊更容易起。

    python3 viral_channels.py            # 通道 × 阈值
    python3 viral_channels.py --check
"""

from __future__ import annotations

import argparse

import numpy as np

if __package__:
    from . import payload_core as core
    from . import viral_spatial as S
else:
    import payload_core as core
    import viral_spatial as S

HOSTS = S.HOSTS          # 与空间层同一套宿主数，直接复用它的模拟器


def channel_graph(kind, hosts=HOSTS, fanout=4, seed=0):
    """通道翻译成图：私信=环形 1 邻、群聊=环形 fanout/2 邻、信息流=Zipf、广播=全连。"""
    if kind == "dm":
        return core.ring(hosts, 1)
    if kind in ("group", "group_full"):
        return core.ring(hosts, max(1, fanout // 2))
    if kind == "feed":
        return core.feed(hosts, seed=seed)
    if kind == "broadcast":
        return core.complete(hosts)
    raise ValueError(kind)


def critical_success(adjacency, mode, low=0.002, high=0.30, steps=160, target=0.2,
                     guard_strength=None):
    """二分：单次投递的成功率要多少，才能让 target 比例的宿主被点亮。"""
    def outbreak(rate):
        world = S.simulate(adjacency, steps=steps, mode=mode, transmission=rate,
                           guard_strength=guard_strength)
        return (world["payload"].sum(axis=1) > 0.02).sum() / adjacency.shape[0]
    return core.bisect(outbreak, low, high, target)




__all__ = [
    "channel_graph",
    "critical_success",
]
