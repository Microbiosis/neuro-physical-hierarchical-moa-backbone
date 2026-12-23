"""Shared criteria reporting helper relocated from payload_core.py."""

from __future__ import annotations


def report(checks, title=None):
    """统一的判据打印；返回退出码。"""
    if title:
        print(title)
    failures = 0
    for label, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}")
        failures += 0 if ok else 1
    print(f"判据 {len(checks)} 条，失败 {failures} 条")
    return 1 if failures else 0
