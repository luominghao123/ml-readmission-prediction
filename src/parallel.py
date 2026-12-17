"""轻量并行工具。

本机沙箱禁止使用命名管道，因此 joblib 的 loky（多进程）与 MemmappingExecutor
都不可用；这里改用标准库的 `ThreadPoolExecutor`（线程共享内存，无需管道）。
numpy 的 C 循环会释放 GIL，实测在本项目的直方图建树任务上可获得约 1.6x 加速。
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, Sequence


def run_tasks(fn: Callable, tasks: Sequence, n_workers: int = 8, label: str = "",
              verbose: bool = True) -> list:
    """用线程池执行 fn(task)，返回结果列表（保持原顺序）。"""
    tasks = list(tasks)
    t0 = time.time()
    if n_workers <= 1 or len(tasks) <= 1:
        out = []
        for i, t in enumerate(tasks, 1):
            out.append(fn(t))
            if verbose and (i % max(1, len(tasks) // 10) == 0 or i == len(tasks)):
                print(f"    [{label}] {i}/{len(tasks)} 用时 {time.time() - t0:.0f}s",
                      flush=True)
        return out

    out: list = [None] * len(tasks)
    done = 0
    step = max(1, len(tasks) // 10)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(fn, t): i for i, t in enumerate(tasks)}
        from concurrent.futures import as_completed
        for fut in as_completed(futures):
            i = futures[fut]
            out[i] = fut.result()
            done += 1
            if verbose and (done % step == 0 or done == len(tasks)):
                print(f"    [{label}] {done}/{len(tasks)} 用时 {time.time() - t0:.0f}s",
                      flush=True)
    return out


def map_tasks(fn: Callable, items: Iterable, n_workers: int = 8, verbose: bool = True):
    return run_tasks(fn, list(items), n_workers=n_workers, verbose=verbose)
