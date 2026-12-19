"""Execution drivers for ErrorProbe (batched, streaming, and sequential VEM)."""
from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

OnDone = Callable[[object, dict], None]


def _start(key, gen, on_done: OnDone):
    try:
        prompts = next(gen)
    except StopIteration as si:
        on_done(key, si.value)
        return None
    return prompts


def run_batched(programs: list[tuple[object, object]], backend, on_done: OnDone) -> None:
    """Lockstep batched execution for memory-off runs."""
    live: list[list] = []
    for key, gen in programs:
        prompts = _start(key, gen, on_done)
        if prompts is not None:
            live.append([key, gen, prompts])

    while live:
        flat: list[list[dict]] = []
        counts: list[int] = []
        for _key, _gen, prompts in live:
            flat.extend(prompts)
            counts.append(len(prompts))
        outputs = backend.generate(flat)

        pos = 0
        next_live: list[list] = []
        for (key, gen, _prompts), n in zip(live, counts):
            chunk = outputs[pos : pos + n]
            pos += n
            try:
                nxt = gen.send(chunk)
            except StopIteration as si:
                on_done(key, si.value)
            else:
                next_live.append([key, gen, nxt])
        live = next_live


def run_streaming(
    programs: list[tuple[object, object]],
    backend,
    on_done: OnDone,
    max_workers: int = 8,
) -> None:
    """Concurrent per-trajectory execution for API runs with memory off."""
    lock = threading.Lock()

    def _done(key, pred):
        with lock:
            on_done(key, pred)

    def drive(key, gen):
        try:
            prompts = _start(key, gen, _done)
            while prompts is not None:
                outputs = backend.generate(prompts)
                try:
                    prompts = gen.send(outputs)
                except StopIteration as si:
                    _done(key, si.value)
                    return
        except Exception as exc:  # noqa: BLE001
            print(f"  [stream] trajectory {key!r} failed: {exc!r} -- skipped (rerun to resume)")

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(drive, key, gen) for key, gen in programs]
        for f in futures:
            f.result()


def run_sequential(
    records: list[dict],
    make_program: Callable[[dict], object],
    backend,
    on_done: OnDone,
    *,
    progress: bool = True,
) -> None:
    """Sequential stream execution required by Algorithm 1 (Verified Episodic Memory).

    Each trajectory finishes completely and updates ``M_t`` before the next
    trajectory retrieves from ``M_t``. Within each trajectory, parallel prompts
    in a single round (e.g., tagger + dependency chunks, or multiple hypotheses)
    are still dispatched together in one ``backend.generate(prompts)`` call.
    """
    total = len(records)
    for idx, rec in enumerate(records, 1):
        gen = make_program(rec)
        try:
            prompts = _start(rec, gen, on_done)
            while prompts is not None:
                outputs = backend.generate(prompts)
                try:
                    prompts = gen.send(outputs)
                except StopIteration as si:
                    on_done(rec, si.value)
                    break
        except Exception as exc:  # noqa: BLE001
            print(f"  [seq {idx}/{total}] trajectory id={rec['id']!r} failed: {exc!r} -- skipped")
        if progress and (idx == 1 or idx % 10 == 0 or idx == total):
            print(f"  [seq {idx}/{total}] completed id={rec['id']}", flush=True)


class OutputWriter:
    """Per-trajectory JSON files under one method directory; resume by existence."""

    def __init__(self, method_dir: str | Path, overwrite: bool = False) -> None:
        self.dir = Path(method_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        if overwrite:
            for p in self.dir.glob("*.json"):
                p.unlink()
        for p in self.dir.glob("*.json.tmp"):
            p.unlink()

    def done_ids(self) -> set[str]:
        return {p.stem for p in self.dir.glob("*.json") if p.stem.isdigit()}

    def write(self, traj_id: str, doc: dict) -> None:
        tmp = self.dir / f"{traj_id}.json.tmp"
        tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.dir / f"{traj_id}.json")

    def write_run_config(self, config: dict) -> None:
        (self.dir / "_run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
