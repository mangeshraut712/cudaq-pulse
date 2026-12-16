# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe: time and profile the phases of test_measured_rounds' first test."""

import cProfile
import gc
import pstats
import sys
import time

import cudaq_pulse as pulse

sys.path.insert(0, ".")
from tests._handles import Q  # noqa: E402

rounds = int(sys.argv[1]) if len(sys.argv) > 1 else sys.getrecursionlimit() + 100
print("python", sys.version, "rounds", rounds, "gc", gc.get_threshold(), flush=True)
source = "def kernel(q):\n    line = get_drive_line(q)\n    probe = get_readout_line(q)\n"
source += "    sync(line, probe)\n    readout(probe, square(16, 0.05))\n" * rounds
scope = dict(vars(pulse))
exec(compile(source, f"<{rounds} readouts>", "exec"), scope)


def phase(name, fn):
    prof = cProfile.Profile()
    t = time.perf_counter()
    prof.enable()
    out = fn()
    prof.disable()
    print(f"PHASE {name}: {time.perf_counter() - t:.2f}s", flush=True)
    st = pstats.Stats(prof)
    st.sort_stats("tottime").print_stats(25)
    st.sort_stats("cumulative").print_stats(40)
    return out


k = phase("kernel", lambda: pulse.kernel(scope["kernel"]))
c = phase("compile", lambda: pulse.compile(k))
lowered = phase("lower", lambda: c.lower(Q[0]))
phase(
    "simulate",
    lambda: pulse.simulate(lowered, levels=2, dt_ns=0.5, shots_count=3, seed=3, branches="all"),
)
