"""Public, fully generated paired state-tracking audit on CPU."""
import argparse
import json
from pathlib import Path
import platform
import sys

import torch
from studies.T30 import prospective as gen


def panel():
    """A prefix of a single deterministic stream, with no outcome filtering."""
    rows = [m for block in range(4) for m in gen.generate(f"open-v1-{block}")][:125]
    gen.require(len({m["auto_fp"] for m in rows}) == len(rows) == 125, "duplicate automaton")
    return rows


def run(m, kind, name):
    """Compute the next state from predicted history. The oracle only scores it."""
    dtype = getattr(torch, name)
    states, inv, _ = gen.truth(m)
    h = torch.full((m["L"] + 1, m["S"]), -1., dtype=dtype)
    h[0, m["s0"]] = 1.
    steps = []
    for i in range(1, m["L"] + 1):
        history = h[:i]
        bias = torch.full((i,), 2 - m["gamma"], dtype=dtype)
        bias[-1] = 0
        logits = 0.5 * torch.mv(history, history[-1]) + bias
        weights = torch.softmax(logits, dim=0)
        pooled = torch.mv(history.T, weights)
        update, mid = gen.update(pooled, kind, m["rho"])
        h[i] = update[inv[i - 1]]
        trace = dict(logits=logits, weights=weights, pooled=pooled, **mid, h_t=h[i])
        gen.require(all(x.dtype == dtype for x in trace.values()), "unexpected dtype promotion")
        failure = gen.failure(trace, states[i])
        steps.append(dict(index=i, target=states[i], reason=failure,
                          prediction=None if failure and failure != "wrong_state" else int(h[i].argmax())))
    return dict(ok=all(step["reason"] is None for step in steps), steps=steps)


def cells(pairs):
    counts = dict(both_correct=0, lost=0, recovered=0, both_failed=0)
    for reference, other in pairs:
        if reference:
            counts["both_correct" if other else "lost"] += 1
        else:
            counts["recovered" if other else "both_failed"] += 1
    return {**counts, "total": sum(counts.values()),
            "gross_flips": counts["recovered"] + counts["lost"],
            "net_correct_change": counts["recovered"] - counts["lost"]}


def audit(out, limit=125):
    gen.require(1 <= limit <= 125, "limit out of range")
    machines = panel()[:limit]
    runtime = dict(torch=str(torch.__version__), python=sys.version.split()[0],
                   machine=platform.machine(), system=platform.system(), threads=torch.get_num_threads(),
                   script=gen.sha(Path(__file__).read_bytes()), generator=gen.sha(gen.SCRIPT.read_bytes()))
    manifest = dict(runtime=runtime, machines=machines)
    path = out / "manifest.json"
    if path.exists():
        gen.require(path.read_bytes() == gen.encode(manifest), "use a new output directory")
    else:
        gen.atomic(path, gen.encode(manifest))
    summary = {}
    for kind in ("C", "E"):
        runs = []
        for j, m in enumerate(machines):
            record = {}
            for dtype in gen.BITS:
                dest = out / f"{j:03d}" / kind / (dtype + ".json")
                binding = dict(runtime=runtime, fingerprint=m["fp"], kind=kind, dtype=dtype)
                saved = gen.checkpoint(dest, binding, lambda: run(m, kind, dtype))
                record[dtype] = saved["ok"]
            runs.append(record)
        summary[kind] = {k: cells((r["float64"], r[k]) for r in runs) for k in gen.BITS if k != "float64"}
    gen.atomic(out / "summary.json", gen.encode(summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=125)
    opts = parser.parse_args()
    print(json.dumps(audit(opts.out, opts.limit), indent=2))
