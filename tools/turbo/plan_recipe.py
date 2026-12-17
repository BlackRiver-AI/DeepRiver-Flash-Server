#!/usr/bin/env python3
"""Three-signal precision planner for DeepRiver-V4.1-Flash-Turbo.

Inputs:
  * measure JSON from `brquant measure`: native-weight reconstruction error
    per layer/projection/candidate type against the lossless MXFP4 reference.
  * activation-frequency JSON from `trace_histogram.py`: routed uses per
    layer/expert on representative calibration workloads.
  * kernel-cost JSON: measured decode/verify bandwidths on gfx1151 per type.

Objective: choose one (gate_up, down) precision pair per layer (the grain the
DeepRiver engine supports), keeping all 384 experts, to minimise activation-
weighted numerical error under an expert-byte budget that keeps the set
mostly resident in the Strix Halo expert cache, while accounting for kernel
bandwidth cost. Emits plan.json and a human-readable report.
"""
from __future__ import annotations

import argparse
import json
import math
import os

# GGUF bytes per 256 values (all candidate formats use QK_K=256 blocks).
B256 = {
    "IQ1_S": 50,
    "IQ1_M": 56,
    "IQ2_XXS": 66,
    "IQ2_XS": 74,
    "IQ2_S": 82,
    "IQ3_XXS": 98,
    "MXFP4": 136,
}
ORDER = ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "MXFP4"]
GATE_UP = ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "MXFP4"]
DOWN = ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "MXFP4"]
LAYERS = 40
EXPERTS = 384
DIM = 5120
FF = 2304
TENSOR_VALUES = DIM * FF
PER_EXPERT_BLOCK256 = TENSOR_VALUES // 256  # 46080
GIB = 1024 ** 3


def expert_bytes(t: str, projection: str) -> int:
    """Bytes of one expert's projection tensor (gate or up or down)."""
    return B256[t] * PER_EXPERT_BLOCK256


def layer_expert_bytes(gu: str, dn: str) -> int:
    return EXPERTS * (2 * expert_bytes(gu, "gate_up") + expert_bytes(dn, "down"))


def unit_bytes(t: str, unit: str) -> int:
    """Bytes for one layer's gate_up pair (two tensors) or down tensor."""
    return EXPERTS * (2 if unit == "gate_up" else 1) * expert_bytes(t, unit)


def load_measure(path: str):
    doc = json.load(open(path, encoding="utf-8"))
    n = doc.get("experts_sampled", 1)
    idx = [int(s * (EXPERTS - 1) / max(1, n - 1)) for s in range(n)]
    out = {}
    for r in doc["results"]:
        out[(r["layer"], r["projection"], r["type"])] = r
    return doc, out, idx


def weighted_error(rec, counts_layer, idx):
    per = rec.get("per_expert") or []
    if not per or not counts_layer:
        return float(rec["rel_rmse"])
    wsum = 0.0
    esum = 0.0
    for k, e in enumerate(idx):
        if k >= len(per):
            break
        w = max(1.0, float(counts_layer[e])) if counts_layer[e] > 0 else 1.0
        wsum += w
        esum += w * (per[k] ** 2)
    return math.sqrt(esum / wsum) if wsum > 0 else float(rec["rel_rmse"])


def simulate_cache(plan, counts, cache_gib, ssd_gbps, kcost):
    """Estimate warm decode hit fraction, read MiB/token and latency for a plan.

    The cache is filled with experts in calibration-frequency order (the
    DS41_EXPERT_HISTOGRAM sidecar), then each calibration route contributes
    its expert's per-token bytes if it did not fit.
    """
    cache_bytes = cache_gib * GIB
    # One expert's three projections (gate + up + down), not the whole layer.
    per_expert = [layer_expert_bytes(p["gate_up"], p["down"]) // EXPERTS
                  for p in plan]
    expert_size = [[per_expert[l] for _ in range(EXPERTS)] for l in range(LAYERS)]
    ranked = []
    total_uses = 0
    for l in range(LAYERS):
        for e in range(EXPERTS):
            c = int(counts[l][e])
            if c:
                ranked.append((c, l, e))
                total_uses += c
    ranked.sort(key=lambda x: (-x[0], x[1], x[2]))
    used = 0
    cached = [[False] * EXPERTS for _ in range(LAYERS)]
    n_cached = 0
    for c, l, e in ranked:
        b = expert_size[l][e]
        if used + b <= cache_bytes:
            cached[l][e] = True
            used += b
            n_cached += 1
    hits = 0.0
    read_bytes = 0.0
    for l in range(LAYERS):
        for e in range(EXPERTS):
            c = int(counts[l][e])
            if not c:
                continue
            if cached[l][e]:
                hits += c
            else:
                # Each use reads an expert's three projections once per token.
                read_bytes += c * expert_size[l][e]
    hit_frac = hits / total_uses if total_uses else 0.0
    # Average active expert bytes per token (6 routes, all layers).
    active_bytes = sum(6 * per_expert[l] for l in range(LAYERS))
    read_per_token = read_bytes / total_uses if total_uses else 0.0
    # Compute time for resident weights using measured decode bandwidths.
    t_compute = 0.0
    for l in range(LAYERS):
        gu, dn = plan[l]["gate_up"], plan[l]["down"]
        bg = kcost[gu]["decode_gbps"] * 1e9
        bd = kcost[dn]["decode_gbps"] * 1e9
        t_compute += 6 * (2 * expert_bytes(gu, "gate_up") / bg +
                          expert_bytes(dn, "down") / bd)
    t_io = read_per_token / (ssd_gbps * 1e9)
    # Host reads overlap partially with compute; report the serial estimate and
    # a best-case max() estimate.
    est_tps_serial = 1.0 / (t_compute + t_io) if (t_compute + t_io) else 0.0
    est_tps_overlap = 1.0 / max(t_compute, t_io) if max(t_compute, t_io) else 0.0
    return {
        "hit_fraction": hit_frac,
        "read_mib_per_token": read_per_token / (1 << 20),
        "active_mib_per_token": active_bytes / (1 << 20),
        "compute_ms_per_token": t_compute * 1e3,
        "io_ms_per_token": t_io * 1e3,
        "est_tps_serial": est_tps_serial,
        "est_tps_overlap": est_tps_overlap,
        "experts_cached": n_cached,
    }


def build_unit_table(measure, counts, kcost, gate_up_options=None,
                     down_options=None):
    """Per-layer/projection error table from measured layers.

    Stage-1 calibration measures representative layers for every candidate;
    if a layer was not measured directly, its type error is the average of the
    measured layers for that projection (the representative-layer search
    established the type ordering, which the measurements show is nearly
    constant across depth)."""
    # Average error per (projection-part, type) across measured layers.
    sums = {}
    for key, rec in measure.items():
        if key == "__idx":
            continue
        l, proj, t = key
        sums.setdefault((proj, t), []).append(float(rec["rel_rmse"]))
    type_avg = {k: sum(v) / len(v) for k, v in sums.items() if v}
    gate_up_options = gate_up_options or GATE_UP
    down_options = down_options or DOWN
    table = {}
    for l in range(LAYERS):
        c_layer = counts[l] if counts else [0] * EXPERTS
        for unit, options in (("gate_up", gate_up_options), ("down", down_options)):
            errs = {}
            for t in options:
                if unit == "gate_up":
                    rg = measure.get((l, "gate", t))
                    ru = measure.get((l, "up", t))
                    eg = (weighted_error(rg, c_layer, measure["__idx"])
                          if rg else type_avg.get(("gate", t)))
                    eu = (weighted_error(ru, c_layer, measure["__idx"])
                          if ru else type_avg.get(("up", t)))
                    if eg is None or eu is None:
                        continue
                    errs[t] = math.sqrt(0.5 * (eg * eg + eu * eu))
                else:
                    rd = measure.get((l, "down", t))
                    e = (weighted_error(rd, c_layer, measure["__idx"])
                         if rd else type_avg.get(("down", t)))
                    if e is None:
                        continue
                    errs[t] = e
            if not errs:
                raise SystemExit(f"no measurements for layer {l} {unit}")
            table[(l, unit)] = errs
    return table


def optimize(table, kcost, budget_bytes, layer_weight=None, speed_weight=0.12):
    if layer_weight is None:
        layer_weight = [1.0] * LAYERS
    # Start at the smallest supported type per unit.
    cur = {}
    for key, errs in table.items():
        cur[key] = min(errs, key=lambda t: expert_bytes(t, key[1]))
    cur_bytes = sum(unit_bytes(t, key[1]) for key, t in cur.items())
    if cur_bytes > budget_bytes:
        raise SystemExit(f"cheapest plan {cur_bytes/GIB:.1f} GiB exceeds budget")
    # Latency factor: bytes / decode_gbps relative to the fastest type.
    bw = {t: kcost[t]["decode_gbps"] for t in B256 if t in kcost}
    max_bw = max(bw.values())

    def speed_cost(t, unit):
        # Relative time cost per byte; lower is faster.
        return 1.0 / max(1e-6, bw[t] / max_bw)

    while True:
        best = None
        for key, errs in table.items():
            l, unit = key
            cur_t = cur[key]
            cur_err = errs[cur_t]
            cur_b = unit_bytes(cur_t, unit)
            cur_s = speed_cost(cur_t, unit)
            w = layer_weight[l]
            for t, err in errs.items():
                if t == cur_t:
                    continue
                b = unit_bytes(t, unit)
                db = b - cur_b
                if db <= 0:
                    continue
                if cur_bytes + db > budget_bytes:
                    continue
                gain = w * (cur_err * cur_err - err * err)
                if gain <= 0:
                    continue
                # Penalise slower kernels per extra byte.
                dcost = max(0.0, speed_cost(t, unit) - cur_s)
                denom = (db / GIB) * (1.0 + speed_weight * dcost)
                score = gain / denom if denom > 0 else 0.0
                if best is None or score > best[0]:
                    best = (score, key, t, db, gain)
        if best is None:
            break
        _, key, t, db, _ = best
        cur[key] = t
        cur_bytes += db
    plan = [{"layer": l, "gate_up": cur[(l, "gate_up")], "down": cur[(l, "down")]}
            for l in range(LAYERS)]
    return plan, cur_bytes


def uniform_plan(gu: str, dn: str):
    return [{"layer": l, "gate_up": gu, "down": dn} for l in range(LAYERS)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--kernel-cost", required=True)
    ap.add_argument("--budget-gib", type=float, default=112.0)
    ap.add_argument("--cache-gib", type=float, default=96.0)
    ap.add_argument("--ssd-gbps", type=float, default=3.2)
    ap.add_argument("--sensitivity", default="", help="JSON layer weights from hidden-state sensitivity probe")
    ap.add_argument("--zero-one-bit", action="store_true",
                    help="exclude 1-bit types (IQ1_S/IQ1_M); use IQ2+ only")
    ap.add_argument("--imatrix", default="",
                    help="activation imatrix JSON (reported; applied by brquant)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args(argv)

    mdoc, measure, idx = load_measure(args.measure)
    measure_doc = {"__idx": idx}
    measure_doc.update(measure)
    cdoc = json.load(open(args.calibration, encoding="utf-8"))
    counts = cdoc["counts"]
    kdoc = json.load(open(args.kernel_cost, encoding="utf-8"))
    kcost = kdoc["types"]

    gate_up_options = [t for t in GATE_UP
                       if not (args.zero_one_bit and t.startswith("IQ1"))]
    down_options = [t for t in DOWN
                    if not (args.zero_one_bit and t.startswith("IQ1"))]
    table = build_unit_table(measure_doc, counts, kcost,
                             gate_up_options, down_options)
    imatrix_stats = None
    if args.imatrix:
        imdoc = json.load(open(args.imatrix, encoding="utf-8"))
        def _row_stats(rows, key):
            out = []
            for l, row in enumerate(rows):
                vals = [max(0.0, float(v)) for v in row]
                mean = sum(vals) / len(vals) if vals else 0.0
                if not vals or mean <= 0:
                    out.append({"layer": l, "mean": 0.0, "concentration": 1.0})
                    continue
                # RMS/mean captures how uneven activation importance is across
                # input columns; 1.0 is flat, >1 is peaked.
                rms = math.sqrt(sum(v * v for v in vals) / len(vals))
                out.append({"layer": l, "mean": mean,
                            "concentration": rms / mean,
                            "max_over_mean": max(vals) / mean})
            return out
        imatrix_stats = {
            "schema": imdoc.get("schema", ""),
            "layers": imdoc.get("layers", 0),
            "dim": imdoc.get("dim", 0),
            "ff": imdoc.get("ff", 0),
            "gate": _row_stats(imdoc.get("gate", []), "gate"),
            "down": _row_stats(imdoc.get("down", []), "down"),
        }
    layer_weight = [1.0] * LAYERS
    if args.sensitivity:
        sw = json.load(open(args.sensitivity, encoding="utf-8"))
        vals = sw.get("layers", sw)
        for l in range(LAYERS):
            if str(l) in vals:
                layer_weight[l] = max(1e-6, float(vals[str(l)]))
        # normalise to mean 1 so the weighted RMSE remains comparable
        mean = sum(layer_weight) / LAYERS
        layer_weight = [w / mean for w in layer_weight]

    def eval_plan(plan, label):
        b = sum(layer_expert_bytes(p["gate_up"], p["down"]) for p in plan)
        # Activation-weighted RMS error across all units.
        e2 = 0.0
        wsum = 0.0
        # Total use weight per layer (same for all layers on a complete trace).
        for p in plan:
            l = p["layer"]
            w = max(1.0, float(sum(counts[l]))) * layer_weight[l]
            eg = table[(l, "gate_up")][p["gate_up"]]
            ed = table[(l, "down")][p["down"]]
            e2 += w * 0.5 * (eg * eg + ed * ed)
            wsum += w
        err = math.sqrt(e2 / wsum) if wsum else 0.0
        cache = simulate_cache(plan, counts, args.cache_gib, args.ssd_gbps, kcost)
        return {"label": label, "experts_gib": b / GIB, "weighted_rel_rmse": err,
                **cache}

    plan, plan_bytes = optimize(table, kcost, args.budget_gib * GIB, layer_weight)

    report = {
        "schema": "deepriver-turbo-recipe-v1",
        "budget_gib": args.budget_gib,
        "cache_gib_assumed": args.cache_gib,
        "ssd_gbps_assumed": args.ssd_gbps,
        "chosen_bytes_gib": plan_bytes / GIB,
        "zero_one_bit": bool(args.zero_one_bit),
        "imatrix_path": args.imatrix or None,
        "signals": {
            "numerical": "activation-weighted native MXFP4 reconstruction RMSE (brquant measure)",
            "activation": "routed-expert frequencies from native DS41_EXPERT_TRACE calibration; optional per-column activation imatrix applied by brquant",
            "kernel_cost": "measured gfx1151 decode bandwidth per format (kernel-cost.json)",
        },
        "comparisons": [],
        "sweep": [],
        "layers": [],
    }
    if args.zero_one_bit:
        comparisons = [("IQ2_XXS", "IQ2_XXS"), ("IQ2_XXS", "IQ2_S"),
                       ("IQ2_XS", "IQ2_XS"), ("IQ2_XXS", "IQ3_XXS"),
                       ("MXFP4", "MXFP4")]
    else:
        comparisons = [("IQ1_S", "IQ1_S"), ("IQ1_M", "IQ1_M"),
                       ("IQ2_XXS", "IQ2_XXS"), ("IQ2_XXS", "IQ3_XXS"),
                       ("MXFP4", "MXFP4")]
    for gu, dn in comparisons:
        report["comparisons"].append(eval_plan(uniform_plan(gu, dn), f"uniform {gu}/{dn}"))
    report["comparisons"].append(eval_plan(plan, "chosen"))

    for b in [100, 105, 110, 115, 120, 125, 130, 132, 135, 138, 140, 145, 150, 160]:
        try:
            pl, pb = optimize(table, kcost, b * GIB, layer_weight)
            r = eval_plan(pl, f"budget {b} GiB")
            r["budget_gib"] = b
            report["sweep"].append(r)
        except SystemExit:
            pass

    for p in plan:
        l = p["layer"]
        gu, dn = p["gate_up"], p["down"]
        report["layers"].append({
            "layer": l, "gate_up": gu, "down": dn,
            "gate_up_err": table[(l, "gate_up")][gu],
            "down_err": table[(l, "down")][dn],
            "layer_gib": layer_expert_bytes(gu, dn) / GIB,
            "activation_total": int(sum(counts[l])),
        })

    if imatrix_stats is not None:
        report["imatrix_stats"] = imatrix_stats
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"schema": "deepriver-turbo-plan-v1",
                   "budget_gib": args.budget_gib,
                   "zero_one_bit": bool(args.zero_one_bit),
                   "imatrix": args.imatrix or None,
                   "layers": plan}, f, indent=2)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"{'recipe':24s} {'experts GiB':>11s} {'relRMSE':>9s} {'hits':>7s} "
          f"{'read MiB/tok':>13s} {'compute ms':>10s} {'est tok/s':>9s}")
    for r in report["comparisons"]:
        print(f"{r['label']:24s} {r['experts_gib']:11.2f} {r['weighted_rel_rmse']:9.5f} "
              f"{100*r['hit_fraction']:6.1f}% {r['read_mib_per_token']:13.1f} "
              f"{r['compute_ms_per_token']:10.2f} {r['est_tps_overlap']:9.1f}")
    print(f"plan: {args.out}  report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
