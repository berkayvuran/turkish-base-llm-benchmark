"""Aggregate results/<model>/<task>.jsonl into results/summary.md and results/summary.json.

Per task: mean score, 95% bootstrap CI, random baseline. Per comparator: paired bootstrap
difference vs the reference model on the shared item ids (same items for every model by construction).
"""
import glob, json, os, random, sys, collections

TOPICS = [
    ("Reading comprehension (TR)", ["belebele_tr", "xquad_tr"]),
    ("Grammar / acceptability (TR)", ["turblimp"]),
    ("Turkey-specific knowledge (TR)", ["turkishmmlu_history", "turkishmmlu_geography", "turkishmmlu_religion_and_ethics", "turkishmmlu_turkish_language_and_literature"]),
    ("Math word problems (TR)", ["gsm8k_tr"]),
    ("Translation EN->TR", ["translation_en_tr"]),
]
METRIC = {"belebele_tr": "acc", "xquad_tr": "F1", "turblimp": "acc", "gsm8k_tr": "exact", "translation_en_tr": "chrF++"}
BASELINE = {"belebele_tr": 0.25, "turblimp": 0.5}
for t in TOPICS[2][1]: BASELINE[t] = 0.2
B = 2000

def load(root):
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(d): continue
        m = os.path.basename(d); out[m] = {}
        for fn in glob.glob(os.path.join(d, "*.jsonl")):
            task = os.path.basename(fn)[:-6]
            rows = [json.loads(l) for l in open(fn) if l.strip()]
            out[m][task] = {r["id"]: float(r["score"]) for r in rows}
    return out

def mean(xs): return sum(xs) / len(xs) if xs else float("nan")

def boot_ci(xs, rng):
    n = len(xs); ms = []
    for _ in range(B):
        ms.append(mean([xs[rng.randrange(n)] for _ in range(n)]))
    ms.sort(); return ms[int(0.025 * B)], ms[int(0.975 * B)]

def paired(a, b, rng):
    """a, b: dict id->score. Returns mean diff (a-b), CI, and two-sided bootstrap p."""
    ids = sorted(set(a) & set(b)); d = [a[i] - b[i] for i in ids]
    if not d: return None
    ms = []
    n = len(d)
    for _ in range(B):
        ms.append(mean([d[rng.randrange(n)] for _ in range(n)]))
    ms.sort(); lo, hi = ms[int(0.025 * B)], ms[int(0.975 * B)]
    p = 2 * min(sum(1 for x in ms if x <= 0), sum(1 for x in ms if x >= 0)) / B
    return {"n": n, "diff": mean(d), "lo": lo, "hi": hi, "p": min(1.0, p)}

def main(root="results", ref="Bilge-9B-base (4-bit)"):
    rng = random.Random(1)
    data = load(root)
    models = list(data)
    summary = {}
    lines = ["# Results", "", f"Reference model: **{ref}**. Scores are means over the same fixed items for every model; brackets are 95% bootstrap confidence intervals; Δ is the paired difference vs the reference with its 95% CI (negative = reference scored higher). Random-guess baseline where it exists.", ""]
    for topic, tasks in TOPICS:
        lines += [f"## {topic}", ""]
        for t in tasks:
            if not any(t in data[m] for m in models): continue
            lines += [f"### {t} ({METRIC.get(t, 'acc')}, n={len(next(data[m][t] for m in models if t in data[m]))}, random baseline {BASELINE.get(t, 'n/a')})", "", "| model | score | 95% CI | Δ vs reference | 95% CI of Δ | p |", "|---|---|---|---|---|---|"]
            for m in models:
                if t not in data[m]: continue
                xs = list(data[m][t].values()); mu = mean(xs); lo, hi = boot_ci(xs, rng)
                summary.setdefault(m, {})[t] = {"score": mu, "ci": [lo, hi], "n": len(xs)}
                if m == ref or ref not in data or t not in data[ref]:
                    lines.append(f"| {m} | {mu:.3f} | [{lo:.3f}, {hi:.3f}] | | | |")
                else:
                    pr = paired(data[m][t], data[ref][t], rng)
                    summary[m][t]["vs_ref"] = pr
                    lines.append(f"| {m} | {mu:.3f} | [{lo:.3f}, {hi:.3f}] | {pr['diff']:+.3f} | [{pr['lo']:+.3f}, {pr['hi']:+.3f}] | {pr['p']:.3f} |")
            lines.append("")
    # topic averages
    lines += ["## Topic averages (unweighted mean of the tasks in each topic)", "", "| model | " + " | ".join(t for t, _ in TOPICS) + " |", "|---|" + "---|" * len(TOPICS)]
    for m in models:
        cells = []
        for topic, tasks in TOPICS:
            vals = [summary[m][t]["score"] for t in tasks if t in summary.get(m, {})]
            cells.append(f"{mean(vals):.3f}" if vals else "-")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    # turblimp per phenomenon
    lines += ["", "## TurBLiMP by phenomenon (accuracy)", ""]
    per = {}
    for m in models:
        fn = os.path.join(root, m, "turblimp.jsonl")
        if not os.path.exists(fn): continue
        agg = collections.defaultdict(list)
        for l in open(fn):
            r = json.loads(l); agg[r["phenomenon"]].append(r["score"])
        per[m] = {k: mean(v) for k, v in agg.items()}
    if per:
        phs = sorted({k for v in per.values() for k in v})
        lines += ["| phenomenon | " + " | ".join(per) + " |", "|---|" + "---|" * len(per)]
        for ph in phs:
            lines.append(f"| {ph} | " + " | ".join(f"{per[m].get(ph, float('nan')):.2f}" for m in per) + " |")
    os.makedirs(root, exist_ok=True)
    open(os.path.join(root, "summary.md"), "w").write("\n".join(lines) + "\n")
    json.dump(summary, open(os.path.join(root, "summary.json"), "w"), indent=2)
    print("\n".join(lines))

if __name__ == "__main__":
    main(*sys.argv[1:])
