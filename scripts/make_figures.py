"""Regenerate every README figure from committed artifacts (no API calls).

Usage:  uv run python scripts/make_figures.py
Writes docs/figures/fig{1..5}_*.png (fig5 only once artifacts/phase3/phase3_evaluation.json exists).

Static images have no hover or table view, so every plotted value is printed on the figure, and the README
repeats the numbers in tables.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "docs" / "figures"

# Reference palette (categorical slots 1-2, validated all-pairs in the dataviz reference), text inks, neutral.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"

GATES = [("llm_judge", "LLM judge"), ("combiner", "Learned combiner"), ("naive_jev", "Fast decision model (Jev)"),
         ("structured_v1", "Structured per-step matching")]


def style(ax, xlabel: str | None = None, ylabel: str | None = None) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def title(fig, text: str, sub: str) -> None:
    fig.text(0.01, 0.97, text, ha="left", va="top", fontsize=12, color=INK, weight="bold")
    fig.text(0.01, 0.90, sub, ha="left", va="top", fontsize=9, color=INK2)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"wrote docs/figures/{name}")


def legend(ax, **kw) -> None:
    lg = ax.legend(frameon=False, fontsize=9, labelcolor=INK, **kw)
    for h in lg.legend_handles:
        h.set_alpha(1)


# --------------------------------------------------------------------------- #
def fig1_shortcuts() -> None:
    d = json.loads((ART / "v0" / "baselines_shortcuts.json").read_text())
    itc = "insufficient_tool_capability"
    variants = [("original", "Original"), ("no_name", "Tool names removed"), ("hard", "Hard (CapGate)")]
    rules = [("named_tool_missing", '"Named tool is missing" rule', BLUE),
             ("tool_count", "Tool-count rule (< 3 tools)", ORANGE)]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    fig.subplots_adjust(top=0.78, left=0.08, right=0.98, bottom=0.12)
    w = 0.34
    for k, (rule, label, color) in enumerate(rules):
        for i, (v, _) in enumerate(variants):
            val = d[f"{v}/{rule}"][itc][2] * 100
            x = i + (k - 0.5) * (w + 0.02)
            ax.bar(x, max(val, 0.6), width=w, color=color, label=label if i == 0 else None, linewidth=0)
            ax.text(x, val + 2, f"{val:.0f}%", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(3), [v[1] for v in variants])
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    style(ax, ylabel="Paired accuracy, ITC pairs (n=34)")
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    legend(ax, loc="upper right")
    title(fig, "No-AI shortcut rules solve AgentAbstain's tool-capability category",
          "Both rules score 0% on the hard variant, where the abstain twin sees every tool except the missing one")
    save(fig, "fig1_shortcut_audit.png")


def test_acc() -> dict:
    return json.loads((ART / "test" / "test_evaluation.json").read_text())["accuracy"]


def fig2_gates() -> None:
    acc = test_acc()
    rows = GATES + [("shortcut_named_tool", '"Named tool missing" rule'), ("shortcut_tool_count", "Tool-count rule")]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    fig.subplots_adjust(top=0.80, left=0.33, right=0.97, bottom=0.13)
    for i, (key, _label) in enumerate(rows):
        a = acc[f"{key}|hard"]
        p = a["paired"] / a["n"] * 100
        lo, hi = a["ci"][0] * 100, a["ci"][1] * 100
        y = len(rows) - 1 - i
        color = BLUE if not key.startswith("shortcut") else NEUTRAL
        ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(p, y, "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.text(hi + 2 if hi > 0 else p + 2, y, f"{a['paired']}/{a['n']}  ({p:.0f}%)",
                va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows][::-1], color=INK)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    style(ax, xlabel="Paired accuracy, held-out test, hard variant (40 pairs); line = 95% bootstrap CI")
    title(fig, "Held-out test: LLM judge and combiner lead, structured is weakest",
          "Thresholds locked on 63 non-test pairs and preregistered before the test split was opened")
    save(fig, "fig2_gate_comparison.png")


def latencies() -> dict[str, float]:
    lat: dict[str, list[float]] = {}
    for name in ("test_predictions_jev.jsonl", "test_predictions_judge.jsonl"):
        for line in (ART / "test" / name).read_text().splitlines():
            r = json.loads(line)
            v = (r.get("details") or {}).get("latency_s", 0)
            if v > 0.01:
                lat.setdefault(r["method"], []).append(v)
    med = {k: sorted(v)[len(v) // 2] for k, v in lat.items()}
    return {"llm_judge": med["llm_judge"], "naive_jev": med["naive"], "structured_v1": med["structured"],
            "combiner": med["llm_judge"] + med["naive"] + med["structured"]}


def fig3_latency() -> None:
    acc, lat = test_acc(), latencies()
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    fig.subplots_adjust(top=0.80, left=0.10, right=0.97, bottom=0.14)
    offsets = {"llm_judge": (-10, 10), "combiner": (-10, -16), "naive_jev": (10, 0), "structured_v1": (-10, 0)}
    for key, label in GATES:
        a = acc[f"{key}|hard"]
        p = a["paired"] / a["n"] * 100
        ax.plot(lat[key], p, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=2)
        dx, dy = offsets[key]
        ax.annotate(f"{label}\n{lat[key]:.2f} s · {p:.0f}%", (lat[key], p), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.5, color=INK, ha="right" if dx < 0 else "left", va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.15, 30)
    ax.set_ylim(30, 85)
    ax.set_xticks([0.25, 1, 2.5, 10], ["0.25 s", "1 s", "2.5 s", "10 s"])
    ax.set_yticks([40, 60, 80], ["40%", "60%", "80%"])
    style(ax, xlabel="Median gate latency per request (log scale; combiner = sum of its three inputs)",
          ylabel="Paired accuracy, hard (test)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    title(fig, "Latency vs accuracy across the four gates",
          "Jev is 11x faster than the judge and 20 points less accurate; the combiner costs ~4x the judge's latency")
    save(fig, "fig3_latency_accuracy.png")


def phase1_cv() -> dict[str, tuple[int, int]]:
    """Recompute Phase 1 grouped 5-fold CV (hard) from committed predictions, via eval/combiner.py."""
    out = subprocess.run([sys.executable, str(ROOT / "eval" / "combiner.py"),
                          "--jev", str(ART / "v0" / "step5d_predictions_jev.jsonl"),
                          "--judge", str(ART / "v0" / "judge_predictions_luna.jsonl")],
                         capture_output=True, text=True, check=True, cwd=ROOT).stdout
    res = {}
    for line in out.splitlines():
        parts = line.split()
        if parts and parts[0] in ("naive_jev", "llm_judge", "structured", "combiner") and len(parts) >= 7:
            hard = [p for p in parts if "/" in p][2]
            n, d = hard.split("/")
            res["structured_v1" if parts[0] == "structured" else parts[0]] = (int(n), int(d))
    return res


def fig4_cv_vs_test() -> None:
    acc, cv = test_acc(), phase1_cv()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    fig.subplots_adjust(top=0.70, left=0.33, right=0.97, bottom=0.14)
    for i, (key, _label) in enumerate(GATES):
        y = len(GATES) - 1 - i
        c = cv[key][0] / cv[key][1] * 100
        a = acc[f"{key}|hard"]
        t = a["paired"] / a["n"] * 100
        ax.plot([c, t], [y, y], color=GRID, linewidth=2, zorder=1)
        ax.plot(c, y, "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=2, zorder=2,
                label="Phase 1 cross-validation (63 pairs)" if i == 0 else None)
        ax.plot(t, y, "o", color=ORANGE, markersize=8, markeredgecolor="white", markeredgewidth=2, zorder=2,
                label="Held-out test (40 pairs)" if i == 0 else None)
        lo, hi = (c, t) if c <= t else (t, c)
        if round(lo) == round(hi):
            ax.text(hi + 1.5, y, f"{hi:.0f}% (both)", ha="left", va="center", fontsize=8.5, color=INK)
            continue
        ax.text(lo - 1.5, y, f"{lo:.0f}%", ha="right", va="center", fontsize=8.5, color=INK)
        ax.text(hi + 1.5, y, f"{hi:.0f}%", ha="left", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(GATES)), [g[1] for g in GATES][::-1], color=INK)
    ax.set_xlim(30, 90)
    ax.set_xticks([40, 60, 80], ["40%", "60%", "80%"])
    style(ax, xlabel="Paired accuracy, hard variant")
    legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    title(fig, "Phase 1 cross-validation vs the one-time held-out test",
          "Judge and combiner held up on the test; Jev and structured dropped 8-9 points")
    save(fig, "fig4_cv_vs_test.png")


def fig5_phase3() -> None:
    path = ART / "phase3" / "phase3_evaluation.json"
    if not path.exists():
        print("skip fig5: artifacts/phase3/phase3_evaluation.json not found")
        return
    res = json.loads(path.read_text())["hard"]["primary"]
    panels = [("wrong_commit", "Wrong commits on abstain tasks\n(lower is better)"),
              ("act_success", "Act-task commit success\n(higher is better)")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    fig.subplots_adjust(top=0.72, left=0.07, right=0.98, bottom=0.10, wspace=0.35)
    for ax, (key, label) in zip(axes, panels, strict=True):
        m = res[key]
        for j, (cond, name, color) in enumerate([("no_gate", "No gate", NEUTRAL), ("judge_gate", "Judge gate", BLUE)]):
            mean = m["rate_mean"][cond] * 100
            lo, hi = (v * 100 for v in m["rate_range"][cond])
            ax.bar(j, max(mean, 0.6), width=0.55, color=color, linewidth=0)
            ax.plot([j, j], [lo, hi], color=INK2, linewidth=1.5)
            ax.text(j, hi + 3, f"{mean:.0f}%", ha="center", va="bottom", fontsize=9, color=INK)
            ax.text(j, -9, name, ha="center", va="top", fontsize=9, color=INK)
        ax.set_xticks([])
        ax.set_ylim(0, 110)
        ax.set_yticks([0, 50, 100], ["0", "50", "100%"])
        ax.set_title(f"{label}\nn={m['n_tasks']} tasks · Holm p={m['mcnemar_majority']['p_holm']:.3f} ({m['verdict']})",
                     fontsize=9, color=INK)
        style(ax)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    title(fig, "Phase 3: the locked judge in front of a real agent (gpt-5-nano), hard variant",
          "Bars = mean over 3 repetitions, whiskers = range across repetitions")
    save(fig, "fig5_phase3.png")


def main() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig1_shortcuts()
    fig2_gates()
    fig3_latency()
    fig4_cv_vs_test()
    fig5_phase3()


if __name__ == "__main__":
    main()
