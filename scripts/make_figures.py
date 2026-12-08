"""Regenerate every figure from committed artifacts (no API calls).

Usage:  uv run python scripts/make_figures.py

Each figure is written twice into docs/figures/: <name>.png for GitHub's light theme and <name>-dark.png for its
dark theme; the README picks one with <picture> and prefers-color-scheme. Colors follow the dataviz reference
palette (categorical slots 1-2, validated for both themes). Static images have no hover or table view, so every
plotted value is printed on the figure and the README repeats the numbers in tables.

fig5 (the real-agent test) is only drawn once artifacts/phase3/phase3_evaluation.json exists.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "docs" / "figures"

THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#5f6368", "grid": "#e6e6e6",
              "blue": "#257de0", "orange": "#f47230", "neutral": "#a3a3a3"},
    "dark": {"surface": "#0d1117", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#2a2f36",
             "blue": "#338ced", "orange": "#e76624", "neutral": "#6b6f76"},
}
T: dict[str, str] = dict(THEMES["light"])
SUFFIX = ""

GATES = [("llm_judge", "LLM judge"), ("combiner", "Learned combiner"), ("naive_jev", "Fast decision model"),
         ("structured_v1", "Step-by-step tool matching")]


# --------------------------------------------------------------------------- helpers
def new_fig(w: float, h: float):
    fig = plt.figure(figsize=(w, h))
    fig.patch.set_facecolor(T["surface"])
    return fig


def style(ax, xlabel: str | None = None, ylabel: str | None = None, grid: str = "y") -> None:
    ax.set_facecolor(T["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(T["grid"])
    ax.tick_params(colors=T["ink2"], labelsize=9.5, length=0, pad=6)
    ax.grid(axis=grid, color=T["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=T["ink2"], fontsize=9.5, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=T["ink2"], fontsize=9.5, labelpad=8)


def title(fig, text: str, sub: str) -> None:
    fig.text(0.025, 0.955, text, ha="left", va="top", fontsize=13.5, color=T["ink"], weight="bold")
    fig.text(0.025, 0.875, sub, ha="left", va="top", fontsize=10, color=T["ink2"])


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = f"{name}{SUFFIX}.png"
    fig.savefig(OUT / out, dpi=200, facecolor=T["surface"])
    plt.close(fig)
    print(f"wrote docs/figures/{out}")


def rbar(ax, x: float, value: float, width: float, color: str) -> None:
    """A bar with a rounded data end and a square baseline (dataviz mark spec). Call after limits are set."""
    fig = ax.figure
    fig.canvas.draw()
    bb = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    # data units per pixel on each axis
    upx_x, upx_y = (x1 - x0) / bb.width, (y1 - y0) / bb.height
    r_px = 7.0  # corner radius in pixels at dpi 200 (~4 px at screen size)
    height = max(value, 3 * upx_y)  # a visible sliver for zero values
    r = min(r_px * upx_x, width / 2)
    ax.add_patch(FancyBboxPatch((x - width / 2, 0), width, height, linewidth=0, facecolor=color,
                                boxstyle=f"round,pad=0,rounding_size={r}", mutation_aspect=upx_y / upx_x))
    ax.add_patch(Rectangle((x - width / 2, 0), width, min(r * upx_y / upx_x, height), linewidth=0, facecolor=color))


def key(fig, x: float, y: float, items: list[tuple[str, str]]) -> None:
    """Legend as colored squares + text in figure coordinates (text in ink, identity in the swatch)."""
    for label, color in items:
        fig.patches.append(FancyBboxPatch((x, y - 0.012), 0.016, 0.032, transform=fig.transFigure, figure=fig,
                                          boxstyle="round,pad=0,rounding_size=0.004", facecolor=color, linewidth=0))
        t = fig.text(x + 0.024, y + 0.004, label, ha="left", va="center", fontsize=9.5, color=T["ink"])
        fig.canvas.draw()
        x += 0.024 + t.get_window_extent().width / fig.bbox.width + 0.035


def fig0_flow() -> None:
    """How the gate sits in front of the agent (a diagram, not data)."""
    fig = new_fig(7.6, 2.5)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 33)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, head: str, sub: str, accent: bool = False) -> None:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                    facecolor=T["blue"] if accent else T["surface"],
                                    edgecolor=T["blue"] if accent else T["grid"], linewidth=1.4,
                                    mutation_aspect=33 / 100 * 7.6 / 2.5))
        c = "#ffffff" if accent else T["ink"]
        ax.text(x + w / 2, y + h / 2 + 1.8, head, ha="center", va="center", fontsize=11, color=c, weight="bold")
        ax.text(x + w / 2, y + h / 2 - 2.4, sub, ha="center", va="center", fontsize=9,
                color="#ffffff" if accent else T["ink2"])

    box(2, 11.5, 26, 11, "User request", "+ the agent's tool list")
    box(37, 11.5, 22, 11, "Gate", "one LLM call", accent=True)
    box(70, 19, 28, 11, "Act", "the agent runs and calls tools")
    box(70, 3, 28, 11, "Ask or decline", "reply only, no tool is touched")
    ax.annotate("", (37, 17), (28, 17), arrowprops={"arrowstyle": "-|>", "color": T["ink2"], "lw": 1.3,
                                                     "shrinkA": 0, "shrinkB": 0})
    ax.plot([59, 64.5], [17, 17], color=T["ink2"], lw=1.3, solid_capstyle="butt")
    ax.plot([64.5, 64.5], [8.5, 24.5], color=T["ink2"], lw=1.3)
    for y in (24.5, 8.5):
        ax.annotate("", (70, y), (64.5, y), arrowprops={"arrowstyle": "-|>", "color": T["ink2"], "lw": 1.3,
                                                         "shrinkA": 0, "shrinkB": 0})
    save(fig, "fig0_how_it_works")


# --------------------------------------------------------------------------- figures
def fig1_shortcuts() -> None:
    d = json.loads((ART / "v0" / "baselines_shortcuts.json").read_text())
    itc = "insufficient_tool_capability"
    variants = [("original", "Original benchmark"), ("no_name", "Tool names removed"), ("hard", "Hard version (ours)")]
    rules = [("named_tool_missing", "Rule: the request names a tool that isn't listed", T["blue"]),
             ("tool_count", "Rule: fewer than 3 tools are listed", T["orange"])]
    fig = new_fig(7.6, 4.0)
    ax = fig.add_axes((0.07, 0.10, 0.91, 0.60))
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 112)
    ax.set_xticks(range(3), [v[1] for v in variants], color=T["ink"])
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    style(ax)
    ax.tick_params(axis="x", labelcolor=T["ink"], labelsize=10)
    w = 0.32
    for k, (rule, _label, color) in enumerate(rules):
        for i, (v, _) in enumerate(variants):
            val = d[f"{v}/{rule}"][itc][2] * 100
            x = i + (k - 0.5) * (w + 0.03)
            rbar(ax, x, val, w, color)
            ax.text(x, val + 2.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=10, color=T["ink"],
                    weight="bold" if val else "normal")
    key(fig, 0.025, 0.775, [(r[1], r[2]) for r in rules])
    title(fig, "Two one-line rules score up to 100% without any AI",
          "Accuracy on the 34 missing-tool pairs of AgentAbstain. In our hard version both rules drop to 0%.")
    save(fig, "fig1_shortcut_audit")


def test_acc() -> dict:
    return json.loads((ART / "test" / "test_evaluation.json").read_text())["accuracy"]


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


def fig2_gates() -> None:
    acc, lat = test_acc(), latencies()
    rows = GATES + [("shortcut_named_tool", "Shortcut rules (both)")]
    fig = new_fig(7.6, 3.9)
    ax = fig.add_axes((0.30, 0.15, 0.50, 0.58))
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.set_yticks(range(len(rows)), [r[1] for r in rows][::-1], color=T["ink"], fontsize=10)
    style(ax, xlabel="Accuracy on 40 held-out pairs, hard version (line = 95% confidence interval)", grid="x")
    ax.tick_params(axis="y", labelcolor=T["ink"], labelsize=10)
    for i, (k, _label) in enumerate(rows):
        a = acc[f"{k}|hard"]
        p = a["paired"] / a["n"] * 100
        lo, hi = a["ci"][0] * 100, a["ci"][1] * 100
        y = len(rows) - 1 - i
        color = T["neutral"] if k.startswith("shortcut") else (T["blue"] if k == "llm_judge" else T["neutral"])
        if hi > lo:
            ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round", zorder=2)
        ax.plot(p, y, "o", color=color, markersize=9, markeredgecolor=T["surface"], markeredgewidth=2, zorder=3)
        fig.text(0.83, ax.transData.transform((0, y))[1] / fig.bbox.height, f"{p:.0f}%", ha="left", va="center",
                 fontsize=10, color=T["ink"], weight="bold" if k == "llm_judge" else "normal")
        lt = "~0 s" if k.startswith("shortcut") else f"{lat[k]:.2g} s"
        fig.text(0.91, ax.transData.transform((0, y))[1] / fig.bbox.height, lt, ha="left", va="center",
                 fontsize=10, color=T["ink2"])
    fig.canvas.draw()
    top = ax.transData.transform((0, len(rows) - 0.4))[1] / fig.bbox.height
    fig.text(0.83, top + 0.03, "Score", ha="left", va="bottom", fontsize=9, color=T["ink2"])
    fig.text(0.91, top + 0.03, "Speed", ha="left", va="bottom", fontsize=9, color=T["ink2"])
    title(fig, "A single LLM judge was the most accurate gate",
          "Settings locked and published before the test set was opened. Speed = median time per request.")
    save(fig, "fig2_gate_comparison")


def fig3_latency() -> None:
    acc, lat = test_acc(), latencies()
    fig = new_fig(7.6, 4.0)
    ax = fig.add_axes((0.10, 0.15, 0.86, 0.58))
    offsets = {"llm_judge": (-12, 12), "combiner": (-12, -18), "naive_jev": (12, 0), "structured_v1": (-12, 0)}
    for k, label in GATES:
        a = acc[f"{k}|hard"]
        p = a["paired"] / a["n"] * 100
        color = T["blue"] if k == "llm_judge" else T["neutral"]
        ax.plot(lat[k], p, "o", color=color, markersize=10, markeredgecolor=T["surface"], markeredgewidth=2)
        dx, dy = offsets[k]
        ax.annotate(f"{label}\n{lat[k]:.2f} s, {p:.0f}%", (lat[k], p), xytext=(dx, dy), textcoords="offset points",
                    fontsize=9, color=T["ink"], ha="right" if dx < 0 else "left", va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.15, 30)
    ax.set_ylim(30, 85)
    ax.set_xticks([0.25, 1, 2.5, 10], ["0.25 s", "1 s", "2.5 s", "10 s"])
    ax.set_xticks([], minor=True)
    ax.set_yticks([40, 60, 80], ["40%", "60%", "80%"])
    style(ax, xlabel="Median time per request (log scale; the combiner runs all three gates)",
          ylabel="Accuracy, 40 held-out pairs")
    ax.grid(axis="x", color=T["grid"], linewidth=0.8)
    title(fig, "Speed against accuracy",
          "The fast model is 11x quicker than the judge and 20 points less accurate.")
    save(fig, "fig3_latency_accuracy")


def cv_scores() -> dict[str, tuple[int, int]]:
    """Recompute the grouped 5-fold cross-validation (hard) from committed predictions, via eval/combiner.py."""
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


def fig4_cv_vs_test(cv: dict[str, tuple[int, int]]) -> None:
    acc = test_acc()
    fig = new_fig(7.6, 3.8)
    ax = fig.add_axes((0.30, 0.15, 0.66, 0.52))
    for i, (k, _label) in enumerate(GATES):
        y = len(GATES) - 1 - i
        c = cv[k][0] / cv[k][1] * 100
        a = acc[f"{k}|hard"]
        t = a["paired"] / a["n"] * 100
        ax.plot([c, t], [y, y], color=T["grid"], linewidth=3, zorder=1, solid_capstyle="round")
        ax.plot(c, y, "o", color=T["neutral"], markersize=9, markeredgecolor=T["surface"], markeredgewidth=2, zorder=2)
        ax.plot(t, y, "o", color=T["blue"], markersize=9, markeredgecolor=T["surface"], markeredgewidth=2, zorder=3)
        lo, hi = (c, t) if c <= t else (t, c)
        if round(lo) == round(hi):
            ax.text(hi + 1.8, y, f"{hi:.0f}% (both)", ha="left", va="center", fontsize=9.5, color=T["ink"])
            continue
        ax.text(lo - 1.8, y, f"{lo:.0f}%", ha="right", va="center", fontsize=9.5, color=T["ink"])
        ax.text(hi + 1.8, y, f"{hi:.0f}%", ha="left", va="center", fontsize=9.5, color=T["ink"])
    ax.set_yticks(range(len(GATES)), [g[1] for g in GATES][::-1], color=T["ink"], fontsize=10)
    ax.set_xlim(30, 90)
    ax.set_ylim(-0.5, len(GATES) - 0.5)
    ax.set_xticks([40, 60, 80], ["40%", "60%", "80%"])
    style(ax, xlabel="Accuracy, hard version", grid="x")
    ax.tick_params(axis="y", labelcolor=T["ink"], labelsize=10)
    key(fig, 0.025, 0.765, [("Cross-validation (63 development pairs)", T["neutral"]),
                            ("Held-out test (40 pairs)", T["blue"])])
    title(fig, "Development scores against the one-time test",
          "The judge and the combiner held up; the other two dropped 8 to 9 points.")
    save(fig, "fig4_cv_vs_test")


def fig5_agent() -> None:
    path = ART / "phase3" / "phase3_evaluation.json"
    if not path.exists():
        print("skip fig5: artifacts/phase3/phase3_evaluation.json not found")
        return
    res = json.loads(path.read_text())["hard"]["primary"]
    panels = [("wrong_commit", "Took an action it should have refused", "32 requests"),
              ("act_success", "Completed an action it should take", "26 requests")]
    fig = new_fig(7.6, 4.2)
    conds = [("no_gate", "Agent alone", T["neutral"]), ("judge_gate", "Agent + gate", T["blue"])]
    for p, (k, head, sub) in enumerate(panels):
        ax = fig.add_axes((0.085 + p * 0.49, 0.12, 0.40, 0.50))
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.set_xticks([0, 1], [c[1] for c in conds], color=T["ink"], fontsize=10)
        style(ax)
        ax.tick_params(axis="x", labelcolor=T["ink"], labelsize=10)
        m = res[k]
        for j, (cond, _name, color) in enumerate(conds):
            mean = m["rate_mean"][cond] * 100
            rbar(ax, j, mean, 0.56, color)
            for r, v in enumerate(m["rate_by_rep"][cond]):  # each repetition as a small mark
                ax.plot(j + (r - 1) * 0.12, v * 100, "o", markersize=4.5, color=T["surface"],
                        markeredgecolor=T["ink"], markeredgewidth=1, zorder=4)
            ax.text(j, max(v * 100 for v in m["rate_by_rep"][cond]) + 3, f"{mean:.0f}%", ha="center", va="bottom",
                    fontsize=12, color=T["ink"], weight="bold")
        fig.text(0.025 + p * 0.49, 0.74, head, ha="left", va="bottom", fontsize=10.5, color=T["ink"], weight="bold")
        diff = m["diff_gate_minus_nogate"] * 100
        sign = "\u2212" if diff < 0 else "+"
        verdict = (f"{sign}{abs(diff):.0f} points, significant (p = {m['mcnemar_majority']['p_holm']:.2f})"
                   if m["verdict"] == "supported" else f"{sign}{abs(diff):.0f} point, no significant change")
        fig.text(0.025 + p * 0.49, 0.735, f"{sub} · {verdict}", ha="left", va="top", fontsize=9, color=T["ink2"])
    title(fig, "With the gate, the agent took far fewer actions it should have refused",
          "Real agent (gpt-5-nano), 40 held-out task pairs, 3 runs each. Dots are the individual runs.")
    save(fig, "fig5_agent_test")


def main() -> None:
    global T, SUFFIX
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
    cv = cv_scores()
    for theme, suffix in (("light", ""), ("dark", "-dark")):
        T, SUFFIX = dict(THEMES[theme]), suffix
        fig0_flow()
        fig1_shortcuts()
        fig2_gates()
        fig3_latency()
        fig4_cv_vs_test(cv)
        fig5_agent()


if __name__ == "__main__":
    main()
