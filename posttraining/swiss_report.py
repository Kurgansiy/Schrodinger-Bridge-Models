"""Summarize Swiss Roll outcomes, compute paired seed contrasts, and audit training budgets."""

import argparse
import itertools
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "tsbm": "TSBM",
    "d2e_clv": "D2E-cLV",
    "d2e_ctb": "D2E-cTB",
    "naive_am": "Naive AM",
    "naive_clv": "Naive cLV",
    "naive_ctb": "Naive cTB",
    "draft_k": "DRaFT-K",
    "pref": "Pref",
}
PANEL = {
    "hit_rate": "Endpoints in reward region (%)",
    "sliced_w1": "Sliced Wasserstein-1",
    "endpoint_to_target": "Endpoint to nearest spiral point",
    "target_to_endpoint": "Spiral point to nearest endpoint",
}
TEST_METRICS = (
    "sliced_w1",
    "sliced_w2_squared",
    "endpoint_to_target",
    "target_to_endpoint",
    "hit_gap_pp",
    "abs_hit_gap_pp",
    "reward_gap",
    "abs_reward_gap",
    "control_energy",
    "transport_cost",
)
GROUP = ["objective", "strength"]
ID = [*GROUP, "variant", "method", "seed"]
PAIRED_COLUMNS = [
    *GROUP,
    "comparison",
    "setting",
    "metric",
    "arm_a",
    "arm_b",
    "seeds",
    "fixed_pref",
    "mean_a_minus_b",
    "ci_low",
    "ci_high",
    "p",
    "p_holm",
]


def load_runs(root):
    records, examples, seen, ref_ids, arms = [], {}, {}, {}, {}
    for path in sorted((root / "runs").glob("*/run.json")):
        meta = json.loads(path.read_text())
        if meta["status"].lower() != "finished":
            continue
        cfg = meta["config"]
        identity = tuple(cfg[k] for k in ID)
        if identity in seen:
            raise ValueError(
                f"Duplicate finished study arm/seed {identity}: {seen[identity]} and {path}. "
                "Use a study directory containing only one run per arm and seed."
            )
        seen[identity] = path
        arm_config = dict(cfg, seed=None, train=dict(cfg["train"], seed=None))
        if arms.setdefault(identity[:-1], arm_config) != arm_config:
            raise ValueError(f"Incompatible protocols across seeds in arm {identity[:-1]}")
        ref_id = Path(meta["ref_file"]).parent.name
        if ref_ids.setdefault(identity[:2], ref_id) != ref_id:
            raise ValueError(f"Different evaluation references for {identity[:2]}")
        block = pd.read_csv(path.parent / "metrics.csv").sort_values("cycle")
        final = int(meta["final_cycle"])
        if list(block.cycle) != list(range(final + 1)):
            raise ValueError(f"Incomplete or repeated cycles in {path}")
        block = block.assign(
            **{k: cfg[k] for k in ID},
            final=block.cycle == final,
            actual_final_cycle=final,
            run_id=meta["run_id"],
            evaluation_steps=cfg["evaluation"]["steps"],
            generation_steps=cfg["train"]["steps"],
            loss_steps=cfg["train"]["loss_steps"] or cfg["train"]["steps"],
            budget_seconds=cfg.get("time_budget"),
        )
        for k in ("forward_updates", "backward_updates", "forward_paths", "backward_paths"):
            block["cumulative_" + k] = block[k].cumsum()
        block["total_paths"] = (
            block.cumulative_forward_paths + block.cumulative_backward_paths + block.init_paths
        )
        if not (
            block.cumulative_forward_updates
            + block.cumulative_backward_updates
            + block.init_updates
            == block.total_updates
        ).all():
            raise ValueError(f"Inconsistent optimizer accounting in {path}")
        records.append(block)
        if cfg["variant"] == "standard" and cfg["seed"] == 1:
            examples.setdefault(identity[:2], {})[cfg["method"]] = dict(meta, path=path.parent)
    if not records:
        raise ValueError("No finished Swiss Roll runs")
    return pd.concat(records, ignore_index=True), examples


def summary(frame, keys, metrics):
    grouped = frame.groupby(keys)[metrics]
    result = pd.concat(
        {
            "mean": grouped.mean(),
            "sd": grouped.std(),
            "q05": grouped.quantile(0.05),
            "q95": grouped.quantile(0.95),
        },
        axis=1,
    )
    result.columns = [f"{metric}_{stat}" for stat, metric in result]
    return pd.concat([result, frame.groupby(keys).seed.nunique().rename("seeds")], axis=1).copy()


def pref_values(rows):
    """The primary cycle-zero cloud is identical across training seeds and methods."""
    zero = rows[rows.cycle == 0]
    preferred = zero[zero.method == "pref"]
    if preferred.empty:
        preferred = zero[zero.variant == "standard"]
    values = (zero if preferred.empty else preferred).iloc[0].copy()
    # The common fixed baseline applies to the primary evaluation grid.
    values.loc[values.index.str.startswith("matched_")] = np.nan
    for key in {*TEST_METRICS, *PANEL}:
        if not np.allclose(zero[key], values[key], rtol=1e-10, atol=1e-12):
            raise ValueError(f"Inconsistent fixed Pref baseline for {key}")
    return values


def contrasts(rows, arm_col, comparison, setting, rng, *, pref=None, anchor=None):
    """Bootstrap over training seeds. Pref is fixed when comparing a trained method to Pref."""
    result = []
    if rows.empty:
        return result
    objective, strength = rows.iloc[0][GROUP]
    for key in [*TEST_METRICS, *("matched_" + k for k in TEST_METRICS)]:
        if key not in rows or not rows[key].notna().any():
            continue
        wide = rows.pivot(index="seed", columns=arm_col, values=key)
        if pref is not None and key in pref and pd.notna(pref[key]):
            wide["pref"] = pref[key]
        entries = []
        for a, b in itertools.combinations(sorted(wide.columns), 2):
            if anchor and anchor not in (a, b):
                continue
            diff = (wide[a] - wide[b]).dropna().to_numpy()
            if not len(diff):
                continue
            lo, hi, p = np.nan, np.nan, np.nan
            if len(diff) > 1:
                draws = rng.choice(diff, (4000, len(diff))).mean(axis=1)
                lo, hi = np.quantile(draws, [0.025, 0.975])
                p = float(wilcoxon(diff).pvalue) if np.any(diff) else 1.0
            entries.append(
                dict(
                    objective=objective,
                    strength=strength,
                    comparison=comparison,
                    setting=setting,
                    metric=key,
                    arm_a=a,
                    arm_b=b,
                    seeds=len(diff),
                    fixed_pref="pref" in (a, b),
                    mean_a_minus_b=diff.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    p=p,
                    p_holm=np.nan,
                )
            )
        tests = sorted((r for r in entries if np.isfinite(r["p"])), key=lambda r: r["p"])
        adjusted = 0.0
        for i, row in enumerate(tests):
            adjusted = max(adjusted, min(1.0, (len(tests) - i) * row["p"]))
            row["p_holm"] = adjusted
        result.extend(entries)
    return result


def plot_curves(table, out, baseline, *, by_time=False):
    fig, axes = plt.subplots(2, 2, layout="constrained", figsize=(12, 8))
    for ax, (key, label) in zip(axes.flat, PANEL.items(), strict=True):
        scale = 100 if key == "hit_rate" else 1
        for name, group in table[table.method != "pref"].groupby("method"):
            by = group.groupby("cycle")
            x = by.train_seconds.mean() if by_time else by[key].mean().index
            ax.plot(x, by[key].mean() * scale, label=LABELS[name])
            ax.fill_between(
                x, by[key].quantile(0.05) * scale, by[key].quantile(0.95) * scale, alpha=0.10
            )
        ax.axhline(scale * baseline[key], color="0.45", ls=":", label="Pref (fixed)")
        ax.set(
            xlabel="Mean cumulative training time (s)" if by_time else "Outer cycle", ylabel=label
        )
    axes.flat[0].axhline(
        100 * baseline["target_hit_rate"], color="black", ls="--", label="Tilted target"
    )
    axes.flat[0].legend(fontsize=8, ncol=2)
    fig.savefig(out / ("quality_vs_time.png" if by_time else "learning.png"), dpi=150)
    plt.close(fig)


def densities(paths, out):
    cfg = next(iter(paths.values()))
    with np.load(cfg["ref_file"]) as ref, np.load(cfg["target_file"]) as target:
        clouds = [
            ("Starts", ref["starts"], None),
            ("Pretrained", ref["legacy"], None),
            ("Tilted target", ref["bank"], target["weights"]),
        ]
    for name, info in paths.items():
        if name == "pref":
            continue
        with np.load(info["path"] / "endpoints" / f"{info['final_cycle']:02d}.npz") as f:
            clouds.append((LABELS[name], f["endpoint"], None))
    edges = np.linspace(-4.5, 4.5, 181)
    maps = []
    for name, points, weights in clouds:
        h = np.histogram2d(*points.T, bins=edges, weights=weights)[0]
        mass = len(points) if weights is None else weights.sum()
        maps.append((name, gaussian_filter(h.T, 1.6) / (mass * np.diff(edges)[0] ** 2)))
    fig, axes = plt.subplots(
        (len(maps) + 3) // 4,
        4,
        squeeze=False,
        layout="constrained",
        figsize=(12, 3 * ((len(maps) + 3) // 4)),
    )
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, (name, density) in zip(axes.flat, maps, strict=False):
        ax.set_visible(True)
        im = ax.imshow(
            density,
            origin="lower",
            extent=[edges[0], edges[-1]] * 2,
            cmap="magma",
            vmin=0,
            vmax=max(a.max() for _, a in maps),
        )
        ax.set(title=name, xlim=(-3.5, 3.5), ylim=(-3.5, 3.5))
    fig.colorbar(im, ax=[ax for ax in axes.flat if ax.get_visible()], label="Density")
    fig.savefig(out / "seed1_densities.png", dpi=150)
    plt.close(fig)


def report(root):
    data, examples = load_runs(root)
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7451)
    # Scheduled Pref needs no training seed. The cycle-zero observation also supplies this
    # comparator while a partial sweep is still waiting for its explicit Pref run.
    fixed = {key: pref_values(g) for key, g in data.groupby(GROUP)}
    baselines = pd.DataFrame(list(fixed.values())).assign(
        method="pref",
        variant="standard",
        cycle=0,
        final=True,
        actual_final_cycle=0,
        seed=0,
        run_id="fixed_cycle_zero",
    )
    data = pd.concat([data[data.method != "pref"], baselines], ignore_index=True)
    data["fixed_pref"] = data.method == "pref"
    data["budget_seconds"] = pd.to_numeric(data.budget_seconds)
    data["budget_overshoot_seconds"] = data.train_seconds - data.budget_seconds
    data.loc[~data.final, "budget_overshoot_seconds"] = np.nan
    metrics = [
        k
        for k in data.select_dtypes(include="number").columns
        if k
        not in {
            *ID,
            "cycle",
            "budget_seconds",
            "evaluation_steps",
            "generation_steps",
            "loss_steps",
        }
    ]
    keys = [*GROUP, "variant", "method"]
    final = data[data.final].copy()
    final.to_csv(out / "final_runs.csv", index=False)

    def save_summary(rows, group_keys, file):
        table = summary(rows, group_keys, metrics).reset_index()
        table.loc[table.method == "pref", "seeds"] = 0
        table.to_csv(out / file, index=False)

    save_summary(data, [*keys, "cycle"], "cycle_summary.csv")
    save_summary(final, keys, "final_summary.csv")
    primary, ablations, budgets = [], [], []
    budget_rows = []
    for key, group in data.groupby(GROUP):
        standard = group[group.variant == "standard"]
        pref = fixed[key]
        for cycle, rows in standard[standard.cycle.isin([6, 12, 24])].groupby("cycle"):
            primary.extend(contrasts(rows, "method", "primary_cycle", cycle, rng, pref=pref))
        # Budget runs can finish at different cycles. Compare only the realized endpoint
        # at a common update count or at the first whole cycle crossing the allotted time.
        finales = group[group.final & (group.method != "pref")].copy()
        for label, budget_col, select in [
            ("fixed_time", "budget_seconds", finales.budget_seconds.notna()),
            (
                "fixed_updates",
                "total_updates",
                finales.variant.str.startswith(("cycles-", "fixed_updates")),
            ),
        ]:
            for budget, rows in finales[select].groupby(budget_col):
                rows = rows.assign(comparison=label, budget=budget)
                budget_rows.append(rows)
                budgets.extend(contrasts(rows, "method", label, budget, rng, pref=pref))
        # At common cycle counts compare methods under each ablation and the changed
        # setting against the corresponding standard setting within each method.
        experimental = group[
            (group.method != "pref")
            & group.budget_seconds.isna()
            & ~group.variant.str.startswith(("cycles-", "fixed_updates"))
            & group.cycle.isin([6, 12, 24])
        ]
        for (variant, cycle), rows in experimental.groupby(["variant", "cycle"]):
            if variant != "standard":
                ablations.extend(
                    contrasts(rows, "method", "ablation_methods", f"{variant}@{cycle}", rng)
                )
        for (method, cycle), rows in experimental.groupby(["method", "cycle"]):
            ablations.extend(
                contrasts(
                    rows,
                    "variant",
                    "ablation_vs_standard",
                    f"{method}@{cycle}",
                    rng,
                    anchor="standard",
                )
            )
            matched = rows[rows.variant.str.contains("loss_steps-")]
            ablations.extend(contrasts(matched, "variant", "loss_grid", f"{method}@{cycle}", rng))
        if not standard.empty:
            folder = out / f"{key[0]}-{key[1]:g}"
            folder.mkdir(exist_ok=True)
            plot_curves(standard, folder, pref)
            plot_curves(standard, folder, pref, by_time=True)
            if key in examples:
                densities(examples[key], folder)
    for file, result in [
        ("paired_contrasts.csv", primary),
        ("ablation_contrasts.csv", ablations),
        ("budget_contrasts.csv", budgets),
    ]:
        comparisons = pd.DataFrame(result, columns=PAIRED_COLUMNS)
        if file == "paired_contrasts.csv":
            comparisons = comparisons.assign(
                cycle=comparisons.setting, method_a=comparisons.arm_a, method_b=comparisons.arm_b
            )
        comparisons.to_csv(out / file, index=False)
    budget_table = (
        pd.concat(budget_rows, ignore_index=True)
        if budget_rows
        else final.iloc[:0].assign(comparison="", budget=np.nan)
    )
    budget_table.to_csv(out / "budget_runs.csv", index=False)
    save_summary(budget_table, [*GROUP, "comparison", "budget", "method"], "budget_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parents[1] / "outputs/swiss30"
    )
    report(parser.parse_args().output.resolve())
