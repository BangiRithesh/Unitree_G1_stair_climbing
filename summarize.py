"""Summarize paired course outcomes. All percentage-point differences use matched seeds."""
import csv
from pathlib import Path
from statistics import median
from scipy.stats import binomtest


def load(filename):
    with Path(filename).open() as f:
        return {(r["mode"], int(r["seed"])): r for r in csv.DictReader(f)}


def report(rows, modes, expected):
    seeds = sorted({seed for _, seed in rows})
    assert len(seeds) == expected and len(rows) == expected * len(modes)
    lines = ["| Controller | Completed | Completion |", "|---|---:|---:|"]
    for mode in modes:
        n = sum(rows[mode,seed]["status"] == "complete" for seed in seeds)
        lines.append(f"| {mode} | {n}/{expected} | {100*n/expected:.1f}% |")
    wins = losses = 0
    both = []
    for seed in seeds:
        before, after = (rows[m,seed]["status"] == "complete" for m in ("off","height"))
        wins += after and not before
        losses += before and not after
        if before and after:
            both.append(seed)
    lines += ["",f"Contact height correction rescued {wins} paired courses and lost {losses}. "
              f"The difference was {100*(wins-losses)/expected:+.1f} percentage points."]
    if wins+losses:
        lines.append(f"Two-sided exact paired test p = {binomtest(wins,wins+losses).pvalue:.4g}.")
    if both:
        lines += ["",f"Median measurements on the {len(both)} courses completed by both controllers.",
                  "", "| Measurement | Fixed estimate | Height correction |", "|---|---:|---:|"]
        for key, label in [("sim_seconds","Simulated seconds"),("absolute_motor_work_J","Absolute joint work (J)"),
                           ("peak_pad_force_N","Peak single-pad normal force (N)"),
                           ("loaded_pad_slip_sum_m","Loaded-pad tangential travel, summed (m)")]:
            if key in rows["off",both[0]]:
                a,b=(median(float(rows[m,i][key]) for i in both) for m in ("off","height"))
                lines.append(f"| {label} | {a:.3f} | {b:.3f} |")
    return lines


if __name__ == "__main__":
    rows=load("uncertainty.csv")
    lines=["# Contact adaptation on uncertain stairs","","## Matched height-error trials",""]
    lines += report(rows, ("oracle","off","timing","height","both"), 40)
    lines += ["","| Absolute per-riser error | Fixed estimate | Height correction |","|---|---:|---:|"]
    for error in (.004,.008,.012,.016):
        seeds=[i for (m,i),r in rows.items() if m=="off" and abs(float(r["error_m"]))==error]
        a,b=(sum(rows[m,i]["status"]=="complete" for i in seeds) for m in ("off","height"))
        lines.append(f"| {1000*error:.0f} mm | {a}/{len(seeds)} | {b}/{len(seeds)} |")
    lines += ["", "## Independent trials with height and edge error",""]
    lines += report(load("holdout.csv"), ("off","height"), 12)
    Path("CONTACT_RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
