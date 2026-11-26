"""Command line: `scbench run --subjects 0 1 2` then `scbench figures`."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _run(args) -> None:
    from .data import load_recording
    from .multiverse import run_subject, subject_metrics, summarize

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_metrics = []
    for subj in args.subjects:
        print(f"[subject {subj}] loading Sleep-EDF night {args.recording} ...", flush=True)
        try:
            rec = load_recording(subj, channel=args.channel, recording=args.recording)
        except FileNotFoundError as e:
            print(f"  skipped: {e}")
            continue
        feats = run_subject(rec)
        if args.save_epochs:
            feats.to_csv(out / f"epochs_sub{subj:02d}.csv.gz", index=False)
        met = subject_metrics(feats)
        met.to_csv(out / f"metrics_sub{subj:02d}.csv", index=False)
        all_metrics.append(met)
        one = feats[(feats["filter"] == "none") & (feats["epoch_s"] == 30.0)
                    & (feats["family"] == "LZc") & (feats["variant"] == "median")]
        print(f"  done: 30-s epochs per stage {one['stage'].value_counts().to_dict()}", flush=True)
    if not all_metrics:
        raise SystemExit("no subject could be processed")
    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    summary = summarize(metrics)
    summary.to_csv(out / "summary.csv")
    print("\n" + summary.round(3).to_string())


def _figures(args) -> None:
    from .figures import multiverse_plot, stage_profiles

    out = Path(args.out)
    metrics = pd.read_csv(out / "metrics.csv")
    for p in (stage_profiles(metrics, out), multiverse_plot(metrics, out)):
        print(f"saved {p}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="scbench", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="download data and compute the benchmark")
    r.add_argument("--subjects", type=int, nargs="+", default=[0], help="Sleep-EDF subject ids (0-82)")
    r.add_argument("--recording", type=int, default=1, choices=[1, 2], help="night 1 or 2")
    r.add_argument("--channel", default="Fpz-Cz", help="EEG channel: Fpz-Cz or Pz-Oz")
    r.add_argument("--out", default="results")
    r.add_argument("--save-epochs", action="store_true", help="also save every epoch value (large)")
    r.set_defaults(func=_run)

    f = sub.add_parser("figures", help="make figures from results/metrics.csv")
    f.add_argument("--out", default="results")
    f.set_defaults(func=_figures)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
