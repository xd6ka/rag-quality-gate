"""Compare two stored reports without re-running anything.

``run_eval --baseline`` scores a fresh run against an earlier one; this tool does the
same arithmetic on two reports that already exist, which is what you want when the
baseline and the candidate were produced minutes apart on a laptop and the interesting
question is "did the config change help, and did it break anything else".
"""
import argparse
import json
from pathlib import Path

from . import metrics


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two stored reports")
    parser.add_argument("baseline")
    parser.add_argument("current")
    parser.add_argument("--band-questions", type=float, default=2.0)
    parser.add_argument("--tolerance", type=float, default=0.08, help="fallback when a metric has no band")
    parser.add_argument("--out", default=None, help="write the comparison JSON here")
    args = parser.parse_args()

    baseline, current = load(Path(args.baseline)), load(Path(args.current))
    band_table = metrics.band(baseline["records"], args.band_questions)
    comparison = metrics.compare(baseline["aggregate"], current["aggregate"], args.tolerance, band=band_table)

    print(f"{Path(args.baseline).name} -> {Path(args.current).name}")
    print(f"  config: {baseline['config']} -> {current['config']}")
    print(f"  band = {args.band_questions} questions of each metric's resolution")
    for row in comparison["rows"]:
        mark = "REGRESSION" if row["regression"] else ("improvement" if row["improvement"] else "")
        print(f"  {row['metric']:<32} {row['baseline']:.3f} -> {row['current']:.3f}  "
              f"({row['delta']:+.3f}, band {row['band']:.3f}) {mark}")
    print("gate:", "PASS" if comparison["passed"] else "FAIL")

    flips = metrics.flip_rate(baseline["records"], current["records"])
    print(f"per-question flips: {flips['count']} ({flips['share']}) {flips['flips']}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(comparison, flips=flips), indent=2), encoding="utf-8")
        print(f"written {out}")
    return 0 if comparison["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
