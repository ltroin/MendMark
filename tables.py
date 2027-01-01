"""Compute recovery and claim rates from aggregate counts. Uses the standard library."""

import csv
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent
CONDITIONS = "clean100 clean150 clean200 del10 del30 del50 sub10 sub30 sub50 dipper".split()
METHODS = (
    "pathmark_key mendmark_key pathmark_public mendmark_public mendmark_135m mendmark_1b".split()
)
DATASETS = ("C4", "LFQA")


def rows(name):
    with (BASE / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def percent(x, n):
    x, n = float(x), int(n)
    if n <= 0 or not 0 <= x <= n:
        raise ValueError("Invalid count")
    return 100 * x / n


def show(title, columns, lines):
    print("\n" + title)
    width = max(7, max(map(len, columns))) + 1
    print(" " * 22 + "".join(f"{c:>{width}}" for c in columns))
    for label, values in lines:
        assert len(values) == len(columns)
        print(f"{label:<22}" + "".join(f"{v:>{width}}" for v in values))


def rates(lines):
    return [(label, [f"{v:.1f}" for v in data]) for label, data in lines]


def main():
    recovery = {(r["dataset"], int(r["bits"]), r["condition"]): r for r in rows("recovery")}

    def cell(method, dataset, bits, cond):
        r = recovery[dataset, bits, cond]
        return percent(r[method], r["n"])

    def series(method, dataset, bits):
        return [cell(method, dataset, bits, c) for c in CONDITIONS]

    baselines = {}
    for r in rows("baselines"):
        baselines.setdefault(r["method"], {})[int(r["bits"]), r["condition"]] = percent(
            r["recovered"], r["n"]
        )
    fields = [(32, "clean200"), (64, "clean200"), (32, "del30"), (32, "sub30"), (32, "dipper")]
    comparison = [(m, [data[k] for k in fields]) for m, data in baselines.items()]
    for m in ("pathmark_key", "mendmark_key", "mendmark_135m"):
        comparison.append((m, [cell(m, "C4", b, c) for b, c in fields]))
    show(
        "Table 1  C4 recovery (%)",
        ["clean32", "clean64", "del30", "sub30", "dipper"],
        rates(comparison),
    )

    for table, bits in [(2, 64), (7, 32)]:
        for d in DATASETS:
            lines = []
            for m in METHODS:
                values = series(m, d, bits)
                averages = [mean(values)]
                if bits == 64:
                    averages.append(mean(series(m, d, 32)))
                lines.append((m, values + averages))
            show(
                f"Table {table}  {d} recovery at {bits} bits (%)",
                CONDITIONS + (["mean64", "mean32"] if bits == 64 else ["mean32"]),
                rates(lines),
            )

    unseen = {}
    for r in rows("unseen"):
        unseen.setdefault(r["condition"], {})[int(r["bits"])] = [
            percent(r[m], r["n"]) for m in ("pathmark_key", "mendmark_135m")
        ]
    show(
        "Table 3  Unseen edits (%)",
        ["Path32", "Mend32", "Path64", "Mend64"],
        rates([(c, x[32] + x[64]) for c, x in unseen.items()]),
    )

    lines = []
    for m in ("pathmark_key", "equal_trust", "mendmark_key", "mendmark_public", "mendmark_135m"):
        sample = [cell(m, "C4", 64, c) for c in ("del30", "sub30", "dipper")]
        averages = [mean(series(m, d, 32) + series(m, d, 64)) for d in DATASETS]
        lines.append((m, sample + averages))
    show("Table 4  Ablation (%)", ["del30", "sub30", "dipper", "C4", "LFQA"], rates(lines))

    swap = {r["condition"]: r for r in rows("exchange")}
    lines = []
    for m in ("pathmark_pathmark", "mendmark_pathmark", "pathmark_mendmark", "mendmark_mendmark"):
        if m == "mendmark_mendmark":
            values = series("mendmark_135m", "C4", 64)
        else:
            values = [percent(swap[c][m], recovery["C4", 64, c]["n"]) for c in CONDITIONS]
        lines.append((m, values + [mean(values)]))
    show("Table 10  Code and decoder (%)", CONDITIONS + ["mean"], rates(lines))

    claims = rows("claims")
    for b in [64, 32]:
        a = [r for r in recovery.values() if int(r["bits"]) == b]
        n = sum(int(r["n"]) for r in a)
        total = sum(int(r["mendmark_135m"]) for r in a)
        lines = []
        for r in claims:
            if int(r["bits"]) != b:
                continue
            assert int(r["n"]) == n
            right = [percent(r["right_" + v], n) for v in ("1e-2", "1e-3", "1e-4", "1e-6")]
            wrong = [percent(r["wrong_" + v], n) for v in ("1e-2", "1e-3", "1e-4", "1e-6")]
            lines.append((r["method"], [f"{x:.1f}" for x in right] + [f"{x:.2f}" for x in wrong]))
        show(
            f"Table 12  {b} bits, right and wrong claims (% of {n} texts)",
            [p + v for p in ("R", "W") for v in ("1e-2", "1e-3", "1e-4", "1e-6")],
            lines,
        )
        print(f"MendMark recovered {total} of {n} messages ({percent(total,n):.1f}%).")


if __name__ == "__main__":
    main()
