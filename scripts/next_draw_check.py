"""Check a fresh run before it is published, and summarise it: the new draws, how the wheel did on them, the next wheel.

Usage: python -I scripts/next_draw_check.py --since DRAW_NO [--summary out.md]

Exits non-zero, publishing nothing, when the run is not ready: results/assimilation.json or results/conditional.json
missing or unreadable, a NaN or infinity anywhere in them, the next wheel not 15 numbers in 15 lines of six, the
wheel not for a night after the last draw, the wheel exports not matching it, or the report not carrying it.
DRAW_NO is the last draw before this run fetched new ones; the summary covers the draws after it.
"""
import argparse, csv, json, math, sys


def finite(x, path="$"):
    if isinstance(x, float) and not math.isfinite(x):
        raise ValueError(f"{path} is {x}")
    if isinstance(x, dict):
        for k, v in x.items():
            finite(v, f"{path}.{k}")
    if isinstance(x, list):
        for i, v in enumerate(x):
            finite(v, f"{path}[{i}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", type=int, required=True)
    ap.add_argument("--summary")
    a = ap.parse_args()
    problems = []
    try:
        A = json.load(open("results/assimilation.json"), parse_constant=lambda c: float(c))
        C = json.load(open("results/conditional.json"), parse_constant=lambda c: float(c))
        finite(A)
        finite(C)
    except Exception as e:  # unreadable or not finite: nothing else can be checked
        sys.exit(f"not ready: {e}")
    R, N = A["real"], A["real"]["next"]
    rows = list(csv.DictReader(open("data/uk_lotto_full.csv", newline="")))
    last = rows[-1]
    if A["last_draw"] != last["date"]:
        problems.append(f"results end at {A['last_draw']}, the data at {last['date']}")
    if not N["night"] > last["date"]:
        problems.append(f"the wheel is for {N['night']}, not after the last draw {last['date']}")
    if len(N["numbers"]) != 15 or len(set(N["numbers"])) != 15 or not all(1 <= x <= 59 for x in N["numbers"]):
        problems.append(f"the wheel's numbers are {N['numbers']}")
    if len(N["lines"]) != 15 or not all(len(l) == 6 and set(l) <= set(N["numbers"]) for l in N["lines"]):
        problems.append("the wheel's lines are not 15 lines of six of its numbers")
    exported = [list(map(int, l.split(",")[1:])) for l in open("results/exports/wheel.csv").read().splitlines()[1:]]
    if exported != N["lines"]:
        problems.append("results/exports/wheel.csv does not match the wheel")
    if N["night"] not in open("results/exports/wheel_app.txt").read():
        problems.append("results/exports/wheel_app.txt is not for the wheel's night")
    report = open("results/report.html").read()
    if json.dumps(N["numbers"], separators=(",", ":")) not in report:
        problems.append("results/report.html does not carry the wheel")
    if problems:
        sys.exit("not ready:\n  " + "\n  ".join(problems))

    new = [r for r in rows if int(r["draw_no"]) > a.since]
    played = {(p["date"], p["round"]): p for p in R.get("recent", {}).get("rounds", [])}
    out = [f"## UK Lotto: wheel for {N['night']}", ""]
    if new:
        out += ["### New draws, and the wheel chosen before them", "",
                "| Draw | Date | Round | Machine | Set | Drawn, in order | Among the 15 | Best line | Prizes |", "|---|---|---|---|---|---|---|---|---|"]
        for r in new:
            p = played.get((r["date"], int(r["round"])))
            order = ", ".join(r[f"d{k}"] for k in range(1, 7))
            got = f"{p['in15']} | {p['best']} | £{p['prizes']}" if p else "– | – | –"
            out.append(f"| {r['draw_no']} | {r['date']} | {r['round']} | {r['machine']} | {r['ball_set']} | {order} | {got} |")
        out.append("")
    else:
        out += ["No new draws since the last run.", ""]
    M = R["models"]
    out += [f"### The wheel for {N['night']}", "",
            f"**{' '.join(map(str, N['numbers']))}**: 15 lines, £{2 * len(N['lines'])} a draw.",
            f"The mixture's own chance of 4+ of the six among them: {100 * N['forecast4']:.2f}% ± {100 * N.get('forecast4_se', 0):.2f}% "
            f"(any 15: {100 * A['chance']['rate4']:.2f}%).", "",
            f"### Backtest, {R['rounds']:,} rounds from {R['first_night']}", "",
            "| Forecast | 4+ of 15 | p | Log score vs fair (nats) | Weight |", "|---|---|---|---|---|"]
    W = R["mixture_weights"]
    for n, m in M.items():
        w = f"{100 * W[n]:.1f}%" if n in W else "–"
        out.append(f"| {n} | {100 * m['rate4']:.2f}% | {m['p4']:.3f} | {m['log_lik_ratio']:+.2f} | {w} |")
    out += ["", f"Chance: {100 * A['chance']['rate4']:.2f}%. Report: https://svr-net.github.io/lotto/"]
    text = "\n".join(out) + "\n"
    if a.summary:
        open(a.summary, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
