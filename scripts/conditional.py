"""Conditional probability analysis of the 59-ball era: P(a number is drawn | a condition), and whether
conditioning predicts the next draw walk-forward.

    python -I scripts/conditional.py [--csv data/uk_lotto_full.csv] [--out results/conditional.json] [--start 2017-01-01]

Part 1, tables. For every condition below, over every round of the 59-ball era (draw 2066 on):
    the rounds and numbers that met it, how many of those numbers were drawn, P(drawn | condition), its lift over
    the unconditional P = 6/59, and an exact two-sided binomial p. Families with many cells (pairs, machines, ball
    sets, positions) are also tested as a whole (chi-square) and every p is adjusted for the number of tests within
    its family (Benjamini-Hochberg q).
      repeat k      the number was drawn k rounds before (k = 1..10)
      gap           rounds since the number was last drawn, in bins
      recent count  times drawn in the last 20 rounds
      neighbour     a number one either side was drawn in the round before
      final digit   a number with the same final digit was drawn in the round before
      same night    round 2 given round 1 of the same night (nights with two rounds)
      pair          P(j | i drawn in the same round), every pair
      machine       P(i | the machine), every machine and number
      ball set      P(i | the ball set)
      position      P(ball k of the order is i), every position
      odd / low     the count of odd (and of 1-29) numbers given the round before's: independence of the two
Part 2, prediction. From --start, before every round each conditional rule is estimated from the earlier rounds only
(lift of each number's current cell, shrunk toward 1 by a Beta prior: worth 50 observations, or set by empirical
Bayes from how much more the rule's cells vary than binomial noise would make them, re-estimated before every round), the 15 numbers with the
highest P(drawn | condition) are chosen, and the round is scored: rounds with 4+ of the six among the 15 (exact
binomial against 3.17%), and the log-probability the conditional P gave each number's outcome minus the
unconditional 6/59's (per round, sign-flip test, one-sided). "combined" multiplies the lifts of every rule
(naive Bayes). Every probability here is computed from the draws; nothing is set by hand.
"""
import argparse, csv, json, math, random
from collections import defaultdict
from datetime import date

POOL, PICK, SET = 59, 6, 15
P0 = PICK / POOL


# ---------------------------------------------------------------- exact tests, standard library only
def log_binom_pmf(n, k, p):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log1p(-p)


def binom_two_sided(n, k, p):  # sum of P(X = x) over every x no likelier than k
    if n == 0:
        return 1.0
    lk = log_binom_pmf(n, k, p) + 1e-9
    return min(1.0, sum(math.exp(lx) for lx in (log_binom_pmf(n, x, p) for x in range(n + 1)) if lx <= lk))


def binom_sf(n, k, p):  # P(X >= k)
    return min(1.0, sum(math.exp(log_binom_pmf(n, x, p)) for x in range(k, n + 1)))


def gammaq(a, x):  # regularised upper incomplete gamma Q(a, x)
    if x <= 0:
        return 1.0
    if x < a + 1:
        s = t = 1.0 / a
        ap = a
        for _ in range(10000):
            ap += 1
            t *= x / ap
            s += t
            if abs(t) < abs(s) * 1e-15:
                break
        return max(0.0, 1 - s * math.exp(-x + a * math.log(x) - math.lgamma(a)))
    b, c, d = x + 1 - a, 1e300, 1 / (x + 1 - a)
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return min(1.0, math.exp(-x + a * math.log(x) - math.lgamma(a)) * h)


def chi2_sf(x, df):
    return gammaq(df / 2, x / 2)


def bh(ps):  # Benjamini-Hochberg q-values, in the given order
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    q, run = [0.0] * m, 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        run = min(run, ps[i] * m / rank)
        q[i] = run
    return q


def hypergeom(N, K, n):  # P(k of n drawn are among K of N)
    return [math.comb(K, k) * math.comb(N - K, n - k) / math.comb(N, n) for k in range(n + 1)]


def contingency(table, expected_row):  # chi-square of observed counts against expected proportions, row by row
    chi, df = 0.0, 0
    for row in table:
        n = sum(row)
        if n == 0:
            continue
        for o, e in zip(row, expected_row):
            if e * n > 0:
                chi += (o - e * n) ** 2 / (e * n)
        df += len(row) - 1
    return chi, df


# ---------------------------------------------------------------- data
def load(path):
    rows = []
    for r in csv.DictReader(open(path, newline="")):
        if int(r["draw_no"]) < 2066:
            continue
        order = [int(r[f"d{k}"]) - 1 for k in range(1, 7)]
        rows.append({"date": r["date"], "draw_no": int(r["draw_no"]), "round": int(r["round"]), "set": frozenset(order), "order": order,
                     "machine": r["machine"].strip(), "ball_set": r["ball_set"].strip()})
    return rows


def cell(name, n, k, p=P0, **extra):
    return {"condition": name, "n": n, "drawn": k, "p_cond": k / n if n else None, "p_base": p, "lift": (k / n) / p if n else None,
            "p": binom_two_sided(n, k, p), **extra}


def with_q(cells):
    for c, q in zip(cells, bh([c["p"] for c in cells])):
        c["q"] = q
    return cells


# ---------------------------------------------------------------- part 1: the tables
def gap_bin(g):
    for lo, hi, name in ((1, 1, "1"), (2, 2, "2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 20, "11-20"), (21, 40, "21-40"), (41, 10**9, "41+")):
        if lo <= g <= hi:
            return name


def count_bin(c):
    return str(c) if c < 5 else "5+"


def features(R, t, last_seen, recent):
    """Every number's cell in each single-number rule before round t."""
    prev = R[t - 1]["set"] if t else frozenset()
    f = {}
    for i in range(POOL):
        g = t - last_seen[i] if last_seen[i] >= 0 else None
        f[i] = {
            "repeat 1": "yes" if i in prev else "no",
            "gap": gap_bin(g) if g else "never",
            "recent count": count_bin(recent[i]),
            "neighbour": "yes" if (i - 1 in prev or i + 1 in prev) and i not in prev else "no",
            "final digit": "yes" if any((j + 1) % 10 == (i + 1) % 10 and j != i for j in prev) else "no",
            "machine": R[t]["machine"] + ":" + str(i + 1),
            "ball set": R[t]["ball_set"] + ":" + str(i + 1),
        }
    return f


def tables(R):
    T = len(R)
    out = {}
    # repeat k
    cells = []
    for k in range(1, 11):
        n = d = 0
        for t in range(k, T):
            n += PICK
            d += len(R[t]["set"] & R[t - k]["set"])
        cells.append(cell(f"drawn {k} round{'s' if k > 1 else ''} before", n, d))
    out["repeat"] = with_q(cells)
    # gap, recent count, neighbour, final digit: walk the rounds
    acc = defaultdict(lambda: [0, 0])
    last_seen, W = [-1] * POOL, 20
    recent = [0] * POOL
    for t in range(T):
        if t > W:  # the window holds rounds t-W .. t-1
            for i in R[t - W - 1]["set"]:
                recent[i] -= 1
        if t >= 1:
            f = features(R, t, last_seen, recent)
            for i in range(POOL):
                for fam in ("gap", "recent count", "neighbour", "final digit"):
                    a = acc[(fam, f[i][fam])]
                    a[0] += 1
                    a[1] += i in R[t]["set"]
        for i in R[t]["set"]:
            last_seen[i] = t
            recent[i] += 1
    for fam, keys in (("gap", ["1", "2", "3-5", "6-10", "11-20", "21-40", "41+"]), ("recent count", ["0", "1", "2", "3", "4", "5+"]),
                      ("neighbour", ["yes", "no"]), ("final digit", ["yes", "no"])):
        label = {"gap": "last drawn {} rounds before", "recent count": "drawn {} times in the last 20 rounds",
                 "neighbour": "a neighbour drawn the round before: {}", "final digit": "same final digit drawn the round before: {}"}[fam]
        out[fam] = with_q([cell(label.format(k), *acc[(fam, k)]) for k in keys if acc[(fam, k)][0]])
    # same night: round 2 given round 1
    n = d = 0
    for t in range(1, T):
        if R[t]["date"] == R[t - 1]["date"]:
            n += PICK
            d += len(R[t]["set"] & R[t - 1]["set"])
    out["same night"] = with_q([cell("drawn in round 1 of the same night", n, d)])
    # pairs: P(j | i) = co-occurrences / rounds with i; expected 5/58
    occ = [0] * POOL
    co = defaultdict(int)
    for r in R:
        s = sorted(r["set"])
        for i in s:
            occ[i] += 1
        for a in range(PICK):
            for b in range(a + 1, PICK):
                co[(s[a], s[b])] += 1
    pe = (PICK - 1) / (POOL - 1)
    pairs = []
    for i in range(POOL):
        for j in range(i + 1, POOL):
            n_ = occ[i]  # trials: rounds with i; success: j also drawn (symmetric enough for a screen)
            pairs.append(cell(f"{j + 1} given {i + 1}", n_, co[(i, j)], pe, pair=[i + 1, j + 1]))
    with_q(pairs)
    exp_pair = T * math.comb(POOL - 2, PICK - 2) / math.comb(POOL, PICK)
    chi = sum((co[(i, j)] - exp_pair) ** 2 / exp_pair for i in range(POOL) for j in range(i + 1, POOL))
    df = math.comb(POOL, 2) - 1
    out["pair"] = {"chi2": chi, "df": df, "p": chi2_sf(chi, df), "expected_per_pair": exp_pair,
                   "significant_q05": sum(c["q"] < 0.05 for c in pairs), "top": sorted(pairs, key=lambda c: c["p"])[:12]}
    # machine, ball set: per group a 59-cell table; whole-family chi-square, and the strongest cells
    for fam, key in (("machine", "machine"), ("ball set", "ball_set")):
        groups = defaultdict(lambda: [0] * POOL)
        rounds = defaultdict(int)
        for r in R:
            rounds[r[key]] += 1
            for i in r["set"]:
                groups[r[key]][i] += 1
        per, cells = [], []
        for g in sorted(groups, key=lambda g: -rounds[g]):
            n_ = rounds[g]
            row = groups[g]
            e = n_ * P0
            chi = sum((o - e) ** 2 / e for o in row)  # numbers drawn per number: approx independent cells, df 58
            per.append({"group": g, "rounds": n_, "chi2": chi, "df": POOL - 1, "p": chi2_sf(chi, POOL - 1)})
            cells += [cell(f"{i + 1} on {fam} {g}", n_, row[i], group=g, number=i + 1) for i in range(POOL)]
        with_q(cells)
        tot_chi, tot_df = sum(x["chi2"] for x in per), sum(x["df"] for x in per)
        out[fam] = {"groups": with_q(per), "chi2": tot_chi, "df": tot_df, "p": chi2_sf(tot_chi, tot_df),
                    "significant_q05": sum(c["q"] < 0.05 for c in cells), "top": sorted(cells, key=lambda c: c["p"])[:12]}
    # position: ball k of the order is i, expected 1/59
    per, cells = [], []
    for k in range(PICK):
        row = [0] * POOL
        for r in R:
            row[r["order"][k]] += 1
        e = T / POOL
        chi = sum((o - e) ** 2 / e for o in row)
        per.append({"group": f"ball {k + 1}", "rounds": T, "chi2": chi, "df": POOL - 1, "p": chi2_sf(chi, POOL - 1)})
        cells += [cell(f"{i + 1} as ball {k + 1}", T, row[i], 1 / POOL, position=k + 1, number=i + 1) for i in range(POOL)]
    with_q(cells)
    out["position"] = {"groups": with_q(per), "chi2": sum(x["chi2"] for x in per), "df": sum(x["df"] for x in per),
                       "p": chi2_sf(sum(x["chi2"] for x in per), sum(x["df"] for x in per)),
                       "significant_q05": sum(c["q"] < 0.05 for c in cells), "top": sorted(cells, key=lambda c: c["p"])[:12]}
    # odd count and low count: this round's given the round before's, against the exact hypergeometric
    for fam, is_x, K in (("odd count", lambda i: (i + 1) % 2 == 1, 30), ("low count", lambda i: i < 29, 29)):
        h = hypergeom(POOL, K, PICK)
        table = [[0] * (PICK + 1) for _ in range(PICK + 1)]
        for t in range(1, T):
            a = sum(map(is_x, R[t - 1]["set"]))
            b = sum(map(is_x, R[t]["set"]))
            table[a][b] += 1
        keep = [k for k in range(PICK + 1) if h[k] * T > 20]  # pool the sparse tails into their neighbours
        lo, hi = keep[0], keep[-1]
        def pool(v):
            return [sum(v[: lo + 1])] + v[lo + 1: hi] + [sum(v[hi:])]
        hp = pool(h)
        rows = [pool(table[a]) for a in range(PICK + 1)]
        rows = [pool([rows[a][j] for a in range(PICK + 1)]) for j in range(len(hp))]  # pool the conditioning side too
        rows = [list(r) for r in zip(*rows)]
        chi, df = contingency(rows, hp)
        out[fam] = {"chi2": chi, "df": df, "p": chi2_sf(chi, df), "expected": h,
                    "given_previous": [{"previous": a, "rounds": sum(table[a]), "mean": (sum(b * table[a][b] for b in range(PICK + 1)) / sum(table[a])) if sum(table[a]) else None}
                                       for a in range(PICK + 1)], "expected_mean": PICK * K / POOL}
    return out


# ---------------------------------------------------------------- part 2: walk-forward prediction
RULES = ["repeat 1", "gap", "recent count", "neighbour", "final digit", "machine", "ball set"]


def sign_flip(d, B=20000, seed=1):
    rng = random.Random(seed)
    obs = sum(d)
    ge = 0
    for _ in range(B):
        s = sum(x if rng.random() < 0.5 else -x for x in d)
        ge += s >= obs - 1e-12
    return (ge + 1) / (B + 1)


def eb_strength(cells, p=P0):
    """Empirical Bayes: how strongly to shrink each cell's rate toward p. The spread of the cells' rates beyond what
    binomial noise gives (DerSimonian-Laird moment estimate tau^2) sets a Beta prior worth p(1-p)/tau^2 - 1 draws;
    no excess spread means no conditioning at all."""
    cells = [(n, k) for n, k in cells if n > 0]
    if len(cells) < 2:
        return 1e12
    N = sum(n for n, _ in cells)
    Q = sum((k - n * p) ** 2 / (n * p * (1 - p)) for n, k in cells)
    denom = N - sum(n * n for n, _ in cells) / N
    tau2 = (Q - (len(cells) - 1)) * p * (1 - p) / denom if denom > 0 else 0
    return max(1.0, p * (1 - p) / tau2 - 1) if tau2 > 1e-12 else 1e12  # at least one observation's worth


def predict(R, start, prior=None):
    T = len(R)
    acc = {r: defaultdict(lambda: [0, 0]) for r in RULES}
    last_seen, recent, W = [-1] * POOL, [0] * POOL, 20
    names = RULES + ["combined"]
    res = {n: {"rounds": 0, "hits4": 0, "dlog": []} for n in names}
    strength = {r: [] for r in RULES}
    for t in range(T):
        if t > W:  # the window holds rounds t-W .. t-1
            for i in R[t - W - 1]["set"]:
                recent[i] -= 1
        f = features(R, t, last_seen, recent)
        if t >= 1 and R[t]["date"] >= start:
            lifts = {}
            for r in RULES:  # P(drawn | the number's cell), shrunk toward P0 by a Beta prior (fixed, or empirical Bayes)
                a = prior if prior is not None else eb_strength(acc[r].values())
                strength[r].append(a)
                lifts[r] = [((acc[r][f[i][r]][1] + a * P0) / (acc[r][f[i][r]][0] + a)) / P0 for i in range(POOL)]
            lifts["combined"] = [math.prod(lifts[r][i] for r in RULES) for i in range(POOL)]
            drawn = R[t]["set"]
            for n in names:
                L = lifts[n]
                z = sum(L) / POOL  # rescale so the 59 probabilities still add to 6
                q = [min(0.999, P0 * l / z) for l in L]
                top = sorted(range(POOL), key=lambda i: (-q[i], i))[:SET]
                hit = len(drawn & set(top)) >= 4
                d = sum(math.log(q[i] / P0) if i in drawn else math.log((1 - q[i]) / (1 - P0)) for i in range(POOL))
                o = res[n]
                o["rounds"] += 1
                o["hits4"] += hit
                o["dlog"].append(d)
        if t >= 1:  # learn this round only after predicting it
            for r in RULES:
                for i in range(POOL):
                    a = acc[r][f[i][r]]
                    a[0] += 1
                    a[1] += i in R[t]["set"]
        for i in R[t]["set"]:
            last_seen[i] = t
            recent[i] += 1
    p4 = sum(math.comb(SET, k) * math.comb(POOL - SET, PICK - k) for k in range(4, PICK + 1)) / math.comb(POOL, PICK)
    out = {}
    for n, o in res.items():
        s = sum(o["dlog"])
        out[n] = {"rounds": o["rounds"], "hits4": o["hits4"], "rate4": o["hits4"] / o["rounds"], "chance4": p4,
                  "p4": binom_sf(o["rounds"], o["hits4"], p4), "log_score_vs_base": s, "p_log": sign_flip(o["dlog"], seed=len(n))}
        if n in strength:  # the share of rounds where the data supported any conditioning, and the median prior then
            used = sorted(x for x in strength[n] if x < 1e11)
            out[n]["conditioned_share"] = len(used) / len(strength[n])
            out[n]["median_prior"] = used[len(used) // 2] if used else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/uk_lotto_full.csv")
    ap.add_argument("--out", default="results/conditional.json")
    ap.add_argument("--start", default="2017-01-01")
    a = ap.parse_args()
    R = load(a.csv)
    res = {"rounds": len(R), "first": R[0]["date"], "last": R[-1]["date"], "p_base": P0, "tables": tables(R), "start": a.start,
           "prediction": {"fixed prior 50": predict(R, a.start, 50.0), "empirical Bayes": predict(R, a.start)}}
    json.dump(res, open(a.out, "w"), indent=1)
    t = res["tables"]
    print(f"{len(R)} rounds, {R[0]['date']} to {R[-1]['date']}; P(drawn) = 6/59 = {P0:.4f}")
    for fam in ("repeat", "gap", "recent count", "neighbour", "final digit", "same night"):
        print(f"\n{fam}")
        for c in t[fam]:
            print(f"  {c['condition']:<48} n {c['n']:>6}  P {c['p_cond']:.4f}  lift {c['lift']:.3f}  p {c['p']:.3f}  q {c['q']:.3f}")
    for fam in ("pair", "machine", "ball set", "position"):
        x = t[fam]
        print(f"\n{fam}: chi2 {x['chi2']:.1f} on {x['df']} df, p {x['p']:.3f}; cells with q < 0.05: {x['significant_q05']}")
        for g in x.get("groups", []):
            print(f"  {g['group']:<12} rounds {g['rounds']:>5}  chi2 {g['chi2']:7.1f}  p {g['p']:.3f}  q {g['q']:.3f}")
        for c in x["top"][:5]:
            print(f"  strongest: {c['condition']:<28} n {c['n']:>5} drawn {c['drawn']:>4}  P {c['p_cond']:.4f}  lift {c['lift']:.3f}  p {c['p']:.4f}  q {c['q']:.3f}")
    for fam in ("odd count", "low count"):
        x = t[fam]
        print(f"\n{fam} given the round before's: chi2 {x['chi2']:.1f} on {x['df']} df, p {x['p']:.3f}; expected mean {x['expected_mean']:.3f}")
        print("  " + "  ".join(f"prev {g['previous']}: {g['mean']:.2f} ({g['rounds']})" for g in x["given_previous"] if g["rounds"]))
    for how, pr in res["prediction"].items():
        print(f"\nwalk-forward from {a.start}, {how}: the 15 numbers with the highest P(drawn | condition), learned from earlier rounds only")
        for n, o in pr.items():
            extra = f"  conditioned {100 * o['conditioned_share']:.0f}% of rounds" if "conditioned_share" in o else ""
            print(f"  {n:<14} rounds {o['rounds']}  4+ {o['hits4']:>3} ({100 * o['rate4']:.2f}% vs {100 * o['chance4']:.2f}%, p {o['p4']:.3f})"
                  f"  log score vs 6/59 {o['log_score_vs_base']:+8.2f} nats (p {o['p_log']:.3f}){extra}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
