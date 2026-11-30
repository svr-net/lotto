"""Append the draws missing from data/uk_lotto_full.csv, from lottery.co.uk's per-draw result pages.

Usage: python -I scripts/fetch_lottery_co_uk.py [--csv data/uk_lotto_full.csv] [--check]

Use this when lottery.co.uk/merseyworld (scripts/fetch_merseyworld.py) is unreachable. Each draw night's page
(https://www.lottery.co.uk/lotto/results-DD-MM-YYYY) gives, per round, the six balls in the order drawn, the bonus
ball, the machine and the ball set, and the night's Match 6 prize and winners. Nights are the Wednesdays and Saturdays
after the last date in the CSV, up to today; a night without a page yet ends the run. Draw numbers follow on from
the CSV's last one. --check re-fetches the CSV's last night instead and reports whether it matches, appending nothing.
"""
import argparse, csv, html, re, sys, urllib.error, urllib.request
from datetime import date, timedelta

PAGE = "https://www.lottery.co.uk/lotto/results-{d:%d-%m-%Y}"
HEAD = ["draw_no", "date", "round", "n1", "n2", "n3", "n4", "n5", "n6", "bonus", "jackpot", "wins", "machine", "ball_set",
        "d1", "d2", "d3", "d4", "d5", "d6"]


def fetch(d):
    req = urllib.request.Request(PAGE.format(d=d), headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def balls(block, rnd):
    main = [int(x) for x in re.findall(rf'lotto-ball-round-{rnd}[^"]*">(\d+)<', block)]
    bonus = [int(x) for x in re.findall(rf'lotto-bonus-ball-round-{rnd}[^"]*">(\d+)<', block)]
    return main, bonus


def per_round(text, label):  # "Round 1: X & Round 2: Y" -> {1: X, 2: Y}
    m = re.search(rf"<strong>{label}:</strong>(.*?)</td>", text, re.S)
    if not m:
        raise ValueError(f"no {label}")
    return {int(k): v.strip() for k, v in re.findall(r"Round (\d):\s*([^&<]+)", html.unescape(m.group(1)))}


def parse(text, d):
    drawn = re.search(r'id="ballsDrawn".*?</span>\s*</td>', text, re.S)
    if not drawn:
        return None  # no result on the page yet
    sets, machines = per_round(text, "Ball Set Used"), per_round(text, "Ball Machine Used")
    m6 = re.search(r"<strong>Match 6</strong></td>(.*?)</tr>", text, re.S)
    cells = [re.sub(r"<[^>]+>|&pound;|,|\s", "", c) for c in re.findall(r"<td[^>]*>(.*?)</td>", m6.group(1), re.S)] if m6 else []
    digits = lambda c: re.sub(r"\D", "", c.split(".")[0])  # "Rollover0" -> "0"
    jackpot = digits(cells[0]) if cells else ""  # prize, round 1 winners, round 2 winners, total winners, fund
    wins = digits(cells[3]) if len(cells) >= 4 else ""
    rows = []
    for rnd in sorted(machines):
        order, bonus = balls(drawn.group(0), rnd)
        if len(order) != 6 or len(set(order)) != 6 or not all(1 <= b <= 59 for b in order) or len(bonus) != 1:
            raise ValueError(f"{d}: round {rnd}: bad balls {order} {bonus}")
        ball_set = re.sub(r"^L", "", sets[rnd])  # the CSV writes set "L1" as 1
        rows.append([d.isoformat(), rnd, *sorted(order), bonus[0], jackpot, wins, machines[rnd], ball_set, *order])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/uk_lotto_full.csv")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    old = list(csv.reader(open(a.csv, newline="")))
    if old[0] != HEAD:
        sys.exit(f"unexpected header in {a.csv}")
    last_no, last_date = int(old[-1][0]), date.fromisoformat(old[-1][1])
    if a.check:
        got = parse(fetch(last_date) or "", last_date)
        want = [r[1:] for r in old[1:] if r[1] == old[-1][1]]
        got = [[str(x) for x in r] for r in got or []]
        for g, w in zip(got, want):
            print("match" if g == w else f"differs:\n  page {g}\n  csv  {w}")
        return
    new, d = [], last_date
    while True:
        d += timedelta(days=1)
        if d > date.today():
            break
        if d.weekday() not in (2, 5):  # Wednesday, Saturday
            continue
        rows = parse(fetch(d) or "", d)
        if not rows:
            print(f"{d}: no result yet")
            break
        last_no += 1
        new += [[last_no, *r] for r in rows]
        print(f"{d}: draw {last_no}, " + "; ".join(f"round {r[1]} {r[11]} set {r[12]}: {r[13:]}" for r in rows))
    if new:
        with open(a.csv, "a", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(new)
    print(f"appended {len(new)} rounds to {a.csv}")


if __name__ == "__main__":
    main()
