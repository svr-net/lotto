# lotto

One 15-number wheel for the UK Lotto (6 from 59): the 15 numbers the conditional rules make most probable, every
event before the night counted in full and recent rounds weighing more, beside the forecasts of a particle filter,
neural networks, radix digits and a reverse-engineered machine, all learned from every real draw and scored
walk-forward. The report is published at https://svr-net.github.io/lotto/.

Everything is C++: the pipeline, the fetcher, the run's check, the report and the tests.

## What's here

- `data/uk_lotto_full.csv`: every draw since 1994, with the order the balls came out, from lottery.merseyworld.com
  (`fetch --merseyworld` rewrites it; the site now answers automated requests with a challenge, so `--html` reads a
  saved copy of its page). `fetch` appends the missing nights from lottery.co.uk (from draw 3227 on). The two sources
  agree on every set drawn but not always on the order the balls came out: over the 16 nights to 21 Nov 2026 they
  differ in 18 of 32 rounds, nearly every second round, and on the machine and ball set on 3 nights.
  `fetch --check` compares the CSV's last night with lottery.co.uk.
- `sim/`: the C++, built on Alpine by `sim/Dockerfile`.
  - `assimilate.cpp`: the driver, over `pipeline.hpp`. Before every real draw night of the 59-ball era it makes six
    forecasts from the draws before it, and every round that night resets them:
    - a Rao-Blackwellised particle filter (`assimilate.hpp`): the machine as a hidden state, its bias scale and drift
      learned, updated on the exact probability of each draw's order;
    - a family of 18 small neural networks (`nn.hpp`, MLP + Adam; two widths, three learning rates, three penalties)
      whose output is a distribution over machines (a mean nudge to the filter's forecast and a spread, per number)
      from its uncertainty, gaps, recent and first-ball counts, the radix digits, the machine forecast and the
      conditional log-lift; their probabilities and training are adaptive nested Monte Carlo (machines sampled from
      the distribution, more of them until the estimate's error is below tolerance, each machine's draw exact),
      weighted by their real predictions;
    - 80 radix strategies (`radix.hpp`): every number's digits in the first ten prime bases, hot, cold, overdue and
      early-ball rules, weighted by their real predictions;
    - the reverse-engineered machine (`reverse.hpp`): physical hypotheses (a bias per machine, per ball set, per
      pairing; repeats, neighbours and final digits of the last round), each a Bayesian model updated on every draw,
      with a forecast of which machine and ball set run next learned from the schedule;
    - conditional probability (`conditional.hpp`, below);
    - fair.
    Every forecast is a distribution over machines; how a machine becomes a draw is a separate map (`drawmap.hpp`):
    ball k of the six in proportion to its probability to a power beta_k per position (1 = Plackett-Luce), learned
    on its own, walk-forward, by a Laplace step on every real order. Scores, simulated draws and the networks'
    training all go through it.
    The mixture of the six, at equal prior weight and reweighted by every real draw, chooses the 15 numbers most
    likely to hold 4+ of the six. The wheel is the conditional rules' most probable 15 (`Conditional::wheel`, below),
    laid out as a "3 if 4" wheel (15 lines, a 3-match line whenever 4 of the six are among the 15); its record is
    every scored round with the 15 it would have chosen before that night. Each forecast also states its own chance of 4+ for its 15, given what it knew before the
    night (Rao-Blackwellised: the first three balls simulated, the last three summed over exactly, about six times
    less noise than counting simulated draws); round by round these stated chances are checked for calibration
    (exact Poisson-binomial) and scored against the exact chance any 15 have (Brier and log score). The same pipeline
    runs on simulated machines with a planted bias, to show what it finds when there is something to find (on every
    machine, or on one machine only). Every hypothesis, ball position included, is also tested on its own against 100
    fair histories with the real machines and ball sets. Nothing is tuned by hand.
    The driver then writes the report (`results/report_template.html` -> `results/report.html`), checks the run
    (readable, finite, a wheel of 15 for the next night, carried by the report) and, with `--since`, writes the
    night's summary.
  - `conditional.hpp`: conditional probability, the sixth forecast, 25 rules. 22 are P(a number is drawn | an event
    before the night): the number itself; drawn 1, 2 or 3 rounds back; the gap since last drawn; counts in the last 20
    and 100 rounds; its distance from each number of the last round, the same final digit or others of its decade in
    the last round; odd and low, by the last round's balance; the last bonus ball; every pair (i given j in the last
    round, or two rounds back) and every triplet (i given j and k both in the last round); the weekday; the machine,
    the ball set and the pairing that run the round, and what each drew the last time it ran. Every event is read as
    it stood before the night, for learning and forecasting alike. 3 are rules of ties, which numbers come out together
    in the same round: every pair, every triplet, and pairs by their distance (consecutive numbers), each class against
    the chance that its pairs are drawn, its counts scaled by their exact design effect (pairs that share a number are
    drawn together more often than independent ones). Classes of pairs by decade or by odd and low were tried and left
    out: their cells move together, so they conditioned on chance. A rule
    of ties is a machine with ties (`assimilate.hpp`): each ball's chance lifted by the balls already out that round, so
    it changes which sets of six are likely, and the draw map scores, samples and states the chance of 4+ through it
    exactly. Each rule's cells are shrunk towards chance by a Beta prior whose strength is averaged over, not
    estimated: every strength, and no conditioning at all (nine times as likely a priori as all of them together),
    weighted by the exact likelihood of the rule's cells, so chance patterns leave a rule
    near chance (a point estimate of the strength conditioned on chance a third of the time and lost about nine times
    as much on fair draws; even odds for no conditioning, about four times as much). Each rule is
    a forecast of its own; "combined" weighs every rule's log-lift by an exponent learned from the real orders (a
    Gaussian over the exponents, a Laplace step on every draw, from a prior of 0, at the scales the draws' evidence
    weighs), so rules are combined only as far as the draws support them. On fair simulated draws multiplying every
    lift (naive Bayes) loses about 80 nats; this, under one. The rules are weighted by their real predictions, the
    combined log-lift is a network input, and every rule's cells, with exact tests adjusted for multiple comparisons,
    are the report's "Conditional" tab, beside the ball-position and same-night families.
    The wheel is the 15 numbers the 22 rules before the night make most probable, every event counted in full and
    recent rounds weighing more: each cell also counts its rounds by recency (a round t rounds back weighs 2^(-t/H),
    for half-lives H of 13, 26, 52, 104, 208 and 416 rounds), its rate (k + a p) / (n + a) on those weights for
    smoothings a of 1, 3, 10 and 30; a number's score in a memory adds every rule's log-lift (a rule of the machine,
    the ball set or the pairing averaged over how often each ran in that memory), and every memory votes with its
    scores standardised. The 15 highest sums are the wheel.
  - `fetch.cpp`, `sources.hpp`: the fetcher and the two sources' readers (curl and string search).
  - `tests.cpp`: the tests: the pipeline on small budgets, a planted bias found and a fair machine left alone, a
    planted machine bias reverse-engineered, planted followers, pairs and triplets found by the conditional rules,
    numbers drawn more of late found by the wheel, one core against the lock-free threads, the wheel, the report and
    the run's check, the sources' readers, the dates and the exact tests.
  - `kernel.hpp`, `threads.hpp`, `models.hpp`, `data.hpp`: the fused Monte Carlo kernel (C++ and WGSL), the lock-free
    multi-core backend, the wheel and exact probabilities, the data reader and the draw calendar.
  - `web.cpp`: a thin WebAssembly wrapper the report calls to simulate the wheel on the viewer's device, on the CPU or
    on WebGPU; both give the same histograms.
- `results/assimilation.json`: the results, including the wheel's round-by-round record over the last six months
  (the report's "Last 6 months" tab) and the conditional rules' tables; `results/report.html`, the report;
  `results/exports/`: `wheel_app.txt` and `wheel.csv` (the wheel's lines) and `lotto_sim.wasm`.
- `tests/web_sim_check.js`: the report in headless Chromium (Playwright), served as Pages serves it: no page errors,
  the simulator's WebAssembly and WebGPU give the same histograms, the Conditional tab shows every rule.

## Running

```sh
docker build --network=host --target native --output type=local,dest=sim/bin sim       # sim/bin/assimilate, fetch, tests (static)
docker build --network=host --target web --output type=local,dest=results/exports sim  # lotto_sim.wasm
./sim/bin/fetch                         # append the new nights to data/uk_lotto_full.csv
./sim/bin/assimilate                    # results/assimilation.json, the exports and results/report.html, then the check
./sim/bin/tests                         # the tests (names as arguments run only those)
node tests/web_sim_check.js             # the report in a browser
```

Or with g++ alone: `g++ -std=c++20 -O3 -march=x86-64-v2 -Wall -Wextra -Werror -pthread -o sim/bin/assimilate
sim/assimilate.cpp`, and the same for `fetch` and `tests`. `./sim/bin/assimilate --only-report 1` rebuilds the
report from the results as they are.

Merging to `main` publishes the report to GitHub Pages (`.github/workflows/pages.yml`).

After every draw night it runs by itself (`.github/workflows/next-draw.yml`, Wednesday and Saturday at 22:41 UTC, and
again the next morning at 07:13 UTC). It builds the C++, fetches the new draws from lottery.co.uk, reruns the whole
pipeline, which checks itself, and runs the tests. It then commits the data and results to `main` and republishes
the report. Each run's page in the Actions tab summarises the night: the new draws, how the wheel did on them and the
next wheel. A failed run commits nothing, and GitHub emails the failure. To run it by hand, use "Run workflow" in the
Actions tab; tick "force" to rerun without new draws.

Every line of six numbers has the same chance of winning. Nothing here changes that.
