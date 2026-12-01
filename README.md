# lotto

One 15-number wheel for the UK Lotto (6 from 59), chosen by radix digits, a reverse-engineered machine and a neural
network over a particle filter, learned from every real draw and scored walk-forward against chance. The report is published at
https://svr-net.github.io/lotto/.

## What's here

- `data/uk_lotto_full.csv`: every draw since 1994, with the order the balls came out (`scripts/fetch_merseyworld.py`
  updates it). When merseyworld is unreachable, `scripts/fetch_lottery_co_uk.py` appends the missing nights from
  lottery.co.uk instead (from draw 3227 on). The two sources agree on every set drawn but not always on the order the
  balls came out: over the 16 nights to 21 Nov 2026 they differ in 18 of 32 rounds, nearly every second round, and on
  the machine and ball set on 3 nights. `--check` compares the CSV's last night with lottery.co.uk.
- `sim/`: everything is computed in C++, built on Alpine by `sim/Dockerfile`.
  - `assimilate.cpp`: the driver. Before every real draw night of the 59-ball era it makes six forecasts from the
    draws before it, and every round that night resets them:
    - a Rao-Blackwellised particle filter (`assimilate.hpp`): the machine as a hidden state, its bias scale and drift
      learned, updated on the exact probability of each draw's order;
    - a family of 18 small neural networks (`nn.hpp`, MLP + Adam; two widths, three learning rates, three penalties)
      whose output is a distribution over machines (a mean nudge to the filter's forecast and a spread, per number)
      from its uncertainty, gaps, recent and first-ball counts, the radix digits and the machine forecast; their
      probabilities and training are adaptive nested Monte Carlo (machines sampled from the distribution, more of
      them until the estimate's error is below tolerance, each machine's draw exact), weighted by their real predictions;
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
    likely to hold 4+ of the six; they are laid out as a "3 if 4" wheel (15 lines, a 3-match line whenever 4 of the
    six are among the 15). Each forecast also states its own chance of 4+ for its 15, given what it knew before the
    night (Rao-Blackwellised: the first three balls simulated, the last three summed over exactly, about six times
    less noise than counting simulated draws); round by round these stated chances are checked for calibration
    (exact Poisson-binomial) and scored against the exact chance any 15 have (Brier and log score). The same pipeline runs on simulated machines with a planted bias, to show what it finds
    when there is something to find (on every machine, or on one machine only). Every hypothesis, ball position
    included, is also tested on its own against 100 fair histories with the real machines and ball sets.
    Nothing is tuned by hand.
  - `conditional.hpp`: conditional probability, the sixth forecast: P(a number is drawn | a condition) for repeats,
    gaps, recent counts, neighbours, final digits, the machine and the ball set, learned on every real draw, each rule
    shrunk by empirical Bayes (no conditioning unless its cells vary more than chance gives), every rule and their
    product weighted by their real predictions; the combined lift is also a network input.
  - `kernel.hpp`, `threads.hpp`, `models.hpp`, `data.hpp`: the fused Monte Carlo kernel (C++ and WGSL), the lock-free
    multi-core backend, the wheel and exact probabilities, the data reader.
  - `web.cpp`: a thin WebAssembly wrapper the report calls to simulate the wheel on the viewer's device, on the CPU or
    on WebGPU; both give the same histograms.
- `results/assimilation.json`: the results, including the wheel's round-by-round record over the last six months
  (the report's "Last 6 months" tab); `results/exports/`: `wheel_app.txt` and `wheel.csv` (the wheel's lines)
  and `lotto_sim.wasm`.
- `scripts/conditional.py` -> `results/conditional.json`: conditional probability analysis (the report's "Conditional"
  tab). P(a number is drawn | a condition) for repeats, gaps, recent counts, neighbours, final digits, pairs, machines,
  ball sets and ball positions, with exact tests adjusted for multiple comparisons. Each rule is also used
  walk-forward to predict the next round, its conditional probabilities shrunk by empirical Bayes.
- `scripts/build_report.py` puts the results into `results/report_template.html` -> `results/report.html`.
- `tests/`: `python -m pytest` (runs the C++ binaries).

## Running

```sh
docker build --network=host --target native --output type=local,dest=sim/bin sim       # sim/bin/assimilate (static)
docker build --network=host --target web --output type=local,dest=results/exports sim  # lotto_sim.wasm
python -I scripts/fetch_merseyworld.py
./sim/bin/assimilate                    # results/assimilation.json and the wheel's exports, ~5 min
python scripts/build_report.py
```

Merging to `main` publishes the report to GitHub Pages (`.github/workflows/pages.yml`).

After every draw night it runs by itself (`.github/workflows/next-draw.yml`, Wednesday and Saturday at 22:41 UTC, and
again the next morning at 07:13 UTC). It fetches the new draws from lottery.co.uk, rebuilds and reruns the whole
pipeline, and checks the run with `scripts/next_draw_check.py` and the tests. It then commits the data and results to
`main` and republishes the report. Each run's page in the Actions tab summarises the night: the new draws, how the
wheel did on them and the next wheel. A failed run commits nothing, and GitHub emails the failure. To run it by hand,
use "Run workflow" in the Actions tab; tick "force" to rerun without new draws.

Every line of six numbers has the same chance of winning. Nothing here changes that.
