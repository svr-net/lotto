# lotto

One 15-number wheel for the UK Lotto (6 from 59), and one play of 15 numbers and 4 Lucky Stars for EuroMillions (5 from
50 and 2 from 12): the conditional rules' means and variances encoded in an elliptic conformal geometry and learned
walk-forward with forward differentials, beside the forecasts of a particle filter, neural networks, radix digits and a
reverse-engineered machine, all learned from every real draw and scored walk-forward. The report is published at
https://svr-net.github.io/lotto/, with a tab for each game and an About tab that explains everything on the page.

The pipeline, the fetcher, the run's check, the report and the tests are C++; how other EuroMillions players choose is
learned in [Synaptic](https://github.com/svr-net/synaptic).

## What's here

- `data/uk_lotto_full.csv`: every draw since 1994, with the order the balls came out, from lottery.merseyworld.com
  (`fetch --merseyworld` rewrites it; the site now answers automated requests with a challenge, so `--html` reads a
  saved copy of its page). `fetch` appends the missing nights from lottery.co.uk (from draw 3227 on). The two sources
  agree on every set drawn but not always on the order the balls came out: over the 16 nights to 21 Nov 2026 they
  differ in 18 of 32 rounds, nearly every second round, and on the machine and ball set on 3 nights.
  `fetch --check` compares the CSV's last night with lottery.co.uk.
- `data/euromillions_full.csv`: every EuroMillions draw since the first (13 February 2004) from lottery.co.uk, with the
  order the balls and stars came out, the machine and ball set (unknown for 6 draws) and what one UK winner of each prize
  tier was paid (0: no UK winner or no such tier that night; the jackpot as it stood). `fetch --game euromillions`
  appends the new nights, and writes the whole file when there is none.
- `sim/`: the sources, built by `sim/Dockerfile`.
  - One engine for every pool of balls: `games.hpp` holds each pool's sizes, windows, wheel design and columns (UK Lotto's
    59; EuroMillions' 50 main numbers, and its 12 Lucky Stars), and the engine's headers compile once per pool, in the
    namespace of the pool named by `GAME`. What follows is written for UK Lotto; the other pools run the same code.
  - `euromillions.cpp`: EuroMillions' driver. It studies the main numbers (every draw since 2004) and the Lucky Stars
    (every draw since 27 September 2016, when they became 12) separately (`euro_main.cpp`, `euro_stars.cpp`, over
    `engine.hpp` and `pool.hpp`), scored walk-forward from 2018. `euromillions.hpp` plays them together: the 15 numbers
    and 4 stars the encoding scores highest once the balls other players crowd onto are marked down, in 12 lines at
    £2.50: every number on four, no three numbers on two, and every pair of the 4 stars twice. When four of the drawn
    are among the 15, three are on a line in 77% of cases ("3 if 4" for certain takes 25 lines, the fewest found). Every
    past draw is priced with what its tiers paid in the UK that night. Writes `results/euromillions.json`, the exports and the report, then checks the run.
  - `crowd.synaptic`: how other EuroMillions players choose, from what the winners were paid. A prize is its tier's pool
    divided by its winners, so minus its log, less the tier's usual level, is the crowd of the balls drawn, each weighted
    by the tier's matches; one Kalman step per prize learns all 62 balls' crowds, walk-forward. From 2018 on, its forecast
    explains 58 to 78% of the variance of ten tiers' prizes (27 to 42% for 4 + 2). The crowd has eight votes against a ball,
    beside the wheel's four models (`CROWD_VOTES` in `games.hpp`). Every play since 2018 priced on all later draws, and
    the tiers' wins held at the same numbers, prizes are 18% (± 1%) higher than without it, in both halves of the record
    (four votes: 14%), as much as with a crowd known in hindsight; leaning towards the crowd loses 10%. It is a Synaptic
    library (`crowd.a`, `crowd.h`) that `euromillions.hpp` calls; `synaptic.sh` fetches the Synaptic release that builds it.
  - `assimilate.cpp`: UK Lotto's driver, over `pipeline.hpp` and `uk_lotto.hpp`. Before every real draw night of the 59-ball era it makes six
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
    likely to hold 4+ of the six. The wheel is the 15 that the conditional variance encoding in an elliptic conformal
    geometry scores highest (`ecga.hpp`, below), laid out as a "3 if 4" wheel (15 lines, a 3-match line whenever 4 of the six are among the 15); its record is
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
    the last round; odd and low, by the last round's balance; the last bonus ball (in EuroMillions the last Lucky
    Stars, and for the stars the last main numbers); every pair (i given j in the last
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
    are in the results and on the game's tab of the report.
  - `ecga.hpp`, `jet.hpp`: the wheel, adaptive conditional variance encoding in an elliptic conformal geometry.
    For every rule before the night and every number, the cell's conditional mean and variance of the log rate (exact
    for its Beta posterior; the machine, ball set and pairing averaged over the night's schedule forecast, with the law
    of total variance). Grade-isolated blocks: grade 1 the means, grade 2 the log variances, grade 3 the mean over its
    spread (smoothly gated). Each block is mapped conformally onto a sphere of learned curvature kappa in [0.05, 5]; a
    number's score is minus its elliptic distances to each grade's learned control point, scaled by conformal factors
    exp(s_k) with grade 1 as reference. The output is the 1-jet (Phi, dPhi(v)), v the number's own conditional standard
    deviation, and the wheel ranks Phi - rho |dPhi(v)|, rho learned. The loss: the six drawn (softmax), plus
    conditional dispersion, an anti-collapse floor, grade leakage, anchor norm, gauge and curvature terms with
    primal-dual multipliers. A fused kernel computes each score as a 1-jet over the 13 quantities it depends on and
    chains the loss back to the parameters in closed form: scores, loss and gradient in one pass. After each night, two
    Adam steps on 16 past nights drawn alike from the whole history, anchors and curvature on the slow timescale; four
    models, their standardised scores summed; the 15 highest are the wheel.
  - `recalibrate.hpp`: the trial beside the Lucky Stars, the wheel's parameters recalibrated by solving backwards from the
    draws; the trial beside UK Lotto's wheel gives the neural networks' forecast two votes (`games.hpp` sets both). Trials are
    recorded on every new draw (`trial` in the results, "Two ways of choosing" on the page) and never played.
  - `fetch.cpp`, `sources.hpp`: the fetcher and the two sources' readers (curl and string search).
  - `tests.cpp`: the tests: the pipeline on small budgets, a planted bias found and a fair machine left alone, a
    planted machine bias reverse-engineered, planted followers, pairs and triplets found by the conditional rules,
    numbers drawn more often found by the wheel, its forward differentials against finite differences, a planted crowd
    found from the prizes alone, one core
    against the lock-free threads, the wheel, EuroMillions' play priced line by line and its pools' planted numbers, the
    report and the runs' checks, the sources' readers, the dates and the exact tests.
  - `kernel.hpp`, `threads.hpp`, `models.hpp`, `data.hpp`, `common.hpp`, `report.hpp`: the fused Monte Carlo kernel (C++
    and WGSL), the lock-free multi-core backend, the wheel and exact probabilities, the data reader, dates and files, the
    report page.
  - `web.cpp`: a thin WebAssembly wrapper the report calls to simulate UK Lotto's wheel on the viewer's device, on the
    CPU or on WebGPU; both give the same histograms.
- `results/assimilation.json`: the results, including the wheel's round-by-round record over the last six months
  and by year, and the conditional rules' tables; `results/euromillions.json`, the same for each of
  EuroMillions' pools and the play; `results/report.html`, the report on both; `results/exports/`: `wheel_app.txt` and
  `wheel.csv` (the wheel's lines), `euromillions_app.txt` and `euromillions.csv` (the play's) and `lotto_sim.wasm`.
- `tests/web_sim_check.js`: the report in headless Chromium (Playwright), served as Pages serves it: no page errors,
  the simulator's WebAssembly and WebGPU give the same histograms, both games' tabs have the
  same sections and show their play, record and tables as the results have them, and About is there.
- `mc/`: Monte Carlo option pricing in WGSL, with its own Dockerfile and [README](mc/README.md); separate from the games.

## Running

```sh
docker build --network=host --target native --output type=local,dest=sim/bin sim       # sim/bin/assimilate, euromillions, fetch, tests (static)
docker build --network=host --target web --output type=local,dest=results/exports sim  # lotto_sim.wasm
./sim/bin/fetch                         # append the new nights to data/uk_lotto_full.csv
./sim/bin/fetch --game euromillions     # and to data/euromillions_full.csv
./sim/bin/assimilate                    # results/assimilation.json, the exports and results/report.html, then the check
./sim/bin/euromillions                  # the same for EuroMillions: results/euromillions.json, its exports, the report
./sim/bin/tests                         # the tests (names as arguments run only those)
node tests/web_sim_check.js             # the report in a browser
```

Or without Docker, on Linux with glibc 2.39 and g++ 13 or newer: the steps are `.github/workflows/next-draw.yml`'s
("Build"). `./sim/bin/assimilate --only-report 1` rebuilds the report from the results as they are.

Merging to `main` publishes the report to GitHub Pages (`.github/workflows/pages.yml`).

After every draw night it runs by itself (`.github/workflows/next-draw.yml`: Tuesday and Friday for EuroMillions,
Wednesday and Saturday for UK Lotto, at 22:41 UTC, and again the next morning at 07:13 UTC). It builds the programs, fetches
both games' new draws from lottery.co.uk, reruns the whole pipeline of the game that was drawn, which checks itself, and
runs the tests. It then commits the data and results to `main` and republishes the report. Each run's page in the
Actions tab summarises the night: the new draws, how the wheel or the play did on them and the next one. A failed run
commits nothing, and GitHub emails the failure. To run it by hand, use "Run workflow" in the Actions tab; tick "force"
to rerun both games without new draws.
