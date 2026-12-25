// The one 15-number wheel: conditional variance encoded in an elliptic conformal geometry and learned walk-forward
// (ecga.hpp), beside the forecasts of radix digits, a reverse-engineered machine and a neural network over a particle
// filter, reset to every real draw.
//
// Every real draw night of the 59-ball era, forecasts are made from the real draws before it only; after it, every
// round that night resets them. Nothing is set by hand to lean the result: each part is learned walk-forward.
//   particle filter   the machine as a hidden state (assimilate.hpp), Rao-Blackwellised: particles over the bias
//                     scale and drift memory (wide log-uniform priors), each tracking the 59 log-weights as a
//                     Gaussian updated on every real draw; resampling moves set by the effective sample size;
//   neural network    a distribution over machines around the filter's forecast, a mean nudge and a spread per number,
//                     from a small MLP (nn.hpp), estimated by adaptive nested Monte Carlo, on the filter's estimate and
//                     uncertainty, gaps, recent and first-ball counts and the radix digit lifts in every prime base,
//                     the conditional log-lift, inputs standardised by running statistics; its nested Monte Carlo
//                     centred on the filter's forecast times the conditional lift, its spread the filter's and the
//                     conditional cells' posterior uncertainty together; a family over learning rate and penalty, weighted by
//                     how well each predicted the real draws;
//   radix digits      80 digit strategies in the first ten prime bases (radix.hpp), weighted the same way;
//   reverse-engineered machine   the physical hypotheses of reverse.hpp that forecast sets (a bias per machine, per
//                     ball set, per pairing; repeats, neighbours, final digits of the last round), each learned on every
//                     real draw, the machine and set of the coming night forecast from the schedule, weighted the same way;
//   conditional       25 rules of conditional probability (conditional.hpp): P(a number is drawn | an event before the
//                     night) for 22 events (the number, its repeats, gaps, counts, distances, digits, the last round's
//                     bonus, odd and low counts, followers of a number or a pair, the weekday, the machine, the ball set
//                     and what they last drew) and 3 rules of ties, which pairs and triplets come out together in the
//                     same round (every pair, every triplet, and pairs by distance), each a machine whose balls lift
//                     the next ball's chance; learned on every real round, each rule shrunk towards
//                     chance by averaging over its prior strength; every rule and their learned combination an expert,
//                     weighted the same way; also a network input;
//   mixture           fair, filter, network, radix, machine and conditional at equal prior weight, then weighted by their
//                     real predictions.
//   draw map          every forecast is a distribution over machines; how a machine becomes a draw is mapped separately
//                     (drawmap.hpp), a power per position of the order learned on the real orders, and every score,
//                     simulated draw and network gradient goes through it.
// Inner loop: each forecast is simulated (thousands of draws of six) to choose its 15 numbers, those most often
// holding 4+ of the six (hill-climbing by swaps), and, on fresh draws, to state its own chance of 4+. The wheel is
// the 15 that the conditional variance encoding in an elliptic conformal geometry scores highest before each night
// (ecga.hpp), in 15 lines of the "3 if 4" design, at least one line matching 3 whenever 4 of the six are
// among them; its record is every scored round as it would have played it.
// Scored from --start: the exact log-probability each forecast gave the real set against fair's (sign-flip test),
// the real rounds with 4+ among its 15 and with a 3+ line, against exact chance; and each forecast's stated chance of
// 4+ for its 15 (Rao-Blackwellised: the first three balls simulated, the last three summed exactly), round by round:
// calibrated against what came (Poisson-binomial) and scored against exact chance (Brier, event log score).
// Reverse-engineering: every physical hypothesis's evidence on the real draws, ranked among --nulls fair histories with
// the real machines and ball sets (reverse.hpp).
// Validation: the same pipeline on simulated histories from a machine with six numbers made likelier by each
// --validate delta (0 = fair; "m" first: only on the most used machine), to show what it finds when there is
// something to find.
//
// The pipeline as functions, shared by the driver (assimilate.cpp) and the tests (tests.cpp): the walk-forward run, the
// validation cases, the results, the wheel's exports, the report (results/report_template.html with the results in it)
// and the check of a finished run with its summary of the night.
#pragma once
#include <cstdio>
#include <memory>

#include "conditional.hpp"
#include "ecga.hpp"
#include "nn.hpp"
#include "radix.hpp"
#include "reverse.hpp"
#include "threads.hpp"

struct Config {  // compute budget only: none of these leans the forecasts
    std::string start = "2017-01-01";
    int particles = 2048, samples = 4096, batches = 4, batch = 8;
    uint64_t seed = 2026;
    NestedMC nmc;  // the networks' adaptive nested Monte Carlo: tolerance, first and largest number of machines
};
constexpr int NN_H[] = {8, 16};                                               // the family of networks, weighted by the draws:
constexpr double NN_LR[] = {1e-4, 3e-4, 1e-3}, NN_PENALTY[] = {1, 10, 100};  // width x learning rate x penalty
constexpr int NN_GRID = int(std::size(NN_LR) * std::size(NN_PENALTY)), NETS = int(std::size(NN_H)) * NN_GRID;
inline int net_h(int k) { return NN_H[k / NN_GRID]; }
inline double net_lr(int k) { return NN_LR[k % NN_GRID / std::size(NN_PENALTY)]; }
inline double net_pen(int k) { return NN_PENALTY[k % std::size(NN_PENALTY)]; }
// the machine-aware part: the reverse-engineered hypotheses that forecast sets (ball position forecasts orders only)
constexpr int MAC[] = {MACHINE, BALL_SET, PAIR, REPEATS, NEIGHBOURS, DIGIT};
constexpr int NMAC = int(std::size(MAC));
constexpr int PARTS = 6, MODELS = PARTS + 1;  // fair, filter, network, radix, machine-aware, conditional; then the mixture of them
inline const char* MODEL_NAMES[MODELS] = {"fair", "particle filter", "filter + neural net", "radix digits", "reverse-engineered machine", "conditional probability", "mixture"};
constexpr int BASE_F = 7, COND_F = BASE_F + NBASES + 1;  // inputs: 7 base, the radix lifts, the machine forecast, the conditional log-lift

struct Calib { double forecast4 = 0, expected = 0, calib_p = 1, brier_skill = 0, event_log = 0, p_event = 1; };
struct Tally {
    std::vector<double> diff; int rounds = 0, hits4 = 0, line3 = 0, nights = 0;
    std::vector<double> f4; std::vector<char> y4;  // per round: the model's own chance of 4+ for its 15, chosen before the night, and whether 4+ came
    // the tests, computed once (20,000 sign flips of every round each): the console and the JSON both report them
    mutable bool tested = false, calibrated = false; mutable double p_better = 1; mutable Calib calib;
};
// How good the stated conditional chances P(4+ | the model's forecast) were, round by round, against the exact chance p4
// any 15 have. calib_p: two-sided, of the real count of 4+ rounds under the model's own chances (Poisson-binomial, exact);
// a low p means the stated chances were wrong, whatever they were. Brier skill and the event log score: above 0 when the
// stated chances beat p4's on the rounds that came, p_event from flipping the signs of the per-round differences.
inline Calib calibrate_(const Tally& T, double p4, uint64_t seed);
inline Calib calibrate(const Tally& T, double p4, uint64_t seed) {
    if (!T.calibrated) { T.calib = calibrate_(T, p4, seed); T.calibrated = true; }
    return T.calib;
}
inline double p_better(const Tally& T, uint64_t seed) {  // fair's differences are all 0, so its p is 1
    if (!T.tested) { T.p_better = sign_flip_p(T.diff, 20000, seed); T.tested = true; }
    return T.p_better;
}
inline Calib calibrate_(const Tally& T, double p4, uint64_t seed) {
    Calib c; const int n = int(T.f4.size()); if (!n) return c;
    std::vector<double> pb(n + 1, 0.0), d(n); pb[0] = 1;  // the distribution of the count of 4+ rounds under the stated chances
    double bs = 0, b0 = 0;
    for (int t = 0; t < n; t++) {
        const double f = std::clamp(T.f4[t], 1e-9, 1 - 1e-9); const int y = T.y4[t];
        for (int k = t + 1; k >= 0; k--) pb[k] = pb[k] * (1 - f) + (k ? pb[k - 1] * f : 0);
        c.expected += f; bs += (y - f) * (y - f); b0 += (y - p4) * (y - p4);
        d[t] = y ? std::log(f / p4) : std::log1p(-f) - std::log1p(-p4); c.event_log += d[t];
    }
    int h = 0; for (char y : T.y4) h += y;
    double lo = 0, hi = 0; for (int k = 0; k <= n; k++) { if (k <= h) lo += pb[k]; if (k >= h) hi += pb[k]; }
    c.forecast4 = c.expected / n; c.calib_p = std::min(1.0, 2 * std::min(lo, hi)); c.brier_skill = b0 > 0 ? 1 - bs / b0 : 0;
    c.p_event = sign_flip_p(d, 20000, seed);
    return c;
}
struct Played {  // one real round as the wheel played it: chosen before the night, scored after
    std::string date; std::string machine, ball_set; Mask draw, set; int lines3 = 0, best = 0, money = 0, slot = 0;
};
struct Outcome {
    std::vector<Played> played;  // the wheel on every scored round
    struct { int rounds = 0, caught = 0, hits4 = 0, line3 = 0, money = 0; } wheel;  // its totals over them
    struct { double kappa = 0, alpha[ecga::NK] = {}, gate = 0, rho = 0; } geometry;  // the wheel's learned geometry at the end, over its models
    Tally t[MODELS];
    double tau_q[3] = {}, memory_q[3] = {}, log_ev_vs_fair = 0; int resamples = 0;
    double alpha[PARTS] = {}, nets[NETS] = {}, radix[EXPERTS] = {}, mac[NMAC] = {}, cond_w[CEXPERTS] = {}, nudge_rms = 0, spread_rms = 0;
    double map_m[PICK] = {}, map_sd[PICK] = {};  // the draw map: log beta per position, mean and sd
    double k_forecast = 0, k_train = 0, train_at_kmax = 0;  // the networks' nested Monte Carlo: mean machines per forecast and per training round
    double ctx_logp[3] = {}, ctx_hits[3] = {}; int ctx_n = 0;  // forecasting the machine, the ball set and the pair: log score, hits
    Conditional cond;              // the conditional part as it stands after the last night: its cells are the report's tables
    Tally ct[CEXPERTS];            // each conditional expert walk-forward: its log score against fair, its top 15's 4+ rounds
    double cond_on[CRULES] = {};   // each rule's chance that its cells differ, summed over the scored nights
    int rounds = 0, nights = 0; std::string first_night, last_night;
    Mask next15 = 0; std::string next_night; std::array<double, POOL> next_q{};  // the next wheel; the mixture's ball probabilities then
};

// raw features of every number from the draws before round t0 (Mlp::F per number); scaled later by running statistics
inline void features(const std::vector<Round>& R, int t0, const std::array<double, POOL>& marg, const double* sd, const double* radix_feat,
                     const std::array<double, POOL>& mac, const double* cond, double* X) {
    auto counts = [&](int W, bool first_ball) {
        std::array<double, POOL> c{};
        for (int t = std::max(0, t0 - W); t < t0; t++) { if (first_ball) c[R[t].order[0]] += 1; else for (int i = 0; i < POOL; i++) c[i] += R[t].draw >> i & 1; }
        return c;
    };
    auto c20 = counts(20, false), c100 = counts(100, false), f200 = counts(200, true);
    for (int i = 0; i < POOL; i++) {
        int gap = t0 + 1; for (int t = t0 - 1; t >= 0; t--) if (R[t].draw >> i & 1) { gap = t0 - t; break; }
        double* x = X + i * Mlp::F;
        x[0] = std::log(POOL * marg[i]); x[1] = sd[i]; x[2] = std::log1p(double(gap));
        x[3] = c20[i]; x[4] = c100[i]; x[5] = t0 > 0 && (R[t0 - 1].draw >> i & 1); x[6] = f200[i];
        for (int b = 0; b < NBASES; b++) x[BASE_F + b] = radix_feat[i * NBASES + b];
        x[BASE_F + NBASES] = std::log(POOL * mac[i]);
        x[COND_F] = cond[i];
    }
}
struct Standardiser {  // running mean and variance of each feature over every number of the earlier nights (Welford)
    double n = 0, mean[Mlp::F] = {}, m2[Mlp::F] = {};
    void apply(double* X) const {
        for (int i = 0; i < POOL; i++) for (int k = 0; k < Mlp::F; k++) {
            double sd = n > 1 ? std::sqrt(m2[k] / (n - 1)) : 0;
            X[i * Mlp::F + k] = sd > 1e-12 ? (X[i * Mlp::F + k] - mean[k]) / sd : 0;
        }
    }
    void update(const double* X) {
        for (int i = 0; i < POOL; i++) { n++; for (int k = 0; k < Mlp::F; k++) { double x = X[i * Mlp::F + k], d = x - mean[k]; mean[k] += d / n; m2[k] += d * (x - mean[k]); } }
    }
};
inline void normalise(const double* lw, double* w, int n) {
    double mx = *std::max_element(lw, lw + n), t = 0;
    for (int i = 0; i < n; i++) t += w[i] = std::exp(lw[i] - mx);
    for (int i = 0; i < n; i++) w[i] /= t;
}

inline Outcome run(const std::vector<Round>& R, const Config& C, Backend& be, bool with_next) {
    std::vector<std::pair<int, int>> nights;
    for (int t = 0; t < int(R.size()); t++) if (t == 0 || R[t].date != R[t - 1].date) nights.push_back({t, t + 1}); else nights.back().second = t + 1;
    if (with_next) nights.push_back({int(R.size()), int(R.size())});
    Filter filter(C.particles, stream(C.seed, 100), be);
    RadixHistory H(R);
    std::vector<Mlp> nets;
    for (int k = 0; k < NETS; k++) { nets.emplace_back(stream(C.seed, 77, k), net_h(k)); nets[k].lr = net_lr(k); nets[k].penalty = net_pen(k); }
    double lw_net[NETS] = {}, lw_rad[EXPERTS] = {}, lw_mac[NMAC] = {}, lw_cond[CEXPERTS] = {}, lw[PARTS] = {};  // equal priors throughout
    Conditional cond;  // P(drawn | condition), learned on every real round
    EcgaWheel geo;     // the wheel: conditional variance in an elliptic conformal geometry
    std::vector<HypState> hyps; for (int h : MAC) hyps.emplace_back(h);
    std::vector<ContextModel> ctx; for (int h = 0; h <= PAIR; h++) ctx.emplace_back(h);
    std::vector<std::vector<std::string>> prev(PAIR + 1);  // last night's groups, per kind
    Standardiser stdz;
    DrawMap map;  // the separate mapping of every distribution to draws, learned on its own
    std::vector<double> RX, RB, RS; std::vector<Order> RO;  // replay: standardised features, filter log-forecast, filter sd and order of every round
    const double fair_lp = -std::log(choose(POOL, PICK)), fair_p = std::exp(fair_lp);
    double fair_order = 0; for (int k = 0; k < PICK; k++) fair_order -= std::log(double(POOL - k));
    Mixture fair = Mixture::fair();
    Outcome out; double rms_sum = 0, spread_sum = 0; int rms_n = 0; double kf_sum = 0, kt_sum = 0, kt_max = 0; long kf_n = 0, kt_n = 0;

    for (size_t n = 0; n < nights.size(); n++) {
        const auto [t0, t1] = nights[n];
        const bool next = t0 == int(R.size()), scored = !next && R[t0].date >= C.start;
        const uint64_t ns = stream(C.seed, 1000 + n);
        // ---- forecasts from the real draws before this night, each a distribution over machines
        Mixture filt = filter_mixture(filter, be);
        auto marg = filt.marginal();
        double mean[POOL] = {}, sd[POOL] = {};  // the filter's spread over each log-weight: across particles and within each
        for (int p = 0; p < filter.P; p++) { double w = filter.weight(p); const double* th = filter.theta(p); const double* vr = filter.var(p); for (int i = 0; i < POOL; i++) { mean[i] += w * th[i]; sd[i] += w * (th[i] * th[i] + vr[i]); } }
        for (int i = 0; i < POOL; i++) sd[i] = std::sqrt(std::max(0.0, sd[i] - mean[i] * mean[i]));
        std::vector<double> rq; double rfeat[POOL * NBASES];
        radix_experts(H, R, t0, rq, rfeat);
        double wrad[EXPERTS]; normalise(lw_rad, wrad, EXPERTS);
        // the reverse-engineered machine: which machine and set run next, and what each hypothesis expects of them
        const Mask last = t0 > 0 ? R[t0 - 1].draw : 0;
        const int slots = std::max<int>(1, int(prev[MACHINE].size()));  // the coming night is expected to hold as many rounds as the last
        std::vector<Mixture> mh(NMAC); double wmac[NMAC]; normalise(lw_mac, wmac, NMAC);
        Mixture mac;
        for (int j = 0; j < NMAC; j++) {
            const int h = MAC[j]; std::map<std::string, double> cx;
            if (is_group(h)) for (int sl = 0; sl < slots; sl++) for (auto& [k, pk] : ctx[h].predict(prev[h], sl)) cx[k] += pk / slots;
            hyps[j].forecast(cx, last, mh[j]);
            if (mh[j].size() == 0) mh[j] = fair;
            mac.add(mh[j], wmac[j]);
        }
        auto macm = mac.marginal();
        // conditional probability: every rule's P(drawn | the number's cell), the night's weekday known, its machine,
        // ball set and pairing over their forecast
        const std::string night = next ? next_draw_date(R.back().date) : R[t0].date;
        Dist cctx[XCONTEXTS]; cctx[X_DAY][DAY_NAMES[weekday(night)]] = 1;
        constexpr int CX[PAIR + 1] = {X_MACHINE, X_SET, X_PAIRING};
        for (int h = 0; h <= PAIR; h++) for (int sl = 0; sl < slots; sl++) for (auto& [k, pk] : ctx[h].predict(prev[h], sl)) cctx[CX[h]][k] += pk / slots;
        std::vector<Mixture> cexp; std::vector<double> cv; double cfeat[POOL], cdiffer[CRULES];
        cond.forecast(cctx, cexp, cfeat, cdiffer, cv);
        double wcond[CEXPERTS]; normalise(lw_cond, wcond, CEXPERTS);
        std::vector<std::array<double, POOL>> cm(CEXPERTS); for (int e = 0; e < CEXPERTS; e++) cm[e] = cexp[e].marginal();
        // the networks' nested Monte Carlo is reset on the conditional distribution: its centre is the filter's
        // log-forecast plus the conditional part's log-lift (its experts by their weights), its spread the filter's
        // uncertainty and the conditional cells' posterior uncertainty together
        double clift[POOL], csd[POOL];
        for (int i = 0; i < POOL; i++) {
            double q = 0, v = 0; for (int e = 0; e < CEXPERTS; e++) { q += wcond[e] * cm[e][i]; v += wcond[e] * cv[size_t(e) * POOL + i]; }
            clift[i] = std::log(POOL * q); csd[i] = std::sqrt(sd[i] * sd[i] + v);
        }
        std::vector<double> raw(POOL * Mlp::F), X; double base[POOL];
        features(R, t0, marg, sd, rfeat, macm, cfeat, raw.data());
        X = raw; stdz.apply(X.data()); stdz.update(raw.data());
        for (int i = 0; i < POOL; i++) base[i] = std::log(marg[i]) + clift[i];
        // the networks: each a distribution over machines, sampled by adaptive nested Monte Carlo
        double wnet[NETS]; normalise(lw_net, wnet, NETS);
        std::vector<std::vector<double>> qnet(NETS); int knet[NETS]; double rms = 0, spread = 0;
        std::vector<std::array<double, POOL>> mus(NETS), sigs(NETS);
        be.parallel(NETS, [&](int a, int b) { for (int k = a; k < b; k++) knet[k] = nets[k].forecast(X.data(), base, csd, C.nmc, stream(ns, 40, k), qnet[k], mus[k].data(), sigs[k].data()); });
        for (int k = 0; k < NETS; k++) {
            for (int i = 0; i < POOL; i++) { rms += wnet[k] * mus[k][i] * mus[k][i] / POOL; spread += wnet[k] * sigs[k][i] * sigs[k][i] / POOL; }
            kf_sum += knet[k]; kf_n++;
        }
        // every part's machines in one list, mapped to draws once: fair, filter, networks, radix, machine-aware. all.w holds
        // each machine's weight within its own sub-model (a network, a radix expert, a hypothesis); sub the sub-model's weight
        double alpha[PARTS]; normalise(lw, alpha, PARTS);
        Mixture all; std::vector<double> sub; int off[PARTS + 1], net_off[NETS + 1], mac_off[NMAC + 1], cond_off[CEXPERTS + 1];
        auto put = [&](const Mixture& m, double w) { all.add(m, 1.0); sub.insert(sub.end(), m.size(), w); };
        off[0] = all.size(); put(fair, 1);
        off[1] = all.size(); put(filt, 1);
        off[2] = all.size(); for (int k = 0; k < NETS; k++) { net_off[k] = all.size(); Mixture one; one.w.assign(knet[k], 1.0 / knet[k]); one.q = qnet[k]; put(one, wnet[k]); }
        net_off[NETS] = off[3] = all.size(); for (int e = 0; e < EXPERTS; e++) put(Mixture::single(&rq[size_t(e) * POOL]), wrad[e]);
        off[4] = all.size(); for (int j = 0; j < NMAC; j++) { mac_off[j] = all.size(); put(mh[j], wmac[j]); }
        mac_off[NMAC] = off[5] = all.size(); for (int e = 0; e < CEXPERTS; e++) { cond_off[e] = all.size(); put(cexp[e], wcond[e]); }
        cond_off[CEXPERTS] = off[PARTS] = all.size();
        const Mapped M(all, map, be);
        std::vector<double> wm[MODELS];  // each model's weights over the list (zero outside its part); the mixture's over all of it
        for (int m = 0; m < MODELS; m++) wm[m].assign(all.size(), 0.0);
        for (int m = 0; m < PARTS; m++) for (int c = off[m]; c < off[m + 1]; c++) { wm[m][c] = sub[c] * all.w[c]; wm[PARTS][c] = alpha[m] * wm[m][c]; }
        auto marginal = [&](const std::vector<double>& w) {
            std::array<double, POOL> q{}; double t = 0;
            for (int c = 0; c < all.size(); c++) if (w[c] > 0) { t += w[c]; for (int i = 0; i < POOL; i++) q[i] += w[c] * all.at(c)[i]; }
            for (double& x : q) x /= t;
            return q;
        };

        const Mask wheel15 = geo.wheel(cond, cctx);  // the wheel tonight, before its rounds, over the forecast of its schedule
        if (next) {
            out.next15 = wheel15;
            out.next_night = night;
            out.next_q = marginal(wm[PARTS]);
            break;
        }
        // ---- score the night's real rounds: every machine's exact probability of the set, through the map
        std::vector<std::array<double, PARTS>> lps; std::vector<std::array<double, NETS>> lpn; std::vector<std::array<double, EXPERTS>> lpr; std::vector<std::array<double, NMAC>> lpm; std::vector<std::array<double, CEXPERTS>> lpc;
        std::vector<double> rc(all.size());
        // each conditional expert's 15 likeliest numbers: by its ball probabilities, or for an expert with ties by how
        // often each number comes out in its simulated draws
        Mask cond15[CEXPERTS] = {};
        if (scored) for (int e = 0; e < CEXPERTS; e++) {
            if (cexp[e].ties.empty()) { cond15[e] = top_set(cm[e], SET); continue; }
            std::vector<double> we(all.size(), 0.0); for (int c = cond_off[e]; c < cond_off[e + 1]; c++) we[c] = all.w[c];
            std::array<double, POOL> seen{}; for (Mask d : M.sample(we, std::max(64, C.samples / 4), stream(ns, 50 + e), be)) for (; d; d &= d - 1) seen[std::countr_zero(d)]++;
            cond15[e] = top_set(seen, SET);
        }
        for (int t = t0; t < t1; t++) {
            be.parallel(all.size(), [&](int a, int b) { for (int c = a; c < b; c++) rc[c] = M.set_prob(c, R[t].draw) / fair_p; });
            auto range = [&](int a, int b) { double s = 0; for (int c = a; c < b; c++) s += all.w[c] * rc[c]; return s; };  // a sub-model's P(set) / fair
            auto lg = [&](double r) { return fair_lp + std::log(std::max(1e-300, r)); };
            std::array<double, NETS> ln; double pn = 0;
            for (int k = 0; k < NETS; k++) { const double r = range(net_off[k], net_off[k + 1]); ln[k] = lg(r); pn += wnet[k] * r; }
            std::array<double, EXPERTS> lr; double pr = 0;
            for (int e = 0; e < EXPERTS; e++) { lr[e] = lg(rc[off[3] + e]); pr += wrad[e] * rc[off[3] + e]; }
            std::array<double, NMAC> lm; double pm = 0;
            for (int j = 0; j < NMAC; j++) { const double r = range(mac_off[j], mac_off[j + 1]); lm[j] = lg(r); pm += wmac[j] * r; }
            std::array<double, CEXPERTS> lc; double pc = 0;
            for (int e = 0; e < CEXPERTS; e++) { const double r = range(cond_off[e], cond_off[e + 1]); lc[e] = lg(r); pc += wcond[e] * r; }
            if (scored) for (int e = 0; e < CEXPERTS; e++) {  // each conditional expert on its own, with its 15
                Tally& T = out.ct[e]; T.diff.push_back(lc[e] - fair_lp); T.rounds++; T.hits4 += std::popcount(R[t].draw & cond15[e]) >= 4;
            }
            std::array<double, PARTS> lp = {lg(rc[0]), lg(range(off[1], off[2])), lg(pn), lg(pr), lg(pm), lg(pc)};
            double mixp = 0; for (int m = 0; m < PARTS; m++) mixp += alpha[m] * std::exp(lp[m] - fair_lp);
            if (scored) for (int m = 0; m < MODELS; m++) out.t[m].diff.push_back((m < PARTS ? lp[m] : fair_lp + std::log(mixp)) - fair_lp);
            lps.push_back(lp); lpn.push_back(ln); lpr.push_back(lr); lpm.push_back(lm); lpc.push_back(lc);
        }
        if (scored) {
            if (out.first_night.empty()) out.first_night = R[t0].date;
            out.last_night = R[t0].date; out.nights++; out.rounds += t1 - t0;
            const Wheel ww = wheel_of(wheel15);  // the wheel, each round as it would have played
            for (int t = t0; t < t1; t++) {
                Played pl{R[t].date, R[t].machine, R[t].ball_set, R[t].draw, wheel15, 0, 0, 0, t - t0};
                for (Mask l : ww.lines) { const int k = std::popcount(R[t].draw & l); pl.lines3 += k >= 3; pl.money += PAY[k]; pl.best = std::max(pl.best, k); }
                const int in = std::popcount(R[t].draw & wheel15);
                out.wheel.rounds++; out.wheel.caught += in; out.wheel.hits4 += in >= 4; out.wheel.line3 += pl.best >= 3; out.wheel.money += pl.money;
                out.played.push_back(pl);
            }
            // every model's 15: its simulated draws (each sample already spread over the cores), then the hill climbs,
            // one model per core at once (each climb is serial; the result is the same as one after another)
            Mask sets[MODELS];
            { Rng r{stream(ns, 9)}; sets[0] = 0; while (std::popcount(sets[0]) < SET) sets[0] |= Mask(1) << r.below(POOL); }  // chance: any 15
            std::vector<std::vector<Mask>> sims(MODELS);
            for (int m = 1; m < MODELS; m++) sims[m] = M.sample(wm[m], C.samples, stream(ns, 10 + m), be);
            be.parallel(MODELS - 1, [&](int a, int b) { for (int m = a + 1; m < b + 1; m++) sets[m] = best_fifteen(sims[m], top_set(marginal(wm[m]), SET)); });
            for (int m = 0; m < MODELS; m++) {
                const Mask set = sets[m];
                // the model's own chance of 4+ for its 15, on draws the choice never saw (fair: any 15, exactly)
                const double f4 = m == 0 ? fair_p4() : M.chance4(wm[m], set, C.samples, stream(ns, 20 + m), be);
                Tally& T = out.t[m]; T.nights++;
                Wheel w = wheel_of(set);
                for (int t = t0; t < t1; t++) {
                    const bool hit = std::popcount(R[t].draw & set) >= 4;
                    T.rounds++; T.hits4 += hit; T.f4.push_back(f4); T.y4.push_back(hit);
                    int best = 0; for (Mask l : w.lines) best = std::max(best, std::popcount(R[t].draw & l));
                    T.line3 += best >= 3;
                }
            }
            rms_sum += rms; spread_sum += spread; rms_n++;
            for (int t = t0; t < t1; t++) for (int h = 0; h <= PAIR; h++) {  // how well the schedule was forecast
                auto p = ctx[h].predict(prev[h], t - t0); const std::string k = group_key(h, R[t]);
                std::string best; double bp = -1; for (auto& [key, v] : p) if (v > bp) { bp = v; best = key; }
                out.ctx_logp[h] += std::log(p.count(k) ? std::max(1e-12, p[k]) : 1e-12); out.ctx_hits[h] += best == k;
                if (h == 0) out.ctx_n++;
            }
        }
        // ---- learn from the night's real rounds: weights, the draw map, networks, filter
        for (auto& lp : lps) for (int m = 0; m < PARTS; m++) lw[m] += lp[m];
        for (auto& ln : lpn) for (int k = 0; k < NETS; k++) lw_net[k] += ln[k];
        for (auto& lr : lpr) for (int e = 0; e < EXPERTS; e++) lw_rad[e] += lr[e];
        for (auto& lm : lpm) for (int j = 0; j < NMAC; j++) lw_mac[j] += lm[j];
        for (auto& lc : lpc) for (int e = 0; e < CEXPERTS; e++) lw_cond[e] += lc[e];
        if (scored) for (int r = 0; r < CRULES; r++) out.cond_on[r] += cdiffer[r];
        geo.learn(R, t0, t1);
        cond.learn(R, t0, t1);
        std::vector<Order> night_orders; for (int t = t0; t < t1; t++) night_orders.push_back(R[t].order);
        learn_map(map, M, wm[PARTS], night_orders, be);  // the map learns from the mixture's machines, apart from every model
        for (int t = t0; t < t1; t++) for (auto& hs : hyps) hs.update(R[t], last);
        for (int h = 0; h <= PAIR; h++) { for (int t = t0; t < t1; t++) ctx[h].update(group_key(h, R[t]), prev[h], t - t0); prev[h].clear(); for (int t = t0; t < t1; t++) prev[h].push_back(group_key(h, R[t])); }
        for (int t = t0; t < t1; t++) { RX.insert(RX.end(), X.begin(), X.end()); RB.insert(RB.end(), base, base + POOL); RS.insert(RS.end(), csd, csd + POOL); RO.push_back(R[t].order); }
        const int stored = int(RO.size()), fresh = t1 - t0;
        std::vector<double> ksum(NETS, 0.0), kmaxed(NETS, 0.0);
        be.parallel(NETS, [&](int a, int b) {  // each network trains on the night's rounds and a replay of all earlier ones
            for (int k = a; k < b; k++) {
                std::vector<double> g(nets[k].NP, 0.0);
                Rng rr{stream(ns, 30, k)};
                for (int bt = 0; bt < C.batches; bt++) {
                    for (int j = 0; j < C.batch; j++) {
                        int idx = (bt == 0 && j < fresh) ? stored - fresh + j : int(rr.below(uint32_t(stored))), K = 0;
                        nets[k].accumulate(&RX[size_t(idx) * POOL * Mlp::F], &RB[size_t(idx) * POOL], &RS[size_t(idx) * POOL], RO[idx], map, C.nmc,
                                           stream(ns, 31 + uint64_t(bt * C.batch + j), k), g, &K);
                        ksum[k] += K; kmaxed[k] += K >= C.nmc.kmax;
                    }
                    nets[k].step(g, C.batch);
                }
            }
        });
        for (int k = 0; k < NETS; k++) { kt_sum += ksum[k]; kt_max += kmaxed[k]; kt_n += C.batches * C.batch; }
        for (int t = t0; t < t1; t++) assimilate(filter, R[t].order, stream(C.seed, uint64_t(t), 200), be);
        out.log_ev_vs_fair = filter.log_evidence - fair_order * t1;
    }
    std::vector<std::pair<double, double>> tw, mw;
    for (int p = 0; p < filter.P; p++) { tw.push_back({filter.tau(p), filter.weight(p)}); mw.push_back({filter.memory(p), filter.weight(p)}); }
    const double qs[3] = {0.05, 0.5, 0.95};
    for (int i = 0; i < 3; i++) { out.tau_q[i] = weighted_quantile(tw, qs[i]); out.memory_q[i] = weighted_quantile(mw, qs[i]); }
    out.resamples = filter.resamples;
    normalise(lw, out.alpha, PARTS); normalise(lw_net, out.nets, NETS); normalise(lw_rad, out.radix, EXPERTS); normalise(lw_mac, out.mac, NMAC); normalise(lw_cond, out.cond_w, CEXPERTS);
    out.cond = std::move(cond);
    out.geometry.kappa = geo.mean([](auto& m) { return m.kappa(); }); out.geometry.gate = geo.mean([](auto& m) { return m.gate(); });
    out.geometry.rho = geo.mean([](auto& m) { return m.rho(); });
    for (int k = 0; k < ecga::NK; k++) out.geometry.alpha[k] = geo.mean([k](auto& m) { return m.alpha(k); });
    out.nudge_rms = rms_n ? std::sqrt(rms_sum / rms_n) : 0; out.spread_rms = rms_n ? std::sqrt(spread_sum / rms_n) : 0;
    for (int k = 0; k < PICK; k++) { out.map_m[k] = map.m[k]; out.map_sd[k] = std::sqrt(map.v[k]); }
    out.k_forecast = kf_n ? kf_sum / kf_n : 0; out.k_train = kt_n ? kt_sum / kt_n : 0; out.train_at_kmax = kt_n ? kt_max / kt_n : 0;
    return out;
}

// ---------------------------------------------------------------- reporting
inline std::string mask_json(Mask m) { std::string s = "["; for (int i = 0; i < POOL; i++) if (m >> i & 1) s += (s.size() > 1 ? ", " : "") + std::to_string(i + 1); return s + "]"; }
// The conditional part: per expert its weight, its walk-forward log score against fair and its 15's 4+ rounds; per
// rule the chance its cells differ from chance (now, and averaged over the scored nights), its typical strength if they
// do, its exponent in the combination and, with the real draws (R), its cells and the family tests
inline void write_conditional(FILE* f, const Outcome& o, double p4, const char* ind, const std::vector<Round>* R) {
    double em[CRULES], es[CRULES]; const double scale = o.cond.exponents(em, es);
    std::fprintf(f, "%s\"conditional\": {\"combination_scale\": %.4f, \"rules\": {\n", ind, scale);
    for (int e = 0; e < CEXPERTS; e++) {
        const Tally& T = o.ct[e]; double sum = 0; for (double d : T.diff) sum += d;
        std::fprintf(f, "%s  \"%s\": {\"weight\": %.6f, \"log_lik_ratio\": %.4f, \"p_better\": %.4f, \"rounds\": %d, \"hits4\": %d, \"rate4\": %.5f, \"p4\": %.4f", ind, COND_NAMES[e],
                     o.cond_w[e], sum, p_better(T, 6060 + e), T.rounds, T.hits4, T.rounds ? double(T.hits4) / T.rounds : 0, binom_sf(T.rounds, T.hits4, p4));
        if (e < CRULES) {
            const Strength S = o.cond.strength(e);
            std::fprintf(f, ", \"differ\": %.4f, \"strength\": %.4g, \"conditioned\": %.4f, \"exponent\": %.4f, \"exponent_sd\": %.4f", S.differ(), S.typical(),
                         o.nights ? o.cond_on[e] / o.nights : 0, em[e], es[e]);
            if (R) { std::fprintf(f, ", "); o.cond.write_cells(f, e); }
        }
        std::fprintf(f, "}%s\n", e + 1 < CEXPERTS ? "," : "");
    }
    std::fprintf(f, "%s}", ind);
    if (R) { std::fprintf(f, ",\n"); write_families(f, *R, (std::string(ind) + " ").c_str()); }
    std::fprintf(f, "}");
}
inline void write_outcome(FILE* f, const Outcome& o, double p4, double p3, const char* ind, const std::vector<Round>* R = nullptr) {
    std::fprintf(f, "%s\"nights\": %d, \"rounds\": %d, \"first_night\": \"%s\", \"last_night\": \"%s\",\n", ind, o.nights, o.rounds, o.first_night.c_str(), o.last_night.c_str());
    std::fprintf(f, "%s\"filter\": {\"tau\": [%.5f, %.5f, %.5f], \"memory_rounds\": [%.0f, %.0f, %.0f], \"log_evidence_vs_fair\": %.4f, \"resamples\": %d},\n",
                 ind, o.tau_q[0], o.tau_q[1], o.tau_q[2], o.memory_q[0], o.memory_q[1], o.memory_q[2], o.log_ev_vs_fair, o.resamples);
    std::fprintf(f, "%s\"networks\": [", ind);
    for (int k = 0; k < NETS; k++) std::fprintf(f, "%s{\"width\": %d, \"lr\": %g, \"penalty\": %g, \"weight\": %.6f}", k ? ", " : "", net_h(k), net_lr(k), net_pen(k), o.nets[k]);
    std::fprintf(f, "], \"nudge_rms\": %.5f, \"spread_rms\": %.5f,\n", o.nudge_rms, o.spread_rms);
    std::fprintf(f, "%s\"nested_mc\": {\"forecast_machines\": %.2f, \"train_machines\": %.2f, \"train_at_kmax\": %.4f},\n", ind, o.k_forecast, o.k_train, o.train_at_kmax);
    std::fprintf(f, "%s\"draw_map\": {\"beta\": [", ind);
    for (int k = 0; k < PICK; k++) std::fprintf(f, "%s%.5f", k ? ", " : "", std::exp(o.map_m[k]));
    std::fprintf(f, "], \"log_beta_sd\": [");
    for (int k = 0; k < PICK; k++) std::fprintf(f, "%s%.5f", k ? ", " : "", o.map_sd[k]);
    std::fprintf(f, "]},\n%s\"radix\": {\"bases\": {", ind);
    for (int b = 0; b < NBASES; b++) { double s = 0; for (int r = 0; r < RULES; r++) s += o.radix[b * RULES + r]; std::fprintf(f, "%s\"%d\": %.6f", b ? ", " : "", PRIMES[b], s); }
    std::fprintf(f, "}, \"rules\": {");
    for (int r = 0; r < RULES; r++) { double s = 0; for (int b = 0; b < NBASES; b++) s += o.radix[b * RULES + r]; std::fprintf(f, "%s\"%s\": %.6f", r ? ", " : "", RULE_NAMES[r], s); }
    std::fprintf(f, "}},\n%s\"machine_aware\": {\"hypotheses\": {", ind);
    for (int j = 0; j < NMAC; j++) std::fprintf(f, "%s\"%s\": %.6f", j ? ", " : "", HYP_NAMES[MAC[j]], o.mac[j]);
    std::fprintf(f, "}, \"schedule\": {");
    for (int h = 0; h <= PAIR; h++) std::fprintf(f, "%s\"%s\": {\"log_score\": %.4f, \"hit_rate\": %.4f}", h ? ", " : "", HYP_NAMES[h], o.ctx_n ? o.ctx_logp[h] / o.ctx_n : 0, o.ctx_n ? o.ctx_hits[h] / o.ctx_n : 0);
    std::fprintf(f, "}},\n");
    write_conditional(f, o, p4, ind, R);
    std::fprintf(f, ",\n%s\"wheel\": {\"rounds\": %d, \"caught\": %d, \"hits4\": %d, \"line3\": %d, \"prizes\": %d}", ind, o.wheel.rounds, o.wheel.caught, o.wheel.hits4, o.wheel.line3, o.wheel.money);
    std::fprintf(f, ",\n%s\"geometry\": {\"kappa\": %.4f, \"alpha\": [%.4f, %.4f, %.4f], \"gate3\": %.4f, \"rho\": %.4f}", ind, o.geometry.kappa,
                 o.geometry.alpha[0], o.geometry.alpha[1], o.geometry.alpha[2], o.geometry.gate, o.geometry.rho);
    std::fprintf(f, ",\n%s\"mixture_weights\": {", ind);
    for (int m = 0; m < PARTS; m++) std::fprintf(f, "%s\"%s\": %.6f", m ? ", " : "", MODEL_NAMES[m], o.alpha[m]);
    std::fprintf(f, "},\n%s\"models\": {\n", ind);
    for (int m = 0; m < MODELS; m++) {
        const Tally& T = o.t[m]; double sum = 0; for (double d : T.diff) sum += d;
        const Calib c = calibrate(T, p4, 5252 + m);
        std::fprintf(f, "%s \"%s\": {\"log_lik_ratio\": %.4f, \"per_round\": %.6f, \"p_better\": %.4f, \"rounds\": %d, \"hits4\": %d, \"rate4\": %.5f, \"p4\": %.4f, \"forecast4\": %.5f,"
                        " \"expected4\": %.3f, \"calib_p\": %.4f, \"brier_skill\": %.6f, \"event_log_score\": %.4f, \"p_event\": %.4f,"
                        " \"line3\": %d, \"rate3\": %.5f, \"p3\": %.4f}%s\n",
                     ind, MODEL_NAMES[m], sum, T.diff.empty() ? 0 : sum / T.diff.size(), p_better(T, 4242 + m), T.rounds, T.hits4, double(T.hits4) / T.rounds,
                     binom_sf(T.rounds, T.hits4, p4), c.forecast4, c.expected, c.calib_p, c.brier_skill, c.event_log, m ? c.p_event : 1.0,
                     T.line3, double(T.line3) / T.rounds, binom_sf(T.rounds, T.line3, p3), m + 1 < MODELS ? "," : "");
    }
    std::fprintf(f, "%s}", ind);
}
inline void print_outcome(const char* label, const Outcome& o, double p4, double p3) {
    std::printf("%s: %d rounds from %s; filter tau %.4f (%.4f-%.4f), memory %.0f rounds, evidence vs fair %+.2f; weights fair %.3f filter %.3f net %.3f radix %.3f machine %.3f conditional %.3f\n", label, o.rounds,
                o.first_night.c_str(), o.tau_q[1], o.tau_q[0], o.tau_q[2], o.memory_q[1], o.log_ev_vs_fair, o.alpha[0], o.alpha[1], o.alpha[2], o.alpha[3], o.alpha[4], o.alpha[5]);
    std::printf("  conditional (weight, log score vs fair):");
    for (int e = 0; e < CEXPERTS; e++) { double s = 0; for (double d : o.ct[e].diff) s += d; std::printf(" %s %.3f %+.2f", COND_NAMES[e], o.cond_w[e], s); }
    std::printf("\n  cells differ now (chance > 50%%, exponent):");
    double em[CRULES], es[CRULES]; const double scale = o.cond.exponents(em, es);
    for (int r = 0; r < CRULES; r++) if (const double d = o.cond.strength(r).differ(); d > 0.5) std::printf(" %s (%.0f%%, %+.2f)", COND_NAMES[r], 100 * d, em[r]);
    std::printf("; combination scale %.3f", scale);
    std::printf("\n");
    std::printf("  draw map beta by position:"); for (int k = 0; k < PICK; k++) std::printf(" %.3f", std::exp(o.map_m[k]));
    std::printf("; networks: nudge rms %.4f, spread rms %.4f, machines per forecast %.1f, per training round %.1f (%.1f%% at the cap)\n", o.nudge_rms, o.spread_rms, o.k_forecast, o.k_train, 100 * o.train_at_kmax);
    std::printf("  wheel (conditional variance, elliptic conformal): drawn numbers among them %d, 4+ %d rounds, 3+ line %d rounds, prizes £%d over %d rounds;"
                " kappa %.3f, alpha %.3f %.3f %.3f, gate3 %.3f, rho %+.3f\n", o.wheel.caught, o.wheel.hits4, o.wheel.line3, o.wheel.money, o.wheel.rounds,
                o.geometry.kappa, o.geometry.alpha[0], o.geometry.alpha[1], o.geometry.alpha[2], o.geometry.gate, o.geometry.rho);
    if (o.ctx_n) std::printf("  schedule forecast hit rate: machine %.1f%%, ball set %.1f%%, pair %.1f%%\n", 100 * o.ctx_hits[0] / o.ctx_n, 100 * o.ctx_hits[1] / o.ctx_n, 100 * o.ctx_hits[2] / o.ctx_n);
    std::printf("  %-20s %10s %8s %8s %9s %8s %9s %8s %9s %8s %9s\n", "model", "logLR", "p", "4+ rate", "(chance)", "p", "3+ line", "p", "own 4+", "calib p", "event LS");
    for (int m = 0; m < MODELS; m++) {
        const Tally& T = o.t[m]; double sum = 0; for (double d : T.diff) sum += d;
        const Calib c = calibrate(T, p4, 5252 + m);
        std::printf("  %-20s %+10.3f %8.4f %7.2f%% %8.2f%% %8.4f %8.2f%% %8.4f %8.3f%% %8.4f %+9.3f\n", MODEL_NAMES[m], sum, p_better(T, 4242 + m),
                    100.0 * T.hits4 / T.rounds, 100 * p4, binom_sf(T.rounds, T.hits4, p4), 100.0 * T.line3 / T.rounds, binom_sf(T.rounds, T.line3, p3), 100 * c.forecast4, c.calib_p, c.event_log);
    }
}
inline void write_exports(const std::string& dir, const Outcome& o) {  // the wheel's lines for entering in the app, and as CSV
    Wheel w = wheel_of(o.next15);
    std::string nums; for (int i = 0; i < POOL; i++) if (o.next15 >> i & 1) nums += (nums.empty() ? "" : " ") + std::to_string(i + 1);
    FILE* a = std::fopen((dir + "/wheel_app.txt").c_str(), "w"); FILE* c = std::fopen((dir + "/wheel.csv").c_str(), "w");
    if (!a || !c) { std::fprintf(stderr, "cannot write the exports in %s\n", dir.c_str()); std::exit(2); }
    std::fprintf(a, "UK Lotto: \"3 if 4\" wheel for %s on %s\n%zu lines, £%zu a draw (£2 a line).\nGuarantee: whenever 4 of the six drawn numbers are among these 15, at least one line matches 3.\n\n",
                 o.next_night.c_str(), nums.c_str(), w.lines.size(), w.lines.size() * 2);
    std::fprintf(c, "line,n1,n2,n3,n4,n5,n6\n");
    for (size_t l = 0; l < w.lines.size(); l++) {
        std::fprintf(a, "Line %2zu:", l + 1); std::fprintf(c, "%zu", l + 1);
        for (int i = 0; i < POOL; i++) if (w.lines[l] >> i & 1) { std::fprintf(a, " %3d", i + 1); std::fprintf(c, ",%d", i + 1); }
        std::fprintf(a, "\n"); std::fprintf(c, "\n");
    }
    std::fclose(a); std::fclose(c);
}


// ---------------------------------------------------------------- validation: what it finds when there is something to find
struct Val { double delta; bool machine; Mask planted; double oracle4; Outcome o; };
inline std::string most_used_machine(const std::vector<Round>& R, int* uses = nullptr) {
    std::map<std::string, int> n; for (auto& r : R) n[r.machine]++;
    std::string target; int most = 0; for (auto& [k, c] : n) if (c > most) { most = c; target = k; }
    if (uses) *uses = most;
    return target;
}
// "0,0.6,m1": every case a delta; "0.6" makes six numbers 60% likelier on every machine, "m0.6" only on the most used one
inline std::vector<std::pair<double, bool>> validation_cases(const std::string& s) {
    std::vector<std::pair<double, bool>> out;
    for (size_t a = 0; a < s.size();) {
        size_t b = s.find(',', a); if (b == std::string::npos) b = s.size();
        if (b > a) { const bool m = s[a] == 'm'; out.push_back({std::stod(s.substr(a + m, b - a - m)), m}); }
        a = b + 1;
    }
    return out;
}
// Case v: the real schedule, every round drawn ball by ball from a machine with six planted numbers 1 + d times likelier
// (on every machine, or on the most used one only), then the whole pipeline on it
inline Val validate(const std::vector<Round>& R, const Config& C, Backend& be, double d, bool on_machine, size_t v) {
    int most = 0; const std::string target = most_used_machine(R, &most);
    Rng pr{stream(C.seed, 5000 + v)}; Mask planted = 0;
    while (std::popcount(planted) < PICK) planted |= Mask(1) << pr.below(POOL);
    double q[POOL]; for (int i = 0; i < POOL; i++) q[i] = (planted >> i & 1) ? 1 + d : 1.0;
    std::vector<Round> S = R;
    double fairq[POOL]; std::fill(fairq, fairq + POOL, 1.0);
    for (size_t t = 0; t < S.size(); t++) {  // each round drawn from the planted machine, ball by ball
        const double* w = (!on_machine || S[t].machine == target) ? q : fairq;
        Rng r{stream(C.seed, 7000 + v, t)}; Mask got = 0; double tot = 0; for (int i = 0; i < POOL; i++) tot += w[i];
        for (int k = 0; k < PICK; k++) {
            double u = u53(r) * tot; int i = 0;
            for (; i < POOL - 1; i++) { if (got >> i & 1) continue; u -= w[i]; if (u < 0) break; }
            while (got >> i & 1) i--;
            S[t].order[k] = uint8_t(i); got |= Mask(1) << i; tot -= w[i];
        }
        S[t].draw = got;
    }
    Mask best = planted; for (int i = 0; std::popcount(best) < SET; i++) best |= Mask(1) << i;
    double qn[POOL], tq = 0; for (int i = 0; i < POOL; i++) tq += q[i];
    for (int i = 0; i < POOL; i++) qn[i] = q[i] / tq;
    const Mapped planted_machine(Mixture::single(qn), DrawMap{}, be);  // the planted machine draws by Plackett-Luce: the map at beta = 1
    double oracle = planted_machine.chance4({1.0}, best, 400000, stream(C.seed, 8000 + v), be);
    if (on_machine) { const double share = double(most) / R.size(); oracle = share * oracle + (1 - share) * fair_p4(); }  // planted only on its machine's rounds
    return {d, on_machine, planted, oracle, run(S, C, be, false)};
}

// ---------------------------------------------------------------- the results, the report
// The real run (real: null when not run) with its six-month record, its next wheel and, being the real draws, the
// conditional part's tables; the reverse-engineering test; every validation case
inline void write_results(FILE* f, const Config& C, const char* backend, const std::vector<Round>& R, const Outcome* real, const ReverseResult& rev, const std::vector<Val>& vals) {
    const double p4 = fair_p4(), p3 = fair_p_line3();
    std::fprintf(f, "{\n \"nested_mc\": {\"tol\": %g, \"k0\": %d, \"kmax\": %d},\n", C.nmc.tol, C.nmc.k0, C.nmc.kmax);
    std::fprintf(f, " \"backend\": \"%s\", \"particles\": %d, \"networks\": %d, \"radix_experts\": %d, \"samples\": %d, \"start\": \"%s\", \"rounds_total\": %zu, \"last_draw\": \"%s\",\n"
                    " \"chance\": {\"rate4\": %.6f, \"rate3\": %.6f},\n \"real\": {\n",
                 backend, C.particles, NETS, EXPERTS, C.samples, C.start.c_str(), R.size(), R.back().date.c_str(), p4, p3);
    if (real) {
        write_outcome(f, *real, p4, p3, "  ", &R);
        // the wheel's real record over the last six months, round by round
        const std::string& lastd = R.back().date; int y = std::stoi(lastd.substr(0, 4)), mo = std::stoi(lastd.substr(5, 2)) - 6;
        if (mo < 1) { mo += 12; y--; }
        char ym[64]; std::snprintf(ym, sizeof ym, "%04d-%02d", y, mo); const std::string from = ym + lastd.substr(7);
        std::fprintf(f, ",\n  \"recent\": {\"from\": \"%s\", \"price\": 2, \"rounds\": [", from.c_str());
        bool first = true;
        for (auto& pl : real->played) {
            if (pl.date < from) continue;  // the same day six months before the last draw
            std::fprintf(f, "%s\n   {\"date\": \"%s\", \"round\": %d, \"machine\": \"%s\", \"ball_set\": \"%s\", \"draw\": %s, \"numbers\": %s, \"in15\": %d, \"best\": %d, \"lines3\": %d, \"prizes\": %d}",
                         first ? "" : ",", pl.date.c_str(), pl.slot + 1, pl.machine.c_str(), pl.ball_set.c_str(), mask_json(pl.draw).c_str(), mask_json(pl.set).c_str(),
                         std::popcount(pl.draw & pl.set), pl.best, pl.lines3, pl.money);
            first = false;
        }
        std::fprintf(f, "]}");
        std::fprintf(f, ",\n  \"next\": {\"night\": \"%s\", \"numbers\": %s, \"lines\": [", real->next_night.c_str(), mask_json(real->next15).c_str());
        Wheel nw = wheel_of(real->next15);
        for (size_t l = 0; l < nw.lines.size(); l++) std::fprintf(f, "%s%s", l ? ", " : "", mask_json(nw.lines[l]).c_str());
        std::fprintf(f, "], \"weights\": [");
        for (int i = 0; i < POOL; i++) std::fprintf(f, "%s%.7f", i ? ", " : "", real->next_q[i]);
        std::fprintf(f, "]}\n");
    }
    std::fprintf(f, " },\n \"reverse\": {\"nulls\": %d, \"hypotheses\": {", rev.nulls);
    for (int h = 0; h < NHYP && rev.nulls; h++) std::fprintf(f, "%s\"%s\": {\"evidence\": %.4f, \"null_mean\": %.4f, \"null_p95\": %.4f, \"p\": %.4f, \"scale\": %.4f}", h ? ", " : "",
                                               HYP_NAMES[h], rev.evidence[h], rev.null_mean[h], rev.null_p95[h], rev.p[h], rev.tau[h]);
    std::fprintf(f, "}},\n \"validation\": [\n");
    const std::string target = most_used_machine(R);
    for (size_t v = 0; v < vals.size(); v++) {
        std::fprintf(f, "  {\"delta\": %g, \"machine\": %s, \"planted\": %s, \"oracle_rate4\": %.5f,\n", vals[v].delta, vals[v].machine ? ("\"" + target + "\"").c_str() : "null",
                     mask_json(vals[v].planted).c_str(), vals[v].oracle4);
        write_outcome(f, vals[v].o, p4, p3, "   ");
        std::fprintf(f, "}%s\n", v + 1 < vals.size() ? "," : "");
    }
    std::fprintf(f, " ]\n}\n");
}
inline std::string directory_of(const std::string& path) { const size_t s = path.rfind('/'); return s == std::string::npos ? "." : path.substr(0, s); }
// The report: report_template.html, beside the report, with the results in place of its /*DATA*/null
inline bool write_report(const std::string& results, const std::string& report) {
    std::string tpl, json; const std::string slot = "/*DATA*/null";
    if (!read_file(directory_of(report) + "/report_template.html", tpl) || !read_file(results, json) || tpl.find(slot) == std::string::npos) return false;
    for (size_t p = 0; (p = json.find("</", p)) != std::string::npos; p += 3) json.replace(p, 2, "<\\/");  // never closes the page's script
    tpl.replace(tpl.find(slot), slot.size(), "{\"assimilation\": " + json + "}");
    std::ofstream out(report, std::ios::binary); out << tpl;
    return bool(out);
}

// ---------------------------------------------------------------- the check of a finished run, and its summary
// Before a run is published: every number in the results finite, the wheel 15 numbers in 15 lines of six for a night
// after the last draw, its exports and the report carrying it. Returns what is wrong (nothing: ready).
inline std::vector<std::string> check_run(const std::vector<Round>& R, const Outcome& o, const std::string& results, const std::string& exports, const std::string& report) {
    std::vector<std::string> bad; std::string text;
    if (!read_file(results, text)) bad.push_back("cannot read " + results);
    bool quoted = false; std::string word;  // a bare word outside the strings that is not true, false, null or an exponent
    for (size_t i = 0; i <= text.size(); i++) {
        const char c = i < text.size() ? text[i] : ' ';
        if (quoted) { if (c == '\\') i++; else if (c == '"') quoted = false; continue; }
        if (std::isalpha(static_cast<unsigned char>(c))) { word += char(std::tolower(c)); continue; }
        if (word == "nan" || word == "inf") { bad.push_back(results + " holds " + word); break; }
        word.clear(); quoted = c == '"';
    }
    if (!(o.next_night > R.back().date)) bad.push_back("the wheel is for " + o.next_night + ", not after the last draw " + R.back().date);
    const Wheel w = wheel_of(o.next15);
    if (std::popcount(o.next15) != SET) bad.push_back("the wheel's numbers are " + mask_json(o.next15));
    if (w.lines.size() != 15 || !std::all_of(w.lines.begin(), w.lines.end(), [&](Mask l) { return std::popcount(l) == PICK && !(l & ~o.next15); })) bad.push_back("the wheel's lines are not 15 lines of six of its numbers");
    std::string csv, app, page; std::vector<Mask> lines;
    if (read_file(exports + "/wheel.csv", csv)) {
        std::stringstream ss(csv); std::string line; std::getline(ss, line);
        while (std::getline(ss, line)) { std::stringstream ls(line); std::string cell; Mask m = 0; std::getline(ls, cell, ','); while (std::getline(ls, cell, ',')) m |= Mask(1) << (std::stoi(cell) - 1); lines.push_back(m); }
    }
    if (lines != w.lines) bad.push_back(exports + "/wheel.csv does not match the wheel");
    if (!read_file(exports + "/wheel_app.txt", app) || app.find(o.next_night) == std::string::npos) bad.push_back(exports + "/wheel_app.txt is not for the wheel's night");
    if (!read_file(report, page) || page.find(mask_json(o.next15)) == std::string::npos) bad.push_back(report + " does not carry the wheel");
    return bad;
}
// The night's summary (markdown): the draws after draw `since` and how the wheel chosen before them did, the next wheel,
// the backtest
inline void write_summary(FILE* f, const std::vector<Round>& R, const Outcome& o, int since) {
    const double p4 = fair_p4(); const Wheel w = wheel_of(o.next15);
    std::string nums; for (int i = 0; i < POOL; i++) if (o.next15 >> i & 1) nums += (nums.empty() ? "" : " ") + std::to_string(i + 1);
    std::fprintf(f, "## UK Lotto: wheel for %s\n\n", o.next_night.c_str());
    bool any = false;
    for (size_t t = 0; t < R.size(); t++) {
        if (R[t].draw_no <= since) continue;
        if (!any) std::fprintf(f, "### New draws, and the wheel chosen before them\n\n| Draw | Date | Round | Machine | Set | Drawn, in order | Among the 15 | Best line | Prizes |\n|---|---|---|---|---|---|---|---|---|\n");
        any = true;
        int slot = 0; while (slot < int(t) && R[t - slot - 1].date == R[t].date) slot++;
        const Played* p = nullptr; for (auto& pl : o.played) if (pl.date == R[t].date && pl.slot == slot) p = &pl;
        std::string order; for (int k = 0; k < PICK; k++) order += (k ? ", " : "") + std::to_string(R[t].order[k] + 1);
        std::fprintf(f, "| %d | %s | %d | %s | %s | %s | ", R[t].draw_no, R[t].date.c_str(), slot + 1, R[t].machine.c_str(), R[t].ball_set.c_str(), order.c_str());
        if (p) std::fprintf(f, "%d | %d | £%d |\n", std::popcount(p->draw & p->set), p->best, p->money); else std::fprintf(f, "– | – | – |\n");
    }
    std::fprintf(f, any ? "\n" : "No new draws since the last run.\n\n");
    std::fprintf(f, "### The wheel for %s\n\n**%s**: %zu lines, £%zu a draw.\nThe 15 numbers the conditional variance encoding in an elliptic conformal geometry scores highest. Over the backtest's %d rounds: 4+ among them in %d, a 3+ line in %d, £%d in prizes.\n\n",
                 o.next_night.c_str(), nums.c_str(), w.lines.size(), 2 * w.lines.size(), o.wheel.rounds, o.wheel.hits4, o.wheel.line3, o.wheel.money);
    std::fprintf(f, "### Backtest, %d rounds from %s\n\n| Forecast | 4+ of 15 | p | Log score vs fair (nats) | Weight |\n|---|---|---|---|---|\n", o.rounds, o.first_night.c_str());
    for (int m = 0; m < MODELS; m++) {
        const Tally& T = o.t[m]; double s = 0; for (double d : T.diff) s += d;
        char wt[32] = "–"; if (m < PARTS) std::snprintf(wt, sizeof wt, "%.1f%%", 100 * o.alpha[m]);
        std::fprintf(f, "| %s | %.2f%% | %.3f | %+.2f | %s |\n", MODEL_NAMES[m], 100.0 * T.hits4 / T.rounds, binom_sf(T.rounds, T.hits4, p4), s, wt);
    }
    std::fprintf(f, "\nReport: https://svr-net.github.io/lotto/\n");
}
