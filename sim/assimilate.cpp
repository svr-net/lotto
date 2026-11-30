// The one 15-number wheel: radix digits, a reverse-engineered machine and a neural network over a particle filter,
// reset to every real draw.
//
// Every real draw night of the 59-ball era, forecasts are made from the real draws before it only; after it, every
// round that night resets them. Nothing is set by hand to lean the result: each part is learned walk-forward.
//   particle filter   the machine as a hidden state (assimilate.hpp), Rao-Blackwellised: particles over the bias
//                     scale and drift memory (wide log-uniform priors), each tracking the 59 log-weights as a
//                     Gaussian updated on every real draw; resampling moves set by the effective sample size;
//   neural network    a distribution over machines around the filter's forecast, a mean nudge and a spread per number,
//                     from a small MLP (nn.hpp), estimated by adaptive nested Monte Carlo, on the filter's estimate and
//                     uncertainty, gaps, recent and first-ball counts and the radix digit lifts in every prime base,
//                     inputs standardised by running statistics; a family over learning rate and penalty, weighted by
//                     how well each predicted the real draws;
//   radix digits      80 digit strategies in the first ten prime bases (radix.hpp), weighted the same way;
//   reverse-engineered machine   the physical hypotheses of reverse.hpp that forecast sets (a bias per machine, per
//                     ball set, per pairing; repeats, neighbours, final digits of the last round), each learned on every
//                     real draw, the machine and set of the coming night forecast from the schedule, weighted the same way;
//   mixture           fair, filter, network, radix and machine at equal prior weight, then weighted by their real predictions.
//   draw map          every forecast is a distribution over machines; how a machine becomes a draw is mapped separately
//                     (drawmap.hpp), a power per position of the order learned on the real orders, and every score,
//                     simulated draw and network gradient goes through it.
// Inner loop: each forecast is simulated (thousands of draws of six) to choose its 15 numbers, those most often
// holding 4+ of the six (hill-climbing by swaps), and, on fresh draws, to state its own chance of 4+. The mixture's
// 15 are the wheel: 15 lines of the "3 if 4" design, at least one line matching 3 whenever 4 of the six are among them.
// Scored from --start: the exact log-probability each forecast gave the real set against fair's (sign-flip test),
// the real rounds with 4+ among its 15 and with a 3+ line, against exact chance.
// Reverse-engineering: every physical hypothesis's evidence on the real draws, ranked among --nulls fair histories with
// the real machines and ball sets (reverse.hpp).
// Validation: the same pipeline on simulated histories from a machine with six numbers made likelier by each
// --validate delta (0 = fair; "m" first: only on the most used machine), to show what it finds when there is
// something to find.
//
//   assimilate [--csv data/uk_lotto_full.csv] [--out results/assimilation.json] [--exports results/exports]
//              [--start 2017-01-01] [--particles 2048] [--samples 4096] [--nulls 100] [--validate 0,0.3,0.6,1,m0.6,m1]
//              [--backend threads|cpu]
#include <cstdio>
#include <memory>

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
constexpr int PARTS = 5, MODELS = PARTS + 1;  // fair, filter, network, radix, machine-aware; then the mixture of them
static const char* MODEL_NAMES[MODELS] = {"fair", "particle filter", "filter + neural net", "radix digits", "reverse-engineered machine", "mixture"};
constexpr int BASE_F = 7;
// how fast every weight forgets: each round, the log-weights so far are multiplied by gamma before the round's score is
// added (1 = never forgets; 0.95 remembers about 20 rounds). Not chosen by hand: every gamma runs side by side and the
// wheel uses them weighted by how well each one's mixture predicted the real draws before the night (walk-forward).
constexpr double GAMMAS[] = {1, 0.999, 0.995, 0.98, 0.95};
constexpr int NG = int(std::size(GAMMAS));

struct Tally { std::vector<double> diff; int rounds = 0, hits4 = 0, line3 = 0, nights = 0; double forecast4 = 0; };
struct Played {  // one real round as the wheel played it: chosen before the night, scored after
    std::string date; std::string machine, ball_set; Mask draw, set; int lines3 = 0, best = 0, money = 0, slot = 0;
};
struct Outcome {
    std::vector<Played> played;  // the mixture's wheel on every scored round
    Tally t[MODELS];
    double tau_q[3] = {}, memory_q[3] = {}, log_ev_vs_fair = 0; int resamples = 0;
    double alpha[PARTS] = {}, nets[NETS] = {}, radix[EXPERTS] = {}, mac[NMAC] = {}, nudge_rms = 0, spread_rms = 0, gamma_w[NG] = {}, gamma_ll[NG] = {};
    double map_m[PICK] = {}, map_sd[PICK] = {};  // the draw map: log beta per position, mean and sd
    double k_forecast = 0, k_train = 0, train_at_kmax = 0;  // the networks' nested Monte Carlo: mean machines per forecast and per training round
    double ctx_logp[3] = {}, ctx_hits[3] = {}; int ctx_n = 0;  // forecasting the machine, the ball set and the pair: log score, hits
    int rounds = 0, nights = 0; std::string first_night, last_night;
    Mask next15 = 0; double next_forecast4 = 0; std::string next_night; std::array<double, POOL> next_q{};
};

static std::string next_draw_date(const std::string& d) {  // the next Wednesday or Saturday
    int y = std::stoi(d.substr(0, 4)), m = std::stoi(d.substr(5, 2)), day = std::stoi(d.substr(8, 2));
    auto days = [](int y, int m, int d) { y -= m <= 2; int era = y / 400, yoe = y - era * 400, doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
                                          return era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468; };
    long z = days(y, m, day);
    do z++; while (((z + 4) % 7 + 7) % 7 != 3 && ((z + 4) % 7 + 7) % 7 != 6);  // 0 = Sunday
    z += 719468; long era = z / 146097, doe = z - era * 146097, yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    long doy = doe - (365 * yoe + yoe / 4 - yoe / 100), mp = (5 * doy + 2) / 153, dd = doy - (153 * mp + 2) / 5 + 1, mm = mp < 10 ? mp + 3 : mp - 9, yy = yoe + era * 400 + (mm <= 2);
    char buf[64]; std::snprintf(buf, sizeof buf, "%04ld-%02ld-%02ld", yy, mm, dd);
    return buf;
}

// raw features of every number from the draws before round t0 (Mlp::F per number); scaled later by running statistics
static void features(const std::vector<Round>& R, int t0, const std::array<double, POOL>& marg, const double* sd, const double* radix_feat,
                     const std::array<double, POOL>& mac, double* X) {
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
static void normalise(const double* lw, double* w, int n) {
    double mx = *std::max_element(lw, lw + n), t = 0;
    for (int i = 0; i < n; i++) t += w[i] = std::exp(lw[i] - mx);
    for (int i = 0; i < n; i++) w[i] /= t;
}

// the weights of n sub-models under every gamma (W: NG x n) and blended by the gammas' weights
template <int N> static void gamma_weights(const double (&L)[NG][N], const double* meta, double (&W)[NG][N], double* out) {
    std::fill(out, out + N, 0.0);
    for (int g = 0; g < NG; g++) { normalise(L[g], W[g], N); for (int i = 0; i < N; i++) out[i] += meta[g] * W[g][i]; }
}
static Outcome run(const std::vector<Round>& R, const Config& C, Backend& be, bool with_next) {
    std::vector<std::pair<int, int>> nights;
    for (int t = 0; t < int(R.size()); t++) if (t == 0 || R[t].date != R[t - 1].date) nights.push_back({t, t + 1}); else nights.back().second = t + 1;
    if (with_next) nights.push_back({int(R.size()), int(R.size())});
    Filter filter(C.particles, stream(C.seed, 100), be);
    RadixHistory H(R);
    std::vector<Mlp> nets;
    for (int k = 0; k < NETS; k++) { nets.emplace_back(stream(C.seed, 77, k), net_h(k)); nets[k].lr = net_lr(k); nets[k].penalty = net_pen(k); }
    double lw_net[NG][NETS] = {}, lw_rad[NG][EXPERTS] = {}, lw_mac[NG][NMAC] = {}, lw[NG][PARTS] = {}, lw_g[NG] = {};  // equal priors throughout, one set per gamma
    double gll[NG] = {};  // each gamma's mixture: log score against fair over the scored rounds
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
        double meta[NG]; normalise(lw_g, meta, NG);
        double wrad[EXPERTS], Wrad[NG][EXPERTS]; gamma_weights(lw_rad, meta, Wrad, wrad);
        // the reverse-engineered machine: which machine and set run next, and what each hypothesis expects of them
        const Mask last = t0 > 0 ? R[t0 - 1].draw : 0;
        const int slots = std::max<int>(1, int(prev[MACHINE].size()));  // the coming night is expected to hold as many rounds as the last
        std::vector<Mixture> mh(NMAC); double wmac[NMAC], Wmac[NG][NMAC]; gamma_weights(lw_mac, meta, Wmac, wmac);
        Mixture mac;
        for (int j = 0; j < NMAC; j++) {
            const int h = MAC[j]; std::map<std::string, double> cx;
            if (is_group(h)) for (int sl = 0; sl < slots; sl++) for (auto& [k, pk] : ctx[h].predict(prev[h], sl)) cx[k] += pk / slots;
            hyps[j].forecast(cx, last, mh[j]);
            if (mh[j].size() == 0) mh[j] = fair;
            mac.add(mh[j], wmac[j]);
        }
        auto macm = mac.marginal();
        std::vector<double> raw(POOL * Mlp::F), X; double base[POOL];
        features(R, t0, marg, sd, rfeat, macm, raw.data());
        X = raw; stdz.apply(X.data()); stdz.update(raw.data());
        for (int i = 0; i < POOL; i++) base[i] = std::log(marg[i]);
        // the networks: each a distribution over machines, sampled by adaptive nested Monte Carlo
        double wnet[NETS], Wnet[NG][NETS]; gamma_weights(lw_net, meta, Wnet, wnet);
        std::vector<std::vector<double>> qnet(NETS); int knet[NETS]; double rms = 0, spread = 0;
        std::vector<std::array<double, POOL>> mus(NETS), sigs(NETS);
        be.parallel(NETS, [&](int a, int b) { for (int k = a; k < b; k++) knet[k] = nets[k].forecast(X.data(), base, sd, C.nmc, stream(ns, 40, k), qnet[k], mus[k].data(), sigs[k].data()); });
        for (int k = 0; k < NETS; k++) {
            for (int i = 0; i < POOL; i++) { rms += wnet[k] * mus[k][i] * mus[k][i] / POOL; spread += wnet[k] * sigs[k][i] * sigs[k][i] / POOL; }
            kf_sum += knet[k]; kf_n++;
        }
        // every part's machines in one list, mapped to draws once: fair, filter, networks, radix, machine-aware. all.w holds
        // each machine's weight within its own sub-model (a network, a radix expert, a hypothesis); sub the sub-model's weight
        double alpha[PARTS], Alpha[NG][PARTS]; gamma_weights(lw, meta, Alpha, alpha);
        Mixture all; std::vector<double> sub; int off[PARTS + 1], net_off[NETS + 1], mac_off[NMAC + 1];
        std::vector<int> owner;  // the sub-model of every machine: 0 fair, 1 filter, then nets, experts, hypotheses
        int off_n = 0;
        auto put = [&](const Mixture& m, double w) { all.add(m, 1.0); sub.insert(sub.end(), m.size(), w); owner.insert(owner.end(), m.size(), int(off_n++)); };
        off[0] = all.size(); put(fair, 1);
        off[1] = all.size(); put(filt, 1);
        off[2] = all.size(); for (int k = 0; k < NETS; k++) { net_off[k] = all.size(); Mixture one; one.w.assign(knet[k], 1.0 / knet[k]); one.q = qnet[k]; put(one, wnet[k]); }
        net_off[NETS] = off[3] = all.size(); for (int e = 0; e < EXPERTS; e++) put(Mixture::single(&rq[size_t(e) * POOL]), wrad[e]);
        off[4] = all.size(); for (int j = 0; j < NMAC; j++) { mac_off[j] = all.size(); put(mh[j], wmac[j]); }
        mac_off[NMAC] = off[PARTS] = all.size();
        const Mapped M(all, map, be);
        std::vector<double> wm[MODELS];  // each model's weights over the list (zero outside its part); the mixture's over all of it
        for (int m = 0; m < MODELS; m++) wm[m].assign(all.size(), 0.0);
        auto sub_w = [&](int g, int c) {  // a machine's sub-model weight under gamma g
            const int o = owner[c];
            return o < 2 ? 1.0 : o < 2 + NETS ? Wnet[g][o - 2] : o < 2 + NETS + EXPERTS ? Wrad[g][o - 2 - NETS] : Wmac[g][o - 2 - NETS - EXPERTS];
        };
        for (int m = 0; m < PARTS; m++) for (int c = off[m]; c < off[m + 1]; c++) {
            wm[m][c] = sub[c] * all.w[c];  // sub holds the gamma-blended sub-model weight
            for (int g = 0; g < NG; g++) wm[PARTS][c] += meta[g] * Alpha[g][m] * sub_w(g, c) * all.w[c];
        }
        auto marginal = [&](const std::vector<double>& w) {
            std::array<double, POOL> q{}; double t = 0;
            for (int c = 0; c < all.size(); c++) if (w[c] > 0) { t += w[c]; for (int i = 0; i < POOL; i++) q[i] += w[c] * all.at(c)[i]; }
            for (double& x : q) x /= t;
            return q;
        };

        if (next) {  // the next draw: the mixture's 15 are the wheel
            auto draws = M.sample(wm[PARTS], C.samples * 2, stream(ns, 1), be);
            out.next15 = best_fifteen(draws, top_set(marginal(wm[PARTS]), SET));
            out.next_forecast4 = double(count4(M.sample(wm[PARTS], C.samples * 2, stream(ns, 2), be), out.next15)) / (C.samples * 2);
            out.next_night = next_draw_date(R.back().date);
            out.next_q = marginal(wm[PARTS]);
            break;
        }
        // ---- score the night's real rounds: every machine's exact probability of the set, through the map
        std::vector<std::array<std::array<double, PARTS>, NG>> lps_g; std::vector<std::array<double, NG>> mix_g; std::vector<std::array<double, NETS>> lpn; std::vector<std::array<double, EXPERTS>> lpr; std::vector<std::array<double, NMAC>> lpm;
        std::vector<double> rc(all.size());
        for (int t = t0; t < t1; t++) {
            be.parallel(all.size(), [&](int a, int b) { for (int c = a; c < b; c++) rc[c] = M.set_prob(c, R[t].draw) / fair_p; });
            auto range = [&](int a, int b) { double s = 0; for (int c = a; c < b; c++) s += all.w[c] * rc[c]; return s; };  // a sub-model's P(set) / fair
            auto lg = [&](double r) { return fair_lp + std::log(std::max(1e-300, r)); };
            std::array<double, NETS> ln; std::array<double, EXPERTS> lr; std::array<double, NMAC> lm; double rn[NETS], rm[NMAC];
            for (int k = 0; k < NETS; k++) { rn[k] = range(net_off[k], net_off[k + 1]); ln[k] = lg(rn[k]); }
            for (int e = 0; e < EXPERTS; e++) lr[e] = lg(rc[off[3] + e]);
            for (int j = 0; j < NMAC; j++) { rm[j] = range(mac_off[j], mac_off[j + 1]); lm[j] = lg(rm[j]); }
            const double rf = range(off[1], off[2]);
            std::array<std::array<double, PARTS>, NG> lpg; std::array<double, NG> mixg; double part[PARTS] = {}, mixp = 0;
            for (int g = 0; g < NG; g++) {  // every gamma's parts and mixture, P / fair
                double pn = 0, pr = 0, pm = 0;
                for (int k = 0; k < NETS; k++) pn += Wnet[g][k] * rn[k];
                for (int e = 0; e < EXPERTS; e++) pr += Wrad[g][e] * rc[off[3] + e];
                for (int j = 0; j < NMAC; j++) pm += Wmac[g][j] * rm[j];
                const double pp[PARTS] = {rc[0], rf, pn, pr, pm};
                mixg[g] = 0;
                for (int m = 0; m < PARTS; m++) { lpg[g][m] = lg(pp[m]); mixg[g] += Alpha[g][m] * pp[m]; part[m] += meta[g] * pp[m]; }
                mixp += meta[g] * mixg[g];
            }
            std::array<double, PARTS> lp; for (int m = 0; m < PARTS; m++) lp[m] = lg(part[m]);
            if (scored) {
                for (int m = 0; m < MODELS; m++) out.t[m].diff.push_back((m < PARTS ? lp[m] : lg(mixp)) - fair_lp);
                for (int g = 0; g < NG; g++) gll[g] += std::log(mixg[g]);
            }
            lps_g.push_back(lpg); mix_g.push_back(mixg); lpn.push_back(ln); lpr.push_back(lr); lpm.push_back(lm);
        }
        if (scored) {
            if (out.first_night.empty()) out.first_night = R[t0].date;
            out.last_night = R[t0].date; out.nights++; out.rounds += t1 - t0;
            for (int m = 0; m < MODELS; m++) {
                Mask set;
                if (m == 0) { Rng r{stream(ns, 9)}; set = 0; while (std::popcount(set) < SET) set |= Mask(1) << r.below(POOL); }  // chance: any 15
                else set = best_fifteen(M.sample(wm[m], C.samples, stream(ns, 10 + m), be), top_set(marginal(wm[m]), SET));
                auto fresh = M.sample(wm[m], C.samples, stream(ns, 20 + m), be);  // the model's own chance of 4+, on draws the choice never saw
                Tally& T = out.t[m]; T.nights++; T.forecast4 += double(count4(fresh, set)) / C.samples;
                Wheel w = wheel_of(set);
                for (int t = t0; t < t1; t++) {
                    T.rounds++; T.hits4 += std::popcount(R[t].draw & set) >= 4;
                    int best = 0; for (Mask l : w.lines) best = std::max(best, std::popcount(R[t].draw & l));
                    T.line3 += best >= 3;
                    if (m == MODELS - 1) {
                        Played pl{R[t].date, R[t].machine, R[t].ball_set, R[t].draw, set, 0, best, 0, t - t0};
                        for (Mask l : w.lines) { int k = std::popcount(R[t].draw & l); pl.lines3 += k >= 3; pl.money += PAY[k]; }
                        out.played.push_back(pl);
                    }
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
        for (size_t r = 0; r < lpn.size(); r++) for (int g = 0; g < NG; g++) {  // each gamma forgets, then adds the round
            const double y = GAMMAS[g];
            for (int m = 0; m < PARTS; m++) lw[g][m] = y * lw[g][m] + lps_g[r][g][m];
            for (int k = 0; k < NETS; k++) lw_net[g][k] = y * lw_net[g][k] + lpn[r][k];
            for (int e = 0; e < EXPERTS; e++) lw_rad[g][e] = y * lw_rad[g][e] + lpr[r][e];
            for (int j = 0; j < NMAC; j++) lw_mac[g][j] = y * lw_mac[g][j] + lpm[r][j];
            lw_g[g] += std::log(mix_g[r][g]);  // the gammas themselves: by every real draw, never forgotten
        }
        std::vector<Order> night_orders; for (int t = t0; t < t1; t++) night_orders.push_back(R[t].order);
        learn_map(map, M, wm[PARTS], night_orders, be);  // the map learns from the mixture's machines, apart from every model
        double beta[PICK]; map.betas(beta);  // draws back to machines through the same map: the filter and the machine hypotheses
        for (int t = t0; t < t1; t++) for (auto& hs : hyps) hs.update(R[t], last, beta);
        for (int h = 0; h <= PAIR; h++) { for (int t = t0; t < t1; t++) ctx[h].update(group_key(h, R[t]), prev[h], t - t0); prev[h].clear(); for (int t = t0; t < t1; t++) prev[h].push_back(group_key(h, R[t])); }
        for (int t = t0; t < t1; t++) { RX.insert(RX.end(), X.begin(), X.end()); RB.insert(RB.end(), base, base + POOL); RS.insert(RS.end(), sd, sd + POOL); RO.push_back(R[t].order); }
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
        for (int t = t0; t < t1; t++) assimilate(filter, R[t].order, stream(C.seed, uint64_t(t), 200), be, beta);
        out.log_ev_vs_fair = filter.log_evidence - fair_order * t1;
    }
    std::vector<std::pair<double, double>> tw, mw;
    for (int p = 0; p < filter.P; p++) { tw.push_back({filter.tau(p), filter.weight(p)}); mw.push_back({filter.memory(p), filter.weight(p)}); }
    const double qs[3] = {0.05, 0.5, 0.95};
    for (int i = 0; i < 3; i++) { out.tau_q[i] = weighted_quantile(tw, qs[i]); out.memory_q[i] = weighted_quantile(mw, qs[i]); }
    out.resamples = filter.resamples;
    normalise(lw_g, out.gamma_w, NG);
    { double A[NG][PARTS], Nn[NG][NETS], Rr[NG][EXPERTS], Mm[NG][NMAC];
      gamma_weights(lw, out.gamma_w, A, out.alpha); gamma_weights(lw_net, out.gamma_w, Nn, out.nets); gamma_weights(lw_rad, out.gamma_w, Rr, out.radix); gamma_weights(lw_mac, out.gamma_w, Mm, out.mac); }
    for (int g = 0; g < NG; g++) out.gamma_ll[g] = gll[g];
    out.nudge_rms = rms_n ? std::sqrt(rms_sum / rms_n) : 0; out.spread_rms = rms_n ? std::sqrt(spread_sum / rms_n) : 0;
    for (int k = 0; k < PICK; k++) { out.map_m[k] = map.m[k]; out.map_sd[k] = std::sqrt(map.v[k]); }
    out.k_forecast = kf_n ? kf_sum / kf_n : 0; out.k_train = kt_n ? kt_sum / kt_n : 0; out.train_at_kmax = kt_n ? kt_max / kt_n : 0;
    return out;
}

// ---------------------------------------------------------------- reporting
static std::string mask_json(Mask m) { std::string s = "["; for (int i = 0; i < POOL; i++) if (m >> i & 1) s += (s.size() > 1 ? ", " : "") + std::to_string(i + 1); return s + "]"; }
static void write_outcome(FILE* f, const Outcome& o, double p4, double p3, const char* ind) {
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
    std::fprintf(f, "]},\n%s\"forgetting\": [", ind);
    for (int g = 0; g < NG; g++) std::fprintf(f, "%s{\"gamma\": %g, \"weight\": %.6f, \"log_lik_ratio\": %.4f}", g ? ", " : "", GAMMAS[g], o.gamma_w[g], o.gamma_ll[g]);
    std::fprintf(f, "],\n%s\"radix\": {\"bases\": {", ind);
    for (int b = 0; b < NBASES; b++) { double s = 0; for (int r = 0; r < RULES; r++) s += o.radix[b * RULES + r]; std::fprintf(f, "%s\"%d\": %.6f", b ? ", " : "", PRIMES[b], s); }
    std::fprintf(f, "}, \"rules\": {");
    for (int r = 0; r < RULES; r++) { double s = 0; for (int b = 0; b < NBASES; b++) s += o.radix[b * RULES + r]; std::fprintf(f, "%s\"%s\": %.6f", r ? ", " : "", RULE_NAMES[r], s); }
    std::fprintf(f, "}},\n%s\"machine_aware\": {\"hypotheses\": {", ind);
    for (int j = 0; j < NMAC; j++) std::fprintf(f, "%s\"%s\": %.6f", j ? ", " : "", HYP_NAMES[MAC[j]], o.mac[j]);
    std::fprintf(f, "}, \"schedule\": {");
    for (int h = 0; h <= PAIR; h++) std::fprintf(f, "%s\"%s\": {\"log_score\": %.4f, \"hit_rate\": %.4f}", h ? ", " : "", HYP_NAMES[h], o.ctx_n ? o.ctx_logp[h] / o.ctx_n : 0, o.ctx_n ? o.ctx_hits[h] / o.ctx_n : 0);
    std::fprintf(f, "}},\n%s\"mixture_weights\": {", ind);
    for (int m = 0; m < PARTS; m++) std::fprintf(f, "%s\"%s\": %.6f", m ? ", " : "", MODEL_NAMES[m], o.alpha[m]);
    std::fprintf(f, "},\n%s\"models\": {\n", ind);
    for (int m = 0; m < MODELS; m++) {
        const Tally& T = o.t[m]; double sum = 0; for (double d : T.diff) sum += d;
        std::fprintf(f, "%s \"%s\": {\"log_lik_ratio\": %.4f, \"per_round\": %.6f, \"p_better\": %.4f, \"rounds\": %d, \"hits4\": %d, \"rate4\": %.5f, \"p4\": %.4f, \"forecast4\": %.5f,"
                        " \"line3\": %d, \"rate3\": %.5f, \"p3\": %.4f}%s\n",
                     ind, MODEL_NAMES[m], sum, T.diff.empty() ? 0 : sum / T.diff.size(), m ? sign_flip_p(T.diff, 20000, 4242 + m) : 1.0, T.rounds, T.hits4, double(T.hits4) / T.rounds,
                     binom_sf(T.rounds, T.hits4, p4), T.forecast4 / std::max(1, T.nights), T.line3, double(T.line3) / T.rounds, binom_sf(T.rounds, T.line3, p3), m + 1 < MODELS ? "," : "");
    }
    std::fprintf(f, "%s}", ind);
}
static void print_outcome(const char* label, const Outcome& o, double p4, double p3) {
    std::printf("%s: %d rounds from %s; filter tau %.4f (%.4f-%.4f), memory %.0f rounds, evidence vs fair %+.2f; weights fair %.3f filter %.3f net %.3f radix %.3f machine %.3f\n", label, o.rounds,
                o.first_night.c_str(), o.tau_q[1], o.tau_q[0], o.tau_q[2], o.memory_q[1], o.log_ev_vs_fair, o.alpha[0], o.alpha[1], o.alpha[2], o.alpha[3], o.alpha[4]);
    std::printf("  draw map beta by position:"); for (int k = 0; k < PICK; k++) std::printf(" %.3f", std::exp(o.map_m[k]));
    std::printf("; networks: nudge rms %.4f, spread rms %.4f, machines per forecast %.1f, per training round %.1f (%.1f%% at the cap)\n", o.nudge_rms, o.spread_rms, o.k_forecast, o.k_train, 100 * o.train_at_kmax);
    std::printf("  forgetting, gamma (weight, mixture log score vs fair):"); for (int g = 0; g < NG; g++) std::printf(" %g (%.3f, %+.2f)", GAMMAS[g], o.gamma_w[g], o.gamma_ll[g]);
    std::printf("\n");
    if (o.ctx_n) std::printf("  schedule forecast hit rate: machine %.1f%%, ball set %.1f%%, pair %.1f%%\n", 100 * o.ctx_hits[0] / o.ctx_n, 100 * o.ctx_hits[1] / o.ctx_n, 100 * o.ctx_hits[2] / o.ctx_n);
    std::printf("  %-20s %10s %8s %8s %9s %8s %9s %8s\n", "model", "logLR", "p", "4+ rate", "(chance)", "p", "3+ line", "p");
    for (int m = 0; m < MODELS; m++) {
        const Tally& T = o.t[m]; double sum = 0; for (double d : T.diff) sum += d;
        std::printf("  %-20s %+10.3f %8.4f %7.2f%% %8.2f%% %8.4f %8.2f%% %8.4f\n", MODEL_NAMES[m], sum, m ? sign_flip_p(T.diff, 20000, 4242 + m) : 1.0,
                    100.0 * T.hits4 / T.rounds, 100 * p4, binom_sf(T.rounds, T.hits4, p4), 100.0 * T.line3 / T.rounds, binom_sf(T.rounds, T.line3, p3));
    }
}
static void write_exports(const std::string& dir, const Outcome& o) {  // the wheel's lines for entering in the app, and as CSV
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

int main(int argc, char** argv) {
    std::string csv = "data/uk_lotto_full.csv", out = "results/assimilation.json", exports = "results/exports", backend_name = "threads", validate = "0,0.3,0.6,1,m0.6,m1";
    int nulls = 100;
    Config C; bool real_on = true;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--csv") csv = v; else if (a == "--out") out = v; else if (a == "--exports") exports = v; else if (a == "--start") C.start = v; else if (a == "--backend") backend_name = v;
        else if (a == "--particles") C.particles = std::stoi(v); else if (a == "--samples") C.samples = std::stoi(v);
        else if (a == "--nmc-tol") C.nmc.tol = std::stod(v); else if (a == "--nmc-kmax") C.nmc.kmax = std::stoi(v);
        else if (a == "--nulls") nulls = std::stoi(v); else if (a == "--validate") validate = v; else if (a == "--seed") C.seed = std::stoull(v); else if (a == "--real") real_on = v != "0";
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    std::unique_ptr<Backend> be;
    if (backend_name == "cpu") be = std::make_unique<CpuBackend>(); else if (backend_name == "threads") be = std::make_unique<ThreadsBackend>();
    else { std::fprintf(stderr, "unknown backend %s\n", backend_name.c_str()); return 2; }
    const std::vector<Round> R = load_rounds(csv);
    const double p4 = fair_p4(), p3 = fair_p_line3();
    std::printf("backend %s; %zu rounds of the 59-ball era; %d particles; %d networks; %d radix experts; %d simulated draws per choice; chance: 4+ of 15 %.4f, 3+ line %.4f\n",
                be->name(), R.size(), C.particles, NETS, EXPERTS, C.samples, p4, p3);
    std::fflush(stdout);

    Outcome real;
    if (real_on) {
        real = run(R, C, *be, true);
        print_outcome("real draws", real, p4, p3);
        std::printf("  wheel for %s: %s (the mixture's own chance of 4+: %.2f%%)\n", real.next_night.c_str(), mask_json(real.next15).c_str(), 100 * real.next_forecast4);
        std::fflush(stdout);
        if (exports != "none") write_exports(exports, real);
    }
    ReverseResult rev;
    if (real_on && nulls > 0) {  // the physical hypotheses on the real draws, ranked among fair histories with the same schedule
        rev = reverse_test(R, nulls, stream(C.seed, 9000), *be);
        std::printf("reverse-engineering, evidence against fair (nats) vs %d fair histories with the real machines and ball sets:\n", nulls);
        for (int h = 0; h < NHYP; h++) std::printf("  %-14s %+8.2f  (fair: mean %+.2f, 95%% %+.2f)  p %.3f  scale %.3f\n", HYP_NAMES[h], rev.evidence[h], rev.null_mean[h], rev.null_p95[h], rev.p[h], rev.tau[h]);
        std::fflush(stdout);
    }
    // validation cases: "0.6" makes six numbers 60% likelier on every machine, "m0.6" only on the most used machine
    std::vector<std::pair<double, bool>> deltas;
    for (size_t a = 0; a < validate.size();) {
        size_t b = validate.find(',', a); if (b == std::string::npos) b = validate.size();
        if (b > a) { bool m = validate[a] == 'm'; deltas.push_back({std::stod(validate.substr(a + m, b - a - m)), m}); }
        a = b + 1;
    }
    std::map<std::string, int> uses; for (auto& r : R) uses[r.machine]++;
    std::string target; int most = 0; for (auto& [k, c] : uses) if (c > most) { most = c; target = k; }
    struct Val { double delta; bool machine; Mask planted; double oracle4; Outcome o; };
    std::vector<Val> vals;
    for (size_t v = 0; v < deltas.size(); v++) {
        const auto [d, on_machine] = deltas[v];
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
        const Mapped planted_machine(Mixture::single(qn), DrawMap{}, *be);  // the planted machine draws by Plackett-Luce: the map at beta = 1
        double oracle = double(count4(planted_machine.sample({1.0}, 400000, stream(C.seed, 8000 + v), *be), best)) / 400000;
        if (on_machine) { double share = double(most) / R.size(); oracle = share * oracle + (1 - share) * p4; }  // planted only on its machine's rounds
        Outcome o = run(S, C, *be, false);
        char label[96]; std::snprintf(label, sizeof label, "simulated machine, six numbers +%.0f%%%s", 100 * d, on_machine ? (" on " + target + " only").c_str() : "");
        print_outcome(label, o, p4, p3);
        std::printf("  planted %s; knowing them, the best 15 hold 4+ in %.2f%% of rounds\n", mask_json(planted).c_str(), 100 * oracle);
        std::fflush(stdout);
        vals.push_back({d, on_machine, planted, oracle, std::move(o)});
    }

    FILE* f = std::fopen(out.c_str(), "w");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", out.c_str()); return 2; }
    std::fprintf(f, "{\n \"nested_mc\": {\"tol\": %g, \"k0\": %d, \"kmax\": %d},\n", C.nmc.tol, C.nmc.k0, C.nmc.kmax);
    std::fprintf(f, " \"backend\": \"%s\", \"particles\": %d, \"networks\": %d, \"radix_experts\": %d, \"samples\": %d, \"start\": \"%s\", \"rounds_total\": %zu, \"last_draw\": \"%s\",\n"
                    " \"chance\": {\"rate4\": %.6f, \"rate3\": %.6f},\n \"real\": {\n",
                 be->name(), C.particles, NETS, EXPERTS, C.samples, C.start.c_str(), R.size(), R.back().date.c_str(), p4, p3);
    if (real_on) {
        write_outcome(f, real, p4, p3, "  ");
        // the wheel's real record over the last six months, round by round
        const std::string& lastd = R.back().date; int y = std::stoi(lastd.substr(0, 4)), mo = std::stoi(lastd.substr(5, 2)) - 6;
        if (mo < 1) { mo += 12; y--; }
        char ym[64]; std::snprintf(ym, sizeof ym, "%04d-%02d", y, mo); const std::string from = ym + lastd.substr(7);
        std::fprintf(f, ",\n  \"recent\": {\"from\": \"%s\", \"price\": 2, \"rounds\": [", from.c_str());
        bool first = true;
        for (auto& pl : real.played) {
            if (pl.date < from) continue;  // the same day six months before the last draw
            std::fprintf(f, "%s\n   {\"date\": \"%s\", \"round\": %d, \"machine\": \"%s\", \"ball_set\": \"%s\", \"draw\": %s, \"numbers\": %s, \"in15\": %d, \"best\": %d, \"lines3\": %d, \"prizes\": %d}",
                         first ? "" : ",", pl.date.c_str(), pl.slot + 1, pl.machine.c_str(), pl.ball_set.c_str(), mask_json(pl.draw).c_str(), mask_json(pl.set).c_str(),
                         std::popcount(pl.draw & pl.set), pl.best, pl.lines3, pl.money);
            first = false;
        }
        std::fprintf(f, "]}");
        std::fprintf(f, ",\n  \"next\": {\"night\": \"%s\", \"numbers\": %s, \"forecast4\": %.5f, \"lines\": [", real.next_night.c_str(), mask_json(real.next15).c_str(), real.next_forecast4);
        Wheel nw = wheel_of(real.next15);
        for (size_t l = 0; l < nw.lines.size(); l++) std::fprintf(f, "%s%s", l ? ", " : "", mask_json(nw.lines[l]).c_str());
        std::fprintf(f, "], \"weights\": [");
        for (int i = 0; i < POOL; i++) std::fprintf(f, "%s%.7f", i ? ", " : "", real.next_q[i]);
        std::fprintf(f, "]}\n");
    }
    std::fprintf(f, " },\n \"reverse\": {\"nulls\": %d, \"hypotheses\": {", rev.nulls);
    for (int h = 0; h < NHYP && rev.nulls; h++) std::fprintf(f, "%s\"%s\": {\"evidence\": %.4f, \"null_mean\": %.4f, \"null_p95\": %.4f, \"p\": %.4f, \"scale\": %.4f}", h ? ", " : "",
                                               HYP_NAMES[h], rev.evidence[h], rev.null_mean[h], rev.null_p95[h], rev.p[h], rev.tau[h]);
    std::fprintf(f, "}},\n \"validation\": [\n");
    for (size_t v = 0; v < vals.size(); v++) {
        std::fprintf(f, "  {\"delta\": %g, \"machine\": %s, \"planted\": %s, \"oracle_rate4\": %.5f,\n", vals[v].delta, vals[v].machine ? ("\"" + target + "\"").c_str() : "null",
                     mask_json(vals[v].planted).c_str(), vals[v].oracle4);
        write_outcome(f, vals[v].o, p4, p3, "   ");
        std::fprintf(f, "}%s\n", v + 1 < vals.size() ? "," : "");
    }
    std::fprintf(f, " ]\n}\n");
    std::fclose(f);
    std::printf("wrote %s\n", out.c_str());
}
