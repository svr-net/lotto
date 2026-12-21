// Conditional probability: P(a number is drawn | an event before the night), learned from every real round and shrunk
// towards 6/59 as far as the draws ask. A part of the mixture, an input of the networks, and the report's Conditional tab.
//
// Every rule splits the 59 numbers into cells by an event. Every event is read as it stood before the night, the same
// for learning as for forecasting (a night's second round is forecast before its first is drawn):
//   number           the number itself (its own rate over every round)
//   repeat, lag 2, lag 3   drawn in the last round before the night; in the one before; three rounds back
//   gap              rounds since last drawn: 1, 2, 3-5, 6-10, 11-20, 21-40, 41+ (or never)
//   recent count     times drawn in the last 20 rounds: 0 .. 4, 5+
//   long count       times drawn in the last 100 rounds: 0-6, 7-8, 9-10, 11-12, 13-14, 15+ (10.2 on average)
//   neighbour        a number one either side was drawn in the last round (and the number itself was not)
//   final digit      a number with the same final digit was drawn in the last round
//   decade count     how many of the last round's other numbers share its decade (1-9, 10-19, ..., 50-59): 0, 1, 2, 3+
//   odd count        odd or even, by how many of the last round's six were odd
//   low count        low (1-29) or high, by how many of the last round's six were low
//   bonus            it was the last round's bonus ball
//   follower         P(i | j drawn in the last round), every pair j != i: each of the last round's other numbers is a
//                    piece of evidence, their lifts multiplied (naive Bayes)
//   weekday          the number on the night's day of the week (known in advance)
//   machine, ball set, machine x set   the number on the machine, the ball set, the pairing that runs the round
//   machine last, set last   drawn the last time the round's machine (ball set) ran
// Each cell counts the numbers in it before a round (n) and how many of them were drawn (k). Given a Beta prior of
// strength a around P = 6/59, its conditional chance is (k + a P) / (n + a). The strength is not estimated but averaged
// over: every a of A_GRID, and no conditioning at all (every cell at P) as likely a priori as all of them together,
// each weighted by how well it explains the rule's cells (Beta-binomial against binomial, exact). Cells that vary only
// as chance makes them leave the rule near 6/59; a point estimate of the spread (DerSimonian-Laird) conditioned on chance
// about one rule-night in three and lost about nine times as much on fair draws. The machine, ball set and pairing of a
// coming night are not known before it: those rules' lifts are averaged over the schedule forecast (reverse.hpp).
//
// Each rule is an expert whose ball probabilities are proportional to its lift. "combined" weighs every rule's log-lift
// by an exponent learned from the real orders: a Gaussian over the exponents, one Laplace step on every order (the
// draw ball by ball, Plackett-Luce), from a prior of 0 +- s per rule (0: no conditioning; 1: the lift as estimated),
// for each scale s of COMB_SD, the scales mixed by their evidence. The rules are combined only as far as the draws
// support them: on fair simulated draws naive Bayes (every exponent 1) loses about 80 nats over the 59-ball era, this
// about one. The driver weights the experts by their real predictions (exact log score), and the combined log-lift
// feeds the networks.
#pragma once
#include <cctype>
#include <map>

#include "reverse.hpp"

enum CondRule { C_NUMBER, C_REPEAT, C_LAG2, C_LAG3, C_GAP, C_RECENT, C_LONG, C_NEIGHBOUR, C_DIGIT, C_DECADE, C_ODD, C_LOW, C_BONUS, C_FOLLOWER,
                C_WEEKDAY, C_MACHINE, C_BALL_SET, C_PAIRING, C_MACHINE_LAST, C_SET_LAST, CRULES };
constexpr int CEXPERTS = CRULES + 1;  // each rule, then the learned combination of all of them
inline const char* COND_NAMES[CEXPERTS] = {"number", "repeat", "lag 2", "lag 3", "gap", "recent count", "long count", "neighbour", "final digit",
                                           "decade count", "odd count", "low count", "bonus", "follower", "weekday", "machine", "ball set",
                                           "machine x set", "machine last", "set last", "combined"};
constexpr int COND_WINDOW = 20, LONG_WINDOW = 100;
// What a rule's cell depends on beyond the draws before the night: nothing, the weekday, or the round's machine, ball
// set or pairing. The driver passes each as a chance per group (the weekday is known; the rest are forecast).
enum CondContext { X_NONE, X_DAY, X_MACHINE, X_SET, X_PAIRING, XCONTEXTS };
inline CondContext cond_context(int r) {
    switch (r) {
        case C_WEEKDAY: return X_DAY;
        case C_MACHINE: case C_MACHINE_LAST: return X_MACHINE;
        case C_BALL_SET: case C_SET_LAST: return X_SET;
        case C_PAIRING: return X_PAIRING;
        default: return X_NONE;
    }
}
using Dist = std::map<std::string, double>;
inline const char* DAY_NAMES[7] = {"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"};
inline std::string round_group(int x, const Round& r) {  // a real round's group under a context
    return x == X_DAY ? DAY_NAMES[weekday(r.date)] : x == X_MACHINE ? r.machine : x == X_SET ? r.ball_set : x == X_PAIRING ? r.machine + "|" + r.ball_set : "";
}
constexpr Mask ODD = [] { Mask m = 0; for (int i = 0; i < POOL; i += 2) m |= Mask(1) << i; return m; }();  // the numbers 1, 3, 5, ...
constexpr Mask LOW = (Mask(1) << 29) - 1;                                                             // 1-29

// The strengths a rule's Beta prior around P may have (in numbers counted), log-uniform a priori; "no conditioning"
// (every cell at P) is as likely a priori as all of them together. A cell's log Bayes factor at strength a is the
// log of its Beta-binomial likelihood over its binomial one at P.
constexpr double A_GRID[] = {10, 31.6, 100, 316, 1000, 3160, 1e4, 3.16e4, 1e5, 3.16e5, 1e6};
constexpr int NA = int(std::size(A_GRID));
inline double lbeta(double x, double y) { return std::lgamma(x) + std::lgamma(y) - std::lgamma(x + y); }
struct Cell {
    double n = 0, k = 0;  // numbers in it before a round, numbers drawn
    double lbf[NA] = {};  // its log Bayes factor at each strength, as of its last refresh
    bool dirty = false;
    void refresh(double p, double* total) {  // keeps a rule's total log Bayes factor per strength in step
        const double null = k * std::log(p) + (n - k) * std::log(1 - p);
        for (int j = 0; j < NA; j++) {
            const double a = A_GRID[j], l = lbeta(k + a * p, n - k + a * (1 - p)) - lbeta(a * p, a * (1 - p)) - null;
            total[j] += l - lbf[j]; lbf[j] = l;
        }
        dirty = false;
    }
};
using Cells = std::map<std::string, Cell>;
// A rule's posterior over its strength: the chance of no conditioning, and of each strength
struct Strength {
    double none, w[NA];
    explicit Strength(const double* lbf) {
        double mx = 0, z; for (int j = 0; j < NA; j++) mx = std::max(mx, lbf[j] - std::log(double(NA)));
        z = none = std::exp(-mx);
        for (int j = 0; j < NA; j++) z += w[j] = std::exp(lbf[j] - std::log(double(NA)) - mx);
        none /= z; for (double& x : w) x /= z;
    }
    double differ() const { return 1 - none; }  // the chance its cells differ at all
    double typical() const {  // its strength, if they do (geometric mean)
        double s = 0, l = 0; for (int j = 0; j < NA; j++) { s += w[j]; l += w[j] * std::log(A_GRID[j]); }
        return s > 0 ? std::exp(l / s) : A_GRID[NA - 1];
    }
};
// In-place Cholesky factor (lower) of an n x n symmetric positive definite matrix, and solving L L' x = b with it
inline void cholesky(double* A, int n) {
    for (int j = 0; j < n; j++) {
        double d = A[j * n + j]; for (int k = 0; k < j; k++) d -= A[j * n + k] * A[j * n + k];
        A[j * n + j] = std::sqrt(std::max(d, 1e-300));
        for (int i = j + 1; i < n; i++) { double s = A[i * n + j]; for (int k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k]; A[i * n + j] = s / A[j * n + j]; }
    }
}
inline void chol_solve(const double* L, int n, double* b) {
    for (int i = 0; i < n; i++) { for (int k = 0; k < i; k++) b[i] -= L[i * n + k] * b[k]; b[i] /= L[i * n + i]; }
    for (int i = n - 1; i >= 0; i--) { for (int k = i + 1; k < n; k++) b[i] -= L[k * n + i] * b[k]; b[i] /= L[i * n + i]; }
}

// The combination at one prior scale: a Gaussian over the rules' exponents (mean m, precision prec), from 0 +- sd per
// rule, and the log evidence of the orders it has learned (Laplace). The driver's "combined" mixes the scales of
// COMB_SD by their evidence, so the draws also decide how far the rules may be trusted together.
constexpr double COMB_SD[] = {0.03, 0.1, 0.3, 1};
constexpr int NCOMB = int(std::size(COMB_SD));
struct Combination {
    double m[CRULES] = {}, prec[CRULES * CRULES] = {}, lev = 0;
    explicit Combination(double sd = 1) { for (int r = 0; r < CRULES; r++) prec[r * CRULES + r] = 1 / (sd * sd); }
    double logdet_chol(double* L) const { std::copy(prec, prec + CRULES * CRULES, L); cholesky(L, CRULES); double s = 0; for (int r = 0; r < CRULES; r++) s += 2 * std::log(L[r * CRULES + r]); return s; }
    void cov(double* S) const {  // the precision's inverse, column by column
        double L[CRULES * CRULES]; logdet_chol(L);
        for (int c = 0; c < CRULES; c++) { double e[CRULES] = {}; e[c] = 1; chol_solve(L, CRULES, e); for (int r = 0; r < CRULES; r++) S[r * CRULES + c] = e[r]; }
    }
    // One Laplace step on a real order: one Newton step of the log posterior from its mean, the order's features x the
    // night's forecast log-lifts (only the n rules in act lift anything); adds the order's marginal likelihood
    void learn(const double (*x)[POOL], const int* act, int n, const Order& o) {
        double z[POOL], e[POOL], mx = -1e300, tot = 0;
        for (int i = 0; i < POOL; i++) { z[i] = 0; for (int a = 0; a < n; a++) z[i] += m[act[a]] * x[act[a]][i]; mx = std::max(mx, z[i]); }
        for (int i = 0; i < POOL; i++) tot += e[i] = std::exp(z[i] - mx);
        double g[CRULES] = {}, H[CRULES * CRULES] = {}, ex[CRULES], exx[CRULES * CRULES];
        Mask used = 0;
        for (int k = 0; k < PICK; k++) {  // the gradient and curvature of log P(order), ball by ball
            std::fill(ex, ex + n, 0.0); std::fill(exx, exx + n * n, 0.0);
            for (int j = 0; j < POOL; j++) {
                if (used >> j & 1) continue;
                const double pj = e[j] / tot;
                for (int a = 0; a < n; a++) { const double xa = pj * x[act[a]][j]; ex[a] += xa; for (int b = 0; b <= a; b++) exx[a * n + b] += xa * x[act[b]][j]; }
            }
            for (int a = 0; a < n; a++) { g[a] += x[act[a]][o[k]] - ex[a]; for (int b = 0; b <= a; b++) H[a * n + b] += exx[a * n + b] - ex[a] * ex[b]; }
            used |= Mask(1) << o[k]; tot -= e[o[k]];
        }
        double L[CRULES * CRULES], step[CRULES] = {};
        const double before = logdet_chol(L);
        double old[CRULES * CRULES]; std::copy(prec, prec + CRULES * CRULES, old);
        for (int a = 0; a < n; a++) for (int b = 0; b <= a; b++) { prec[act[a] * CRULES + act[b]] += H[a * n + b]; if (a != b) prec[act[b] * CRULES + act[a]] += H[a * n + b]; }
        const double after = logdet_chol(L);
        for (int a = 0; a < n; a++) step[act[a]] = g[a];
        chol_solve(L, CRULES, step);
        double pull = 0; for (int r = 0; r < CRULES; r++) for (int s = 0; s < CRULES; s++) pull += step[r] * old[r * CRULES + s] * step[s];
        for (int r = 0; r < CRULES; r++) m[r] += step[r];
        for (int i = 0; i < POOL; i++) { z[i] = 0; for (int a = 0; a < n; a++) z[i] += m[act[a]] * x[act[a]][i]; }
        lev += pl_logprob(z, o) - 0.5 * pull + 0.5 * (before - after);  // the likelihood at the new mean, the prior's pull, the volume
    }
};

struct Conditional {
    static constexpr double P = double(PICK) / POOL;
    Cells cells[CRULES];
    double lbf[CRULES][NA] = {};  // each rule's log Bayes factor per strength: the sum of its cells'
    std::vector<Mask> hist;  // every round before the night
    int last[POOL], bonus = -1, recent[POOL] = {}, longc[POOL] = {};
    std::map<std::string, Mask> on_machine, on_set;  // the last draw on each machine, each ball set
    std::vector<Combination> comb;  // the combination, one per prior scale
    double xl[CRULES][POOL] = {};  // the night's log-lifts, as forecast, from which its orders teach the combination
    Conditional() { std::fill(last, last + POOL, -1); for (double sd : COMB_SD) comb.emplace_back(sd); }

    static std::string gap_bin(int g) {
        return g <= 0 ? "never" : g == 1 ? "1" : g == 2 ? "2" : g <= 5 ? "3-5" : g <= 10 ? "6-10" : g <= 20 ? "11-20" : g <= 40 ? "21-40" : "41+";
    }
    static std::string long_bin(int c) { return c <= 6 ? "0-6" : c <= 8 ? "7-8" : c <= 10 ? "9-10" : c <= 12 ? "11-12" : c <= 14 ? "13-14" : "15+"; }
    // Calls f(cell) for every cell number i is in under rule r before the night; g: the round's group under the rule's context
    template <class F> void each_cell(int r, int i, const std::string& g, F&& f) const {
        const int T = int(hist.size());
        const Mask prev = T ? hist[T - 1] : 0, me = Mask(1) << i;
        auto back = [&](int k) { return T >= k && (hist[T - k] >> i & 1); };
        auto yn = [&](bool b) { f(b ? "yes" : "no"); };
        auto share = [&](auto same) { int c = 0; for (Mask m = prev & ~me; m; m &= m - 1) c += same(std::countr_zero(m)); return c; };
        switch (r) {
            case C_NUMBER: return f(std::to_string(i + 1));
            case C_REPEAT: return yn(back(1));
            case C_LAG2: return yn(back(2));
            case C_LAG3: return yn(back(3));
            case C_GAP: return f(gap_bin(last[i] < 0 ? 0 : T - last[i]));
            case C_RECENT: return f(recent[i] >= 5 ? "5+" : std::to_string(recent[i]));
            case C_LONG: return f(long_bin(longc[i]));
            case C_NEIGHBOUR: return yn(!(prev & me) && share([&](int j) { return j == i - 1 || j == i + 1; }));
            case C_DIGIT: return yn(share([&](int j) { return (j + 1) % 10 == (i + 1) % 10; }));
            case C_DECADE: { const int c = share([&](int j) { return (j + 1) / 10 == (i + 1) / 10; }); return f(c >= 3 ? "3+" : std::to_string(c)); }
            case C_ODD: return f(std::string(ODD & me ? "odd" : "even") + ", " + std::to_string(std::popcount(prev & ODD)) + " odd");
            case C_LOW: return f(std::string(LOW & me ? "low" : "high") + ", " + std::to_string(std::popcount(prev & LOW)) + " low");
            case C_BONUS: return yn(bonus == i);
            case C_FOLLOWER: for (Mask m = prev & ~me; m; m &= m - 1) f(std::to_string(std::countr_zero(m) + 1) + " > " + std::to_string(i + 1)); return;
            case C_WEEKDAY: case C_MACHINE: case C_BALL_SET: case C_PAIRING: return f(g + ": " + std::to_string(i + 1));
            case C_MACHINE_LAST: case C_SET_LAST: { auto& m = r == C_MACHINE_LAST ? on_machine : on_set; auto it = m.find(g); return yn(it != m.end() && (it->second & me)); }
        }
    }
    Strength strength(int r) const { return Strength(lbf[r]); }
    // A cell's posterior lift over P, averaged over the rule's strengths (no conditioning: P), and (logvar) how uncertain
    // its log rate still is: Var(rate) / mean^2 (the delta method), finite even for a rate near 0
    double lift(int r, const std::string& key, const Strength& S, double* logvar) const {
        auto it = cells[r].find(key);
        const double n = it == cells[r].end() ? 0 : it->second.n, k = it == cells[r].end() ? 0 : it->second.k;
        double m = S.none * P, m2 = S.none * P * P;
        for (int j = 0; j < NA; j++) {
            const double a = A_GRID[j], mj = (k + a * P) / (n + a);
            m += S.w[j] * mj; m2 += S.w[j] * (mj * mj + mj * (1 - mj) / (n + a + 1));
        }
        *logvar = std::max(0.0, m2 - m * m) / (m * m);
        return m / P;
    }
    // Number i's log-lift under rule r (ll) and its variance (lv); a context rule's lift averaged over its groups' chances
    void rule_lift(int r, int i, const Dist& ctx, const Strength& a, double& ll, double& lv) const {
        auto at = [&](const std::string& g, double& v) {
            double l = 0; v = 0; each_cell(r, i, g, [&](const std::string& key) { double x; l += std::log(lift(r, key, a, &x)); v += x; });
            return l;
        };
        if (cond_context(r) == X_NONE) { ll = at("", lv); return; }
        double s = 0, w = 0, vs = 0;
        for (auto& [g, pg] : ctx) { double v; s += pg * std::exp(at(g, v)); vs += pg * v; w += pg; }
        ll = w > 0 ? std::log(s / w) : 0; lv = w > 0 ? vs / w : 0;
    }
    // Each scale's weight, from the evidence of the orders so far
    void comb_weights(double* w) const { double mx = -1e300, s = 0; for (auto& c : comb) mx = std::max(mx, c.lev); for (int c = 0; c < NCOMB; c++) s += w[c] = std::exp(comb[c].lev - mx); for (int c = 0; c < NCOMB; c++) w[c] /= s; }
    // The exponents' mean and standard deviation over the scales by their weights, and the scales' mean
    double exponents(double* mean, double* sd) const {
        double w[NCOMB], S[CRULES * CRULES], sc = 0; comb_weights(w);
        std::fill(mean, mean + CRULES, 0.0); std::fill(sd, sd + CRULES, 0.0);
        for (int c = 0; c < NCOMB; c++) { comb[c].cov(S); sc += w[c] * COMB_SD[c]; for (int r = 0; r < CRULES; r++) { mean[r] += w[c] * comb[c].m[r]; sd[r] += w[c] * (S[r * CRULES + r] + comb[c].m[r] * comb[c].m[r]); } }
        for (int r = 0; r < CRULES; r++) sd[r] = std::sqrt(std::max(0.0, sd[r] - mean[r] * mean[r]));
        return sc;
    }
    // Every expert's ball probabilities (q: CEXPERTS x POOL), every number's combined log-lift (feat: POOL), the chance
    // each rule's cells differ (differ: CRULES) and each expert's posterior variance of every number's log-lift
    // (lv: CEXPERTS x POOL) before the night. ctx: the chance of each group per context. Keeps the night's log-lifts for
    // learning the combination.
    void forecast(const Dist* ctx, std::vector<double>& q, double* feat, double* differ, std::vector<double>& lv) {
        double V[CRULES][POOL], S[CRULES * CRULES], w[NCOMB];
        for (int r = 0; r < CRULES; r++) {
            const Strength s = strength(r); differ[r] = s.differ();
            for (int i = 0; i < POOL; i++) rule_lift(r, i, ctx[cond_context(r)], s, xl[r][i], V[r][i]);
        }
        q.assign(size_t(CEXPERTS) * POOL, 0.0); lv.assign(size_t(CEXPERTS) * POOL, 0.0);
        for (int r = 0; r < CRULES; r++) { softmax(xl[r], &q[size_t(r) * POOL]); std::copy_n(V[r], POOL, &lv[size_t(r) * POOL]); }
        comb_weights(w);
        for (int c = 0; c < NCOMB; c++) {  // combined: each scale's forecast, mixed by the scales' weights
            const Combination& k = comb[c]; double z[POOL], qc[POOL]; k.cov(S);
            for (int i = 0; i < POOL; i++) {
                double v = 0; z[i] = 0;
                for (int r = 0; r < CRULES; r++) {
                    z[i] += k.m[r] * xl[r][i]; v += k.m[r] * k.m[r] * V[r][i];
                    for (int s = 0; s < CRULES; s++) v += xl[r][i] * S[r * CRULES + s] * xl[s][i];  // and the exponents' own uncertainty
                }
                lv[size_t(CRULES) * POOL + i] += w[c] * v;
            }
            softmax(z, qc);
            for (int i = 0; i < POOL; i++) q[size_t(CRULES) * POOL + i] += w[c] * qc[i];
        }
        for (int i = 0; i < POOL; i++) feat[i] = std::log(POOL * q[size_t(CRULES) * POOL + i]);
    }
    // Learn a night's real rounds (rounds t0 .. t1 - 1): the combination from each order, then every cell (each number
    // in it before the night counts one, and one drawn if it was), then move on past the night
    void learn(const std::vector<Round>& R, int t0, int t1) {
        int act[CRULES], n = 0;  // the rules that lift anything tonight
        for (int r = 0; r < CRULES; r++) if (std::any_of(xl[r], xl[r] + POOL, [](double x) { return x != 0; })) act[n++] = r;
        if (n) for (int t = t0; t < t1; t++) for (auto& c : comb) c.learn(xl, act, n, R[t].order);
        std::vector<Cell*> touched[CRULES];
        for (int t = t0; t < t1; t++) {
            std::string g[XCONTEXTS]; for (int x = 0; x < XCONTEXTS; x++) g[x] = round_group(x, R[t]);
            for (int r = 0; r < CRULES; r++) for (int i = 0; i < POOL; i++) {
                const double d = R[t].draw >> i & 1;
                each_cell(r, i, g[cond_context(r)], [&](const std::string& key) {
                    Cell& c = cells[r][key]; c.n += 1; c.k += d;
                    if (!c.dirty) { c.dirty = true; touched[r].push_back(&c); }
                });
            }
        }
        for (int r = 0; r < CRULES; r++) for (Cell* c : touched[r]) c->refresh(P, lbf[r]);  // only the cells the night changed
        for (int t = t0; t < t1; t++) {
            const int T = int(hist.size());
            if (T >= COND_WINDOW) for (Mask m = hist[T - COND_WINDOW]; m; m &= m - 1) recent[std::countr_zero(m)]--;
            if (T >= LONG_WINDOW) for (Mask m = hist[T - LONG_WINDOW]; m; m &= m - 1) longc[std::countr_zero(m)]--;
            hist.push_back(R[t].draw);
            for (Mask m = R[t].draw; m; m &= m - 1) { const int i = std::countr_zero(m); last[i] = T; recent[i]++; longc[i]++; }
            bonus = R[t].bonus; on_machine[R[t].machine] = R[t].draw; on_set[R[t].ball_set] = R[t].draw;
        }
    }

    // ------------------------------------------------------------ the report's tables
    // Rule r's cells over every round so far: lift k / (n P), an exact two-sided binomial p, q adjusted within the rule
    // (Benjamini-Hochberg), and the rule's chi-square of homogeneity across its cells. A rule of more than 16 cells
    // lists its 12 strongest; the others list every cell, in order.
    void write_cells(FILE* f, int r) const {
        struct Row { std::string key; double n, k, p; };
        std::vector<Row> rows; double chi = 0;
        for (auto& [key, c] : cells[r]) if (c.n > 0) {
            rows.push_back({key, c.n, c.k, binom_two_sided(int(c.n), int(c.k), P)});
            chi += (c.k - c.n * P) * (c.k - c.n * P) / (c.n * P * (1 - P));
        }
        std::vector<double> ps; for (auto& x : rows) ps.push_back(x.p);
        const auto q = bh_q(ps); int sig = 0; for (double x : q) sig += x < 0.05;
        std::vector<size_t> show(rows.size()); std::iota(show.begin(), show.end(), 0);
        auto natural = [&](size_t a, size_t b) {  // "2" before "11-20", numbers before words
            const std::string &x = rows[a].key, &y = rows[b].key; const bool dx = std::isdigit(x[0]), dy = std::isdigit(y[0]);
            if (dx != dy) return dx;
            if (dx && std::stoi(x) != std::stoi(y)) return std::stoi(x) < std::stoi(y);
            return x < y;
        };
        if (rows.size() > 16) { std::sort(show.begin(), show.end(), [&](size_t a, size_t b) { return rows[a].p < rows[b].p; }); show.resize(12); }
        else std::sort(show.begin(), show.end(), natural);
        const int df = std::max(1, int(rows.size()) - 1);
        std::fprintf(f, "\"chi2\": %.4f, \"df\": %d, \"p\": %.6f, \"cells_total\": %zu, \"significant_q05\": %d, \"cells\": [", chi, df, chi2_sf(chi, df), rows.size(), sig);
        for (size_t s = 0; s < show.size(); s++) {
            const Row& x = rows[show[s]];
            std::fprintf(f, "%s{\"cell\": \"%s\", \"n\": %.0f, \"drawn\": %.0f, \"p_cond\": %.6f, \"lift\": %.5f, \"p\": %.6f, \"q\": %.6f}", s ? ", " : "", x.key.c_str(), x.n, x.k,
                         x.k / x.n, x.k / x.n / P, x.p, q[show[s]]);
        }
        std::fprintf(f, "]");
    }
};

// The report's family tests of the draws themselves, beyond any one number's rule: whether two numbers come out
// together more than chance (every pair, P(j | i drawn in the same round)), whether a number comes out at one place in
// the order more than chance (ball k of the six), and whether a night's second round repeats its first.
inline void write_families(FILE* f, const std::vector<Round>& R, const char* ind) {
    const double T = double(R.size()), P = double(PICK) / POOL;
    struct Cell { std::string name; double n, k, p0, p; };
    auto family = [&](const char* name, std::vector<Cell> c, double chi, int df, bool last) {
        std::vector<double> ps; for (auto& x : c) ps.push_back(x.p);
        const auto q = bh_q(ps); int sig = 0; for (double x : q) sig += x < 0.05;
        std::vector<size_t> o(c.size()); std::iota(o.begin(), o.end(), 0);
        std::sort(o.begin(), o.end(), [&](size_t a, size_t b) { return c[a].p < c[b].p; }); o.resize(std::min<size_t>(o.size(), 12));
        std::fprintf(f, "%s \"%s\": {\"chi2\": %.4f, \"df\": %d, \"p\": %.6f, \"significant_q05\": %d, \"top\": [", ind, name, chi, df, chi2_sf(chi, df), sig);
        for (size_t s = 0; s < o.size(); s++) {
            const Cell& x = c[o[s]];
            std::fprintf(f, "%s{\"condition\": \"%s\", \"n\": %.0f, \"drawn\": %.0f, \"lift\": %.5f, \"p\": %.6f, \"q\": %.6f}", s ? ", " : "", x.name.c_str(), x.n, x.k, x.n ? x.k / x.n / x.p0 : 0, x.p, q[o[s]]);
        }
        std::fprintf(f, "]}%s\n", last ? "" : ",");
    };
    std::fprintf(f, "%s\"families\": {\n", ind);
    {   // pairs: co-occurrences against T C(57, 4) / C(59, 6) each; a cell is j given i, n the rounds with i, chance 5/58
        std::vector<double> occ(POOL, 0.0), co(POOL * POOL, 0.0);
        for (auto& r : R) for (Mask a = r.draw; a; a &= a - 1) { const int i = std::countr_zero(a); occ[i]++; for (Mask b = a & (a - 1); b; b &= b - 1) co[i * POOL + std::countr_zero(b)]++; }
        const double e = T * choose(POOL - 2, PICK - 2) / choose(POOL, PICK), p0 = double(PICK - 1) / (POOL - 1); double chi = 0;
        std::vector<Cell> c;
        for (int i = 0; i < POOL; i++) for (int j = i + 1; j < POOL; j++) {
            const double k = co[i * POOL + j]; chi += (k - e) * (k - e) / e;
            c.push_back({std::to_string(j + 1) + " given " + std::to_string(i + 1), occ[i], k, p0, binom_two_sided(int(occ[i]), int(k), p0)});
        }
        family("pair", c, chi, POOL * (POOL - 1) / 2 - 1, false);
    }
    {   // ball position: ball k of the order is i, chance 1/59 each
        std::vector<Cell> c; double chi = 0;
        for (int k = 0; k < PICK; k++) {
            double n[POOL] = {}; for (auto& r : R) n[r.order[k]]++;
            for (int i = 0; i < POOL; i++) {
                chi += (n[i] - T / POOL) * (n[i] - T / POOL) / (T / POOL);
                c.push_back({std::to_string(i + 1) + " as ball " + std::to_string(k + 1), T, n[i], 1.0 / POOL, binom_two_sided(int(T), int(n[i]), 1.0 / POOL)});
            }
        }
        family("position", c, chi, PICK * (POOL - 1), false);
    }
    {   // the same night: round 2's numbers that were drawn in round 1
        double n = 0, k = 0;
        for (size_t t = 1; t < R.size(); t++) if (R[t].date == R[t - 1].date) { n += PICK; k += std::popcount(R[t].draw & R[t - 1].draw); }
        const double chi = n ? (k - n * P) * (k - n * P) / (n * P * (1 - P)) : 0;
        family("same night", {{"drawn in round 1 of the same night", n, k, P, binom_two_sided(int(n), int(k), P)}}, chi, 1, true);
    }
    std::fprintf(f, "%s}", ind);
}
