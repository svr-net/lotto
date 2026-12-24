// Conditional probability: P(a number is drawn | an event), learned from every real round and shrunk towards chance
// as far as the draws ask. A part of the mixture, an input of the networks, and the report's Conditional tab.
//
// A rule before the night splits the 59 numbers into cells by an event as it stood before the night, the same for
// learning as for forecasting (a night's second round is forecast before its first is drawn):
//   number           the number itself (its own rate over every round)
//   repeat, lag 2, lag 3   drawn in the last round before the night; in the one before; three rounds back
//   gap              rounds since last drawn: 1, 2, 3-5, 6-10, 11-20, 21-40, 41+ (or never)
//   recent count     times drawn in the last 20 rounds: 0 .. 4, 5+
//   long count       times drawn in the last 100 rounds: 0-6, 7-8, 9-10, 11-12, 13-14, 15+ (10.2 on average)
//   distance         d apart from a number of the last round, every d (1 apart: a neighbour)
//   final digit      a number with the same final digit was drawn in the last round
//   decade count     how many of the last round's other numbers share its decade (1-9, 10-19, ..., 50-59): 0, 1, 2, 3+
//   odd count        odd or even, by how many of the last round's six were odd
//   low count        low (1-29) or high, by how many of the last round's six were low
//   bonus            it was the last round's bonus ball
//   follower         P(i | j drawn in the last round), every pair j != i
//   follower lag 2   P(i | j drawn two rounds back), every pair
//   pair follower    P(i | j and k both drawn in the last round), every triplet
//   weekday          the number on the night's day of the week (known in advance)
//   machine, ball set, machine x set   the number on the machine, the ball set, the pairing that runs the round
//   machine last, set last   drawn the last time the round's machine (ball set) ran
// Each cell counts the numbers in it before a round (n) and how many of them were drawn (k). A number in several cells
// of a rule (distance, the followers) takes each as a piece of evidence, their lifts multiplied (naive Bayes).
//
// A rule of ties asks which numbers come out together in the same round. It splits every pair of numbers (or every
// triplet) into classes; each class counts the pairs of it a round could draw (n: its size, every round) and those
// the round drew (k), against the chance that two given numbers are both drawn, 6/59 x 5/58 (three: x 4/57):
//   pair together      every pair its own class (1,711)
//   distance together  pairs by how far apart they are (1 apart: consecutive numbers)
//   triplet together   every triplet its own class (32,509)
// The pairs of a class share numbers, so under a fair draw its count in a round varies more than a binomial's (or
// less): its exact design effect scales n and k to their binomial equivalents before the Beta-binomial and the tests
// see them (1 for a single pair or triplet). Classes of pairs by their decades, or by odd or even and low or high,
// were tried and left out: they are a few counts of each draw's make-up seen many times over, so their cells move
// together, and summed as independent evidence they conditioned on chance (down to -9 nats on fair draws).
// A rule of ties forecasts no number before the night. Its forecast is a fair
// machine with ties (assimilate.hpp): each ball's chance is lifted by the classes it would make with the balls already
// out that round, which changes which sets of six are likely, and so which 15 hold 4+ most often.
//
// Given a Beta prior of strength a around the chance p, a cell's conditional chance is (k + a p) / (n + a). The
// strength is not estimated but averaged over: every a of A_GRID, and no conditioning at all (every cell at p) nine
// times as likely a priori as all of them together, each weighted by how well it explains the rule's cells (Beta-binomial
// against binomial, exact). Cells that vary only as chance makes them leave the rule near chance; a point estimate of
// the spread (DerSimonian-Laird) conditioned on chance about one rule-night in three and lost about nine times as much
// on fair draws. The machine, ball set and pairing of a coming night are not known before it: those rules' lifts are
// averaged over the schedule forecast (reverse.hpp).
//
// Each rule is an expert. "combined" weighs every rule's log-lift by an exponent learned from the real orders: a
// Gaussian over the exponents, one Laplace step on every order (the draw ball by ball, Plackett-Luce, the rules of ties
// lifting each ball by the balls already out), from a prior of 0 +- s per rule (0: no conditioning; 1: the lift as
// estimated), for each scale s of COMB_SD, the scales a mixture weighted by their evidence. The rules are combined only
// as far as the draws support them: on fair simulated draws naive Bayes (every exponent 1) loses about 80 nats over the
// 59-ball era, this about one. The driver weights the experts by their real predictions (exact log score), and the
// combined log-lift of every number feeds the networks.
//
// The wheel is the 15 numbers the rules before the night make most probable, every event counted in full and recent
// rounds weighing more. Each cell also counts its rounds by recency, a round t rounds back weighing 2^(-t / H), for six
// half-lives H from 13 rounds (about six weeks) to 416 (about four years); a cell's rate in a memory is (k + a p) /
// (n + a) on those weights, for four smoothings a. A number's score in a memory is the sum over the rules of its cells'
// log-lifts (every lift multiplied in); a rule of the machine, the ball set or the pairing averages its lifts over how
// often each has run in that memory. Every memory (half-life and smoothing) votes with its scores standardised, and
// the 15 highest sums are the wheel.
#pragma once
#include <cctype>
#include <map>

#include "reverse.hpp"

enum CondRule { C_NUMBER, C_REPEAT, C_LAG2, C_LAG3, C_GAP, C_RECENT, C_LONG, C_DISTANCE, C_DIGIT, C_DECADE, C_ODD, C_LOW, C_BONUS,
                C_FOLLOWER, C_FOLLOWER2, C_PAIR_FOLLOWER, C_WEEKDAY, C_MACHINE, C_BALL_SET, C_PAIRING, C_MACHINE_LAST, C_SET_LAST,
                C_PAIR, C_PAIR_DISTANCE, C_TRIPLET, CRULES };
constexpr int C_TOGETHER = C_PAIR;  // the rules of ties, from here on: those of pairs, then the triplets
constexpr int TIE_RULES = CRULES - C_TOGETHER, PAIR_RULES = C_TRIPLET - C_TOGETHER;
inline bool together(int r) { return r >= C_TOGETHER; }
constexpr int CEXPERTS = CRULES + 1;  // each rule, then the learned combination of all of them
inline const char* COND_NAMES[CEXPERTS] = {"number", "repeat", "lag 2", "lag 3", "gap", "recent count", "long count", "distance", "final digit",
                                           "decade count", "odd count", "low count", "bonus", "follower", "follower lag 2", "pair follower",
                                           "weekday", "machine", "ball set", "machine x set", "machine last", "set last", "pair together",
                                           "distance together", "triplet together", "combined"};
constexpr int COND_WINDOW = 20, LONG_WINDOW = 100;
// The chance that a given number is drawn; two given numbers both; three; four
constexpr double P1 = double(PICK) / POOL, P2 = P1 * (PICK - 1) / (POOL - 1), P3 = P2 * (PICK - 2) / (POOL - 2), P4 = P3 * (PICK - 3) / (POOL - 3);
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
inline std::string num(int i) { return std::to_string(i + 1); }

// The strengths a rule's Beta prior around its chance may have (in trials counted), log-uniform a priori; "no
// conditioning" (every cell at the chance) nine times as likely a priori as all of them together (at even odds the
// rules lost about four times as much on the real draws; planted events are found about 1 nat later)
constexpr double A_GRID[] = {10, 31.6, 100, 316, 1000, 3160, 1e4, 3.16e4, 1e5, 3.16e5, 1e6};
constexpr int NA = int(std::size(A_GRID));
constexpr double NONE_PRIOR = 0.9;
// The wheel's memories: the half-lives (in rounds) its cells count recent rounds by, and the smoothings (in weighted
// trials) of a cell's rate towards 6/59
constexpr double WHEEL_H[] = {13, 26, 52, 104, 208, 416};
constexpr double WHEEL_A[] = {1, 3, 10, 30};
constexpr int NWH = int(std::size(WHEEL_H)), NWA = int(std::size(WHEEL_A));
inline double lbeta(double x, double y) { return std::lgamma(x) + std::lgamma(y) - std::lgamma(x + y); }
// A cell's log Bayes factor at strength a: the log of its Beta-binomial likelihood over its binomial one at chance p
inline double cell_lbf(double n, double k, double p, double a) {
    return lbeta(k + a * p, n - k + a * (1 - p)) - lbeta(a * p, a * (1 - p)) - (k * std::log(p) + (n - k) * std::log(1 - p));
}
struct Cell {
    double n = 0, k = 0;  // numbers in it before a round, numbers drawn
    double nw[NWH] = {}, kw[NWH] = {};  // the same for the wheel, round t weighing 2^(t / H) (read against 2^(T / H) at round T)
    double lbf[NA] = {};  // its log Bayes factor at each strength, as of its last refresh
    bool dirty = false;
    void refresh(double p, double* total) {  // keeps a rule's total log Bayes factor per strength in step
        for (int j = 0; j < NA; j++) { const double l = cell_lbf(n, k, p, A_GRID[j]); total[j] += l - lbf[j]; lbf[j] = l; }
        dirty = false;
    }
};
using Cells = std::map<std::string, Cell>;
// A rule's posterior over its strength: the chance of no conditioning, and of each strength
struct Strength {
    double none, w[NA];
    explicit Strength(const double* lbf) {
        const double l0 = std::log(NONE_PRIOR), la = std::log((1 - NONE_PRIOR) / NA);
        double mx = l0, z; for (int j = 0; j < NA; j++) mx = std::max(mx, lbf[j] + la);
        z = none = std::exp(l0 - mx);
        for (int j = 0; j < NA; j++) z += w[j] = std::exp(lbf[j] + la - mx);
        none /= z; for (double& x : w) x /= z;
    }
    double differ() const { return 1 - none; }  // the chance its cells differ at all
    double typical() const {  // its strength, if they do (geometric mean)
        double s = 0, l = 0; for (int j = 0; j < NA; j++) { s += w[j]; l += w[j] * std::log(A_GRID[j]); }
        return s > 0 ? std::exp(l / s) : A_GRID[NA - 1];
    }
};
// A cell's posterior lift over its chance p (n trials, k drawn), averaged over the rule's strengths (no conditioning:
// p), and (logvar) how uncertain its log rate still is: Var(rate) / mean^2 (the delta method), finite even near 0
inline double lift_of(double n, double k, double p, const Strength& S, double* logvar) {
    double m = S.none * p, m2 = S.none * p * p;
    for (int j = 0; j < NA; j++) {
        const double a = A_GRID[j], mj = (k + a * p) / (n + a);
        m += S.w[j] * mj; m2 += S.w[j] * (mj * mj + mj * (1 - mj) / (n + a + 1));
    }
    *logvar = std::max(0.0, m2 - m * m) / (m * m);
    return m / p;
}

// A rule of ties' classes. cls maps every pair (at i * POOL + j) or triplet (at (i * POOL + j) * POOL + l), in any
// order, to its class (-1 where a number repeats). Classes of equal size and design effect form a shape, its classes
// kept as a histogram of their counts, so the rule's log Bayes factors cost a few terms however many classes it has.
struct Together {
    int arity = 2; double p = P2, rounds = 0;
    std::vector<int> cls, shape;
    std::vector<std::string> name;
    std::vector<double> size, deff, k;  // per class: its pairs (triplets), its design effect, how many it drew so far
    std::vector<double> ssize, sdeff; std::vector<std::vector<double>> hist;  // per shape: size, design effect, classes by count
    Together() = default;
    // the pairs in classes named by key_of(i, j) (i < j), or (key_of null) every triplet its own class
    explicit Together(std::string (*key_of)(int, int)) : arity(key_of ? 2 : 3), p(key_of ? P2 : P3) {
        cls.assign(arity == 2 ? size_t(POOL) * POOL : size_t(POOL) * POOL * POOL, -1);
        if (arity == 2) {
            std::map<std::string, int> id; std::vector<std::vector<int>> degree;  // per class: how many of its pairs hold each number
            for (int i = 0; i < POOL; i++) for (int j = i + 1; j < POOL; j++) {
                auto [it, fresh] = id.emplace(key_of(i, j), int(name.size()));
                if (fresh) { name.push_back(it->first); size.push_back(0); degree.emplace_back(POOL, 0); }
                const int c = it->second; size[c]++; degree[c][i]++; degree[c][j]++;
                cls[size_t(i) * POOL + j] = cls[size_t(j) * POOL + i] = c;
            }
            // Var(count in a round) = s p (1 - p) + 2 [a (P3 - p^2) + b (P4 - p^2)]: of its s (s - 1) / 2 pairs of
            // pairs, a share a number (three numbers all drawn) and b share none (four)
            for (size_t c = 0; c < name.size(); c++) {
                double a = 0; for (int d : degree[c]) a += d * (d - 1) / 2.0;
                const double s = size[c], b = s * (s - 1) / 2 - a;
                deff.push_back(1 + 2 * (a * (P3 - p * p) + b * (P4 - p * p)) / (s * p * (1 - p)));
            }
        } else {
            for (int i = 0; i < POOL; i++) for (int j = i + 1; j < POOL; j++) for (int l = j + 1; l < POOL; l++) {
                const int c = int(name.size()); name.push_back(num(i) + " & " + num(j) + " & " + num(l)); size.push_back(1); deff.push_back(1);
                const int t[3] = {i, j, l};
                for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) if (y != x) cls[(size_t(t[x]) * POOL + t[y]) * POOL + t[3 - x - y]] = c;
            }
        }
        k.assign(name.size(), 0);
        std::map<std::pair<double, double>, int> sid;
        for (size_t c = 0; c < name.size(); c++) {
            auto [it, fresh] = sid.emplace(std::make_pair(size[c], deff[c]), int(ssize.size()));
            if (fresh) { ssize.push_back(size[c]); sdeff.push_back(deff[c]); hist.push_back({0}); }
            shape.push_back(it->second); hist[it->second][0]++;
        }
    }
    double n(size_t c) const { return rounds * size[c]; }
    double n_eff(size_t c) const { return n(c) / deff[c]; }  // the binomial equivalents
    double k_eff(size_t c) const { return k[c] / deff[c]; }
    void learn(Mask draw) {  // a round: every pair (triplet) it drew
        int d[PICK], m = 0; for (Mask x = draw; x; x &= x - 1) d[m++] = std::countr_zero(x);
        auto bump = [&](int c) {
            const int s = shape[c], h = int(k[c]);
            hist[s][h]--; k[c]++;
            if (hist[s].size() < size_t(h) + 2) hist[s].resize(size_t(h) + 2, 0.0);
            hist[s][h + 1]++;
        };
        for (int a = 0; a < m; a++) for (int b = a + 1; b < m; b++) {
            if (arity == 2) bump(cls[size_t(d[a]) * POOL + d[b]]);
            else for (int e = b + 1; e < m; e++) bump(cls[(size_t(d[a]) * POOL + d[b]) * POOL + d[e]]);
        }
        rounds++;
    }
    void totals(double* lbf) const {  // the rule's log Bayes factor per strength: the sum of its classes'
        std::fill(lbf, lbf + NA, 0.0);
        for (size_t s = 0; s < ssize.size(); s++) for (size_t h = 0; h < hist[s].size(); h++) if (hist[s][h] > 0)
            for (int j = 0; j < NA; j++) lbf[j] += hist[s][h] * cell_lbf(rounds * ssize[s] / sdeff[s], h / sdeff[s], p, A_GRID[j]);
    }
};
inline Together together_rule(int r) {
    switch (r) {
        case C_PAIR: return Together([](int i, int j) { return num(i) + " & " + num(j); });
        case C_PAIR_DISTANCE: return Together([](int i, int j) { return std::to_string(j - i) + " apart"; });
        default: return Together(nullptr);
    }
}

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

// A rule's feature of every ball at each step of an order: a rule before the night its log-lift at every step; a rule
// of ties the log-lifts of the classes each ball would make with the balls already out
using Steps = double[PICK][POOL];
// log P(order) under logits m . x at each step, over the balls left (only the n rules in act lift anything)
inline double steps_logprob(const Steps* x, const double* m, const int* act, int n, const Order& o) {
    double lp = 0; Mask used = 0;
    for (int k = 0; k < PICK; k++) {
        double z[POOL], mx = -1e300, s = 0;
        for (int j = 0; j < POOL; j++) if (!(used >> j & 1)) { z[j] = 0; for (int a = 0; a < n; a++) z[j] += m[act[a]] * x[act[a]][k][j]; mx = std::max(mx, z[j]); }
        for (int j = 0; j < POOL; j++) if (!(used >> j & 1)) s += std::exp(z[j] - mx);
        lp += z[o[k]] - mx - std::log(s); used |= Mask(1) << o[k];
    }
    return lp;
}
// The combination at one prior scale: a Gaussian over the rules' exponents (mean m, precision prec), from 0 +- sd per
// rule, and the log evidence of the orders it has learned (Laplace). "combined" is the scales of COMB_SD weighted by
// their evidence, so the draws also decide how far the rules may be trusted together.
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
    // One Laplace step on a real order: one Newton step of the log posterior from its mean, the order's features x
    // (only the n rules in act lift anything); adds the order's marginal likelihood
    void learn(const Steps* x, const int* act, int n, const Order& o) {
        double g[CRULES] = {}, H[CRULES * CRULES] = {}, ex[CRULES], exx[CRULES * CRULES];
        Mask used = 0;
        for (int k = 0; k < PICK; k++) {  // the gradient and curvature of log P(order), ball by ball
            double z[POOL], e[POOL], mx = -1e300, tot = 0;
            for (int j = 0; j < POOL; j++) if (!(used >> j & 1)) { z[j] = 0; for (int a = 0; a < n; a++) z[j] += m[act[a]] * x[act[a]][k][j]; mx = std::max(mx, z[j]); }
            for (int j = 0; j < POOL; j++) if (!(used >> j & 1)) tot += e[j] = std::exp(z[j] - mx);
            std::fill(ex, ex + n, 0.0); std::fill(exx, exx + n * n, 0.0);
            for (int j = 0; j < POOL; j++) {
                if (used >> j & 1) continue;
                const double pj = e[j] / tot;
                for (int a = 0; a < n; a++) { const double xa = pj * x[act[a]][k][j]; ex[a] += xa; for (int b = 0; b <= a; b++) exx[a * n + b] += xa * x[act[b]][k][j]; }
            }
            for (int a = 0; a < n; a++) { g[a] += x[act[a]][k][o[k]] - ex[a]; for (int b = 0; b <= a; b++) H[a * n + b] += exx[a * n + b] - ex[a] * ex[b]; }
            used |= Mask(1) << o[k];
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
        lev += steps_logprob(x, m, act, n, o) - 0.5 * pull + 0.5 * (before - after);  // the likelihood at the new mean, the prior's pull, the volume
    }
};

struct Conditional {
    static constexpr double P = P1;
    Cells cells[C_TOGETHER];   // the rules before the night
    Together tog[TIE_RULES];   // the rules of ties
    double lbf[CRULES][NA] = {};  // each rule's log Bayes factor per strength: the sum of its cells'
    std::vector<Mask> hist;  // every round before the night
    int last[POOL], bonus = -1, recent[POOL] = {}, longc[POOL] = {};
    std::map<std::string, Mask> on_machine, on_set;  // the last draw on each machine, each ball set
    std::map<std::string, double> runs[XCONTEXTS][NWH];  // how often each machine, ball set, pairing ran, as the wheel weighs rounds
    std::vector<Combination> comb;  // the combination, one per prior scale
    // the night as forecast, from which its orders teach the combination: every number's log-lift under each rule
    // before the night (0 under a rule of ties), every pair's log-lift under each rule of pairs, the triplets'
    // log-lift by count and every triplet's count (capped at 255)
    double xl[CRULES][POOL] = {};
    std::vector<double> phi = std::vector<double>(size_t(PAIR_RULES) * POOL * POOL, 0.0);
    double psi[256] = {};
    std::shared_ptr<const std::vector<uint8_t>> tcount;
    Conditional() {
        std::fill(last, last + POOL, -1);
        for (double sd : COMB_SD) comb.emplace_back(sd);
        for (int r = C_TOGETHER; r < CRULES; r++) tog[r - C_TOGETHER] = together_rule(r);
    }
    size_t cell_count(int r) const { return together(r) ? tog[r - C_TOGETHER].name.size() : cells[r].size(); }

    static std::string gap_bin(int g) {
        return g <= 0 ? "never" : g == 1 ? "1" : g == 2 ? "2" : g <= 5 ? "3-5" : g <= 10 ? "6-10" : g <= 20 ? "11-20" : g <= 40 ? "21-40" : "41+";
    }
    static std::string long_bin(int c) { return c <= 6 ? "0-6" : c <= 8 ? "7-8" : c <= 10 ? "9-10" : c <= 12 ? "11-12" : c <= 14 ? "13-14" : "15+"; }
    // Calls f(cell) for every cell number i is in under rule r (a rule before the night) before the night; g: the
    // round's group under the rule's context
    template <class F> void each_cell(int r, int i, const std::string& g, F&& f) const {
        const int T = int(hist.size());
        const Mask prev = T ? hist[T - 1] : 0, prev2 = T >= 2 ? hist[T - 2] : 0, me = Mask(1) << i;
        auto back = [&](int k) { return T >= k && (hist[T - k] >> i & 1); };
        auto yn = [&](bool b) { f(b ? "yes" : "no"); };
        auto share = [&](auto same) { int c = 0; for (Mask m = prev & ~me; m; m &= m - 1) c += same(std::countr_zero(m)); return c; };
        switch (r) {
            case C_NUMBER: return f(num(i));
            case C_REPEAT: return yn(back(1));
            case C_LAG2: return yn(back(2));
            case C_LAG3: return yn(back(3));
            case C_GAP: return f(gap_bin(last[i] < 0 ? 0 : T - last[i]));
            case C_RECENT: return f(recent[i] >= 5 ? "5+" : std::to_string(recent[i]));
            case C_LONG: return f(long_bin(longc[i]));
            case C_DISTANCE: for (Mask m = prev & ~me; m; m &= m - 1) f(std::to_string(std::abs(i - std::countr_zero(m))) + " apart"); return;
            case C_DIGIT: return yn(share([&](int j) { return (j + 1) % 10 == (i + 1) % 10; }));
            case C_DECADE: { const int c = share([&](int j) { return (j + 1) / 10 == (i + 1) / 10; }); return f(c >= 3 ? "3+" : std::to_string(c)); }
            case C_ODD: return f(std::string(ODD & me ? "odd" : "even") + ", " + std::to_string(std::popcount(prev & ODD)) + " odd");
            case C_LOW: return f(std::string(LOW & me ? "low" : "high") + ", " + std::to_string(std::popcount(prev & LOW)) + " low");
            case C_BONUS: return yn(bonus == i);
            case C_FOLLOWER: for (Mask m = prev & ~me; m; m &= m - 1) f(num(std::countr_zero(m)) + " > " + num(i)); return;
            case C_FOLLOWER2: for (Mask m = prev2 & ~me; m; m &= m - 1) f(num(std::countr_zero(m)) + " > " + num(i)); return;
            case C_PAIR_FOLLOWER:
                for (Mask a = prev & ~me; a; a &= a - 1) for (Mask b = a & (a - 1); b; b &= b - 1) f(num(std::countr_zero(a)) + " & " + num(std::countr_zero(b)) + " > " + num(i));
                return;
            case C_WEEKDAY: case C_MACHINE: case C_BALL_SET: case C_PAIRING: return f(g + ": " + num(i));
            case C_MACHINE_LAST: case C_SET_LAST: { auto& m = r == C_MACHINE_LAST ? on_machine : on_set; auto it = m.find(g); return yn(it != m.end() && (it->second & me)); }
        }
    }
    Strength strength(int r) const { return Strength(lbf[r]); }
    // A cell's lift under rule r (before the night), averaged over the rule's strengths, and its logvar
    double lift(int r, const std::string& key, const Strength& S, double* logvar) const {
        auto it = cells[r].find(key);
        return it == cells[r].end() ? lift_of(0, 0, P, S, logvar) : lift_of(it->second.n, it->second.k, P, S, logvar);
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
    // The ties of the rules of ties, each rule's log-lifts times its exponent m[r]
    std::shared_ptr<const Ties> ties(const double* m) const {
        auto t = std::make_shared<Ties>();
        for (size_t x = 0; x < size_t(POOL) * POOL; x++) {
            double s = 0; for (int r = C_TOGETHER; r < C_TRIPLET; r++) s += m[r] * phi[size_t(r - C_TOGETHER) * POOL * POOL + x];
            t->epair[x] = std::exp(s);
        }
        if (m[C_TRIPLET] != 0) { t->tclass = tcount; t->etrip.resize(std::size(psi)); for (size_t h = 0; h < std::size(psi); h++) t->etrip[h] = std::exp(m[C_TRIPLET] * psi[h]); }
        return t;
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
    // Every expert as machines (experts: CEXPERTS; a rule of ties a fair machine with its ties, "combined" one machine
    // per scale), every number's combined log-lift (feat: POOL), the chance each rule's cells differ (differ: CRULES)
    // and each expert's posterior variance of every number's log-lift (lv: CEXPERTS x POOL) before the night. ctx: the
    // chance of each group per context. Keeps the night's log-lifts for learning the combination.
    void forecast(const Dist* ctx, std::vector<Mixture>& experts, double* feat, double* differ, std::vector<double>& lv) {
        static thread_local double V[CRULES][POOL];
        double S[CRULES * CRULES], w[NCOMB], v;
        for (int r = 0; r < CRULES; r++) {
            const Strength s = strength(r); differ[r] = s.differ();
            std::fill(V[r], V[r] + POOL, 0.0); std::fill(xl[r], xl[r] + POOL, 0.0);
            if (!together(r)) { for (int i = 0; i < POOL; i++) rule_lift(r, i, ctx[cond_context(r)], s, xl[r][i], V[r][i]); continue; }
            const Together& t = tog[r - C_TOGETHER];
            if (r == C_TRIPLET) { for (size_t h = 0; h < std::size(psi); h++) psi[h] = std::log(lift_of(t.rounds, double(h), t.p, s, &v)); continue; }
            std::vector<double> lc(t.name.size());
            for (size_t c = 0; c < lc.size(); c++) lc[c] = std::log(lift_of(t.n_eff(c), t.k_eff(c), t.p, s, &v));
            double* f = &phi[size_t(r - C_TOGETHER) * POOL * POOL];
            for (size_t x = 0; x < size_t(POOL) * POOL; x++) f[x] = t.cls[x] < 0 ? 0.0 : lc[t.cls[x]];
        }
        {   // every triplet's count before the night, as the forecast's ties read it
            const Together& t = tog[C_TRIPLET - C_TOGETHER]; auto c = std::make_shared<std::vector<uint8_t>>(t.cls.size(), 0);
            for (size_t x = 0; x < c->size(); x++) if (t.cls[x] >= 0) (*c)[x] = uint8_t(std::min(255.0, t.k[t.cls[x]]));
            tcount = c;
        }
        experts.assign(CEXPERTS, Mixture{}); lv.assign(size_t(CEXPERTS) * POOL, 0.0);
        double fair[POOL]; std::fill(fair, fair + POOL, 1.0 / POOL);
        for (int r = 0; r < CRULES; r++) {
            if (together(r)) { double m[CRULES] = {}; m[r] = 1; experts[r] = Mixture::single(fair, ties(m)); continue; }
            double q[POOL]; softmax(xl[r], q); experts[r] = Mixture::single(q); std::copy_n(V[r], POOL, &lv[size_t(r) * POOL]);
        }
        comb_weights(w);
        for (int c = 0; c < NCOMB; c++) {  // combined: each scale's machine, weighted by the scale's evidence
            const Combination& k = comb[c]; double z[POOL], qc[POOL]; k.cov(S);
            for (int i = 0; i < POOL; i++) {
                double vi = 0; z[i] = 0;
                for (int r = 0; r < CRULES; r++) {
                    z[i] += k.m[r] * xl[r][i]; vi += k.m[r] * k.m[r] * V[r][i];
                    for (int s = 0; s < CRULES; s++) vi += xl[r][i] * S[r * CRULES + s] * xl[s][i];  // and the exponents' own uncertainty
                }
                lv[size_t(CRULES) * POOL + i] += w[c] * vi;
            }
            softmax(z, qc);
            experts[CRULES].add(Mixture::single(qc, ties(k.m)), w[c]);
        }
        const auto mq = experts[CRULES].marginal();
        for (int i = 0; i < POOL; i++) feat[i] = std::log(POOL * mq[i]);
    }
    // Every rule's feature of every ball at every step of order o, as the night was forecast
    void steps(const Order& o, Steps* x) const {
        for (int r = 0; r < CRULES; r++) {
            if (!together(r)) { for (int k = 0; k < PICK; k++) std::copy_n(xl[r], POOL, x[r][k]); continue; }
            std::fill(x[r][0], x[r][0] + POOL, 0.0);
            for (int k = 1; k < PICK; k++) for (int j = 0; j < POOL; j++) {
                double s = x[r][k - 1][j];
                if (r != C_TRIPLET) s += phi[(size_t(r - C_TOGETHER) * POOL + o[k - 1]) * POOL + j];
                else for (int i = 0; i < k - 1; i++) s += psi[(*tcount)[(size_t(o[k - 1]) * POOL + o[i]) * POOL + j]];
                x[r][k][j] = s;
            }
        }
    }
    // Learn a night's real rounds (rounds t0 .. t1 - 1): the combination from each order, then every cell (each number
    // in it before the night counts one, and one drawn if it was) and every class of ties, then move on past the night
    void learn(const std::vector<Round>& R, int t0, int t1) {
        int act[CRULES], n = 0;  // the rules that lift anything tonight
        for (int r = 0; r < CRULES; r++) {
            const double* a = together(r) ? (r == C_TRIPLET ? psi : &phi[size_t(r - C_TOGETHER) * POOL * POOL]) : xl[r];
            const size_t len = together(r) ? (r == C_TRIPLET ? std::size(psi) : size_t(POOL) * POOL) : POOL;
            if (std::any_of(a, a + len, [](double x) { return x != 0; })) act[n++] = r;
        }
        if (n && tcount) {
            std::vector<double> buf(size_t(CRULES) * PICK * POOL); Steps* x = reinterpret_cast<Steps*>(buf.data());
            for (int t = t0; t < t1; t++) { steps(R[t].order, x); for (auto& c : comb) c.learn(x, act, n, R[t].order); }
        }
        std::vector<Cell*> touched[C_TOGETHER];
        for (int t = t0; t < t1; t++) {
            std::string g[XCONTEXTS]; for (int x = 0; x < XCONTEXTS; x++) g[x] = round_group(x, R[t]);
            double w[NWH]; for (int h = 0; h < NWH; h++) w[h] = std::exp2((int(hist.size()) + t - t0) / WHEEL_H[h]);  // < 2^1000 for 13,000 rounds
            for (int x = X_MACHINE; x < XCONTEXTS; x++) for (int h = 0; h < NWH; h++) runs[x][h][g[x]] += w[h];
            for (int r = 0; r < C_TOGETHER; r++) for (int i = 0; i < POOL; i++) {
                const double d = R[t].draw >> i & 1;
                each_cell(r, i, g[cond_context(r)], [&](const std::string& key) {
                    Cell& c = cells[r][key]; c.n += 1; c.k += d;
                    for (int h = 0; h < NWH; h++) { c.nw[h] += w[h]; c.kw[h] += w[h] * d; }
                    if (!c.dirty) { c.dirty = true; touched[r].push_back(&c); }
                });
            }
            for (auto& tr : tog) tr.learn(R[t].draw);
        }
        for (int r = 0; r < C_TOGETHER; r++) for (Cell* c : touched[r]) c->refresh(P, lbf[r]);  // only the cells the night changed
        for (int r = C_TOGETHER; r < CRULES; r++) tog[r - C_TOGETHER].totals(lbf[r]);
        for (int t = t0; t < t1; t++) {
            const int T = int(hist.size());
            if (T >= COND_WINDOW) for (Mask m = hist[T - COND_WINDOW]; m; m &= m - 1) recent[std::countr_zero(m)]--;
            if (T >= LONG_WINDOW) for (Mask m = hist[T - LONG_WINDOW]; m; m &= m - 1) longc[std::countr_zero(m)]--;
            hist.push_back(R[t].draw);
            for (Mask m = R[t].draw; m; m &= m - 1) { const int i = std::countr_zero(m); last[i] = T; recent[i]++; longc[i]++; }
            bonus = R[t].bonus; on_machine[R[t].machine] = R[t].draw; on_set[R[t].ball_set] = R[t].draw;
        }
    }

    // The wheel for a night on `day`: the 15 numbers the rules before the night make most probable (the header)
    Mask wheel(const std::string& day) const {
        static thread_local double z[NWA][NWH][POOL];
        double S[NWH]; for (int h = 0; h < NWH; h++) S[h] = std::exp2(int(hist.size()) / WHEEL_H[h]);
        for (auto& a : z) for (auto& h : a) std::fill(h, h + POOL, 0.0);
        for (int r = 0; r < C_TOGETHER; r++) {
            const int x = cond_context(r);
            for (int h = 0; h < NWH; h++) {
                Dist ctx;
                if (x == X_NONE) ctx[""] = 1; else if (x == X_DAY) ctx[day] = 1;
                else { double tot = 0; for (auto& [g, w] : runs[x][h]) tot += w; for (auto& [g, w] : runs[x][h]) ctx[g] = w / tot; }
                for (int i = 0; i < POOL; i++) {
                    double s[NWA] = {}, wt = 0;
                    for (auto& [g, pg] : ctx) {
                        double l[NWA] = {};
                        each_cell(r, i, g, [&](const std::string& key) {
                            auto it = cells[r].find(key); double n = 0, k = 0;
                            if (it != cells[r].end()) { n = it->second.nw[h] / S[h]; k = it->second.kw[h] / S[h]; }
                            for (int a = 0; a < NWA; a++) l[a] += std::log((k + WHEEL_A[a] * P) / (n + WHEEL_A[a]) / P);
                        });
                        for (int a = 0; a < NWA; a++) s[a] += pg * std::exp(l[a]);
                        wt += pg;
                    }
                    for (int a = 0; a < NWA; a++) z[a][h][i] += wt > 0 ? std::log(s[a] / wt) : 0;
                }
            }
        }
        std::array<double, POOL> vote{};
        for (auto& a : z) for (auto& h : a) {
            double m = 0, v = 0; for (int i = 0; i < POOL; i++) m += h[i]; m /= POOL;
            for (int i = 0; i < POOL; i++) v += (h[i] - m) * (h[i] - m);
            const double sd = std::sqrt(v / POOL) + 1e-12;
            for (int i = 0; i < POOL; i++) vote[i] += (h[i] - m) / sd;
        }
        return top_set(vote, SET);
    }

    // ------------------------------------------------------------ the report's tables
    // Rule r's cells over every round so far: lift k / (n p), an exact two-sided binomial p (a class of ties on its
    // binomial equivalents), q adjusted within the rule (Benjamini-Hochberg), and the rule's chi-square of homogeneity
    // across its cells. A rule of more than 16 cells lists its 12 strongest; the others list every cell, in order.
    void write_cells(FILE* f, int r) const {
        struct Row { std::string key; double n, k, ne, ke; };  // trials, drawn, and their binomial equivalents
        std::vector<Row> rows; double p = P;
        if (!together(r)) { for (auto& [key, c] : cells[r]) if (c.n > 0) rows.push_back({key, c.n, c.k, c.n, c.k}); }
        else {
            const Together& t = tog[r - C_TOGETHER]; p = t.p;
            if (t.rounds > 0) for (size_t c = 0; c < t.name.size(); c++) rows.push_back({t.name[c], t.n(c), t.k[c], t.n_eff(c), t.k_eff(c)});
        }
        std::vector<double> ps; std::map<std::pair<long, long>, double> memo; double chi = 0;
        for (auto& x : rows) {
            const auto key = std::make_pair(std::lround(x.ne), std::lround(x.ke));
            auto it = memo.find(key); if (it == memo.end()) it = memo.emplace(key, binom_two_sided(int(key.first), int(key.second), p)).first;
            ps.push_back(it->second); chi += (x.ke - x.ne * p) * (x.ke - x.ne * p) / (x.ne * p * (1 - p));
        }
        const auto q = bh_q(ps); int sig = 0; for (double x : q) sig += x < 0.05;
        std::vector<size_t> show(rows.size()); std::iota(show.begin(), show.end(), 0);
        auto natural = [&](size_t a, size_t b) {  // "2" before "11-20", numbers before words
            const std::string &x = rows[a].key, &y = rows[b].key; const bool dx = std::isdigit(x[0]), dy = std::isdigit(y[0]);
            if (dx != dy) return dx;
            if (dx && std::stoi(x) != std::stoi(y)) return std::stoi(x) < std::stoi(y);
            return x < y;
        };
        if (rows.size() > 16) { std::stable_sort(show.begin(), show.end(), [&](size_t a, size_t b) { return ps[a] < ps[b]; }); show.resize(12); }
        else std::sort(show.begin(), show.end(), natural);
        const int df = std::max(1, int(rows.size()) - 1);
        std::fprintf(f, "\"kind\": \"%s\", \"chance\": %.8f, \"chi2\": %.4f, \"df\": %d, \"p\": %.6f, \"cells_total\": %zu, \"significant_q05\": %d, \"cells\": [",
                     together(r) ? "together" : "before", p, chi, df, chi2_sf(chi, df), rows.size(), sig);
        for (size_t s = 0; s < show.size(); s++) {
            const Row& x = rows[show[s]];
            std::fprintf(f, "%s{\"cell\": \"%s\", \"n\": %.0f, \"drawn\": %.0f, \"p_cond\": %.6f, \"lift\": %.5f, \"p\": %.6f, \"q\": %.6f}", s ? ", " : "", x.key.c_str(), x.n, x.k,
                         x.k / x.n, x.k / x.n / p, ps[show[s]], q[show[s]]);
        }
        std::fprintf(f, "]");
    }
};

// The report's family tests of the draws themselves, beyond the rules: whether a number comes out at one place in the
// order more than chance (ball k of the six), and whether a night's second round repeats its first.
inline void write_families(FILE* f, const std::vector<Round>& R, const char* ind) {
    const double T = double(R.size()), P = P1;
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
    {   // ball position: ball k of the order is i, chance 1/59 each
        std::vector<Cell> c; double chi = 0;
        for (int k = 0; k < PICK; k++) {
            double n[POOL] = {}; for (auto& r : R) n[r.order[k]]++;
            for (int i = 0; i < POOL; i++) {
                chi += (n[i] - T / POOL) * (n[i] - T / POOL) / (T / POOL);
                c.push_back({num(i) + " as ball " + std::to_string(k + 1), T, n[i], 1.0 / POOL, binom_two_sided(int(T), int(n[i]), 1.0 / POOL)});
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
