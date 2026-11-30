// Conditional probability: P(a number is drawn | a condition), learned from every real round and shrunk by empirical
// Bayes. A part of the mixture and an input of the neural networks (scripts/conditional.py tabulates the same rules).
//
// The rules, each a partition of the 59 numbers before a round into cells:
//   repeat       drawn in the round before, or not
//   gap          rounds since last drawn: 1, 2, 3-5, 6-10, 11-20, 21-40, 41+ (or never)
//   recent count times drawn in the last 20 rounds: 0 .. 4, 5+
//   neighbour    a number one either side was drawn in the round before (and the number itself was not), or not
//   final digit  a number with the same final digit was drawn in the round before, or not
//   machine      the number on the machine that runs the round (59 cells per machine)
//   ball set     the number with the ball set used (59 cells per set)
// Each cell counts the numbers that were in it before a round (n) and how many of them were drawn (k). A cell's
// conditional chance is (k + a P) / (n + a), P = 6/59, with a the strength of a Beta prior set per rule by empirical
// Bayes: the excess of the cells' spread over binomial noise (DerSimonian-Laird) is the between-cell variance tau^2,
// and a = P(1 - P) / tau^2 - 1; no excess means no conditioning at all (a lift of 1 everywhere). Nothing is set by
// hand. The machine and ball set of a coming night are not known before it: their lifts are averaged over the
// schedule forecast (reverse.hpp's ContextModel).
//
// Each rule is an expert whose ball probabilities are proportional to P(drawn | the number's cell); "combined"
// multiplies every rule's lift (naive Bayes). The driver weights the experts by their real predictions (exact log
// score), like the radix strategies, and the combined log-lift feeds the networks.
#pragma once
#include <map>

#include "reverse.hpp"

enum CondRule { C_REPEAT, C_GAP, C_RECENT, C_NEIGHBOUR, C_DIGIT, C_MACHINE, C_BALL_SET, CRULES };
constexpr int CEXPERTS = CRULES + 1;  // each rule, then all of them together
inline const char* COND_NAMES[CEXPERTS] = {"repeat", "gap", "recent count", "neighbour", "final digit", "machine", "ball set", "combined"};
constexpr int COND_WINDOW = 20;

// Empirical Bayes prior strength for one rule's cells, each (n, k), around the rate p
inline double eb_strength(const std::map<std::string, std::array<double, 2>>& cells, double p) {
    double N = 0, N2 = 0, Q = 0; int c = 0;
    for (auto& [key, nk] : cells) {
        const double n = nk[0], k = nk[1]; if (n <= 0) continue;
        N += n; N2 += n * n; Q += (k - n * p) * (k - n * p) / (n * p * (1 - p)); c++;
    }
    if (c < 2) return 1e12;
    const double denom = N - N2 / N, tau2 = denom > 0 ? (Q - (c - 1)) * p * (1 - p) / denom : 0;
    return tau2 > 1e-12 ? p * (1 - p) / tau2 - 1 : 1e12;
}

// trigamma(x) = d^2/dx^2 log Gamma(x): the variance of log p under p ~ Beta(a, b) is trigamma(a) - trigamma(a + b)
inline double trigamma(double x) {
    double r = 0;
    for (; x < 6; x += 1) r += 1 / (x * x);
    const double y = 1 / (x * x);
    return r + 1 / x + y / 2 + y / x * (1.0 / 6 - y * (1.0 / 30 - y * (1.0 / 42 - y / 30)));
}

struct Conditional {
    std::map<std::string, std::array<double, 2>> cells[CRULES];  // per rule: cell -> (numbers in it, numbers drawn)
    int last[POOL], t = 0, recent[POOL] = {};
    std::vector<Mask> hist;  // every round so far
    Conditional() { std::fill(last, last + POOL, -1); }
    static constexpr double P = double(PICK) / POOL;

    static const char* gap_bin(int g) {
        return g <= 0 ? "never" : g == 1 ? "1" : g == 2 ? "2" : g <= 5 ? "3-5" : g <= 10 ? "6-10" : g <= 20 ? "11-20" : g <= 40 ? "21-40" : "41+";
    }
    // the number's cell under a rule that needs no group, before the next round
    std::string cell(int r, int i) const {
        const Mask prev = hist.empty() ? 0 : hist.back();
        auto in = [&](int j) { return j >= 0 && j < POOL && (prev >> j & 1); };
        switch (r) {
            case C_REPEAT: return in(i) ? "yes" : "no";
            case C_GAP: return gap_bin(last[i] < 0 ? 0 : t - last[i]);
            case C_RECENT: return recent[i] >= 5 ? "5+" : std::to_string(recent[i]);
            case C_NEIGHBOUR: return (in(i - 1) || in(i + 1)) && !in(i) ? "yes" : "no";
            case C_DIGIT: { for (int j = 0; j < POOL; j++) if (j != i && in(j) && (j + 1) % 10 == (i + 1) % 10) return "yes"; return "no"; }
        }
        return "";
    }
    static std::string group_cell(const std::string& g, int i) { return g + ":" + std::to_string(i + 1); }
    double strength(int r) const { return eb_strength(cells[r], P); }
    double lift(int r, const std::string& key, double a, double* logvar = nullptr) const {
        auto it = cells[r].find(key);
        const double n = it == cells[r].end() ? 0 : it->second[0], k = it == cells[r].end() ? 0 : it->second[1];
        const double al = k + a * P, be = n - k + a * (1 - P);  // the cell's posterior Beta(al, be) over its rate
        if (logvar) *logvar = trigamma(al) - trigamma(al + be);  // how uncertain the cell's log rate still is
        return al / (n + a) / P;
    }
    // Every expert's ball probabilities (q: CEXPERTS x POOL) and every number's combined log-lift (feat: POOL) before
    // the next round, the machine and ball set averaged over their forecast; a: the prior strength of each rule (CRULES);
    // lv (optional, CEXPERTS x POOL): each expert's posterior variance of every number's log-lift (combined: the sum).
    void forecast(const std::map<std::string, double>& machine, const std::map<std::string, double>& ball_set, std::vector<double>& q, double* feat, double* a,
                  std::vector<double>* lv = nullptr) const {
        double L[CRULES][POOL], V[CRULES][POOL];
        for (int r = 0; r < CRULES; r++) {
            a[r] = strength(r);
            for (int i = 0; i < POOL; i++) {
                if (r == C_MACHINE || r == C_BALL_SET) {
                    const auto& f = r == C_MACHINE ? machine : ball_set; double s = 0, w = 0, v = 0, x;
                    for (auto& [g, pg] : f) { s += pg * lift(r, group_cell(g, i), a[r], &x); v += pg * x; w += pg; }
                    L[r][i] = w > 0 ? s / w : 1.0; V[r][i] = w > 0 ? v / w : 0.0;
                } else L[r][i] = lift(r, cell(r, i), a[r], &V[r][i]);
            }
        }
        if (lv) {
            lv->assign(size_t(CEXPERTS) * POOL, 0.0);
            for (int i = 0; i < POOL; i++) for (int r = 0; r < CRULES; r++) { (*lv)[size_t(r) * POOL + i] = V[r][i]; (*lv)[size_t(CRULES) * POOL + i] += V[r][i]; }
        }
        q.assign(size_t(CEXPERTS) * POOL, 0.0);
        for (int e = 0; e < CEXPERTS; e++) {
            double* qe = &q[size_t(e) * POOL]; double s = 0;
            for (int i = 0; i < POOL; i++) {
                double l = 1; if (e < CRULES) l = L[e][i]; else for (int r = 0; r < CRULES; r++) l *= L[r][i];
                s += qe[i] = l;
            }
            for (int i = 0; i < POOL; i++) qe[i] /= s;
        }
        for (int i = 0; i < POOL; i++) feat[i] = std::log(POOL * q[size_t(CRULES) * POOL + i]);
    }
    // Learn one real round: every number's cell before it gains one, and one drawn if it was; then move on.
    void update(const Round& r) {
        for (int i = 0; i < POOL; i++) {
            const double d = r.draw >> i & 1;
            for (int ru = 0; ru < CRULES; ru++) {
                const std::string key = ru == C_MACHINE ? group_cell(r.machine, i) : ru == C_BALL_SET ? group_cell(r.ball_set, i) : cell(ru, i);
                auto& c = cells[ru][key]; c[0] += 1; c[1] += d;
            }
        }
        if (int(hist.size()) >= COND_WINDOW) { const Mask old = hist[hist.size() - COND_WINDOW]; for (int i = 0; i < POOL; i++) recent[i] -= old >> i & 1; }
        hist.push_back(r.draw);
        for (int i = 0; i < POOL; i++) if (r.draw >> i & 1) { last[i] = t; recent[i]++; }
        t++;
    }
};
