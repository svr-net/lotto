// The mapping of distributions to draws, kept separate from the models that make the distributions.
//
// Every forecast here is a distribution over machines (a Mixture: component c has weight w[c] and ball
// probabilities q[c]). How a machine turns into a draw is a model of its own, learned on its own: ball k of the six
// (k = 1st .. 6th out) is drawn from the balls still in the machine in proportion to q^beta_k, one exponent per
// position of the order. beta = 1 at every position is Plackett-Luce, where the map starts; beta_k > 1 means the
// machine's bias acts more strongly on the k-th ball, beta_k < 1 less (the balls mix differently as they leave).
// The uniform machine maps to the uniform draw at any beta, so fair stays fair whatever the map learns.
//
// beta is not set by hand: a Gaussian over log beta (prior N(0, 1) per position) is updated after every night by a
// Laplace step on the exact probability of each real draw's order under the mixture of all the forecasts made before
// it (the same update as the particle filter's, without drift). The models never see the map's parameters as
// theirs: they make distributions, and the map alone says what draws those distributions produce, for scoring
// (exact set probabilities, summed over the 720 orders), for choosing the 15 (simulated draws) and for training the
// networks (exact order probabilities and their gradients).
#pragma once
#include <cmath>

#include "assimilate.hpp"

struct DrawMap {
    double m[PICK] = {}, v[PICK];  // the Gaussian over log beta_k
    int updates = 0;
    DrawMap() { std::fill(v, v + PICK, 1.0); }
    double beta(int k) const { return std::exp(m[k]); }
    // log P(order | logits z) under the map, and (optional) its gradient in z
    double order_logprob(const double* z, const Order& o, double* gz = nullptr) const {
        if (gz) std::fill(gz, gz + POOL, 0.0);
        double lp = 0; Mask used = 0;
        for (int k = 0; k < PICK; k++) {
            const double b = beta(k); double mx = -1e300, e[POOL], s = 0;
            for (int j = 0; j < POOL; j++) if (!(used >> j & 1)) mx = std::max(mx, b * z[j]);
            for (int j = 0; j < POOL; j++) s += e[j] = (used >> j & 1) ? 0.0 : std::exp(b * z[j] - mx);
            lp += std::log(e[o[k]] / s);
            if (gz) { for (int j = 0; j < POOL; j++) gz[j] -= b * e[j] / s; gz[o[k]] += b; }
            used |= Mask(1) << o[k];
        }
        return lp;
    }
};

// A mixture of machines prepared for the map: per component and position, the powered ball probabilities
// q^beta_k / sum q^beta_k, with the totals the map's own learning needs.
struct Mapped {
    int C = 0; double beta[PICK];
    std::vector<double> lq, pw, T, U;  // lq: C x POOL log q; pw: C x PICK x POOL; T, U: C x PICK, sum pw lq and pw lq^2
    Mapped(const Mixture& mix, const DrawMap& map, Backend& be) : C(mix.size()), lq(size_t(C) * POOL), pw(size_t(C) * PICK * POOL), T(size_t(C) * PICK), U(size_t(C) * PICK) {
        for (int k = 0; k < PICK; k++) beta[k] = map.beta(k);
        be.parallel(C, [&](int a, int b) {
            for (int c = a; c < b; c++) {
                double* l = &lq[size_t(c) * POOL];
                for (int i = 0; i < POOL; i++) l[i] = std::log(std::max(1e-300, mix.at(c)[i]));
                for (int k = 0; k < PICK; k++) {
                    double* p = &pw[(size_t(c) * PICK + k) * POOL]; double mx = -1e300, s = 0, t = 0, u = 0;
                    for (int i = 0; i < POOL; i++) mx = std::max(mx, beta[k] * l[i]);
                    for (int i = 0; i < POOL; i++) s += p[i] = std::exp(beta[k] * l[i] - mx);
                    for (int i = 0; i < POOL; i++) { p[i] /= s; t += p[i] * l[i]; u += p[i] * l[i] * l[i]; }
                    T[size_t(c) * PICK + k] = t; U[size_t(c) * PICK + k] = u;
                }
            }
        });
    }
    const double* at(int c, int k) const { return &pw[(size_t(c) * PICK + k) * POOL]; }
    // P(set) for component c, exactly: summed over the 720 orders the six could come out in
    double set_prob(int c, Mask draw) const {
        int idx[PICK], n = 0;
        for (int i = 0; i < POOL; i++) if (draw >> i & 1) idx[n++] = i;
        double f[1 << PICK] = {1};
        for (int m = 1; m < (1 << PICK); m++) {
            f[m] = 0;
            for (int x = 0; x < PICK; x++) if (m >> x & 1) {
                const int prev = m ^ (1 << x); const double* p = at(c, std::popcount(unsigned(prev)));
                double used = 0; for (int y = 0; y < PICK; y++) if (prev >> y & 1) used += p[idx[y]];
                double left = 1 - used;
                if (left < 1e-6) {  // what is left, summed directly: 1 - used cancels for a machine that all but fixes the first balls
                    Mask u = 0; for (int y = 0; y < PICK; y++) if (prev >> y & 1) u |= Mask(1) << idx[y];
                    left = 0; for (int i = 0; i < POOL; i++) if (!(u >> i & 1)) left += p[i];
                }
                f[m] += f[prev] * p[idx[x]] / std::max(1e-300, left);
            }
        }
        return f[(1 << PICK) - 1];
    }
    // log P(order) for component c, with its first and second derivatives in log beta_k (d1, d2: PICK each)
    double order_logprob(int c, const Order& o, double* d1, double* d2) const {
        const double* l = &lq[size_t(c) * POOL]; double lp = 0; Mask used = 0;
        for (int k = 0; k < PICK; k++) {
            const double* p = at(c, k); double r = 1, t = T[size_t(c) * PICK + k], u = U[size_t(c) * PICK + k];
            for (Mask s = used; s; s &= s - 1) { int j = std::countr_zero(s); r -= p[j]; t -= p[j] * l[j]; u -= p[j] * l[j] * l[j]; }
            if (r < 1e-6) { r = t = u = 0; for (int j = 0; j < POOL; j++) if (!(used >> j & 1)) { r += p[j]; t += p[j] * l[j]; u += p[j] * l[j] * l[j]; } }  // summed directly
            r = std::max(1e-300, r);
            const double e = t / r, var = std::max(0.0, u / r - e * e), dl = l[o[k]] - e;
            lp += std::log(p[o[k]] / r);
            d1[k] = beta[k] * dl; d2[k] = beta[k] * dl - beta[k] * beta[k] * var;
            used |= Mask(1) << o[k];
        }
        return lp;
    }
    // ball k of the six from component c, among those not yet in d, by the uniform u in [0, 1)
    int draw_ball(int c, int k, Mask d, double u) const {
        const double* p = at(c, k); double tot = 0;
        for (int i = 0; i < POOL; i++) if (!(d >> i & 1)) tot += p[i];
        u *= tot; int i = 0;
        for (; i < POOL - 1; i++) { if (d >> i & 1) continue; u -= p[i]; if (u < 0) break; }
        while (d >> i & 1) i--;
        return i;
    }
    int pick(const std::vector<double>& cum, Rng& r) const { return std::min(C - 1, int(std::upper_bound(cum.begin(), cum.end(), u53(r) * cum.back()) - cum.begin())); }
    // M draws of six: a component by weight w (one per component, need not be normalised), then ball by ball
    std::vector<Mask> sample(const std::vector<double>& w, int M, uint64_t seed, Backend& be) const {
        std::vector<double> cum(C); double t = 0;
        for (int c = 0; c < C; c++) cum[c] = t += w[c];
        std::vector<Mask> out(M);
        be.parallel(M, [&](int a, int b) {
            for (int s = a; s < b; s++) {
                Rng r{stream(seed, uint64_t(s), 4)};
                const int c = pick(cum, r); Mask d = 0;
                for (int k = 0; k < PICK; k++) d |= Mask(1) << draw_ball(c, k, d, u53(r));
                out[s] = d;
            }
        });
        return out;
    }
    // P(4+ of the six in `set` | component c and the first four out, d4 holding h of the set), exactly: summed over
    // every pair the 5th and 6th balls could be.  P(both in X) = sum_{i in X} p5_i / T5 * (X6 - p6_i) / (T6 - p6_i).
    double tail4(int c, Mask set, Mask d4, int h) const {
        if (h >= 4) return 1;
        if (h <= 1) return 0;
        const double* p5 = at(c, PICK - 2); const double* p6 = at(c, PICK - 1);
        const Mask x = h == 3 ? ~set : set;  // h = 3: 1 - P(both out); h = 2: P(both in)
        double t5 = 0, t6 = 0, x6 = 0;
        for (int i = 0; i < POOL; i++) if (!(d4 >> i & 1)) { t5 += p5[i]; t6 += p6[i]; if (x >> i & 1) x6 += p6[i]; }
        return tail4_sums(c, set, d4, h, t5, t6, x6);
    }
    // the same, given the totals over the balls left: t5, t6 of the 5th and 6th powered probabilities, x6 of the 6th
    // over X (out of the set when h = 3, in it when h = 2)
    double tail4_sums(int c, Mask set, Mask d4, int h, double t5, double t6, double x6) const {
        const double* p5 = at(c, PICK - 2); const double* p6 = at(c, PICK - 1);
        const Mask x = h == 3 ? ~set : set;
        double both = 0;
        for (int i = 0; i < POOL; i++) if (!(d4 >> i & 1) && (x >> i & 1)) both += p5[i] * std::max(0.0, x6 - p6[i]) / std::max(1e-300, t6 - p6[i]);
        both /= std::max(1e-300, t5);
        return h == 3 ? 1 - both : both;
    }
    // P(4+ in `set` | component c and the first three out, d3 holding h of the set), exactly: the 4th ball summed over,
    // then tail4. h = 0 cannot reach 4; at h = 1 only a 4th ball in the set can.
    double tail3(int c, Mask set, Mask d3, int h) const {
        if (h == 0) return 0;
        const double* p4 = at(c, PICK - 3); const double* p5 = at(c, PICK - 2); const double* p6 = at(c, PICK - 1);
        double t4 = 0, t5 = 0, t6 = 0, in6 = 0, out6 = 0, s = 0;  // totals over the balls left after three
        for (int j = 0; j < POOL; j++) if (!(d3 >> j & 1)) { t4 += p4[j]; t5 += p5[j]; t6 += p6[j]; ((set >> j & 1) ? in6 : out6) += p6[j]; }
        for (int j = 0; j < POOL; j++) {
            if (d3 >> j & 1) continue;
            const bool in = set >> j & 1;
            if (h == 1 && !in) continue;
            if (h + in >= 4) { s += p4[j]; continue; }
            // after the 4th ball j: the totals less j's share; X is out of the set at 3, in it at 2
            const double x6 = h + in == 3 ? out6 - (in ? 0 : p6[j]) : in6 - (in ? p6[j] : 0);
            s += p4[j] * tail4_sums(c, set, d3 | Mask(1) << j, h + in, t5 - p5[j], t6 - p6[j], x6);
        }
        return s / std::max(1e-300, t4);
    }
    // The chance of 4+ of the six in `set` under the mixture w, Rao-Blackwellised: M simulated first threes (a
    // component by weight, then three balls), each worth its exact conditional chance tail3 rather than a 0 or 1.
    // Unbiased, with a variance never above the plain count's; se (optional) its standard error.
    double chance4(const std::vector<double>& w, Mask set, int M, uint64_t seed, Backend& be, double* se = nullptr) const {
        std::vector<double> cum(C); double t = 0;
        for (int c = 0; c < C; c++) cum[c] = t += w[c];
        std::vector<double> v(M);
        be.parallel(M, [&](int a, int b) {
            for (int s = a; s < b; s++) {
                Rng r{stream(seed, uint64_t(s), 5)};
                const int c = pick(cum, r); Mask d = 0;
                for (int k = 0; k < PICK - 3; k++) d |= Mask(1) << draw_ball(c, k, d, u53(r));
                v[s] = tail3(c, set, d, std::popcount(d & set));
            }
        });
        double m = 0, q = 0; for (double x : v) m += x;  // summed in order: the same on every backend
        m /= M; for (double x : v) q += (x - m) * (x - m);
        if (se) *se = M > 1 ? std::sqrt(q / (M - 1) / M) : 0;
        return m;
    }
};

// One Laplace step of the map on a night's real orders, under the mixture (weights w) the night was forecast with:
// the gradient and curvature of  sum over rounds of log sum_c w_c P_c(order)  in log beta, diagonal.
inline void learn_map(DrawMap& map, const Mapped& M, const std::vector<double>& w, const std::vector<Order>& orders, Backend& be) {
    double g[PICK] = {}, H[PICK] = {};
    std::vector<double> lp(M.C), d1(size_t(M.C) * PICK), d2(size_t(M.C) * PICK);
    for (const Order& o : orders) {
        be.parallel(M.C, [&](int a, int b) { for (int c = a; c < b; c++) lp[c] = M.order_logprob(c, o, &d1[size_t(c) * PICK], &d2[size_t(c) * PICK]); });
        double mx = -1e300, s = 0;
        for (int c = 0; c < M.C; c++) if (w[c] > 0) mx = std::max(mx, lp[c]);
        double e1[PICK] = {}, e2[PICK] = {};
        for (int c = 0; c < M.C; c++) {
            if (w[c] <= 0) continue;
            const double r = w[c] * std::exp(lp[c] - mx); s += r;
            for (int k = 0; k < PICK; k++) { const double a = d1[size_t(c) * PICK + k]; e1[k] += r * a; e2[k] += r * (d2[size_t(c) * PICK + k] + a * a); }
        }
        for (int k = 0; k < PICK; k++) { const double gk = e1[k] / s; g[k] += gk; H[k] += e2[k] / s - gk * gk; }
    }
    for (int k = 0; k < PICK; k++) {
        const double vn = 1 / (1 / map.v[k] + std::max(0.0, -H[k]));
        map.m[k] = std::clamp(map.m[k] + vn * g[k], std::log(0.05), std::log(20.0));
        map.v[k] = vn;
    }
    map.updates++;
}
