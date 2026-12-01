// The neural network overlaid on the particle filter, in plain C++: one small MLP shared by all 59 numbers
// (F features -> H -> H -> 2, tanh) whose output is a distribution, not a point: for each number, the mean mu of a
// nudge to its log-weight and the log-scale s of its spread, sigma = sd * e^s, where sd is the filter's own
// uncertainty about that number. The network's forecast is therefore a distribution over machines,
//     z = filter's log-forecast + conditional log-lift + mu + sigma * eps,   eps ~ N(0, 1) per number,
// with sd the filter's and the conditional cells' uncertainty together (conditional.hpp; the driver sets both),
// and what draws a machine z produces is not the network's business: the separate draw map (drawmap.hpp) says.
//
// Adaptive nested Monte Carlo. The probability the network gives a draw is an expectation over its machines of the
// map's probability of that draw: outer level, machines sampled from the network's distribution; inner level, the
// draw under each machine (exact for an order or a set, simulated draws when choosing the 15). The number of
// machines K is not fixed: it starts at k0 and doubles (keeping the machines already drawn) until the Monte Carlo
// error is below the tolerance or K reaches kmax:
//   forecast   the relative standard error of every number's mean ball probability across the K machines;
//   training   the relative standard error of the estimate of P(real order), sqrt(sum w^2 - 1/K) with w the
//              normalised probabilities of the K machines, so a spread that makes the machines disagree on the
//              real draw gets more of them.
// Training is walk-forward, by Adam on the nested estimate  log (1/K) sum_j P(order | z_j)  (the importance-weighted
// bound, reparameterised: its gradient reaches mu and s through every machine), with a penalty on the size of the
// nudges and of the log-scales. The last layer starts at zero, so the network starts as the filter's mean with the
// filter's own spread, and only the real draws move it. The width, learning rate and penalty are not chosen by hand:
// the driver runs a family across all three and weights them by how well each predicted the real draws.
#pragma once
#include <cmath>
#include <vector>

#include "drawmap.hpp"

struct NestedMC { double tol = 0.02; int k0 = 8, kmax = 128; };  // compute and accuracy only: none of these leans a forecast

struct Mlp {
    // inputs: 7 from the filter and the draws, 10 from the radix digits (one per base), 1 from the machine-aware model,
    // 1 from the conditional probabilities (conditional.hpp: the combined log-lift)
    static constexpr int F = 19, HMAX = 32;
    int H, N1, N2, N3, N4, N5, NP;  // layout: W1[H][F] b1[H] W2[H][H] b2[H] W3[2][H] b3[2]  (output 0: mu, 1: s)
    std::vector<double> p, m, v; long t = 0;
    double lr = 1e-3, decay = 0, penalty = 1.0;  // penalty: on the mean squared nudge and log-scale
    Mlp(uint64_t seed, int width) : H(width), N1(width * F), N2(N1 + width), N3(N2 + width * width), N4(N3 + width), N5(N4 + 2 * width), NP(N5 + 2),
                                    p(NP, 0.0), m(NP, 0.0), v(NP, 0.0) {
        Rng r{seed};
        for (int i = 0; i < N1; i++) p[i] = gauss(r) / std::sqrt(double(F));
        for (int i = N2; i < N3; i++) p[i] = gauss(r) / std::sqrt(double(H));
    }
    struct Cache { double x[F], h1[HMAX], h2[HMAX]; };
    void forward(const double* x, Cache& c, double& mu, double& s) const {
        for (int i = 0; i < F; i++) c.x[i] = x[i];
        for (int j = 0; j < H; j++) { double a = p[N1 + j]; for (int i = 0; i < F; i++) a += p[j * F + i] * x[i]; c.h1[j] = std::tanh(a); }
        for (int j = 0; j < H; j++) { double a = p[N3 + j]; for (int i = 0; i < H; i++) a += p[N2 + j * H + i] * c.h1[i]; c.h2[j] = std::tanh(a); }
        mu = p[N5]; s = p[N5 + 1];
        for (int j = 0; j < H; j++) { mu += p[N4 + j] * c.h2[j]; s += p[N4 + H + j] * c.h2[j]; }
    }
    void backward(const Cache& c, double dmu, double ds, std::vector<double>& g) const {
        double d2[HMAX], d1[HMAX];
        g[N5] += dmu; g[N5 + 1] += ds;
        for (int j = 0; j < H; j++) {
            g[N4 + j] += dmu * c.h2[j]; g[N4 + H + j] += ds * c.h2[j];
            d2[j] = (dmu * p[N4 + j] + ds * p[N4 + H + j]) * (1 - c.h2[j] * c.h2[j]);
        }
        for (int j = 0; j < H; j++) { g[N3 + j] += d2[j]; for (int i = 0; i < H; i++) g[N2 + j * H + i] += d2[j] * c.h1[i]; }
        for (int i = 0; i < H; i++) { double a = 0; for (int j = 0; j < H; j++) a += d2[j] * p[N2 + j * H + i]; d1[i] = a * (1 - c.h1[i] * c.h1[i]); }
        for (int j = 0; j < H; j++) { g[N1 + j] += d1[j]; for (int i = 0; i < F; i++) g[j * F + i] += d1[j] * c.x[i]; }
    }
    // the network's distribution for one night: mu centred over the numbers (only differences matter), s raw
    void dist(const double* X, double* mu, double* s, Cache* cache = nullptr) const {
        Cache tmp; double mean = 0;
        for (int i = 0; i < POOL; i++) { forward(X + i * F, cache ? cache[i] : tmp, mu[i], s[i]); mean += mu[i]; }
        mean /= POOL;
        for (int i = 0; i < POOL; i++) mu[i] -= mean;
    }
    // the forecast: K machines from the distribution, K adaptive on the spread of the ball probabilities they give;
    // q receives K x POOL ball probabilities (each machine at weight 1/K)
    int forecast(const double* X, const double* base, const double* sd, const NestedMC& nmc, uint64_t seed, std::vector<double>& q, double* mu_out = nullptr, double* sig_out = nullptr) const {
        double mu[POOL], s[POOL], sig[POOL];
        dist(X, mu, s);
        for (int i = 0; i < POOL; i++) sig[i] = sd[i] * std::exp(s[i]);
        if (mu_out) std::copy(mu, mu + POOL, mu_out);
        if (sig_out) std::copy(sig, sig + POOL, sig_out);
        q.clear(); double sum[POOL] = {}, sum2[POOL] = {};
        Rng r{seed}; int K = 0;
        for (int target = nmc.k0;; target = std::min(2 * target, nmc.kmax)) {
            for (; K < target; K++) {
                double z[POOL], qq[POOL];
                for (int i = 0; i < POOL; i++) z[i] = base[i] + mu[i] + sig[i] * gauss(r);
                softmax(z, qq);
                q.insert(q.end(), qq, qq + POOL);
                for (int i = 0; i < POOL; i++) { sum[i] += qq[i]; sum2[i] += qq[i] * qq[i]; }
            }
            double worst = 0;
            for (int i = 0; i < POOL; i++) { const double mean = sum[i] / K, var = std::max(0.0, sum2[i] / K - mean * mean); worst = std::max(worst, std::sqrt(var / K) / mean); }
            if (worst < nmc.tol || K >= nmc.kmax) return K;
        }
    }
    // adds the gradient of  -log (1/K) sum_j P(order | z_j) + penalty * mean(mu^2 + s^2)  for one round, the machines z_j
    // drawn from the network's distribution (K adaptive on the estimate's own error); returns the estimate of log P
    double accumulate(const double* X, const double* base, const double* sd, const Order& o, const DrawMap& map, const NestedMC& nmc, uint64_t seed,
                      std::vector<double>& g, int* k_used = nullptr) const {
        Cache c[POOL]; double mu[POOL], s[POOL], sig[POOL];
        dist(X, mu, s, c);
        for (int i = 0; i < POOL; i++) sig[i] = sd[i] * std::exp(s[i]);
        std::vector<double> eps, gz, lp; Rng r{seed}; int K = 0; double lse = 0;
        std::vector<double> w;
        for (int target = nmc.k0;; target = std::min(2 * target, nmc.kmax)) {
            eps.resize(size_t(target) * POOL); gz.resize(size_t(target) * POOL); lp.resize(target);
            for (; K < target; K++) {
                double z[POOL];
                for (int i = 0; i < POOL; i++) { eps[size_t(K) * POOL + i] = gauss(r); z[i] = base[i] + mu[i] + sig[i] * eps[size_t(K) * POOL + i]; }
                lp[K] = map.order_logprob(z, o, &gz[size_t(K) * POOL]);
            }
            const double mx = *std::max_element(lp.begin(), lp.end()); double tot = 0, sq = 0;
            w.resize(K);
            for (int j = 0; j < K; j++) tot += w[j] = std::exp(lp[j] - mx);
            for (int j = 0; j < K; j++) { w[j] /= tot; sq += w[j] * w[j]; }
            lse = mx + std::log(tot / K);
            if (std::sqrt(std::max(0.0, sq - 1.0 / K)) < nmc.tol || K >= nmc.kmax) break;
        }
        if (k_used) *k_used = K;
        double dmu[POOL], ds[POOL], mean = 0;
        for (int i = 0; i < POOL; i++) {
            double a = 0, b = 0;
            for (int j = 0; j < K; j++) { const double gj = w[j] * gz[size_t(j) * POOL + i]; a += gj; b += gj * eps[size_t(j) * POOL + i]; }
            mean += dmu[i] = -a + 2 * penalty * mu[i] / POOL;
            ds[i] = -b * sig[i] + 2 * penalty * s[i] / POOL;
        }
        mean /= POOL;
        for (int i = 0; i < POOL; i++) backward(c[i], dmu[i] - mean, ds[i], g);
        return lse;
    }
    void step(std::vector<double>& g, int batch) {  // Adam with decoupled weight decay
        t++;
        const double b1 = 0.9, b2 = 0.999, c1 = 1 - std::pow(b1, double(t)), c2 = 1 - std::pow(b2, double(t));
        for (int i = 0; i < NP; i++) {
            double gi = g[i] / batch;
            m[i] = b1 * m[i] + (1 - b1) * gi; v[i] = b2 * v[i] + (1 - b2) * gi * gi;
            p[i] -= lr * (m[i] / c1 / (std::sqrt(v[i] / c2) + 1e-8) + decay * p[i]);
            g[i] = 0;
        }
    }
};
