// The wheel: adaptive conditional variance encoding in an elliptic conformal geometry (ECGA), learned walk-forward.
//
// Encoding (conditional variance): for every rule before the night (conditional.hpp) and every number, the cell's
// conditional mean and variance of the log rate over 6/59, exact for its Beta(k + 6/59, n - k + 53/59) posterior
// (digamma and trigamma); a rule of the machine, the ball set or the pairing averaged over the night's schedule
// forecast (reverse.hpp), the spread between them added (law of total variance).
// Grade-isolated blocks, one value per rule, standardised over the 59 numbers: grade 1 the conditional means, grade 2
// the log conditional variances, grade 3 the mean over its spread (smoothly gated by g3 in [0, 1]).
// Elliptic conformal transport: each block is a point of R^22 mapped conformally (inverse stereographic) onto the
// sphere of curvature kappa, kappa in [0.05, 5] (strictly elliptic); its elliptic distance to the grade's control
// point P_k (the anchor of the drawn condition) is d = (2 / sqrt kappa) asin(sqrt kappa |x - P| /
// sqrt((1 + kappa |x|^2)(1 + kappa |P|^2))). A number's score is Phi = -(a1 d1^2 + a2 d2^2 + g3 a3 d3^2), the conformal
// factors a_k = a1 exp(delta_k) in log coordinates, grade 1 the reference.
// Forward differentials (1-jets): the output is the jet (Phi, dPhi(v)) with v each number's own conditional standard deviation along grade 1; the wheel ranks
// Phi - rho |dPhi(v)|, rho in [-0.5, 0.5] learned (above 0 uncertain numbers are held back, below 0 brought forward).
// Loss: the task (the softmax of the scores read as the six drawn) + conditional dispersion (the spread of the scores
// within the drawn and the undrawn, over their total) + an anti-collapse floor + grade-3 leakage + anchor norm + the
// gauge (mean log a_k = log(kappa) / 2) + curvature (log kappa and delta_k towards 0), each weighted by a primal-dual
// multiplier lambda <- clip(lambda exp(0.1 (L - eps)), 1e-4, 1).
// The fused kernel (Model::kernel): each score as a 1-jet over the 13 quantities it depends on, the loss chained back
// to the parameters in closed form, scores, loss and gradient in one pass per number.
// Learning: after each night, its encoding and draws join the history; two Adam steps, each on 16 past nights drawn
// alike from the whole history (every round counts the same), the step decaying with 1 / sqrt(1 + steps / 200); slow
// updates (a third of the step) for the anchors and the curvature, fast for the conformal factors, gate and rho; the
// wheel uses the parameters' running average. Four models learn from their own draws of the history; the wheel is the
// 15 highest sums of their standardised scores.
#pragma once
#include <memory>
#include <random>
#include <span>
#include <thread>

#include "conditional.hpp"
#include "jet.hpp"

namespace GAME {
namespace ecga {
constexpr int D = C_TOGETHER, NK = 3;  // the rules before the night; the grades
constexpr int I_S1 = NK * D, I_D2 = I_S1 + 1, I_D3 = I_S1 + 2, I_K = I_S1 + 3, I_G = I_S1 + 4, I_R = I_S1 + 5, NP = I_S1 + 6;  // anchors, then the rest
using Jt = J<NP>;
constexpr double KLO = 0.05, KHI = 5, SMOOTH = 1, RHO_MAX = 0.5, TAU2 = 0.0025;
constexpr int MODELS = 4, STEPS = 2, BATCH = 16;

inline double digamma(double x) {
    double r = 0; while (x < 6) { r -= 1 / x; x += 1; }
    const double f = 1 / (x * x);
    return r + std::log(x) - 0.5 / x - f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f / 132))));
}
inline double trigamma(double x) {
    double r = 0; while (x < 6) { r += 1 / (x * x); x += 1; }
    const double f = 1 / (x * x);
    return r + 1 / x + f / 2 + f / x * (1.0 / 6 - f * (1.0 / 30 - f * (1.0 / 42 - f / 30)));
}

struct Enc { double x[NK][POOL][D]; double v[POOL][D]; };  // the grade blocks (standardised, over sqrt D); grade 1's tangent

// cx: the night's weekday and the forecast of its machine, ball set and pairing (each a distribution)
inline void encode(const Conditional& s, const Dist* cx, Enc& e) {
    static thread_local double mu[D][POOL], var[D][POOL];
    for (int r = 0; r < D; r++) {
        const int x = cond_context(r); Dist ctx;
        if (x == X_NONE) ctx[""] = 1; else ctx = cx[x];
        if (ctx.empty()) ctx[""] = 1;
        for (int i = 0; i < POOL; i++) {
            double em = 0, em2 = 0, ev = 0, wt = 0;
            for (auto& [g, pg] : ctx) {
                double m = 0, vv = 0;
                s.each_cell(r, i, g, [&](const std::string& key) {
                    auto it = s.cells[r].find(key); const double n = it != s.cells[r].end() ? it->second.n : 0, k = it != s.cells[r].end() ? it->second.k : 0;
                    const double al = k + SMOOTH * P1, be = n - k + SMOOTH * (1 - P1);
                    m += digamma(al) - digamma(al + be) - std::log(P1); vv += trigamma(al) - trigamma(al + be);
                });
                em += pg * m; em2 += pg * m * m; ev += pg * vv; wt += pg;
            }
            mu[r][i] = em / wt; var[r][i] = ev / wt + std::max(0.0, em2 / wt - mu[r][i] * mu[r][i]);
        }
    }
    const double sq = std::sqrt(double(D));
    for (int r = 0; r < D; r++) {
        double f[NK][POOL], sd0 = 0;
        for (int i = 0; i < POOL; i++) { f[0][i] = mu[r][i]; f[1][i] = std::log(var[r][i]); f[2][i] = mu[r][i] / std::sqrt(var[r][i]); }
        for (int k = 0; k < NK; k++) {
            double m = 0, v = 0; for (int i = 0; i < POOL; i++) m += f[k][i]; m /= POOL;
            for (int i = 0; i < POOL; i++) v += (f[k][i] - m) * (f[k][i] - m);
            const double sd = std::sqrt(v / POOL); if (k == 0) sd0 = sd;
            for (int i = 0; i < POOL; i++) e.x[k][i][r] = sd > 1e-12 ? (f[k][i] - m) / sd / sq : 0;
        }
        for (int i = 0; i < POOL; i++) e.v[i][r] = sd0 > 1e-12 ? std::sqrt(var[r][i]) / sd0 / sq : 0;
    }
}

struct Model {
    std::array<double, NP> th{}, m1{}, m2{}, avg{}; int steps = 0;
    enum { DISP, FLOOR, LEAK, NORM, GAUGE, CURV, NL };
    double lam[NL] = {0.01, 0.01, 0.01, 0.01, 0.01, 0.01};
    static constexpr double EPS[NL] = {0.95, 0.0, 0.05, 1.0, 0.5, 1.0};
    Model() { const double s = (1 - KLO) / (KHI - KLO); th[I_K] = std::log(s / (1 - s)); avg = th; }
    double kappa() const { return KLO + (KHI - KLO) / (1 + std::exp(-avg[I_K])); }
    double alpha(int k) const { return std::exp(avg[I_S1] + (k ? avg[I_S1 + k] : 0)); }
    double gate() const { return 1 / (1 + std::exp(-avg[I_G])); }
    double rho() const { return RHO_MAX * std::tanh(avg[I_R]); }

    // The fused kernel. A number's score depends on the parameters only through 13 quantities: per grade its squared
    // distance to the anchor and the anchor's squared norm, grade 1's tangent term, and the six scalars. Those are
    // summed in plain arithmetic, the score is a 1-jet over them alone, and the loss is chained back to the anchors in
    // closed form (dq/dP = -2 (x - P), dq'/dP = -2 v, d|P|^2/dP = 2 P): one pass per number and night, with no jet
    // over every parameter.
    enum { H_Q1, H_T1, H_P1, H_Q2, H_P2, H_Q3, H_P3, H_K, H_S1, H_D2, H_D3, H_G, H_R, NH };
    static constexpr int HQ[NK] = {H_Q1, H_Q2, H_Q3}, HP[NK] = {H_P1, H_P2, H_P3};
    using H = std::array<double, NH>;
    // every number's score at the parameters t; with h, also its derivatives in the 13 quantities
    static void kernel(const Enc& e, const std::array<double, NP>& t, std::array<double, POOL>& s, H* h) {
        using Jh = J<NH>; using DJ = Dual<Jh>;
        const Jh kap = KLO + (KHI - KLO) * sigmoid(Jh::var(t[I_K], H_K)), a1 = exp(Jh::var(t[I_S1], H_S1)), a2 = a1 * exp(Jh::var(t[I_D2], H_D2)),
                 a3 = a1 * exp(Jh::var(t[I_D3], H_D3)), g3 = sigmoid(Jh::var(t[I_G], H_G)), rho = RHO_MAX * tanh(Jh::var(t[I_R], H_R)), two = 2.0 / sqrt(kap);
        Jh P2[NK]; for (int k = 0; k < NK; k++) { double q = 0; for (int r = 0; r < D; r++) q += t[k * D + r] * t[k * D + r]; P2[k] = Jh::var(q, HP[k]); }
        for (int i = 0; i < POOL; i++) {
            double q[NK], y2[NK], qt = 0, x2b = 0;
            for (int k = 0; k < NK; k++) {
                q[k] = 0; y2[k] = 0;
                for (int r = 0; r < D; r++) { const double x = e.x[k][i][r], df = x - t[k * D + r]; q[k] += df * df; y2[k] += x * x; }
            }
            for (int r = 0; r < D; r++) { qt += 2 * (e.x[0][i][r] - t[r]) * e.v[i][r]; x2b += 2 * e.x[0][i][r] * e.v[i][r]; }
            // grade 1, with its tangent
            const DJ one{Jh(1), Jh(0)}, d2{Jh::var(q[0], H_Q1), Jh::var(qt, H_T1)}, X2{Jh(y2[0]), Jh(x2b)}, K{kap, Jh(0)}, PP{P2[0], Jh(0)};
            DJ u = sqrt(K * (d2 + DJ{Jh(1e-12), Jh(0)})) / sqrt((one + K * X2) * (one + K * PP));
            if (u.a.v > 1 - 1e-9) u.a = at_most(u.a, 1 - 1e-9);
            const DJ dist = DJ{two, Jh(0)} * asin(u), dd1 = dist * dist;
            Jh dd[NK]; dd[0] = dd1.a;
            for (int k = 1; k < NK; k++) {
                Jh uu = sqrt(kap * (Jh::var(q[k], HQ[k]) + 1e-12)) / sqrt((1.0 + kap * y2[k]) * (1.0 + kap * P2[k])); if (uu.v > 1 - 1e-9) uu = at_most(uu, 1 - 1e-9);
                const Jh di = two * asin(uu); dd[k] = di * di;
            }
            const Jh val = -(a1 * dd[0] + a2 * dd[1] + g3 * a3 * dd[2]), tan = -(a1 * dd1.b), sc = val - rho * sqrt(tan * tan + 1e-6);
            s[i] = sc.v; if (h) h[i] = sc.d;
        }
    }
    // number i's score back through the kernel to the parameters t: g times its derivatives (h, the kernel's) added to grad
    static void chain(const Enc& e, const std::array<double, NP>& t, const H& h, int i, double g, std::array<double, NP>& grad) {
        for (int k = 0; k < NK; k++) {
            const double gq = g * h[HQ[k]], gp = g * h[HP[k]], gt = k ? 0 : g * h[H_T1];
            for (int r = 0; r < D; r++) { const double p = t[k * D + r]; grad[k * D + r] += -2 * (e.x[k][i][r] - p) * gq + 2 * p * gp - 2 * e.v[i][r] * gt; }
        }
        grad[I_K] += g * h[H_K]; grad[I_S1] += g * h[H_S1]; grad[I_D2] += g * h[H_D2];
        grad[I_D3] += g * h[H_D3]; grad[I_G] += g * h[H_G]; grad[I_R] += g * h[H_R];
    }
    void scores(const Enc& e, std::array<double, POOL>& s) const { kernel(e, avg, s, nullptr); }  // from the running average
    // One night at the parameters being learned: its task, dispersion and floor losses into L, and their gradient,
    // weighted by w, added to grad
    void night(const Enc& e, const std::vector<Mask>& draws, const double w[3], std::array<double, NP>& grad, double L[3]) const {
        std::array<double, POOL> s, G{}; std::array<H, POOL> h; kernel(e, th, s, h.data());
        double mx = -1e300; for (double x : s) mx = std::max(mx, x);
        double z = 0; for (double x : s) z += std::exp(x - mx); const double lse = mx + std::log(z);
        double mean = 0; for (double x : s) mean += x; mean /= POOL;
        double vt = 0; for (double x : s) vt += (x - mean) * (x - mean); vt /= POOL;
        const double nd = double(draws.size()), B = 2 * vt + 1e-9; double task = 0, disp = 0;
        for (Mask dr : draws) {
            double md = 0, mn = 0; for (int i = 0; i < POOL; i++) ((dr >> i & 1) ? md : mn) += s[i]; md /= PICK; mn /= POOL - PICK;
            double vd = 0, vn = 0; for (int i = 0; i < POOL; i++) { const double d = s[i] - ((dr >> i & 1) ? md : mn); ((dr >> i & 1) ? vd : vn) += d * d; }
            const double A = vd / PICK + vn / (POOL - PICK); disp += A / B;
            for (int i = 0; i < POOL; i++) {
                const bool in = dr >> i & 1;
                if (in) { task += (lse - s[i]) / PICK; G[i] -= w[0] / (PICK * nd); }
                const double dA = in ? 2 * (s[i] - md) / PICK : 2 * (s[i] - mn) / (POOL - PICK), dB = 4 * (s[i] - mean) / POOL;
                G[i] += w[1] / nd * (dA * B - A * dB) / (B * B);
            }
        }
        const double fl = vt < TAU2 ? (TAU2 - vt) * (TAU2 - vt) : 0;
        for (int i = 0; i < POOL; i++) {
            G[i] += w[0] * std::exp(s[i] - lse);
            if (vt < TAU2) G[i] -= w[2] * 2 * (TAU2 - vt) * 2 * (s[i] - mean) / POOL;
        }
        L[0] = task / nd; L[1] = disp / nd; L[2] = fl;
        for (int i = 0; i < POOL; i++) chain(e, th, h[i], i, G[i], grad);
    }
    void train(const std::vector<std::unique_ptr<Enc>>& he, const std::vector<std::vector<Mask>>& hd, std::mt19937_64& rng) {
        std::uniform_int_distribution<size_t> pick(0, he.size() - 1);
        for (int st = 0; st < STEPS; st++) {
            std::array<double, NP> grad{}; double Lv[NL] = {};
            const double w[3] = {1.0 / BATCH, lam[DISP] / BATCH, lam[FLOOR] / BATCH};
            for (int b = 0; b < BATCH; b++) {
                const size_t n = pick(rng); double l[3]; night(*he[n], hd[n], w, grad, l);
                Lv[DISP] += l[1] / BATCH; Lv[FLOOR] += l[2] / BATCH;
            }
            // the regularisers, as jets of the parameters (once a step)
            std::array<Jt, NP> p; for (int j = 0; j < NP; j++) p[j] = Jt::var(th[j], j);
            const Jt kap = KLO + (KHI - KLO) * sigmoid(p[I_K]), a3 = exp(p[I_S1] + p[I_D3]), g3 = sigmoid(p[I_G]);
            Jt L[NL];
            L[LEAK] = (g3 * a3) * (g3 * a3);
            for (int k = 0; k < NK; k++) { Jt q(0); for (int r = 0; r < D; r++) q += p[k * D + r] * p[k * D + r]; L[NORM] += (q - 1.0) * (q - 1.0) * (1.0 / NK); }
            const Jt sbar = p[I_S1] + (p[I_D2] + p[I_D3]) * (1.0 / NK), lk = log(kap);
            L[GAUGE] = (sbar - 0.5 * lk) * (sbar - 0.5 * lk);
            L[CURV] = lk * lk + p[I_D2] * p[I_D2] + p[I_D3] * p[I_D3];
            for (int l = LEAK; l < NL; l++) { Lv[l] = L[l].v; for (int j = 0; j < NP; j++) grad[j] += lam[l] * L[l].d[j]; }
            steps++;
            const double lr = 0.01 / std::sqrt(1 + steps / 200.0);
            for (int j = 0; j < NP; j++) {
                const double g = grad[j], r = (j < I_S1 || j == I_K) ? lr / 3 : lr;
                m1[j] = 0.9 * m1[j] + 0.1 * g; m2[j] = 0.999 * m2[j] + 0.001 * g * g;
                th[j] -= r * (m1[j] / (1 - std::pow(0.9, steps))) / (std::sqrt(m2[j] / (1 - std::pow(0.999, steps))) + 1e-8);
                avg[j] = 0.995 * avg[j] + 0.005 * th[j];
            }
            if (st == STEPS - 1) for (int l = 0; l < NL; l++) lam[l] = std::clamp(lam[l] * std::exp(0.1 * (Lv[l] - EPS[l])), 1e-4, 1.0);
        }
    }
};
}  // namespace ecga

// The wheel's models, their history and tonight's encoding
struct EcgaWheel {
    std::vector<ecga::Model> models = std::vector<ecga::Model>(ecga::MODELS);
    std::vector<std::mt19937_64> rng;
    std::vector<std::unique_ptr<ecga::Enc>> history; std::vector<std::vector<Mask>> drawn;
    std::unique_ptr<ecga::Enc> tonight = std::make_unique<ecga::Enc>();
    const std::vector<double>* crowd = nullptr;  // how much each number is played tonight, where known: every choice leans away from it (games.hpp, CROWD_VOTES)
    EcgaWheel() { for (int k = 0; k < ecga::MODELS; k++) rng.emplace_back(1000 + k); }
    // tonight's wheel, before its rounds
    Mask wheel(const Conditional& c, const Dist* cx) {
        ecga::encode(c, cx, *tonight);
        return vote([&](int k, auto& s) { models[k].scores(*tonight, s); });
    }
    // tonight's wheel with another forecast of the numbers among the voters: its log, counted `votes` times
    Mask wheel_with(std::array<double, POOL> forecast, int votes) const {
        auto q = total([&](int k, auto& s) { models[k].scores(*tonight, s); });
        for (double& x : forecast) x = std::log(x);
        add_vote(q, forecast, votes);
        return top_set(q, SET);
    }
    // the 15 highest sums of the models' standardised scores; score(k, s) fills s with model k's
    template <class F> Mask vote(F score) const { return top_set(total(score), SET); }
    // after the night: its encoding and draws join the history, and every model learns, one per core
    void learn(const std::vector<Round>& R, int t0, int t1) {
        history.push_back(std::make_unique<ecga::Enc>(*tonight));
        drawn.emplace_back(); for (int t = t0; t < t1; t++) drawn.back().push_back(R[t].draw);
        std::vector<std::thread> th; for (int k = 0; k < ecga::MODELS; k++) th.emplace_back([&, k] { models[k].train(history, drawn, rng[k]); });
        for (auto& x : th) x.join();
    }
    void release() { history.clear(); history.shrink_to_fit(); drawn.clear(); drawn.shrink_to_fit(); }  // the history once the run is over
    template <class F> double mean(F f) const { double s = 0; for (auto& m : models) s += f(m); return s / models.size(); }

private:
    static void add_vote(std::array<double, POOL>& q, std::span<const double> s, int votes) {  // s standardised
        double m = 0, v = 0; for (double x : s) m += x; m /= POOL; for (double x : s) v += (x - m) * (x - m);
        const double sd = std::sqrt(v / POOL) + 1e-12; for (int i = 0; i < POOL; i++) q[i] += votes * ((s[i] - m) / sd);
    }
    template <class F> std::array<double, POOL> total(F score) const {
        std::array<double, POOL> q{}, s; for (int k = ecga::MODELS - 1; k >= 0; k--) { score(k, s); add_vote(q, s, 1); }
        if (crowd) add_vote(q, *crowd, -CROWD_VOTES);
        return q;
    }
};
}  // namespace GAME
