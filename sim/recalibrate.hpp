// A trial beside the wheel: its adaptive parameters recalibrated by reverse engineering, recorded and never played.
//
// The recalibrated parameters are each model's own plus a correction, the one that best explains the draws so far solved
// backwards: the posterior mode under a prior N(0, RECALIBRATE^2) on every parameter (games.hpp; 0: a pool without this
// trial). After each round one extended Kalman step: with J the scores' derivatives in the parameters (ecga.hpp's
// kernel), p the softmax of the scores and y the balls drawn, the precision gains PICK J'(diag p - p p')J and the
// correction moves by the precision's inverse times J'(y - PICK p).
#pragma once
#include "ecga.hpp"

namespace GAME {
struct Recalibration {
    using Params = std::array<double, ecga::NP>;
    struct Correction {
        Params d{}; std::vector<double> precision = std::vector<double>(ecga::NP * ecga::NP);
        Correction() { for (int j = 0; j < ecga::NP; j++) precision[j * ecga::NP + j] = 1 / (RECALIBRATE * RECALIBRATE); }
    };
    std::vector<Correction> corrections = std::vector<Correction>(ecga::MODELS);  // one per model of the wheel

    static Params corrected(const ecga::Model& m, const Correction& c) { Params p = m.avg; for (int j = 0; j < ecga::NP; j++) p[j] += c.d[j]; return p; }
    // the set tonight, on the encoding the wheel has just made
    Mask set(const EcgaWheel& w) const {
        return w.vote([&](int k, auto& s) { ecga::Model::kernel(*w.tonight, corrected(w.models[k], corrections[k]), s, nullptr); });
    }
    // after the night's rounds, before the wheel learns from them
    void learn(const EcgaWheel& w, const std::vector<Round>& R, int t0, int t1) {
        for (int k = 0; k < ecga::MODELS; k++) for (int t = t0; t < t1; t++) step(corrections[k], w.models[k], *w.tonight, R[t].draw);
    }

private:
    static void step(Correction& c, const ecga::Model& model, const ecga::Enc& e, Mask drawn) {
        constexpr int NP = ecga::NP;
        const Params th = corrected(model, c); std::array<double, POOL> s; std::array<ecga::Model::H, POOL> h;
        ecga::Model::kernel(e, th, s, h.data());
        std::array<Params, POOL> J{}; for (int i = 0; i < POOL; i++) ecga::Model::chain(e, th, h[i], i, 1, J[i]);
        const double mx = *std::max_element(s.begin(), s.end()); double z = 0;
        for (double& x : s) z += x = std::exp(x - mx);
        Params mean{}, g{};
        for (int i = 0; i < POOL; i++) {
            s[i] /= z;
            for (int j = 0; j < NP; j++) { mean[j] += s[i] * J[i][j]; g[j] += (double(drawn >> i & 1) - PICK * s[i]) * J[i][j]; }
        }
        for (int i = 0; i < POOL; i++) {
            for (int j = 0; j < NP; j++) J[i][j] -= mean[j];
            for (int a = 0; a < NP; a++) for (int b = 0; b < NP; b++) c.precision[a * NP + b] += PICK * s[i] * J[i][a] * J[i][b];
        }
        solve(c.precision, g); for (int j = 0; j < NP; j++) c.d[j] += g[j];
    }
    static void solve(std::vector<double> A, Params& b) {  // b <- A^-1 b, by Cholesky
        constexpr int n = ecga::NP;
        for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) {
            double s = A[i * n + j]; for (int k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k];
            A[i * n + j] = i == j ? std::sqrt(s) : s / A[j * n + j];
        }
        for (int i = 0; i < n; i++) { for (int k = 0; k < i; k++) b[i] -= A[i * n + k] * b[k]; b[i] /= A[i * n + i]; }
        for (int i = n - 1; i >= 0; i--) { for (int k = i + 1; k < n; k++) b[i] -= A[k * n + i] * b[k]; b[i] /= A[i * n + i]; }
    }
};
}  // namespace GAME
