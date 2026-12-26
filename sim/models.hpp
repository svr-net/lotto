// The model-side calculations: the wheel's lines, the exact probability of a drawn set under a weighted machine, and
// the statistics that score forecasts against the real draws.
#pragma once
#include <cmath>
#include <string>

#include "kernel.hpp"

namespace GAME {
inline Wheel wheel_of(Mask set) {  // the pool's design (games.hpp) on the numbers of `set`
    int nums[SET], c = 0;
    for (int i = 0; i < POOL && c < SET; i++) if (set >> i & 1) nums[c++] = i;
    Wheel w;
    for (auto& row : DESIGN) { Mask m = 0; for (int i : row) m |= Mask(1) << nums[i]; w.lines.push_back(m); }
    w.set = set;
    return w;
}

// ---------------------------------------------------------------- statistics
inline double mean(const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0 : s / v.size(); }
inline double choose(int n, int k) { double r = 1; for (int i = 0; i < k; i++) r = r * (n - i) / (i + 1); return r; }
inline double fair_k(int set, int k) { return choose(set, k) * choose(POOL - set, PICK - k) / choose(POOL, PICK); }  // k of the drawn among `set` numbers
inline double zstat(const std::vector<double>& v) {  // mean over its standard error
    double m = mean(v), s = 0; for (double x : v) s += (x - m) * (x - m);
    return v.size() > 1 && s > 0 ? m / std::sqrt(s / (v.size() - 1) / v.size()) : 0;
}
// ---------------------------------------------------------------- weighted machines
using Probs = std::array<double, POOL>;
inline double set_logprob(const Probs& q, Mask draw) {  // exact: summed over every order they could come out in
    int idx[PICK], c = 0;
    for (int i = 0; i < POOL; i++) if (draw >> i & 1) idx[c++] = i;
    double f[1 << PICK] = {1}, used[1 << PICK] = {0};
    for (int m = 1; m < (1 << PICK); m++) {
        used[m] = used[m & (m - 1)] + q[idx[std::countr_zero(unsigned(m))]];
        for (int x = 0; x < PICK; x++) if (m >> x & 1) { int prev = m ^ (1 << x); f[m] += f[prev] * q[idx[x]] / std::max(1e-12, 1 - used[prev]); }
    }
    return std::log(f[(1 << PICK) - 1]);
}
}  // namespace GAME
