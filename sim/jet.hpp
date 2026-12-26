// Forward-mode 1-jets. J<N> is a value with its derivatives along N directions (one evaluation gives them all);
// Dual<T> is a value with its derivative along one input direction v, each a T, so Dual<J<N>> is the pushforward
// dPhi(v) together with its own derivatives.
#pragma once
#include <array>
#include <cmath>

namespace GAME {
template <int N> struct J {
    double v = 0; std::array<double, N> d{};
    J() = default;
    J(double x) : v(x) {}
    static J var(double x, int i) { J j(x); j.d[i] = 1; return j; }
};
template <int N> J<N> chain(const J<N>& a, double fv, double fd) { J<N> r(fv); for (int i = 0; i < N; i++) r.d[i] = fd * a.d[i]; return r; }
template <int N> J<N> operator+(const J<N>& a, const J<N>& b) { J<N> r(a.v + b.v); for (int i = 0; i < N; i++) r.d[i] = a.d[i] + b.d[i]; return r; }
template <int N> J<N> operator-(const J<N>& a, const J<N>& b) { J<N> r(a.v - b.v); for (int i = 0; i < N; i++) r.d[i] = a.d[i] - b.d[i]; return r; }
template <int N> J<N> operator-(const J<N>& a) { return chain(a, -a.v, -1); }
template <int N> J<N> operator*(const J<N>& a, const J<N>& b) { J<N> r(a.v * b.v); for (int i = 0; i < N; i++) r.d[i] = a.d[i] * b.v + a.v * b.d[i]; return r; }
template <int N> J<N> operator/(const J<N>& a, const J<N>& b) { const double ib = 1 / b.v; J<N> r(a.v * ib); for (int i = 0; i < N; i++) r.d[i] = (a.d[i] - r.v * b.d[i]) * ib; return r; }
template <int N> J<N> operator*(const J<N>& a, double s) { return chain(a, a.v * s, s); }
template <int N> J<N> operator*(double s, const J<N>& a) { return chain(a, a.v * s, s); }
template <int N> J<N> operator+(const J<N>& a, double s) { return chain(a, a.v + s, 1); }
template <int N> J<N> operator+(double s, const J<N>& a) { return chain(a, a.v + s, 1); }
template <int N> J<N> operator-(const J<N>& a, double s) { return chain(a, a.v - s, 1); }
template <int N> J<N> operator-(double s, const J<N>& a) { return chain(a, s - a.v, -1); }
template <int N> J<N> operator/(double s, const J<N>& a) { return chain(a, s / a.v, -s / (a.v * a.v)); }
template <int N> J<N>& operator+=(J<N>& a, const J<N>& b) { a.v += b.v; for (int i = 0; i < N; i++) a.d[i] += b.d[i]; return a; }
template <int N> J<N> sqrt(const J<N>& a) { const double s = std::sqrt(a.v); return chain(a, s, 0.5 / s); }
template <int N> J<N> log(const J<N>& a) { return chain(a, std::log(a.v), 1 / a.v); }
template <int N> J<N> exp(const J<N>& a) { const double e = std::exp(a.v); return chain(a, e, e); }
template <int N> J<N> asin(const J<N>& a) { return chain(a, std::asin(a.v), 1 / std::sqrt(1 - a.v * a.v)); }
template <int N> J<N> tanh(const J<N>& a) { const double t = std::tanh(a.v); return chain(a, t, 1 - t * t); }
template <int N> J<N> sigmoid(const J<N>& a) { const double s = 1 / (1 + std::exp(-a.v)); return chain(a, s, s * (1 - s)); }
template <int N> J<N> at_most(const J<N>& a, double hi) { return a.v < hi ? a : J<N>(hi); }

template <class T> struct Dual { T a, b; };  // value, and derivative along the input direction
template <class T> Dual<T> operator+(const Dual<T>& x, const Dual<T>& y) { return {x.a + y.a, x.b + y.b}; }
template <class T> Dual<T> operator-(const Dual<T>& x, const Dual<T>& y) { return {x.a - y.a, x.b - y.b}; }
template <class T> Dual<T> operator*(const Dual<T>& x, const Dual<T>& y) { return {x.a * y.a, x.a * y.b + x.b * y.a}; }
template <class T> Dual<T> operator/(const Dual<T>& x, const Dual<T>& y) { const T q = x.a / y.a; return {q, (x.b - q * y.b) / y.a}; }
template <class T> Dual<T> sqrt(const Dual<T>& x) { const T s = sqrt(x.a); return {s, x.b / (2.0 * s)}; }
template <class T> Dual<T> asin(const Dual<T>& x) { return {asin(x.a), x.b / sqrt(1.0 - x.a * x.a)}; }
}  // namespace GAME
