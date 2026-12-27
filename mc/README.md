# Monte Carlo kernels in WGSL

A European call under geometric Brownian motion, priced on a WebGPU device and checked against Black-Scholes.

```bash
docker build --network=host -t mc mc
```
```bash
docker run --rm mc [seeds [paths]]
```

The build validates every shader module with naga and tint; the run prints its checks and timings, and exits 1 if a check
fails. Without a GPU it runs on Mesa's CPU driver.

| File | What it holds |
|---|---|
| `core.wgsl` | `Params`, the random numbers, the moments, `fused_gbm` and its baseline `classic_mc` |
| `reduce_workgroup.wgsl`, `reduce_subgroup.wgsl` | the two reductions inside a workgroup; the second needs the `subgroups` feature |
| `adaptive.wgsl` | `adaptive_qpu_mc`: importance sampling steered by a simulated two-qubit register, for rare payoffs |
| `bench.cpp` | the host: dispatches, the f64 sums, the checks and the benchmark |

## Results

200 seeds of 1,000,003 paths x 64 steps on a CPU (llvmpipe, 4 cores). The estimates and their errors hold for any device;
**the times, and so the last column, do not carry over to a GPU**. `fused_gbm` is the portable reduction.

| Call | Kernel | Estimator | Time (ms) | Bias | Its standard error | ESS / N | RMSE | 1 / (RMSE sqrt s) | x `classic_mc` |
|---|---|---|---|---|---|---|---|---|---|
| at the money | `classic_mc` | plain | 56.9 | -4.17e-04 | 1.0e-03 | 1.0000 | 1.47e-02 | 285 | 1.00 |
| at the money | `classic_mc` | control variate | 56.9 | +3.11e-05 | 3.9e-04 | 1.0000 | 6.02e-03 | 697 | 2.44 |
| at the money | `fused_gbm` | plain | 46.8 | -4.17e-04 | 1.0e-03 | 1.0000 | 1.47e-02 | 315 | 1.10 |
| at the money | `fused_gbm` | control variate | 46.8 | +3.11e-05 | 3.9e-04 | 1.0000 | 6.02e-03 | 768 | 2.69 |
| at the money | `adaptive_qpu_mc` | plain | 87.4 | -2.94e-04 | 1.0e-03 | 0.8136 | 1.44e-02 | 235 | 0.82 |
| at the money | `adaptive_qpu_mc` | control variate | 87.4 | -4.29e-04 | 9.1e-04 | 0.8136 | 1.34e-02 | 253 | 0.88 |
| far out of the money | `classic_mc` | plain | 55.6 | +3.49e-05 | 5.5e-05 | 1.0000 | 7.15e-04 | 5934 | 1.00 |
| far out of the money | `classic_mc` | control variate | 55.6 | +3.91e-05 | 5.4e-05 | 1.0000 | 7.06e-04 | 6013 | 1.01 |
| far out of the money | `fused_gbm` | plain | 45.1 | +3.49e-05 | 5.5e-05 | 1.0000 | 7.15e-04 | 6582 | 1.11 |
| far out of the money | `fused_gbm` | control variate | 45.1 | +3.91e-05 | 5.4e-05 | 1.0000 | 7.06e-04 | 6670 | 1.12 |
| far out of the money | `adaptive_qpu_mc` | plain | 85.7 | -6.24e-06 | 5.2e-06 | 0.1071 | 7.31e-05 | 46706 | 7.87 |
| far out of the money | `adaptive_qpu_mc` | control variate | 85.7 | -6.87e-06 | 5.1e-06 | 0.1071 | 7.24e-05 | 47159 | 7.95 |

- Near the money use `fused_gbm` with the control variate (the discounted price, whose mean is known): `adaptive_qpu_mc`
  is slower and no more exact there. Far out of the money `adaptive_qpu_mc` wins.
- `adaptive_qpu_mc`'s weights are exact and never clamped. One path in ten is left untilted and counted in the density,
  which bounds them by 10.
