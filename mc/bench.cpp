// Validates and times the kernels of core.wgsl and adaptive.wgsl on this machine's WebGPU device (Dawn), against the
// Black-Scholes price: a European call, 64 steps, at the money and far out of it, over several seeds. The sums a dispatch
// leaves per workgroup are finished here in f64. Prints the results as markdown; exits 1 if a check fails.
//
//   bench SHADER_DIR [seeds [paths]]
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <webgpu/webgpu_cpp.h>

constexpr uint32_t WORKGROUP_SIZE = 64, MAX_GROUPS = 256, STEPS = 64, SLOT = 256;  // SLOT: the uniform offsets' alignment
constexpr uint32_t PATH_STEPS = 1u << 26;  // the most a submission may hold, so that none outlasts a driver's watchdog
constexpr double LN2 = 0.693147180559945309417;

struct Option {
    const char* name; double strike, s0 = 100, rate = 0.05, sigma = 0.2, years = 1;
    double drift() const { return rate - 0.5 * sigma * sigma; }
    double growth() const { return std::exp(rate * years); }  // the exact mean of S_T / s0
    double price() const {
        const double sd = sigma * std::sqrt(years), d1 = (std::log(s0 / strike) + (rate + 0.5 * sigma * sigma) * years) / sd;
        auto cdf = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
        return s0 * cdf(d1) - strike / growth() * cdf(d1 - sd);
    }
};
struct Params {  // core.wgsl's
    uint32_t num_paths, first_path, num_blocks, block, seed; float s0, strike, drift, vol, log2_moneyness, tilt; uint32_t zero, pad[4];
    Params(const Option& o, uint32_t paths, uint32_t first, uint32_t b, uint32_t sd) : num_paths(paths), first_path(first), num_blocks(STEPS / 4), block(b), seed(sd), zero(0), pad{} {
        const double dt = o.years / STEPS, shift = (std::log(o.strike / o.s0) - o.drift() * o.years) / (o.sigma * std::sqrt(o.years));
        s0 = float(o.s0); strike = float(o.strike); drift = float(o.drift() * dt / LN2); vol = float(o.sigma * std::sqrt(dt) / LN2);
        log2_moneyness = float(std::log2(o.strike / o.s0));
        tilt = float(std::max(shift, 0.5) / std::sqrt(double(STEPS)) / 1.5);  // the even drift that reaches the strike is level 1.5 of 0 to 3
    }
};
static_assert(sizeof(Params) == 64);

enum { W, W2, Y, Y2, X, X2, XY, PATHS, P, PP, C, CC, MOMENTS };  // moments() of core.wgsl: Y = w p, X = w c
struct Sums {
    double m[MOMENTS] = {}, lo = 0;  // lo: the size of the compensations, zero if the compiler cancelled them
    void add(const float* f) { for (int k = 0; k < MOMENTS; k++) { m[k] += double(f[k]) + f[MOMENTS + k]; lo += std::fabs(f[MOMENTS + k]); } }
};
struct Run { Sums sums; double seconds = 0; };

static int failed = 0;
static void check(bool ok, const std::string& what) { std::printf("- %s %s\n", ok ? "pass:" : "**FAIL:**", what.c_str()); failed += !ok; }
[[noreturn]] static void die(const std::string& why) { std::fprintf(stderr, "%s\n", why.c_str()); std::exit(2); }
static std::string text(const char* f, auto... a) { char b[512]; std::snprintf(b, sizeof b, f, a...); return b; }

class Device {
public:
    explicit Device(const std::string& shaders) : dir(shaders) {
        const auto wait = wgpu::InstanceFeatureName::TimedWaitAny;
        wgpu::InstanceDescriptor id; id.requiredFeatureCount = 1; id.requiredFeatures = &wait; instance = wgpu::CreateInstance(&id);
        wgpu::RequestAdapterOptions options; options.powerPreference = wgpu::PowerPreference::HighPerformance;
        wgpu::Adapter adapter;
        until(instance.RequestAdapter(&options, wgpu::CallbackMode::WaitAnyOnly, [&](wgpu::RequestAdapterStatus, wgpu::Adapter a, wgpu::StringView) { adapter = std::move(a); }));
        if (!adapter) die("no WebGPU adapter");
        wgpu::AdapterInfo info; adapter.GetInfo(&info); name = std::string(std::string_view(info.device)) + ", " + std::string(std::string_view(info.description));
        software = info.adapterType == wgpu::AdapterType::CPU;
        subgroups = adapter.HasFeature(wgpu::FeatureName::Subgroups);
        const auto sg = wgpu::FeatureName::Subgroups;
        wgpu::DeviceDescriptor dd; if (subgroups) { dd.requiredFeatureCount = 1; dd.requiredFeatures = &sg; }
        dd.SetUncapturedErrorCallback([](const wgpu::Device&, wgpu::ErrorType, wgpu::StringView m) { die("WebGPU: " + std::string(std::string_view(m))); });
        until(adapter.RequestDevice(&dd, wgpu::CallbackMode::WaitAnyOnly, [&](wgpu::RequestDeviceStatus, wgpu::Device d, wgpu::StringView) { device = std::move(d); }));
        if (!device) die("no WebGPU device");
        queue = device.GetQueue();

        wgpu::BindGroupLayoutEntry e[3]; for (uint32_t i = 0; i < 3; i++) { e[i].binding = i; e[i].visibility = wgpu::ShaderStage::Compute; e[i].buffer.type = wgpu::BufferBindingType::Storage; }
        e[0].buffer.type = wgpu::BufferBindingType::Uniform; e[0].buffer.hasDynamicOffset = true;
        wgpu::BindGroupLayoutDescriptor ld; ld.entryCount = 3; ld.entries = e; const wgpu::BindGroupLayout bgl = device.CreateBindGroupLayout(&ld);
        wgpu::PipelineLayoutDescriptor pd; pd.bindGroupLayoutCount = 1; pd.bindGroupLayouts = &bgl; layout = device.CreatePipelineLayout(&pd);
        using U = wgpu::BufferUsage; const uint64_t prices = uint64_t(PATH_STEPS / STEPS) * 4, results = MAX_GROUPS * MOMENTS * 8;
        params = buffer(SLOT * STEPS / 4, U::Uniform | U::CopyDst);
        storage[0] = buffer(prices, U::Storage | U::CopySrc); storage[1] = buffer(results, U::Storage | U::CopySrc);
        readback = buffer(std::max(prices, results), U::MapRead | U::CopyDst);
        wgpu::BindGroupEntry b[3]; for (uint32_t i = 0; i < 3; i++) { b[i].binding = i; b[i].buffer = i ? storage[i - 1] : params; b[i].size = i ? b[i].buffer.GetSize() : sizeof(Params); }
        wgpu::BindGroupDescriptor gd; gd.layout = bgl; gd.entryCount = 3; gd.entries = b; group = device.CreateBindGroup(&gd);
    }
    // One run of a kernel ("module:entry point"), from the first submission to the f64 sums; the terminal prices of
    // classic_mc also into `keep`. path_steps: the most per submission.
    Run run(const std::string& kernel, const Option& o, uint32_t paths, uint32_t seed, std::vector<float>* keep = nullptr, uint32_t path_steps = PATH_STEPS) {
        const wgpu::ComputePipeline pipe = pipeline(kernel); const bool classic = kernel.ends_with("classic_mc");
        const uint32_t most = path_steps / STEPS / WORKGROUP_SIZE * WORKGROUP_SIZE, blocks = classic ? STEPS / 4 : 1;
        Run r; if (keep) keep->clear();
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t first = 0; first < paths; first += most) {
            const uint32_t n = std::min(most, paths - first), groups = std::min(MAX_GROUPS, (n + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE);
            for (uint32_t b = 0; b < blocks; b++) { const Params p(o, n, first, b, seed); queue.WriteBuffer(params, b * SLOT, &p, sizeof p); }
            const wgpu::CommandEncoder enc = device.CreateCommandEncoder(); const wgpu::ComputePassEncoder pass = enc.BeginComputePass();
            pass.SetPipeline(pipe);
            for (uint32_t b = 0; b < blocks; b++) { const uint32_t at = b * SLOT; pass.SetBindGroup(0, group, 1, &at); pass.DispatchWorkgroups(groups); }
            pass.End();
            const uint64_t bytes = classic ? uint64_t(n) * 4 : uint64_t(groups) * MOMENTS * 8;
            enc.CopyBufferToBuffer(storage[classic ? 0 : 1], 0, readback, 0, bytes);
            const wgpu::CommandBuffer commands = enc.Finish(); queue.Submit(1, &commands);
            bool ok = false; until(readback.MapAsync(wgpu::MapMode::Read, 0, bytes, wgpu::CallbackMode::WaitAnyOnly, [&](wgpu::MapAsyncStatus s, wgpu::StringView) { ok = s == wgpu::MapAsyncStatus::Success; }));
            if (!ok) die("cannot read the results back");
            const float* f = static_cast<const float*>(readback.GetConstMappedRange(0, bytes));
            if (classic) {
                for (uint32_t i = 0; i < n; i++) {  // moments() of core.wgsl at w = 1, in f64
                    const double p = std::max(f[i] - float(o.strike), 0.0f), c = f[i] / float(o.s0), v[MOMENTS] = {1, 1, p, p * p, c, c * c, p * c, 1, p, p * p, c, c * c};
                    for (int k = 0; k < MOMENTS; k++) r.sums.m[k] += v[k];
                }
                if (keep) keep->insert(keep->end(), f, f + n);
            } else for (uint32_t g = 0; g < groups; g++) r.sums.add(f + g * MOMENTS * 2);
            readback.Unmap();
        }
        r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return r;
    }
    std::string name; bool subgroups = false, software = false;

private:
    std::string dir; wgpu::Instance instance; wgpu::Device device; wgpu::Queue queue; wgpu::PipelineLayout layout;
    wgpu::Buffer params, storage[2], readback; wgpu::BindGroup group; std::map<std::string, wgpu::ComputePipeline> pipelines;
    void until(wgpu::Future f) { if (instance.WaitAny(f, UINT64_MAX) != wgpu::WaitStatus::Success) die("a WebGPU call did not complete"); }
    wgpu::Buffer buffer(uint64_t size, wgpu::BufferUsage usage) { wgpu::BufferDescriptor d; d.size = size; d.usage = usage; return device.CreateBuffer(&d); }
    wgpu::ComputePipeline pipeline(const std::string& kernel) {
        auto& p = pipelines[kernel]; if (p) return p;
        const size_t colon = kernel.find(':'); std::ifstream in(dir + "/" + kernel.substr(0, colon) + ".wgsl"); std::stringstream s; s << in.rdbuf(); const std::string code = s.str(), entry = kernel.substr(colon + 1);
        if (code.empty()) die("no shader for " + kernel);
        wgpu::ShaderSourceWGSL source; source.code = std::string_view(code); wgpu::ShaderModuleDescriptor md; md.nextInChain = &source;
        wgpu::ComputePipelineDescriptor cd; cd.layout = layout; cd.compute.module = device.CreateShaderModule(&md); cd.compute.entryPoint = std::string_view(entry);
        return p = device.CreateComputePipeline(&cd);
    }
};

// The price from a run's sums. beta 0: the plain mean of w p. Otherwise with the control variate w c, whose mean is exact;
// beta comes from another seed, which keeps the estimate unbiased.
struct Estimate { double price, se; };
static Estimate estimate(const Sums& s, const Option& o, double beta) {
    const double n = s.m[PATHS], y = s.m[Y] / n, x = s.m[X] / n, d = 1 / o.growth();
    const double var = (s.m[Y2] / n - y * y) - 2 * beta * (s.m[XY] / n - x * y) + beta * beta * (s.m[X2] / n - x * x);
    return {d * (y - beta * (x - o.growth())), d * std::sqrt(var / (n - 1))};
}
static double best_beta(const Sums& s) { const double n = s.m[PATHS], x = s.m[X] / n; return (s.m[XY] / n - x * s.m[Y] / n) / (s.m[X2] / n - x * x); }

struct Record {  // a kernel's runs over the seeds, with and without the control variate
    double beta = 0, seconds = 0, ess = 0, payoff_ess = 0; std::vector<Estimate> plain, control; std::vector<double> weight, growth;
    void add(const Run& r, const Option& o) {
        const auto& m = r.sums.m; seconds += r.seconds; ess += m[W] * m[W] / m[W2] / m[PATHS]; payoff_ess += m[Y] * m[Y] / m[Y2] / m[PATHS]; plain.push_back(estimate(r.sums, o, 0)); control.push_back(estimate(r.sums, o, beta));
        const double n = m[PATHS]; weight.push_back((m[W] / n - 1) / std::sqrt(std::max(1e-300, (m[W2] / n - m[W] / n * m[W] / n) / n)));
        growth.push_back((m[X] / n - o.growth()) / std::sqrt((m[X2] / n - m[X] / n * m[X] / n) / n));
    }
};
struct Summary { double mean = 0, bias = 0, se = 0, rmse = 0; };  // se: of the mean over the seeds, from the runs' own standard errors
static Summary summary(const std::vector<Estimate>& e, double exact) {
    Summary s; const double n = double(e.size());
    for (auto& x : e) { s.mean += x.price / n; s.rmse += (x.price - exact) * (x.price - exact) / n; s.se += x.se * x.se; }
    s.bias = s.mean - exact; s.se = std::sqrt(s.se) / n; s.rmse = std::sqrt(s.rmse); return s;
}
static double pooled(const std::vector<double>& z) { double s = 0; for (double x : z) s += x; return s / std::sqrt(double(z.size())); }

// The reference for a path: core.wgsl's random numbers, then f64 throughout and the normals by bisection of erfc
static void threefry(uint32_t* x, uint32_t key, int rounds) {
    const uint32_t k[5] = {key, 0, 0, 0, 0x1BD11BDAu ^ key}; const int turn[8][2] = {{10, 26}, {11, 21}, {13, 27}, {23, 5}, {6, 20}, {17, 11}, {25, 10}, {18, 20}};
    x[0] += key;
    for (int r = 0; r < rounds; r++) {
        const int a = r % 2 ? 3 : 1, b = 4 - a;
        x[0] += x[a]; x[a] = std::rotl(x[a], turn[r % 8][0]) ^ x[0]; x[2] += x[b]; x[b] = std::rotl(x[b], turn[r % 8][1]) ^ x[2];
        if (r % 4 == 3) { const uint32_t s = uint32_t(r) / 4 + 1; for (uint32_t i = 0; i < 4; i++) x[i] += k[(s + i) % 5]; x[3] += s; }
    }
}
static double reference_price(const Option& o, uint32_t path, uint32_t seed) {
    double sum = 0;
    for (uint32_t b = 0; b < STEPS / 4; b++) {
        uint32_t x[4] = {path, b, 0, 0}; threefry(x, seed, 12);
        for (uint32_t bits : x) {
            const double p = (double(bits >> 1) + 0.5) * 0x1p-32; double lo = 0, hi = 8;
            for (int i = 0; i < 45; i++) { const double m = 0.5 * (lo + hi); (0.5 * std::erfc(m / std::sqrt(2.0)) > p ? lo : hi) = m; }
            sum += bits & 1 ? -lo : lo;
        }
    }
    return o.s0 * std::exp(o.drift() * o.years + o.sigma * std::sqrt(o.years / STEPS) * sum);
}

int main(int argc, char** argv) {
    if (argc < 2) die("bench SHADER_DIR [seeds [paths]]");
    const int seeds = argc > 2 ? std::atoi(argv[2]) : 32; const uint32_t paths = argc > 3 ? uint32_t(std::atoll(argv[3])) : 1000003;  // a prime: no multiple of the grid
    Device gpu(argv[1]);
    std::printf("Device: %s%s. %u paths x %u steps, %d seeds.\n", gpu.name.c_str(), gpu.software ? " (software: a CPU, so the times say nothing about a GPU)" : "", paths, STEPS, seeds);
    const Option options[] = {{"at the money, strike 100", 100}, {"far out of the money, strike 180", 180}};
    const std::string CLASSIC = "mc:classic_mc", FUSED = "mc:fused_gbm", SUBGROUP = "mc_subgroups:fused_gbm", ADAPTIVE = "mc_adaptive:adaptive_qpu_mc";
    std::vector<std::string> kernels = {CLASSIC, FUSED, ADAPTIVE}; if (gpu.subgroups) kernels.insert(kernels.begin() + 2, SUBGROUP);

    std::printf("\n## Paths and sums\n\n");
    std::vector<float> price; const Option& atm = options[0];
    const double exact = gpu.run(CLASSIC, atm, paths, 1, &price).sums.m[P];
    uint32_t zeros[4] = {}; threefry(zeros, 0, 20);
    check(zeros[0] == 0x9c6ca96a && zeros[1] == 0xe17eae66 && zeros[2] == 0xfc10ecd4 && zeros[3] == 0x5256a7d8, "the reference generator gives Threefry-4x32-20's published vector");
    double worst = 0, drift = 0; const uint32_t compared = std::min(paths, 4000u);
    for (uint32_t i = 0; i < compared; i++) { const double e = price[i] / reference_price(atm, i, 1) - 1; worst = std::max(worst, std::fabs(e)); drift += e / compared; }
    check(worst < 5e-6 && std::fabs(drift) < 5e-7, text("%u prices of classic_mc match f64 paths with exact normals: relative error at most %.1e, on average %+.1e", compared, worst, drift));
    auto off = [&](double sum) { return std::fabs(sum / exact - 1); };
    for (auto& k : kernels) if (k != CLASSIC && k != ADAPTIVE) {
        const Run r = gpu.run(k, atm, paths, 1), again = gpu.run(k, atm, paths, 1), split = gpu.run(k, atm, paths, 1, nullptr, PATH_STEPS / 7);
        check(r.sums.m[PATHS] == paths, text("%s takes every path once (%.0f)", k.c_str(), r.sums.m[PATHS]));
        check(r.sums.lo > 0, text("%s: the compiler has kept the compensation (|lo| sums to %.3g)", k.c_str(), r.sums.lo));
        const double limit = k == SUBGROUP ? 1e-7 : 1e-11;
        check(off(r.sums.m[P]) < limit, text("%s: its payoffs sum to the f64 sum of classic_mc's within %.0e (off by %.1e)", k.c_str(), limit, off(r.sums.m[P])));
        check(!std::memcmp(r.sums.m, again.sums.m, sizeof r.sums.m), text("%s: the same seed gives the same bits", k.c_str()));
        check(std::fabs(split.sums.m[P] / r.sums.m[P] - 1) < limit && split.sums.m[PATHS] == paths, text("%s: split over 7 or more submissions, the same sum", k.c_str()));
    }
    float running = 0; for (float s : price) running += std::max(s - float(atm.strike), 0.0f);
    std::vector<float> tree; for (float s : price) tree.push_back(std::max(s - float(atm.strike), 0.0f));
    while (tree.size() > 1) { std::vector<float> up; for (size_t i = 0; i < tree.size(); i += 2) up.push_back(tree[i] + (i + 1 < tree.size() ? tree[i + 1] : 0.0f)); tree = up; }
    std::printf("- for comparison, the same payoffs in plain f32 are off by %.1e in one running sum and %.1e in a tree\n", off(running), off(tree[0]));

    for (const Option& o : options) {
        std::map<std::string, Record> records;
        for (auto& k : kernels) { gpu.run(k, o, paths, 0xffffffffu); records[k].beta = best_beta(gpu.run(k, o, paths, 0xfffffffeu).sums); }  // warm up; beta from a seed of its own
        for (int s = 1; s <= seeds; s++) for (auto& k : kernels) records[k].add(gpu.run(k, o, paths, uint32_t(s)), o);
        std::printf("\n## Call %s: exact price %.8f\n\n| Kernel | Estimator | Time (ms) | Mean | Bias | Bias / its SE | ESS / N | Payoff ESS / N | RMSE | 1 / (RMSE sqrt s) | x classic_mc |\n|---|---|---|---|---|---|---|---|---|---|---|\n", o.name, o.price());
        double base = 0;
        for (auto& k : kernels) for (int c = 0; c < 2; c++) {
            const Record& r = records[k]; const Summary s = summary(c ? r.control : r.plain, o.price()); const double t = r.seconds / seeds, merit = 1 / (s.rmse * std::sqrt(t));
            if (base == 0) base = merit;
            std::printf("| %s | %s | %.1f | %.6f | %+.2e | %+.2f | %.4f | %.4f | %.2e | %.0f | %.2f |\n", k.c_str(), c ? "control variate" : "plain", 1e3 * t, s.mean, s.bias, s.bias / s.se, r.ess / seeds, r.payoff_ess / seeds, s.rmse, merit, merit / base);
        }
        std::printf("\n");
        for (auto& k : kernels) {
            const Record& r = records[k]; const Summary a = summary(r.plain, o.price()), b = summary(r.control, o.price());
            check(std::fabs(a.bias) < 3.5 * a.se && std::fabs(b.bias) < 3.5 * b.se, text("%s: no bias beyond 3.5 standard errors, plain or controlled", k.c_str()));
            check(std::fabs(pooled(r.growth)) < 3.5, text("%s: the mean of S_T is s0 exp(rT) (%+.2f standard errors)", k.c_str(), pooled(r.growth)));
            if (k == ADAPTIVE) check(std::fabs(pooled(r.weight)) < 3.5, text("%s: the weights average 1 (%+.2f standard errors)", k.c_str(), pooled(r.weight)));
            else check(r.ess == seeds, text("%s: the effective sample size is N", k.c_str()));
        }
    }
    std::printf("\n%s\n", failed ? text("%d checks failed", failed).c_str() : "All checks pass.");
    return failed ? 1 : 0;
}
