// The driver: the real run, the reverse-engineering test and the validation cases (pipeline.hpp), written as the
// results, the wheel's exports and the report; then the run is checked before anything is published.
//
//   assimilate [--csv data/uk_lotto_full.csv] [--out results/assimilation.json] [--exports results/exports]
//              [--report results/report.html] [--start 2017-01-01] [--particles 2048] [--samples 4096] [--nulls 100]
//              [--validate 0,0.3,0.6,1,m0.6,m1] [--backend threads|cpu] [--since DRAW_NO --summary summary.md]
//   assimilate --only-report 1 [--out ...] [--report ...]     the report again from the results as they are
//
// --exports none and --report none skip them (and the check). --since and --summary write the night's summary for the
// Actions page: the draws after DRAW_NO, how the wheel did on them, the next wheel. Exits 1 when the check fails.
#include "pipeline.hpp"

int main(int argc, char** argv) {
    std::string csv = "data/uk_lotto_full.csv", out = "results/assimilation.json", exports = "results/exports", report = "results/report.html", summary;
    std::string backend_name = "threads", cases = "0,0.3,0.6,1,m0.6,m1";
    int nulls = 100, since = -1;
    Config C; bool real_on = true, only_report = false;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--csv") csv = v; else if (a == "--out") out = v; else if (a == "--exports") exports = v; else if (a == "--report") report = v;
        else if (a == "--start") C.start = v; else if (a == "--backend") backend_name = v;
        else if (a == "--particles") C.particles = std::stoi(v); else if (a == "--samples") C.samples = std::stoi(v);
        else if (a == "--nmc-tol") C.nmc.tol = std::stod(v); else if (a == "--nmc-kmax") C.nmc.kmax = std::stoi(v);
        else if (a == "--nulls") nulls = std::stoi(v); else if (a == "--validate") cases = v; else if (a == "--seed") C.seed = std::stoull(v); else if (a == "--real") real_on = v != "0";
        else if (a == "--since") since = std::stoi(v); else if (a == "--summary") summary = v; else if (a == "--only-report") only_report = v != "0";
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (only_report) return write_report(out, report) ? 0 : 2;  // the report again from the results as they are
    std::unique_ptr<Backend> be;
    if (backend_name == "cpu") be = std::make_unique<CpuBackend>(); else if (backend_name == "threads") be = std::make_unique<ThreadsBackend>();
    else { std::fprintf(stderr, "unknown backend %s\n", backend_name.c_str()); return 2; }
    const std::vector<Round> R = load_rounds(csv);
    const double p4 = fair_p4(), p3 = fair_p_line3();
    std::printf("backend %s; %zu rounds of the 59-ball era; %d particles; %d networks; %d radix experts; %d conditional rules; %d simulated draws per choice; chance: 4+ of 15 %.4f, 3+ line %.4f\n",
                be->name(), R.size(), C.particles, NETS, EXPERTS, CRULES, C.samples, p4, p3);
    std::fflush(stdout);

    Outcome real;
    if (real_on) {
        real = run(R, C, *be, true);
        print_outcome("real draws", real, p4, p3);
        std::printf("  wheel for %s: %s (the mixture's own chance of 4+: %.3f%% +- %.3f%%)\n", real.next_night.c_str(), mask_json(real.next15).c_str(), 100 * real.next_forecast4, 100 * real.next_forecast4_se);
        std::fflush(stdout);
        if (exports != "none") write_exports(exports, real);
    }
    ReverseResult rev;
    if (real_on && nulls > 0) {  // the physical hypotheses on the real draws, ranked among fair histories with the same schedule
        rev = reverse_test(R, nulls, stream(C.seed, 9000), *be);
        std::printf("reverse-engineering, evidence against fair (nats) vs %d fair histories with the real machines and ball sets:\n", nulls);
        for (int h = 0; h < NHYP; h++) std::printf("  %-14s %+8.2f  (fair: mean %+.2f, 95%% %+.2f)  p %.3f  scale %.3f\n", HYP_NAMES[h], rev.evidence[h], rev.null_mean[h], rev.null_p95[h], rev.p[h], rev.tau[h]);
        std::fflush(stdout);
    }
    std::vector<Val> vals; const std::string target = most_used_machine(R);
    for (auto [d, on_machine] : validation_cases(cases)) {
        vals.push_back(validate(R, C, *be, d, on_machine, vals.size()));
        char label[96]; std::snprintf(label, sizeof label, "simulated machine, six numbers +%.0f%%%s", 100 * d, on_machine ? (" on " + target + " only").c_str() : "");
        print_outcome(label, vals.back().o, p4, p3);
        std::printf("  planted %s; knowing them, the best 15 hold 4+ in %.2f%% of rounds\n", mask_json(vals.back().planted).c_str(), 100 * vals.back().oracle4);
        std::fflush(stdout);
    }

    FILE* f = std::fopen(out.c_str(), "w");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", out.c_str()); return 2; }
    write_results(f, C, be->name(), R, real_on ? &real : nullptr, rev, vals);
    std::fclose(f);
    std::printf("wrote %s\n", out.c_str());
    if (report != "none") {
        if (!write_report(out, report)) { std::fprintf(stderr, "cannot write %s from %s/report_template.html\n", report.c_str(), directory_of(report).c_str()); return 2; }
        std::printf("wrote %s\n", report.c_str());
    }
    if (real_on && exports != "none" && report != "none") {
        const auto bad = check_run(R, real, out, exports, report);
        if (!bad.empty()) { std::fprintf(stderr, "not ready:\n"); for (auto& b : bad) std::fprintf(stderr, "  %s\n", b.c_str()); return 1; }
        std::printf("checked: ready to publish\n");
    }
    if (real_on && !summary.empty()) {
        FILE* s = std::fopen(summary.c_str(), "w");
        if (!s) { std::fprintf(stderr, "cannot write %s\n", summary.c_str()); return 2; }
        write_summary(s, R, real, since); std::fclose(s);
    }
}
