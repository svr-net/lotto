// UK Lotto's driver: the real run, the reverse-engineering test and the validation cases (pipeline.hpp), written as the
// results, the wheel's exports and the report (uk_lotto.hpp, report.hpp); then the run is checked before anything is
// published.
//
//   assimilate [--csv data/uk_lotto_full.csv] [--out results/assimilation.json] [--exports results/exports]
//              [--report results/report.html] [--start 2017-01-01] [--particles 2048] [--samples 4096] [--nulls 100]
//              [--validate 0,0.3,0.6,1,m0.6,m1] [--backend threads|cpu] [--since DRAW_NO --summary summary.md]
//   assimilate --only-report 1 [--report ...]     the report again from the results beside it as they are
//
// --exports none and --report none skip them (and the check). --since and --summary write the night's summary for the
// Actions page: the draws after DRAW_NO, how the wheel did on them, the next wheel. Exits 1 when the check fails.
#include "uk_lotto.hpp"

using namespace lotto;

int main(int argc, char** argv) {
    std::string out = "results/assimilation.json", exports = "results/exports", report = "results/report.html", summary;
    Config C; C.csv = "data/uk_lotto_full.csv"; int since = -1; bool only_report = false;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--out") out = v; else if (a == "--exports") exports = v; else if (a == "--report") report = v;
        else if (a == "--since") since = std::stoi(v); else if (a == "--summary") summary = v; else if (a == "--only-report") only_report = v != "0";
        else if (!C.option(a, v)) { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (only_report) return write_report(report) ? 0 : 2;
    const auto be = make_backend(C.backend); const std::vector<Round> R = load_rounds(C.csv);
    const Study S = study(R, C, *be);
    FILE* f = create(out); write_results(f, C, be->name(), R, S); std::fclose(f);
    if (exports != "none") write_exports(exports, S.real);
    if (!summary.empty()) { FILE* s = create(summary); write_summary(s, R, S.real, since); std::fclose(s); }
    if (report == "none") return 0;
    if (!write_report(report)) { std::fprintf(stderr, "cannot write %s\n", report.c_str()); return 2; }
    return exports == "none" ? 0 : publishable(check_run(R, S.real, out, exports, report));
}
