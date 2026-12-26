// EuroMillions' driver: the engine on the main numbers, then on the Lucky Stars (euro_main.cpp, euro_stars.cpp), the two
// played together (euromillions.hpp), written as the results, the play's exports and the report; then the run is checked
// before anything is published. The options are assimilate's.
//
//   euromillions [--csv data/euromillions_full.csv] [--out results/euromillions.json] [--exports results/exports]
//                [--report results/report.html] [--start 2018-01-01] [--particles 2048] [--samples 4096] [--nulls 100]
//                [--validate 0,0.3,0.6,1,m0.6,m1] [--backend threads|cpu] [--since DRAW_NO --summary summary.md]
#include "euromillions.hpp"

int main(int argc, char** argv) {
    std::string out = "results/euromillions.json", exports = "results/exports", report = "results/report.html", summary;
    Config C; C.csv = "data/euromillions_full.csv"; C.start = "2018-01-01"; int since = -1;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--out") out = v; else if (a == "--exports") exports = v; else if (a == "--report") report = v;
        else if (a == "--since") since = std::stoi(v); else if (a == "--summary") summary = v;
        else if (!C.option(a, v)) { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    std::printf("the main numbers\n"); PoolStudy numbers = euro_main::study_pool(C);
    std::printf("the Lucky Stars\n"); PoolStudy stars = euro_stars::study_pool(C);
    const euromillions::Play P(C.csv, std::move(numbers), std::move(stars));
    print_play(P);
    FILE* f = create(out); write_results(f, P); std::fclose(f);
    if (exports != "none") write_exports(exports, P);
    if (!summary.empty()) { FILE* s = create(summary); write_summary(s, P, since); std::fclose(s); }
    if (report == "none") return 0;
    if (!write_report(report)) { std::fprintf(stderr, "cannot write %s\n", report.c_str()); return 2; }
    return exports == "none" ? 0 : publishable(check_run(P, out, exports, report));
}
