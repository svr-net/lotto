// UK Lotto as a game: its wheel's exports for the app, the check of a finished run before it is published, and the
// summary of the night. (The engine is pipeline.hpp; EuroMillions' counterpart euromillions.hpp.)
#pragma once
#include "pipeline.hpp"

namespace lotto {
inline void write_exports(const std::string& dir, const Outcome& o) {  // the wheel's lines for entering in the app, and as CSV
    Wheel w = wheel_of(o.next15);
    FILE *a = create(dir + "/wheel_app.txt"), *c = create(dir + "/wheel.csv");
    std::fprintf(a, "UK Lotto: \"3 if 4\" wheel for %s on %s\n%zu lines, £%zu a draw (£2 a line).\nGuarantee: whenever 4 of the six drawn numbers are among these 15, at least one line matches 3.\n\n",
                 o.next_night.c_str(), numbers_text(o.next15).c_str(), w.lines.size(), w.lines.size() * 2);
    std::fprintf(c, "line,n1,n2,n3,n4,n5,n6\n");
    for (size_t l = 0; l < w.lines.size(); l++) {
        std::fprintf(a, "Line %2zu:", l + 1); std::fprintf(c, "%zu", l + 1);
        for (int i = 0; i < POOL; i++) if (w.lines[l] >> i & 1) { std::fprintf(a, " %3d", i + 1); std::fprintf(c, ",%d", i + 1); }
        std::fprintf(a, "\n"); std::fprintf(c, "\n");
    }
    std::fclose(a); std::fclose(c);
}

// ---------------------------------------------------------------- the check of a finished run, and its summary
// Before a run is published: every number in the results finite, the wheel 15 numbers in 15 lines of six for a night
// after the last draw, its exports and the report carrying it. Returns what is wrong (nothing: ready).
inline std::vector<std::string> check_run(const std::vector<Round>& R, const Outcome& o, const std::string& results, const std::string& exports, const std::string& report) {
    std::vector<std::string> bad; if (const std::string b = bad_results(results); !b.empty()) bad.push_back(b);
    if (!(o.next_night > R.back().date)) bad.push_back("the wheel is for " + o.next_night + ", not after the last draw " + R.back().date);
    const Wheel w = wheel_of(o.next15);
    if (std::popcount(o.next15) != SET) bad.push_back("the wheel's numbers are " + mask_json(o.next15));
    if (std::popcount(o.next_trial) != SET) bad.push_back("the trial's numbers are " + mask_json(o.next_trial));
    if (w.lines.size() != LINES || !std::all_of(w.lines.begin(), w.lines.end(), [&](Mask l) { return std::popcount(l) == PICK && !(l & ~o.next15); })) bad.push_back("the wheel's lines are not 15 lines of six of its numbers");
    std::string app, page; std::vector<Mask> lines;
    for (auto& l : csv_numbers(exports + "/wheel.csv")) { Mask m = 0; for (int n : l) m |= Mask(1) << (n - 1); lines.push_back(m); }
    if (lines != w.lines) bad.push_back(exports + "/wheel.csv does not match the wheel");
    if (!read_file(exports + "/wheel_app.txt", app) || app.find(o.next_night) == std::string::npos) bad.push_back(exports + "/wheel_app.txt is not for the wheel's night");
    if (!read_file(report, page) || page.find(mask_json(o.next15)) == std::string::npos) bad.push_back(report + " does not carry the wheel");
    return bad;
}
// The night's summary (markdown): the draws after draw `since` and how the wheel chosen before them did, the next wheel,
// the backtest
inline void write_summary(FILE* f, const std::vector<Round>& R, const Outcome& o, int since) {
    const double p4 = fair_p4(); const Wheel w = wheel_of(o.next15);
    std::fprintf(f, "## UK Lotto: wheel for %s\n\n", o.next_night.c_str());
    bool any = false;
    for (size_t t = 0; t < R.size(); t++) {
        if (R[t].draw_no <= since) continue;
        if (!any) std::fprintf(f, "### New draws, and the wheel chosen before them\n\n| Draw | Date | Round | Machine | Set | Drawn, in order | Among the 15 | Best line | Prizes |\n|---|---|---|---|---|---|---|---|---|\n");
        any = true;
        int slot = 0; while (slot < int(t) && R[t - slot - 1].date == R[t].date) slot++;
        const Played* p = nullptr; for (auto& pl : o.played) if (pl.date == R[t].date && pl.slot == slot) p = &pl;
        std::string order; for (int k = 0; k < PICK; k++) order += (k ? ", " : "") + std::to_string(R[t].order[k] + 1);
        std::fprintf(f, "| %d | %s | %d | %s | %s | %s | ", R[t].draw_no, R[t].date.c_str(), slot + 1, R[t].machine.c_str(), R[t].ball_set.c_str(), order.c_str());
        if (p) std::fprintf(f, "%d | %d | £%d |\n", std::popcount(p->draw & p->set), p->best, p->money); else std::fprintf(f, "– | – | – |\n");
    }
    std::fprintf(f, any ? "\n" : "No new draws since the last run.\n\n");
    std::fprintf(f, "### The wheel for %s\n\n**%s**: %zu lines, £%zu a draw.\nThe 15 numbers the conditional variance encoding in an elliptic conformal geometry scores highest. Over the backtest's %d rounds: 4+ among them in %d, a 3+ line in %d, £%d in prizes.\n\n",
                 o.next_night.c_str(), numbers_text(o.next15).c_str(), w.lines.size(), 2 * w.lines.size(), o.wheel.rounds, o.wheel.hits4, o.wheel.line3, o.wheel.money);
    std::fprintf(f, "### Backtest, %d rounds from %s\n\n| Forecast | 4+ of 15 | p | Log score vs fair (nats) | Weight |\n|---|---|---|---|---|\n", o.rounds, o.first_night.c_str());
    for (int m = 0; m < MODELS; m++) {
        const Tally& T = o.t[m]; double s = 0; for (double d : T.diff) s += d;
        char wt[32] = "–"; if (m < PARTS) std::snprintf(wt, sizeof wt, "%.1f%%", 100 * o.alpha[m]);
        std::fprintf(f, "| %s | %.2f%% | %.3f | %+.2f | %s |\n", MODEL_NAMES[m], 100.0 * T.hits4 / T.rounds, binom_sf(T.rounds, T.hits4, p4), s, wt);
    }
    std::fprintf(f, "\nReport: https://svr-net.github.io/lotto/\n");
}
}  // namespace lotto
