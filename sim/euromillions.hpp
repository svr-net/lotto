// EuroMillions as a game of two pools: 5 main numbers of 50 and 2 Lucky Stars of 12. The engine studies each pool on its
// own (pool.hpp) and before every draw chooses 15 numbers and 4 stars; here they are played together as 12 lines of 5 + 2:
//   numbers   every one on 4 lines; no two lines share three, so the 12 lines hold 120 different threes, the most they
//             can, and when 4 of the five drawn are among the 15 some line holds 3 of them in 77% of cases (games.hpp)
//   stars     every pair of the 4 on two lines (l and l + 6, which share one number): whenever both stars drawn are among
//             the 4, two lines hold both
// Every scored draw is priced with what each UK winner of a tier won that night (data/euromillions_full.csv), not with an
// average. A prize is shared among its winners, so the play leans away from the balls other players hold most, learned from
// the prizes themselves (crowd.synaptic). The play's record, its results, exports, check and summary of the night.
#pragma once
#include <cmath>
#include <map>

#include "crowd.h"  // crowd.synaptic, built (README.md)
#include "games.hpp"
#include "pool.hpp"
#include "report.hpp"
#include "sources.hpp"

namespace euromillions {
constexpr double PRICE = 2.5;  // a line, in the UK since 24 September 2016

struct Line { uint64_t numbers, stars; };
inline std::vector<Line> lines_of(uint64_t numbers, uint64_t stars) {
    const auto n = euro_main::lines_of(numbers), s = euro_stars::lines_of(stars); std::vector<Line> out;
    for (size_t l = 0; l < n.size(); l++) out.push_back({n[l], s[l % s.size()]});
    return out;
}

struct Draw { int no; std::string date, machine, ball_set; uint64_t numbers = 0, stars = 0; std::string order{}; double prize[6][3] = {}; };  // prize[m][s]: pounds a line with m numbers and s stars won
inline std::vector<Draw> load_draws(const std::string& csv) {
    const auto rows = read_csv(csv); const Row& h = rows[0]; std::vector<Draw> out;
    const int c_n = column(h, "n1"), c_s = column(h, "s1"), c_d = column(h, "d1"), c_e = column(h, "e1"), c_m = column(h, "machine"), c_b = column(h, "ball_set");
    int c_p[std::size(TIERS)]; for (size_t t = 0; t < std::size(TIERS); t++) c_p[t] = column(h, tier_column(TIERS[t]));
    for (size_t i = 1; i < rows.size(); i++) {
        const Row& r = rows[i]; Draw d{std::stoi(r[0]), r[1], r[c_m], r[c_b]};
        for (int k = 0; k < 5; k++) { d.numbers |= uint64_t(1) << (std::stoi(r[c_n + k]) - 1); d.order += (k ? ", " : "") + r[c_d + k]; }
        for (int k = 0; k < 2; k++) { d.stars |= uint64_t(1) << (std::stoi(r[c_s + k]) - 1); d.order += (k ? ", ★" : " ★") + r[c_e + k]; }
        for (size_t t = 0; t < std::size(TIERS); t++) d.prize[TIERS[t][0]][TIERS[t][1]] = std::stod(r[c_p[t]]);
        out.push_back(d);
    }
    return out;
}

struct Crowds { Crowd numbers, stars; };
inline Crowds crowds(const std::vector<Draw>& draws) {  // crowd.synaptic over every draw, by the tiers below 5 numbers
    std::vector<int64_t> tiers, drawn; std::vector<double> prizes;
    for (auto& [m, s] : TIERS) if (m < 5) tiers.insert(tiers.end(), {m, s});
    for (auto& d : draws) {
        for (uint64_t x : {d.numbers, d.stars << euro_main::POOL}) for (; x; x &= x - 1) drawn.push_back(std::countr_zero(x));
        for (size_t k = 0; k < tiers.size(); k += 2) prizes.push_back(d.prize[tiers[k]][tiers[k + 1]]);
    }
    constexpr size_t ALL = euro_main::POOL + euro_stars::POOL;
    const size_t n = crowd(tiers.data(), tiers.size(), drawn.data(), drawn.size(), prizes.data(), prizes.size());
    if (synaptic_error() || n != (draws.size() + 1) * ALL) { std::fprintf(stderr, "crowd.synaptic: %s\n", synaptic_error() ? synaptic_error() : "not a crowd for every draw"); std::exit(2); }
    Crowds c; const double* v = static_cast<const double*>(synaptic_result());
    for (size_t t = 0; t <= draws.size(); t++, v += ALL) { const std::string date = t < draws.size() ? draws[t].date : ""; c.numbers[date].assign(v, v + euro_main::POOL); c.stars[date].assign(v + euro_main::POOL, v + ALL); }
    return c;
}

struct Played {  // one draw as the play chosen before it did
    const Draw* draw; uint64_t numbers, stars; int in = 0, stars_in = 0, best = 0, paid = 0, best_line[2] = {}; double prizes = 0;  // best: most numbers on a line; paid: lines that won; best_line: the numbers and stars of the line that won most
};
inline Played played(const Draw& d, uint64_t numbers, uint64_t stars) {
    Played p{&d, numbers, stars}; double top = -1;
    p.in = std::popcount(d.numbers & numbers); p.stars_in = std::popcount(d.stars & stars);
    for (const Line& l : lines_of(numbers, stars)) {
        const int m = std::popcount(d.numbers & l.numbers), s = std::popcount(d.stars & l.stars); const double won = d.prize[m][s];
        p.best = std::max(p.best, m); p.paid += won > 0; p.prizes += won;
        if (won + (m + 0.1 * s) * 1e-6 > top) { top = won + (m + 0.1 * s) * 1e-6; p.best_line[0] = m; p.best_line[1] = s; }
    }
    return p;
}
struct Totals {
    int rounds = 0, caught = 0, hits4 = 0, line3 = 0, caught_stars = 0, stars2 = 0, paid = 0; double prizes = 0;  // paid: draws in which some line won
    void add(const Played& p) { rounds++; caught += p.in; hits4 += p.in >= 4; line3 += p.best >= 3; caught_stars += p.stars_in; stars2 += p.stars_in == 2; paid += p.paid > 0; prizes += p.prizes; }
    void write(FILE* f, size_t lines) const {
        std::fprintf(f, "\"rounds\": %d, \"caught\": %d, \"hits4\": %d, \"line3\": %d, \"caught_stars\": %d, \"stars2\": %d, \"paid\": %d, \"prizes\": %.2f, \"cost\": %.2f",
                     rounds, caught, hits4, line3, caught_stars, stars2, paid, prizes, rounds * lines * PRICE);
    }
};

// The play: the two pools studied beside their crowds and joined on the draws both scored, and the next draw's lines
struct Play {
    std::vector<Draw> draws; Crowds crowd; PoolStudy numbers, stars; std::vector<Played> record; Totals total; std::map<std::string, Totals> years; std::vector<Line> next;
    explicit Play(const Config& C) : draws(load_draws(C.csv)), crowd(crowds(draws)), numbers(euro_main::study_pool(C, crowd.numbers)), stars(euro_stars::study_pool(C, crowd.stars)), next(lines_of(numbers.next, stars.next)) {
        std::map<std::string, uint64_t> star_set; for (auto& r : stars.played) star_set[r.date] = r.set;
        std::map<std::string, const Draw*> on; for (auto& d : draws) on[d.date] = &d;
        for (auto& r : numbers.played) if (auto it = star_set.find(r.date); it != star_set.end()) {
            record.push_back(played(*on.at(r.date), r.set, it->second)); total.add(record.back()); years[r.date.substr(0, 4)].add(record.back());
        }
    }
    Play(const Play&) = delete;  // the record points into the draws
};

inline void write_results(FILE* f, const Play& P) {
    std::fprintf(f, "{\n\"price\": %.2f, \"last_draw\": \"%s\", \"draws_total\": %zu,\n\"wheel\": {", PRICE, P.draws.back().date.c_str(), P.draws.size());
    P.total.write(f, P.next.size());
    std::fprintf(f, "},\n\"years\": {");
    const char* sep = "\n"; for (auto& [y, t] : P.years) { std::fprintf(f, "%s \"%s\": {", sep, y.c_str()); t.write(f, P.next.size()); std::fprintf(f, "}"); sep = ",\n"; }
    const std::string from = six_months_before(P.draws.back().date);
    std::fprintf(f, "},\n\"recent\": {\"from\": \"%s\", \"rounds\": [", from.c_str()); sep = "\n";
    for (auto& p : P.record) if (p.draw->date >= from) {
        std::fprintf(f, "%s {\"date\": \"%s\", \"machine\": \"%s\", \"ball_set\": \"%s\", \"draw\": %s, \"drawn_stars\": %s, \"numbers\": %s, \"stars\": %s, \"in\": %d, \"stars_in\": %d, \"best\": %d, \"best_line\": [%d, %d], \"paid\": %d, \"prizes\": %.2f}",
                     sep, p.draw->date.c_str(), p.draw->machine.c_str(), p.draw->ball_set.c_str(), mask_json(p.draw->numbers).c_str(), mask_json(p.draw->stars).c_str(),
                     mask_json(p.numbers).c_str(), mask_json(p.stars).c_str(), p.in, p.stars_in, p.best, p.best_line[0], p.best_line[1], p.paid, p.prizes);
        sep = ",\n";
    }
    std::fprintf(f, "]},\n\"next\": {\"night\": \"%s\", \"numbers\": %s, \"stars\": %s, \"lines\": [", P.numbers.next_night.c_str(), mask_json(P.numbers.next).c_str(), mask_json(P.stars.next).c_str());
    sep = ""; for (auto& l : P.next) { std::fprintf(f, "%s{\"numbers\": %s, \"stars\": %s}", sep, mask_json(l.numbers).c_str(), mask_json(l.stars).c_str()); sep = ", "; }
    auto write_crowd = [&](const std::vector<double>& c) {  // how much more often than an average ball each is played: 0.1 is a tenth more
        double mean = 0; for (double x : c) mean += x / c.size();
        for (size_t i = 0; i < c.size(); i++) std::fprintf(f, "%s%.4f", i ? ", " : "", std::exp(c[i] - mean) - 1);
    };
    std::fprintf(f, "]},\n\"crowd\": {\"numbers\": ["); write_crowd(P.crowd.numbers.at(""));
    std::fprintf(f, "], \"stars\": ["); write_crowd(P.crowd.stars.at(""));
    std::fprintf(f, "]},\n\"trial\": ");  // the Lucky Stars'
    write_trial(f, euro_stars::TRIAL_FROM, P.stars.next, P.stars.next_trial, P.stars.played, [](auto&) {});
    std::fprintf(f, ",\n\"main\": %s,\n\"lucky_stars\": %s}\n", P.numbers.results.c_str(), P.stars.results.c_str());
}
inline void write_exports(const std::string& dir, const Play& P) {  // the lines for entering in the app, and as CSV
    FILE *a = create(dir + "/euromillions_app.txt"), *c = create(dir + "/euromillions.csv");
    std::fprintf(a, "EuroMillions: play for %s on %s and Lucky Stars %s\n%zu lines, £%.2f a draw (£%.2f a line).\n"
                    "Every number is on 4 lines and no three are together on two; whenever both stars are among the 4, two lines hold both.\n\n",
                 P.numbers.next_night.c_str(), numbers_text(P.numbers.next).c_str(), numbers_text(P.stars.next).c_str(), P.next.size(), P.next.size() * PRICE, PRICE);
    std::fprintf(c, "line,n1,n2,n3,n4,n5,s1,s2\n");
    for (size_t l = 0; l < P.next.size(); l++) {
        std::fprintf(a, "Line %2zu:", l + 1);
        for (uint64_t m = P.next[l].numbers; m; m &= m - 1) std::fprintf(a, " %3d", std::countr_zero(m) + 1);
        std::fprintf(a, "   stars"); for (uint64_t m = P.next[l].stars; m; m &= m - 1) std::fprintf(a, " %3d", std::countr_zero(m) + 1);
        std::fprintf(a, "\n"); std::fprintf(c, "%zu,%s,%s\n", l + 1, numbers_text(P.next[l].numbers, ",").c_str(), numbers_text(P.next[l].stars, ",").c_str());
    }
    std::fclose(a); std::fclose(c);
}
inline void print_play(const Play& P) {
    const Totals& t = P.total;
    std::printf("play, %d draws from %s: numbers among the 15 %d, 4+ in %d, a line with 3+ in %d; stars among the 4 %d, both in %d; some line won in %d; prizes £%.2f for £%.2f\n",
                t.rounds, P.record.empty() ? "-" : P.record.front().draw->date.c_str(), t.caught, t.hits4, t.line3, t.caught_stars, t.stars2, t.paid, t.prizes, t.rounds * P.next.size() * PRICE);
    std::printf("  play for %s: %s, stars %s\n", P.numbers.next_night.c_str(), numbers_text(P.numbers.next).c_str(), numbers_text(P.stars.next).c_str());
}

// Before a run is published: what is wrong with it (nothing: ready)
inline std::vector<std::string> check_run(const Play& P, const std::string& results, const std::string& exports, const std::string& report) {
    std::vector<std::string> bad; if (const std::string b = bad_results(results); !b.empty()) bad.push_back(b);
    const std::string& night = P.numbers.next_night;
    if (!(night > P.draws.back().date) || night != P.stars.next_night) bad.push_back("the play is for " + night + " (its stars " + P.stars.next_night + ") after the draw of " + P.draws.back().date);
    if (std::popcount(P.numbers.next) != euro_main::SET || std::popcount(P.stars.next) != euro_stars::SET) bad.push_back("the play is on " + mask_json(P.numbers.next) + " and stars " + mask_json(P.stars.next));
    if (std::popcount(P.stars.next_trial) != euro_stars::SET) bad.push_back("the trial's stars are " + mask_json(P.stars.next_trial));
    if (P.next.size() != euro_main::LINES) bad.push_back("the play has " + std::to_string(P.next.size()) + " lines");
    for (auto& l : P.next) if (std::popcount(l.numbers) != 5 || std::popcount(l.stars) != 2 || l.numbers & ~P.numbers.next || l.stars & ~P.stars.next) bad.push_back("a line is " + mask_json(l.numbers) + " + " + mask_json(l.stars));
    if (P.record.size() != P.numbers.played.size() || P.record.size() != P.stars.played.size()) bad.push_back("the pools scored different draws");
    std::vector<std::vector<int>> want; for (auto& l : P.next) { want.emplace_back(); for (uint64_t x : {l.numbers, l.stars}) for (; x; x &= x - 1) want.back().push_back(std::countr_zero(x) + 1); }
    if (csv_numbers(exports + "/euromillions.csv") != want) bad.push_back(exports + "/euromillions.csv does not match the play");
    std::string app, page;
    if (!read_file(exports + "/euromillions_app.txt", app) || app.find(night) == std::string::npos) bad.push_back(exports + "/euromillions_app.txt is not for the play's night");
    if (!read_file(report, page) || page.find("\"numbers\": " + mask_json(P.numbers.next) + ", \"stars\": " + mask_json(P.stars.next)) == std::string::npos) bad.push_back(report + " does not carry the play");
    return bad;
}
// The night's summary (markdown): the draws after draw `since` and how the play chosen before them did, the next play,
// the record by year
inline void write_summary(FILE* f, const Play& P, int since) {
    std::fprintf(f, "## EuroMillions: play for %s\n\n", P.numbers.next_night.c_str()); bool any = false;
    for (auto& p : P.record) if (p.draw->no > since) {
        if (!any) std::fprintf(f, "### New draws, and the play chosen before them\n\n| Draw | Date | Machine | Set | Drawn, in order | Among the 15 | Stars among the 4 | Best line | Prizes |\n|---|---|---|---|---|---|---|---|---|\n");
        any = true;
        std::fprintf(f, "| %d | %s | %s | %s | %s | %d | %d | %d + %d | £%.2f |\n", p.draw->no, p.draw->date.c_str(), p.draw->machine.c_str(), p.draw->ball_set.c_str(), p.draw->order.c_str(), p.in, p.stars_in, p.best_line[0], p.best_line[1], p.prizes);
    }
    std::fprintf(f, any ? "\n" : "No new draws since the last run.\n\n");
    std::fprintf(f, "### The play for %s\n\n**%s**, stars **%s**: %zu lines, £%.2f a draw.\n\n| Year | Draws | 4+ of 15 | 3+ line | Both stars | Prizes | Cost |\n|---|---|---|---|---|---|---|\n", P.numbers.next_night.c_str(),
                 numbers_text(P.numbers.next).c_str(), numbers_text(P.stars.next).c_str(), P.next.size(), P.next.size() * PRICE);
    auto row = [&](const std::string& y, const Totals& t) { std::fprintf(f, "| %s | %d | %d | %d | %d | £%.2f | £%.2f |\n", y.c_str(), t.rounds, t.hits4, t.line3, t.stars2, t.prizes, t.rounds * P.next.size() * PRICE); };
    for (auto& [y, t] : P.years) row(y, t);
    row("All", P.total);
    std::fprintf(f, "\nReport: https://svr-net.github.io/lotto/#euromillions\n");
}
}  // namespace euromillions
