// Brings a game's history up to date (sources.hpp).
//
//   fetch [--game lotto|euromillions] [--csv data/...]   append the nights missing from lottery.co.uk: the draw days after
//                                                  the CSV's last date (without the file, EuroMillions from its first
//                                                  draw), up to today (UTC); a night without a result yet ends the
//                                                  run; draw numbers follow on
//   fetch --check [--game ...] [--csv ...]         fetch the CSV's last night again and report whether it matches
//   fetch --merseyworld [--html saved.html] [--csv ...]   rewrite UK Lotto's CSV with the whole history from
//                                                  merseyworld (or from a saved copy of its page)
//
// UK Lotto's two sources agree on every set drawn but not always on the order the balls came out (see the README).
#include <ctime>
#include <stdexcept>

#include "common.hpp"
#include "sources.hpp"

struct Source {  // a game on lottery.co.uk: its name there, its CSV, and how a night's page becomes rows
    std::string name, csv; const Row& head; std::vector<Row> (*parse)(const std::string&, const std::string&); std::string (*next)(const std::string&);
};
static const Source LOTTO = {"lotto", "data/uk_lotto_full.csv", CSV_HEAD, parse_lottery_co_uk, [](const std::string& d) { return next_date(d, {3, 6}); }};
static const Source EUROMILLIONS = {"euromillions", "data/euromillions_full.csv", EURO_HEAD, parse_euromillions, next_euromillions};

static std::string page(const std::string& url, bool missing_ok) {
    int status; std::string body = http_get(url, status);
    if (status == 404 && missing_ok) return "";
    if (status != 200) throw std::runtime_error(url + ": HTTP " + std::to_string(status));
    return body;
}

int main(int argc, char** argv) {
    std::string game = "lotto", csv, html; bool check = false, mersey = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--check") check = true; else if (a == "--merseyworld") mersey = true;
        else if (a == "--game" && i + 1 < argc) game = argv[++i]; else if (a == "--csv" && i + 1 < argc) csv = argv[++i]; else if (a == "--html" && i + 1 < argc) html = argv[++i];
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (game != LOTTO.name && game != EUROMILLIONS.name) { std::fprintf(stderr, "unknown game %s\n", game.c_str()); return 2; }
    const Source& S = game == LOTTO.name ? LOTTO : EUROMILLIONS; if (csv.empty()) csv = S.csv;
    const auto night = [&](const std::string& date) { return S.parse(page(lottery_co_uk_url(S.name, date), true), date); };
    try {
        if (mersey) {
            std::string text;
            if (html.empty()) text = page(MERSEYWORLD_URL, false); else if (!read_file(html, text)) throw std::runtime_error("cannot read " + html);
            const auto rows = parse_merseyworld(text);
            if (rows.empty()) throw std::runtime_error("no draw rows found in the feed");
            std::ofstream out(csv); out << csv_line(CSV_HEAD) << "\n"; for (auto& r : rows) out << csv_line(r) << "\n";
            std::printf("wrote %zu rows (%s -> %s) to %s\n", rows.size(), rows.front()[1].c_str(), rows.back()[1].c_str(), csv.c_str());
            return 0;
        }
        if (&S == &EUROMILLIONS && !std::ifstream(csv)) { std::ofstream out(csv); out << csv_line(S.head) << "\n"; }
        const auto old = read_csv(csv);
        if (old.empty() || old[0] != S.head) throw std::runtime_error("unexpected header in " + csv);
        int last_no = old.size() > 1 ? std::stoi(old.back()[0]) : 0; const std::string last_date = old.size() > 1 ? old.back()[1] : BEFORE_EUROMILLIONS;
        if (check) {
            const auto got = night(last_date);
            std::vector<Row> want; for (size_t i = 1; i < old.size(); i++) if (old[i][1] == last_date) want.push_back(old[i]);
            for (size_t i = 0; i < std::min(got.size(), want.size()); i++) {
                Row g(got[i].begin() + 1, got[i].end()), w(want[i].begin() + 1, want[i].end());
                if (g == w) std::printf("match\n"); else std::printf("differs:\n  page %s\n  csv  %s\n", csv_line(g).c_str(), csv_line(w).c_str());
            }
            if (got.size() != want.size()) std::printf("the page has %zu rounds, the CSV %zu\n", got.size(), want.size());
            return 0;
        }
        char today[16]; const std::time_t now = std::time(nullptr); std::strftime(today, sizeof today, "%Y-%m-%d", std::gmtime(&now));
        std::ofstream out(csv, std::ios::app); int fresh = 0;
        for (std::string d = S.next(last_date); d <= today; d = S.next(d)) {
            auto rows = night(d);
            if (rows.empty()) { std::printf("%s: no result yet\n", d.c_str()); break; }
            last_no++;
            for (auto& r : rows) { r[0] = std::to_string(last_no); out << csv_line(r) << "\n"; std::printf("%s\n", csv_line(r).c_str()); fresh++; }
        }
        std::printf("appended %d rounds to %s\n", fresh, csv.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what()); return 1;
    }
}
