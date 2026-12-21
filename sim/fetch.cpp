// Brings data/uk_lotto_full.csv up to date (sources.hpp).
//
//   fetch [--csv data/uk_lotto_full.csv]           append the nights missing from lottery.co.uk: the Wednesdays and
//                                                  Saturdays after the CSV's last date, up to today (UTC); a night
//                                                  without a result yet ends the run; draw numbers follow on
//   fetch --check [--csv ...]                      fetch the CSV's last night again and report whether it matches
//   fetch --merseyworld [--html saved.html] [--csv ...]   rewrite the CSV with the whole history from merseyworld
//                                                  (or from a saved copy of its page)
//
// The two sources agree on every set drawn but not always on the order the balls came out (see the README).
#include <ctime>
#include <fstream>
#include <stdexcept>

#include "data.hpp"
#include "sources.hpp"

static std::string page(const std::string& url, bool missing_ok) {
    int status; std::string body = http_get(url, status);
    if (status == 404 && missing_ok) return "";
    if (status != 200) throw std::runtime_error(url + ": HTTP " + std::to_string(status));
    return body;
}

int main(int argc, char** argv) {
    std::string csv = "data/uk_lotto_full.csv", html; bool check = false, mersey = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--check") check = true; else if (a == "--merseyworld") mersey = true;
        else if (a == "--csv" && i + 1 < argc) csv = argv[++i]; else if (a == "--html" && i + 1 < argc) html = argv[++i];
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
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
        const auto old = read_csv(csv);
        if (old.empty() || old[0] != CSV_HEAD) throw std::runtime_error("unexpected header in " + csv);
        int last_no = std::stoi(old.back()[0]); const std::string last_date = old.back()[1];
        if (check) {
            const auto got = parse_lottery_co_uk(page(lottery_co_uk_url(last_date), true), last_date);
            std::vector<Row> want; for (size_t i = 1; i < old.size(); i++) if (old[i][1] == last_date) want.push_back(old[i]);
            for (size_t i = 0; i < std::min(got.size(), want.size()); i++) {
                Row g(got[i].begin() + 1, got[i].end()), w(want[i].begin() + 1, want[i].end());
                if (g == w) std::printf("match\n"); else std::printf("differs:\n  page %s\n  csv  %s\n", csv_line(g).c_str(), csv_line(w).c_str());
            }
            if (got.size() != want.size()) std::printf("the page has %zu rounds, the CSV %zu\n", got.size(), want.size());
            return 0;
        }
        char today[16]; const std::time_t now = std::time(nullptr); std::strftime(today, sizeof today, "%Y-%m-%d", std::gmtime(&now));
        std::vector<Row> fresh;
        for (std::string d = next_draw_date(last_date); d <= today; d = next_draw_date(d)) {
            auto rows = parse_lottery_co_uk(page(lottery_co_uk_url(d), true), d);
            if (rows.empty()) { std::printf("%s: no result yet\n", d.c_str()); break; }
            last_no++;
            std::printf("%s: draw %d", d.c_str(), last_no);
            for (auto& r : rows) {
                r[0] = std::to_string(last_no); fresh.push_back(r);
                std::printf("; round %s %s set %s: %s %s %s %s %s %s", r[2].c_str(), r[12].c_str(), r[13].c_str(), r[14].c_str(), r[15].c_str(), r[16].c_str(), r[17].c_str(), r[18].c_str(), r[19].c_str());
            }
            std::printf("\n");
        }
        if (!fresh.empty()) { std::ofstream out(csv, std::ios::app); for (auto& r : fresh) out << csv_line(r) << "\n"; }
        std::printf("appended %zu rounds to %s\n", fresh.size(), csv.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what()); return 1;
    }
}
