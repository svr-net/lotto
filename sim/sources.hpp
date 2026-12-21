// Where the draws come from: the pages of lottery.co.uk and lottery.merseyworld.com, read into rows of
// data/uk_lotto_full.csv. Pages are fetched with curl; reading them is plain string search.
//
// A row: draw_no, date, round, n1..n6 (sorted), bonus, jackpot, wins, machine, ball_set, d1..d6 (in the order drawn).
#pragma once
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <string>
#include <vector>

using Row = std::vector<std::string>;
inline const Row CSV_HEAD = {"draw_no", "date", "round", "n1", "n2", "n3", "n4", "n5", "n6", "bonus", "jackpot", "wins", "machine", "ball_set", "d1", "d2", "d3", "d4", "d5", "d6"};

inline std::string trim(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    size_t a = 0; while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) a++;
    return s.substr(a);
}
inline bool all_digits(const std::string& s) { return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)); }); }
// The row of one round: its six in the order drawn, the bonus and the rest as given
inline Row round_row(const std::string& draw_no, const std::string& date, int round, std::vector<int> order, int bonus, const std::string& jackpot,
                     const std::string& wins, const std::string& machine, const std::string& ball_set) {
    Row r = {draw_no, date, std::to_string(round)};
    std::vector<int> sorted = order; std::sort(sorted.begin(), sorted.end());
    for (int x : sorted) r.push_back(std::to_string(x));
    r.insert(r.end(), {std::to_string(bonus), jackpot, wins, machine, ball_set});
    for (int x : order) r.push_back(std::to_string(x));
    return r;
}
inline std::string csv_line(const Row& r) { std::string s; for (size_t i = 0; i < r.size(); i++) s += (i ? "," : "") + r[i]; return s; }

// GET a page with curl; status: the HTTP status, 0 if curl could not fetch it at all
inline std::string http_get(const std::string& url, int& status) {
    const std::string cmd = "curl -sSL --max-time 120 -A 'Mozilla/5.0' -w '\\n%{http_code}' '" + url + "'";
    std::string out; char buf[1 << 14]; status = 0;
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return out;
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, p)) > 0;) out.append(buf, n);
    const int rc = pclose(p);
    const size_t nl = out.rfind('\n');
    if (rc == 0 && nl != std::string::npos && all_digits(trim(out.substr(nl + 1)))) { status = std::stoi(out.substr(nl + 1)); out.resize(nl); }
    return out;
}

// ---------------------------------------------------------------- lottery.co.uk: one page per draw night
// https://www.lottery.co.uk/lotto/results-DD-MM-YYYY gives, per round, the six balls in the order drawn, the bonus, the
// machine and the ball set, and the night's Match 6 prize and winners.
inline std::string lottery_co_uk_url(const std::string& date) { return "https://www.lottery.co.uk/lotto/results-" + date.substr(8, 2) + "-" + date.substr(5, 2) + "-" + date.substr(0, 4); }
// every number in an element whose class holds the token (not followed by a digit): <span class="... token ...">12<
inline std::vector<int> numbers_after(const std::string& html, const std::string& token) {
    std::vector<int> out;
    for (size_t p = html.find(token); p != std::string::npos; p = html.find(token, p + 1)) {
        const size_t e = p + token.size();
        if (e < html.size() && std::isdigit(static_cast<unsigned char>(html[e]))) continue;
        const size_t q = html.find('"', e);
        if (q == std::string::npos || q + 1 >= html.size() || html[q + 1] != '>') continue;
        size_t d = q + 2; std::string num; while (d < html.size() && std::isdigit(static_cast<unsigned char>(html[d]))) num += html[d++];
        if (!num.empty() && d < html.size() && html[d] == '<') out.push_back(std::stoi(num));
    }
    return out;
}
// "<strong>Label:</strong> Round 1: X & Round 2: Y</td>" -> {X, Y}, by round
inline std::vector<std::pair<int, std::string>> per_round(const std::string& html, const std::string& label) {
    std::vector<std::pair<int, std::string>> out;
    const std::string open = "<strong>" + label + ":</strong>";
    const size_t a = html.find(open); if (a == std::string::npos) return out;
    const size_t b = html.find("</td>", a); if (b == std::string::npos) return out;
    std::string s = html.substr(a + open.size(), b - a - open.size());
    for (auto [from, to] : {std::pair<std::string, std::string>{"&amp;", "&"}, {"&nbsp;", " "}, {"&#39;", "'"}, {"&quot;", "\""}})
        for (size_t p; (p = s.find(from)) != std::string::npos;) s.replace(p, from.size(), to);
    for (size_t p = s.find("Round "); p != std::string::npos; p = s.find("Round ", p + 1)) {
        size_t d = p + 6; if (d + 1 >= s.size() || !std::isdigit(static_cast<unsigned char>(s[d])) || s[d + 1] != ':') continue;
        size_t e = d + 2; while (e < s.size() && s[e] != '&' && s[e] != '<') e++;
        out.push_back({s[d] - '0', trim(s.substr(d + 2, e - d - 2))});
    }
    return out;
}
// The night's rows (draw_no left empty), or none when the page has no result yet; throws on a page it cannot read
inline std::vector<Row> parse_lottery_co_uk(const std::string& html, const std::string& date) {
    const size_t a = html.find("id=\"ballsDrawn\""); if (a == std::string::npos) return {};
    const size_t b = html.find("</td>", a); const std::string drawn = html.substr(a, b == std::string::npos ? std::string::npos : b - a);
    auto sets = per_round(html, "Ball Set Used"), machines = per_round(html, "Ball Machine Used");
    std::vector<std::string> cells;  // the Match 6 row: prize, round 1 winners, round 2 winners, total winners, fund
    if (size_t m = html.find("<strong>Match 6</strong></td>"); m != std::string::npos) {
        const size_t end = html.find("</tr>", m);
        for (size_t p = html.find("<td", m + 10); p != std::string::npos && p < end; p = html.find("<td", p + 1)) {
            const size_t s = html.find('>', p), e = html.find("</td>", p); if (s == std::string::npos || e == std::string::npos) break;
            std::string c, in = html.substr(s + 1, e - s - 1); bool tag = false;
            for (size_t i = 0; i < in.size(); i++) {
                if (in[i] == '<') tag = true; else if (in[i] == '>') tag = false;
                else if (!tag && in.compare(i, 7, "&pound;") == 0) i += 6;
                else if (!tag && in[i] != ',' && !std::isspace(static_cast<unsigned char>(in[i]))) c += in[i];
            }
            cells.push_back(c);
        }
    }
    auto digits = [](const std::string& c) { std::string d; for (char x : c.substr(0, c.find('.'))) if (std::isdigit(static_cast<unsigned char>(x))) d += x; return d; };  // "Rollover0" -> "0"
    const std::string jackpot = cells.empty() ? "" : digits(cells[0]), wins = cells.size() >= 4 ? digits(cells[3]) : "";
    std::sort(machines.begin(), machines.end());
    std::vector<Row> rows;
    for (auto& [rnd, machine] : machines) {
        const auto order = numbers_after(drawn, "lotto-ball-round-" + std::to_string(rnd)), bonus = numbers_after(drawn, "lotto-bonus-ball-round-" + std::to_string(rnd));
        std::vector<int> u = order; std::sort(u.begin(), u.end());
        if (order.size() != 6 || std::adjacent_find(u.begin(), u.end()) != u.end() || u.front() < 1 || u.back() > 59 || bonus.size() != 1)
            throw std::runtime_error(date + ": round " + std::to_string(rnd) + ": bad balls");
        std::string set; for (auto& [r, s] : sets) if (r == rnd) set = s;
        if (!set.empty() && set[0] == 'L') set.erase(0, 1);  // the CSV writes set "L1" as 1
        rows.push_back(round_row("", date, rnd, order, bonus[0], jackpot, wins, machine, set));
    }
    return rows;
}

// ---------------------------------------------------------------- lottery.merseyworld.com: the whole history
// Its "CSV" export is an HTML page wrapping a <PRE> block of rows, newest first, one per round, balls in the order drawn:
//     No., Day,DD,MMM,YYYY, N1,N2,N3,N4,N5,N6,BN,   Jackpot, Wins,   Machine  ,Set
// Rounds of the same draw number get round 1, 2 in the order listed. Returns the rows in draw order.
inline const char* MERSEYWORLD_URL = "http://lottery.merseyworld.com/cgi-bin/lottery?days=2&Machine=Z&Ballset=0&order=0&show=1&year=0&display=CSV";
inline std::vector<Row> parse_merseyworld(const std::string& text) {
    static const char* MONTHS[12] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    std::vector<Row> rows; std::vector<int> nos;
    for (size_t a = 0; a < text.size();) {
        size_t b = text.find('\n', a); if (b == std::string::npos) b = text.size();
        std::vector<std::string> f; std::string line = text.substr(a, b - a); a = b + 1;
        for (size_t p = 0;; ) { const size_t c = line.find(',', p); f.push_back(trim(line.substr(p, c == std::string::npos ? std::string::npos : c - p))); if (c == std::string::npos) break; p = c + 1; }
        if (f.size() != 16 || !all_digits(f[0]) || f[1].empty() || !std::all_of(f[1].begin(), f[1].end(), [](char c) { return std::isalpha(static_cast<unsigned char>(c)); }) || !all_digits(f[2]) || f[4].size() != 4 || !all_digits(f[4])) continue;
        int mon = 0; while (mon < 12 && f[3] != MONTHS[mon]) mon++;
        if (mon == 12 || !std::all_of(f.begin() + 5, f.begin() + 14, all_digits) || f[15].find(' ') != std::string::npos) continue;
        char date[16]; std::snprintf(date, sizeof date, "%s-%02d-%02d", f[4].c_str(), mon + 1, std::stoi(f[2]));
        std::vector<int> order; for (int k = 5; k < 11; k++) order.push_back(std::stoi(f[k]));
        const int no = std::stoi(f[0]), round = 1 + int(std::count(nos.begin(), nos.end(), no));
        nos.push_back(no);
        rows.push_back(round_row(f[0], date, round, order, std::stoi(f[11]), std::to_string(std::stoll(f[12])), std::to_string(std::stoll(f[13])), f[14], f[15]));
    }
    std::stable_sort(rows.begin(), rows.end(), [](const Row& x, const Row& y) { return std::stoi(x[0]) != std::stoi(y[0]) ? std::stoi(x[0]) < std::stoi(y[0]) : std::stoi(x[2]) < std::stoi(y[2]); });
    return rows;
}
