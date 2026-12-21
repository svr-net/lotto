// Reading the draws: the CSV helpers, and the 59-ball era's rounds with the order the balls came out, the machine
// and the ball set.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "kernel.hpp"

using Order = std::array<uint8_t, PICK>;  // the six numbers (0-based) in the order the machine drew them
struct Round { std::string date; Mask draw; Order order{}; std::string machine, ball_set; int draw_no = 0, bonus = -1; };  // bonus 0-based

// Dates: days since 1970-01-01 of a YYYY-MM-DD date and back (the proleptic Gregorian calendar), and its weekday
inline long civil_days(const std::string& d) {
    int y = std::stoi(d.substr(0, 4)), m = std::stoi(d.substr(5, 2)), day = std::stoi(d.substr(8, 2));
    y -= m <= 2; const int era = (y >= 0 ? y : y - 399) / 400, yoe = y - era * 400, doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + day - 1;
    return era * 146097L + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468;
}
inline std::string civil_date(long z) {
    z += 719468; const long era = (z >= 0 ? z : z - 146096) / 146097, doe = z - era * 146097, yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const long doy = doe - (365 * yoe + yoe / 4 - yoe / 100), mp = (5 * doy + 2) / 153, d = doy - (153 * mp + 2) / 5 + 1, m = mp < 10 ? mp + 3 : mp - 9, y = yoe + era * 400 + (m <= 2);
    char buf[64]; std::snprintf(buf, sizeof buf, "%04ld-%02ld-%02ld", y, m, d);
    return buf;
}
inline int weekday(const std::string& d) { return int(((civil_days(d) + 4) % 7 + 7) % 7); }  // 0 = Sunday
inline std::string next_draw_date(const std::string& d) {  // the next Wednesday or Saturday
    long z = civil_days(d);
    do z++; while ((z + 4) % 7 != 3 && (z + 4) % 7 != 6);
    return civil_date(z);
}

inline bool read_file(const std::string& path, std::string& text) {
    std::ifstream in(path, std::ios::binary); if (!in) return false;
    std::stringstream ss; ss << in.rdbuf(); text = ss.str(); return true;
}
inline std::vector<std::vector<std::string>> read_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); std::exit(2); }
    std::vector<std::vector<std::string>> rows; std::string line, cell;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();  // the older rows end in CRLF
        std::stringstream ss(line); rows.emplace_back();
        while (std::getline(ss, cell, ',')) rows.back().push_back(cell);
    }
    return rows;
}
inline int column(const std::vector<std::string>& head, const std::string& name) {
    auto it = std::find(head.begin(), head.end(), name);
    if (it == head.end()) { std::fprintf(stderr, "no column %s\n", name.c_str()); std::exit(2); }
    return int(it - head.begin());
}
inline Mask numbers_mask(const std::vector<std::string>& row, int first) {
    Mask m = 0;
    for (int i = 0; i < PICK; i++) m |= Mask(1) << (std::stoi(row[first + i]) - 1);
    return m;
}
inline std::vector<Round> load_rounds(const std::string& csv) {  // the 59-ball era, from draw 2066, in draw order
    auto rows = read_csv(csv);
    const auto& h = rows[0];
    int c_date = column(h, "date"), c_n1 = column(h, "n1"), c_draw = column(h, "draw_no"), c_d1 = column(h, "d1");
    int c_mach = column(h, "machine"), c_set = column(h, "ball_set"), c_bonus = column(h, "bonus");
    auto trim = [](std::string x) { while (!x.empty() && (x.back() == ' ' || x.back() == '\r')) x.pop_back(); while (!x.empty() && x[0] == ' ') x.erase(0, 1); return x; };
    std::vector<Round> rounds;
    for (size_t i = 1; i < rows.size(); i++) {
        auto& r = rows[i];
        if (r.size() <= size_t(std::max({c_n1 + 5, c_d1 + 5, c_mach, c_set, c_bonus})) || std::stoi(r[c_draw]) < 2066) continue;
        Round x{r[c_date], numbers_mask(r, c_n1), {}, trim(r[c_mach]), trim(r[c_set]), std::stoi(r[c_draw]), std::stoi(r[c_bonus]) - 1};
        for (int k = 0; k < PICK; k++) x.order[k] = uint8_t(std::stoi(r[c_d1 + k]) - 1);
        rounds.push_back(x);
    }
    return rounds;
}
