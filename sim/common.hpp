// What every program shares, whatever the pool of balls: dates, files and CSV rows.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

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
inline std::string next_date(const std::string& d, const int (&days)[2]) {  // the next date after d on one of two weekdays
    long z = civil_days(d) + 1;
    for (; weekday(civil_date(z)) != days[0] && weekday(civil_date(z)) != days[1]; z++) {}
    return civil_date(z);
}
inline std::string six_months_before(const std::string& d) {  // the same day of the month, six months earlier
    int y = std::stoi(d.substr(0, 4)), m = std::stoi(d.substr(5, 2)) - 6;
    if (m < 1) { m += 12; y--; }
    char ym[64]; std::snprintf(ym, sizeof ym, "%04d-%02d", y, m);
    return ym + d.substr(7);
}

inline std::string directory_of(const std::string& path) { const size_t s = path.rfind('/'); return s == std::string::npos ? "." : path.substr(0, s); }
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
