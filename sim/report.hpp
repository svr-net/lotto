// The report page and what the drivers check before a run is published, whatever the game.
#pragma once
#include <bit>
#include <cctype>
#include <cstdint>

#include "common.hpp"

inline std::string numbers_text(uint64_t m, const char* between = " ") {  // the numbers of a mask, ascending
    std::string s; for (; m; m &= m - 1) s += (s.empty() ? "" : between) + std::to_string(std::countr_zero(m) + 1);
    return s;
}
inline std::string mask_json(uint64_t m) { return "[" + numbers_text(m, ", ") + "]"; }

// The report: report_template.html, beside it, with both games' results, beside it too, in place of its /*DATA*/null
// (null for a game with none yet)
inline bool write_report(const std::string& report) {
    const std::string dir = directory_of(report), slot = "/*DATA*/null"; std::string tpl, data;
    if (!read_file(dir + "/report_template.html", tpl) || tpl.find(slot) == std::string::npos) return false;
    for (const char* game : {"assimilation", "euromillions"}) {
        std::string json; if (!read_file(dir + "/" + game + ".json", json)) json = "null";
        for (size_t p = 0; (p = json.find("</", p)) != std::string::npos; p += 3) json.replace(p, 2, "<\\/");  // never closes the page's script
        data += (data.empty() ? "{\"" : ", \"") + std::string(game) + "\": " + json;
    }
    tpl.replace(tpl.find(slot), slot.size(), data + "}");
    std::ofstream out(report, std::ios::binary); out << tpl;
    return bool(out);
}
// A results file that cannot be read, or holds a number that is not finite: what is wrong ("": nothing)
inline std::string bad_results(const std::string& path) {
    std::string text; if (!read_file(path, text)) return "cannot read " + path;
    bool quoted = false; std::string word;  // a bare word outside the strings that is not true, false, null or an exponent
    for (size_t i = 0; i <= text.size(); i++) {
        const char c = i < text.size() ? text[i] : ' ';
        if (quoted) { if (c == '\\') i++; else if (c == '"') quoted = false; continue; }
        if (std::isalpha(static_cast<unsigned char>(c))) { word += char(std::tolower(c)); continue; }
        if (word == "nan" || word == "inf") return path + " holds " + word;
        word.clear(); quoted = c == '"';
    }
    return "";
}
inline std::vector<std::vector<int>> csv_numbers(const std::string& path) {  // an export's lines: every number after its first column
    std::vector<std::vector<int>> out; std::string text; if (!read_file(path, text)) return out;
    std::stringstream ss(text); std::string line; std::getline(ss, line);
    while (std::getline(ss, line)) { std::stringstream ls(line); std::string cell; out.emplace_back(); std::getline(ls, cell, ','); while (std::getline(ls, cell, ',')) out.back().push_back(std::stoi(cell)); }
    return out;
}
inline FILE* create(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "w"); if (!f) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); std::exit(2); }
    return f;
}
// The end of a driver's run: 0 when nothing is wrong
inline int publishable(const std::vector<std::string>& bad) {
    if (bad.empty()) { std::printf("checked: ready to publish\n"); return 0; }
    std::fprintf(stderr, "not ready:\n"); for (auto& b : bad) std::fprintf(stderr, "  %s\n", b.c_str());
    return 1;
}
