// A pool's rounds read from its game's CSV (games.hpp says where): the numbers and the order they came out in, the
// machine, the ball set and the round's other balls.
#pragma once
#include "common.hpp"
#include "kernel.hpp"

namespace GAME {
using Order = std::array<uint8_t, PICK>;  // the numbers (0-based) in the order the machine drew them
struct Round { std::string date; Mask draw; Order order{}; std::string machine, ball_set; int draw_no = 0; Mask other = 0; };  // other: the round's balls outside the pool, as numbers of it

inline std::string next_draw_date(const std::string& d) { return next_date(d, DAYS); }

inline std::vector<Round> load_rounds(const std::string& csv) {  // from the pool's first draw at these sizes, in draw order
    auto rows = read_csv(csv);
    const auto& h = rows[0];
    const int c_date = column(h, "date"), c_draw = column(h, "draw_no"), c_mach = column(h, "machine"), c_set = column(h, "ball_set");
    const int c_n = column(h, NUMBERS), c_d = column(h, ORDER), c_o = column(h, OTHER);
    auto trim = [](std::string x) { while (!x.empty() && (x.back() == ' ' || x.back() == '\r')) x.pop_back(); while (!x.empty() && x[0] == ' ') x.erase(0, 1); return x; };
    std::vector<Round> rounds;
    for (size_t i = 1; i < rows.size(); i++) {
        auto& r = rows[i];
        if (r.size() <= size_t(std::max({c_n + PICK - 1, c_d + PICK - 1, c_o + OTHERS - 1, c_mach, c_set})) || std::stoi(r[c_draw]) < FIRST_DRAW) continue;
        Round x{r[c_date], 0, {}, trim(r[c_mach]), trim(r[c_set]), std::stoi(r[c_draw])};
        for (int k = 0; k < PICK; k++) { x.draw |= Mask(1) << (std::stoi(r[c_n + k]) - 1); x.order[k] = uint8_t(std::stoi(r[c_d + k]) - 1); }
        for (int k = 0; k < OTHERS; k++) if (const int o = std::stoi(r[c_o + k]); o >= 1 && o <= POOL) x.other |= Mask(1) << (o - 1);
        rounds.push_back(x);
    }
    return rounds;
}
}  // namespace GAME
