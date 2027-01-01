// The engine as a pool's own file compiles it (pool.hpp): the whole study of the pool named by GAME, and its lines.
#pragma once
#include "pipeline.hpp"

namespace GAME {
PoolStudy study_pool(const Config& C, const Crowd& crowd) {
    const auto be = make_backend(C.backend); const std::vector<Round> R = load_rounds(C.csv);
    const Study S = study(R, C, *be, &crowd); PoolStudy out;
    char* text = nullptr; size_t n = 0; FILE* f = open_memstream(&text, &n);
    write_results(f, C, be->name(), R, S); std::fclose(f); out.results.assign(text, n); std::free(text);
    for (auto& p : S.real.played) out.played.push_back({p.date, p.machine, p.ball_set, p.draw, p.set, p.trial});
    out.next_night = S.real.next_night; out.next = S.real.next15; out.next_trial = S.real.next_trial;
    return out;
}
std::vector<uint64_t> lines_of(uint64_t set) { return wheel_of(set).lines; }
}  // namespace GAME
