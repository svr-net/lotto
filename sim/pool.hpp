// One pool of balls run through the whole engine, as a driver sees it: the compute budget in, the pool's results and its
// walk-forward record out. Nothing here depends on the pool's sizes, so a game of two pools (euromillions.hpp) can hold
// both; the engine itself is pipeline.hpp, compiled once per pool (games.hpp).
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct NestedMC { double tol = 0.02; int k0 = 8, kmax = 128; };  // compute and accuracy only: none of these leans a forecast
struct Config {  // compute budget only, likewise
    std::string csv, start = "2017-01-01", backend = "threads";
    int particles = 2048, samples = 4096, batches = 4, batch = 8;
    uint64_t seed = 2026;
    NestedMC nmc;                                // the networks' adaptive nested Monte Carlo: tolerance, first and largest number of machines
    int nulls = 100;                             // fair histories the reverse-engineering test ranks the real draws among
    std::string validate = "0,0.3,0.6,1,m0.6,m1";  // the simulated machines (validation_cases)
    // takes "--name value" if it is one of the budget's; the drivers add their own
    bool option(const std::string& a, const std::string& v) {
        if (a == "--csv") csv = v; else if (a == "--start") start = v; else if (a == "--backend") backend = v;
        else if (a == "--particles") particles = std::stoi(v); else if (a == "--samples") samples = std::stoi(v);
        else if (a == "--nmc-tol") nmc.tol = std::stod(v); else if (a == "--nmc-kmax") nmc.kmax = std::stoi(v);
        else if (a == "--nulls") nulls = std::stoi(v); else if (a == "--validate") validate = v; else if (a == "--seed") seed = std::stoull(v);
        else return false;
        return true;
    }
};

// By draw date, how much more often than the others each ball of a pool is played, as known before that draw ("": after the last)
using Crowd = std::map<std::string, std::vector<double>>;
struct PoolRound { std::string date, machine, ball_set; uint64_t draw, set, trial; };  // a scored round: the balls drawn, the set and the trial's (games.hpp) chosen before its night (bit n - 1: number n; no trial: 0)
struct PoolStudy {
    std::string results;             // everything the engine learned and scored, as JSON
    std::vector<PoolRound> played;
    std::string next_night; uint64_t next = 0, next_trial = 0;  // the set, and the trial's, for the night after the last draw
};
// Each pool's engine, compiled in its own file (euro_main.cpp, euro_stars.cpp)
#define POOL_ENGINE(pool) namespace pool { PoolStudy study_pool(const Config& C, const Crowd& crowd); std::vector<uint64_t> lines_of(uint64_t set); }
POOL_ENGINE(euro_main)
POOL_ENGINE(euro_stars)
