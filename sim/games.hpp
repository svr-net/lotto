// The pools of balls the engine runs on, and how each is played. One engine serves them all: every engine header sits in
// namespace GAME and takes its sizes from the pool of that name, so a program can hold an engine per pool, each compiled
// for its own sizes (euro_main.cpp and euro_stars.cpp name theirs before including it; UK Lotto is the default).
//
//   POOL, PICK    the balls in the machine and how many come out
//   SET, LINES, DESIGN   the numbers played, and the lines on them: a design in which HIT of the SET put LINE together
//                 on some line, always or as often as LINES can. In the code and the results "hits4" and "rate4" count
//                 rounds with HIT or more among the set, "line3" rounds with LINE or more on a line (UK Lotto's 4 and 3)
//   PRICE, PAY    pounds a line, and its fixed prizes by matches; 0: a pool of a larger game, which prices the two together
//   SHORT, LONG   the windows of the recent and the long count, in rounds: a number comes about 2 and 10 times in them
//   NUMBERS, ORDER, OTHER, OTHERS   its columns in the game's CSV: the first of its numbers, of its balls as drawn, and
//                 of the round's OTHERS balls outside this pool (rule OTHER_RULE of conditional.hpp)
//   CROWD_VOTES   how the play leans away from the balls other players hold most, where a crowd is known (pool.hpp): its
//                 votes beside the wheel's models' one each; 0: a pool whose prizes don't depend on the number of winners
//   the trial beside the wheel, a second set recorded and never played (at most one of the two is on):
//   RECALIBRATE   the wheel's parameters recalibrated (recalibrate.hpp): their prior's standard deviation; 0: off
//   NET_VOTES     the neural networks' forecast among the wheel's models (EcgaWheel::wheel_with): its votes; 0: off
//   TRIAL_FROM    the first draw after the trial was set up, from which it is recorded ("": no trial)
//   FIRST_DRAW    the draw from which the pool has had these sizes; DAYS its draw days (0 = Sunday)
#pragma once
#ifndef GAME
#define GAME lotto
#endif

namespace lotto {
constexpr int POOL = 59, PICK = 6, SET = 15, LINES = 15, HIT = 4, LINE = 3;
constexpr int DESIGN[LINES][PICK] = {{0, 1, 6, 10, 12, 14}, {0, 2, 4, 9, 10, 11}, {3, 8, 9, 10, 13, 14}, {1, 2, 3, 4, 6, 8},
    {2, 5, 8, 11, 12, 14}, {0, 4, 5, 6, 8, 13}, {5, 6, 7, 8, 9, 12}, {1, 2, 5, 7, 10, 13}, {3, 5, 6, 7, 10, 11},
    {3, 4, 7, 10, 12, 14}, {1, 4, 9, 11, 12, 13}, {0, 1, 7, 8, 11, 14}, {0, 1, 3, 5, 9, 14}, {0, 2, 3, 7, 12, 13},
    {2, 6, 9, 11, 13, 14}};
constexpr int PRICE = 2, PAY[PICK + 1] = {0, 0, 2, 30, 140, 1750, 0};  // 2 matches: a free Lucky Dip
constexpr int SHORT = 20, LONG = 100, OTHERS = 1, FIRST_DRAW = 2066, DAYS[2] = {3, 6};
constexpr int CROWD_VOTES = 0;
constexpr double RECALIBRATE = 0; constexpr int NET_VOTES = 2; constexpr const char* TRIAL_FROM = "2026-12-30";
constexpr const char *NUMBERS = "n1", *ORDER = "d1", *OTHER = "bonus", *OTHER_RULE = "bonus";
}  // namespace lotto

namespace euro_main {  // EuroMillions' main numbers: 5 of 50 since its first draw
constexpr int POOL = 50, PICK = 5, SET = 15, LINES = 12, HIT = 4, LINE = 3;
// Every number on 4 lines and no two lines sharing three, so 120 threes; of the 1,365 fours of the 15, 1,057 have three on
// a line, the most an annealed search found. Lines l and l + 6, which take the same two stars, share one number.
constexpr int DESIGN[LINES][PICK] = {{2, 6, 7, 11, 14}, {0, 1, 3, 7, 10}, {6, 7, 8, 9, 13}, {0, 2, 8, 11, 12}, {1, 6, 9, 10, 12}, {0, 5, 6, 11, 13},
    {1, 2, 5, 8, 9}, {5, 8, 10, 11, 14}, {3, 4, 5, 7, 12}, {1, 4, 12, 13, 14}, {2, 3, 4, 10, 13}, {0, 3, 4, 9, 14}};
constexpr int PRICE = 0, PAY[PICK + 1] = {};
constexpr int SHORT = 20, LONG = 100, OTHERS = 2, FIRST_DRAW = 1, DAYS[2] = {2, 5};
constexpr int CROWD_VOTES = 8;
constexpr double RECALIBRATE = 0; constexpr int NET_VOTES = 0; constexpr const char* TRIAL_FROM = "";
constexpr const char *NUMBERS = "n1", *ORDER = "d1", *OTHER = "s1", *OTHER_RULE = "star last";
}  // namespace euro_main

namespace euro_stars {  // EuroMillions' Lucky Stars: 2 of 12 since 27 September 2016 (9, then 11 before)
constexpr int POOL = 12, PICK = 2, SET = 4, LINES = 6, HIT = 2, LINE = 2;
constexpr int DESIGN[LINES][PICK] = {{0, 1}, {2, 3}, {0, 2}, {1, 3}, {0, 3}, {1, 2}};  // every pair of the 4
constexpr int PRICE = 0, PAY[PICK + 1] = {};
constexpr int SHORT = 12, LONG = 60, OTHERS = 5, FIRST_DRAW = 941, DAYS[2] = {2, 5};
constexpr int CROWD_VOTES = 8;
constexpr double RECALIBRATE = 0.3; constexpr int NET_VOTES = 0; constexpr const char* TRIAL_FROM = "2027-01-05";
constexpr const char *NUMBERS = "s1", *ORDER = "e1", *OTHER = "n1", *OTHER_RULE = "main last";
}  // namespace euro_stars
