// The tests: the whole pipeline on small budgets (pipeline.hpp), the conditional part on planted events, the readers of
// the sources, the dates and the exact tests. Prints each test and exits 1 if any check fails.
//
//   tests [--csv data/uk_lotto_full.csv] [--euro-csv data/euromillions_full.csv] [--results results] [names of the tests to run only those]
//
// --results: the folder holding report_template.html. The page itself is tested in a browser by tests/web_sim_check.js.
// Built with EuroMillions' two pools and its crowd: g++ ... sim/tests.cpp sim/euro_main.cpp sim/euro_stars.cpp sim/bin/crowd.a -Isim/bin
#include <filesystem>
#include <functional>
#include <unistd.h>

#include "euromillions.hpp"
#include "uk_lotto.hpp"

using namespace lotto;

static int failed = 0;
#define CHECK(c) do { if (!(c)) { std::printf("    FAILED line %d: %s\n", __LINE__, #c); failed++; } } while (0)

static Config small(const std::string& start = "2017-01-01") { Config C; C.particles = 256; C.samples = 512; C.start = start; return C; }
template <class F> static std::string text_of(F&& write) {  // what a writer prints, as a string
    char* buf = nullptr; size_t n = 0; FILE* f = open_memstream(&buf, &n); write(f); std::fclose(f);
    std::string s(buf, n); std::free(buf); return s;
}
static double total(const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return s; }
static double sum_of(const double* w, int n) { double s = 0; for (int i = 0; i < n; i++) s += w[i]; return s; }
static std::string scratch_with_template(const std::string& results) {  // a folder for a run's files, with the page's template in it
    const auto dir = std::filesystem::temp_directory_path() / ("lotto_tests_" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    std::filesystem::copy_file(results + "/report_template.html", dir / "report_template.html", std::filesystem::copy_options::overwrite_existing);
    return dir.string();
}
static bool any_four_put_three_on_a_line(Mask set, const std::vector<Mask>& lines) {  // the "3 if 4" guarantee
    std::vector<int> n; for (Mask m = set; m; m &= m - 1) n.push_back(std::countr_zero(m));
    for (size_t a = 0; a < n.size(); a++) for (size_t b = a + 1; b < n.size(); b++) for (size_t c = b + 1; c < n.size(); c++) for (size_t d = c + 1; d < n.size(); d++) {
        const Mask four = Mask(1) << n[a] | Mask(1) << n[b] | Mask(1) << n[c] | Mask(1) << n[d];
        if (std::none_of(lines.begin(), lines.end(), [&](Mask l) { return std::popcount(l & four) >= 3; })) return false;
    }
    return true;
}

static void lock_free_threads_match_one_core(const std::vector<Round>& R, const std::string&) {
    const Config C = small("2026-01-01"); CpuBackend cpu; ThreadsBackend threads;
    std::string out[2]; Backend* bes[2] = {&cpu, &threads};
    for (int b = 0; b < 2; b++) {
        const Study s{run(R, C, *bes[b], true), reverse_test(R, 8, stream(C.seed, 9000), *bes[b]), {}};
        out[b] = text_of([&](FILE* f) { write_results(f, C, "either", R, s); });
    }
    CHECK(out[0] == out[1]);
}

static void finds_a_planted_bias_and_not_a_fair_one(const std::vector<Round>& R, const std::string&) {
    const Config C = small(); ThreadsBackend be; const double p4 = fair_p4();
    const Val fair = validate(R, C, be, 0, false, 0), biased = validate(R, C, be, 1, false, 1);
    auto llr = [](const Tally& T) { return total(T.diff); };
    const Outcome &F = fair.o, &B = biased.o; const Tally& mix = B.t[MODELS - 1];
    CHECK(llr(F.t[MODELS - 1]) < 3 && F.tau_q[1] < 0.05);
    CHECK(llr(mix) > 50 && p_better(mix, 4242 + MODELS - 1) < 0.01 && binom_sf(mix.rounds, mix.hits4, p4) < 0.01);
    CHECK(B.tau_q[1] > 0.08 && B.alpha[0] < 0.01);
    CHECK(std::abs(p4 - 0.031702) < 1e-5 && std::abs(fair_p_line3() - 0.1143) < 1e-3);
    // the stated chance of 4+: exact for fair, calibrated on the fair history, and higher where there is a bias to know
    const Calib ff = calibrate(F.t[0], p4, 5252);
    CHECK(std::abs(ff.forecast4 - p4) < 1e-5 && ff.calib_p > 0.001);
    for (int m = 0; m < MODELS; m++) { const Calib c = calibrate(F.t[m], p4, 5252 + m); CHECK(c.calib_p >= 0 && c.calib_p <= 1 && std::abs(c.expected - c.forecast4 * F.t[m].rounds) < 0.01); }
    const Calib cm = calibrate(mix, p4, 5252 + MODELS - 1);
    CHECK(cm.forecast4 > 1.5 * p4 && cm.event_log > 0 && cm.calib_p > 0.001);
    // conditional probability finds the planted numbers too (its "number" rule), and on the fair history loses little
    CHECK(llr(B.t[PARTS - 1]) > 10 && llr(B.ct[C_NUMBER]) > 10 && B.cond.strength(C_NUMBER).differ() > 0.99);
    CHECK(llr(F.t[PARTS - 1]) > -3 && llr(F.ct[CRULES]) > -3);
}

static void one_fifteen_number_wheel(const std::vector<Round>& R, const std::string& results) {
    const Config C = small("2026-06-01"); ThreadsBackend be;
    const Study s{run(R, C, be, true), {}, {}}; const Outcome& o = s.real;
    const std::string d = scratch_with_template(results), out = d + "/assimilation.json", report = d + "/report.html";
    write_exports(d, o);
    FILE* f = create(out); write_results(f, C, be.name(), R, s); std::fclose(f);
    CHECK(write_report(report));
    const auto bad = check_run(R, o, out, d, report);  // the check before publishing finds nothing wrong
    for (auto& b : bad) std::printf("    %s\n", b.c_str());
    CHECK(bad.empty());
    const std::string summary = text_of([&](FILE* s) { write_summary(s, R, o, R.back().draw_no - 1); });
    CHECK(summary.find(o.next_night) != std::string::npos && summary.find("| " + std::to_string(R.back().draw_no) + " |") != std::string::npos);
    const Wheel w = wheel_of(o.next15);
    CHECK(std::popcount(o.next15) == 15 && w.lines.size() == 15 && std::abs(total({o.next_q.begin(), o.next_q.end()}) - 1) < 1e-4);
    for (Mask l : w.lines) CHECK(std::popcount(l) == 6 && !(l & ~o.next15));
    CHECK(o.next_night == next_draw_date(R.back().date) && weekday(o.next_night) % 3 == 0);  // a Wednesday or a Saturday
    // the wheel's geometry within its bounds, and its record every scored round with the 15 chosen before it
    CHECK(o.geometry.kappa >= ecga::KLO && o.geometry.kappa <= ecga::KHI && o.geometry.gate > 0 && o.geometry.gate < 1 && std::abs(o.geometry.rho) <= ecga::RHO_MAX);
    for (double a : o.geometry.alpha) CHECK(a > 0 && std::isfinite(a));
    CHECK(int(o.played.size()) == o.rounds && o.wheel.rounds == o.rounds && o.wheel.hits4 <= o.rounds && o.wheel.line3 <= o.rounds);
    { int caught = 0, money = 0; for (auto& p : o.played) { caught += std::popcount(p.draw & p.set); money += p.money; CHECK(std::popcount(p.set) == SET); }
      CHECK(caught == o.wheel.caught && money == o.wheel.money); }
    // the trial with the networks' vote: 15 numbers beside the wheel's at every round, not always the same ones; its
    // record holds the rounds from its first draw on
    CHECK(std::popcount(o.next_trial) == SET && std::all_of(o.played.begin(), o.played.end(), [](auto& p) { return std::popcount(p.trial) == SET; }));
    CHECK(std::any_of(o.played.begin(), o.played.end(), [](auto& p) { return p.trial != p.set; }));
    { int rounds = 0; const std::string first = o.played.back().date, t = text_of([&](FILE* s) { write_trial(s, first.c_str(), o.next15, o.next_trial, o.played, [&](const Played&) { rounds++; }); });
      CHECK(rounds == std::count_if(o.played.begin(), o.played.end(), [&](auto& p) { return p.date == first; }) && t.find("\"trial\": " + mask_json(o.next_trial)) != std::string::npos); }
    CHECK(std::abs(sum_of(o.mac, NMAC) - 1) < 1e-4 && std::abs(sum_of(o.alpha, PARTS) - 1) < 1e-4 && std::abs(sum_of(o.radix, EXPERTS) - 1) < 1e-4);
    // conditional probability, a part of the mixture: its experts weighted by their predictions, each rule's strength a distribution
    CHECK(std::abs(sum_of(o.cond_w, CEXPERTS) - 1) < 1e-4);
    for (int r = 0; r < CRULES; r++) {
        const Strength S = o.cond.strength(r); double w = S.none; for (double x : S.w) w += x;
        CHECK(std::abs(w - 1) < 1e-9 && S.none > 0 && o.cond.cell_count(r) > 0 && o.ct[r].rounds == o.rounds);
    }
    // the networks' adaptive nested Monte Carlo stays within its bounds; the separate draw map has one power per position
    CHECK(C.nmc.k0 <= o.k_forecast && o.k_forecast <= C.nmc.kmax && C.nmc.k0 <= o.k_train && o.k_train <= C.nmc.kmax);
    for (int k = 0; k < PICK; k++) CHECK(std::exp(o.map_m[k]) >= 0.05 && std::exp(o.map_m[k]) <= 20 && o.map_sd[k] > 0 && o.map_sd[k] < 1);
    CHECK(any_four_put_three_on_a_line(o.next15, w.lines));
    std::filesystem::remove_all(d);
}

// EuroMillions on a small budget: both pools studied, played together, priced from each night's own prizes, exported,
// reported and checked; and on simulated draws each pool's mixture finds the numbers planted twice as likely
static double planted_score(const PoolStudy& s) {  // the mixture's log score on the first simulated machine, from the results
    const std::string& t = s.results; const std::string key = "\"mixture\": {\"log_lik_ratio\": ";
    const size_t v = t.find("\"validation\""), at = v == std::string::npos ? v : t.find(key, v);
    return at == std::string::npos ? NAN : std::stod(t.substr(at + key.size()));
}
static void euromillions_play(const std::vector<Round>&, const std::string& csv, const std::string& results) {
    Config C = small("2026-06-01"); C.csv = csv; C.nulls = 0; C.validate = "";
    const euromillions::Play P(C);
    const std::string d = scratch_with_template(results), out = d + "/euromillions.json", report = d + "/report.html";
    FILE* f = create(out); euromillions::write_results(f, P); std::fclose(f);
    euromillions::write_exports(d, P); CHECK(write_report(report));
    const auto bad = euromillions::check_run(P, out, d, report);
    for (auto& b : bad) std::printf("    %s\n", b.c_str());
    CHECK(bad.empty());
    const std::string summary = text_of([&](FILE* s) { euromillions::write_summary(s, P, P.draws.back().no - 1); });
    CHECK(summary.find("| " + std::to_string(P.draws.back().no) + " |") != std::string::npos);
    CHECK(P.numbers.next_night == next_euromillions(P.draws.back().date));
    // the recalibration trial: 4 stars beside the play's at every draw, none for the numbers
    CHECK(std::all_of(P.stars.played.begin(), P.stars.played.end(), [](auto& r) { return std::popcount(r.trial) == 4; }));
    CHECK(P.numbers.next_trial == 0 && std::popcount(P.stars.next_trial) == 4);
    // the play leans away from the crowd: over the record, both pools' sets are played less than the average ball
    auto lean = [](const Crowd& crowd, const PoolStudy& s) { double all = 0; for (auto& r : s.played) { const auto& c = crowd.at(r.date); double in = 0, mean = 0; for (size_t i = 0; i < c.size(); i++) { in += (r.set >> i & 1) * c[i] / std::popcount(r.set); mean += c[i] / c.size(); } all += in - mean; } return all / s.played.size(); };
    CHECK(lean(P.crowd.numbers, P.numbers) < -0.02 && lean(P.crowd.stars, P.stars) < -0.02);
    // the lines: each of the 15 numbers on 4, no 3 on two, 3 on one for 1,057 of the fours, and every pair of the 4 stars on two
    std::vector<Mask> numbers; std::map<Mask, int> pairs; for (auto& l : P.next) { numbers.push_back(l.numbers); pairs[l.stars]++; }
    std::vector<Mask> each; for (Mask x = P.numbers.next; x; x &= x - 1) each.push_back(x & -x);
    CHECK(each.size() == 15 && numbers.size() == 12 && pairs.size() == 6);
    for (Mask n : each) CHECK(std::count_if(numbers.begin(), numbers.end(), [&](Mask l) { return l & n; }) == 4);
    int fours = 0; for (Mask a : each) for (Mask b : each) for (Mask c : each) for (Mask d : each) if (a < b && b < c && c < d) fours += std::any_of(numbers.begin(), numbers.end(), [&](Mask l) { return std::popcount(l & (a | b | c | d)) >= 3; });
    CHECK(fours == 1057);
    for (size_t a = 0; a < numbers.size(); a++) for (size_t b = 0; b < a; b++) CHECK(std::popcount(numbers[a] & numbers[b]) < 3);
    for (auto& [m, n] : pairs) CHECK(n == 2 && std::popcount(m) == 2);
    // the prizes, line by line from the CSV's own cells
    const auto rows = read_csv(csv); std::map<std::string, const Row*> on; for (auto& r : rows) on[r[1]] = &r;
    double won = 0;
    for (auto& p : P.record) for (auto& l : euromillions::lines_of(p.numbers, p.stars)) {
        const Row& r = *on.at(p.draw->date); int m = 0, s = 0;
        for (int k = 2; k < 7; k++) m += l.numbers >> (std::stoi(r[k]) - 1) & 1;
        for (int k = 7; k < 9; k++) s += l.stars >> (std::stoi(r[k]) - 1) & 1;
        const auto col = std::find(rows[0].begin(), rows[0].end(), "p" + std::to_string(m) + std::to_string(s));
        if (col != rows[0].end()) won += std::stod(r[col - rows[0].begin()]);
    }
    CHECK(P.total.rounds > 50 && won > 0 && std::abs(won - P.total.prizes) < 1e-6);
    std::filesystem::remove_all(d);
}
// The crowd (crowd.synaptic), on the real draws with prizes made by a planted one: it is found for both pools, and what is
// known before a draw owes nothing to that draw's prizes
static void the_crowd_is_learned_from_the_prizes(const std::vector<Round>&, const std::string& csv) {
    std::vector<euromillions::Draw> draws = euromillions::load_draws(csv);
    std::mt19937_64 g(11); std::normal_distribution<double> N; std::vector<double> numbers(euro_main::POOL), stars(euro_stars::POOL);
    for (auto* v : {&numbers, &stars}) for (double& x : *v) x = 0.15 * N(g);
    for (auto& d : draws) for (int m = 1; m < 5; m++) for (int s = 0; s < 3; s++) if (d.prize[m][s] > 0) {
        double held = 0.1 * N(g); for (uint64_t x = d.numbers; x; x &= x - 1) held += m / 5.0 * numbers[std::countr_zero(x)]; for (uint64_t x = d.stars; x; x &= x - 1) held += s / 2.0 * stars[std::countr_zero(x)];
        d.prize[m][s] = std::exp(2.0 * m + s - held);
    }
    const euromillions::Crowds found = euromillions::crowds(draws);
    auto alike = [](const std::vector<double>& a, const std::vector<double>& b) {  // their correlation
        double ma = 0, mb = 0, ab = 0, aa = 0, bb = 0; for (size_t i = 0; i < a.size(); i++) { ma += a[i] / a.size(); mb += b[i] / b.size(); }
        for (size_t i = 0; i < a.size(); i++) { ab += (a[i] - ma) * (b[i] - mb); aa += (a[i] - ma) * (a[i] - ma); bb += (b[i] - mb) * (b[i] - mb); } return ab / std::sqrt(aa * bb); };
    const double n = alike(numbers, found.numbers.at("")), s = alike(stars, found.stars.at(""));
    std::printf("    the crowd found beside the one planted, correlation: numbers %.3f, stars %.3f\n", n, s);
    CHECK(n > 0.95 && s > 0.95);
    CHECK(std::all_of(found.numbers.at(draws[0].date).begin(), found.numbers.at(draws[0].date).end(), [](double x) { return x == 0; }));
    const std::string last = draws.back().date; for (auto& row : draws.back().prize) for (double& p : row) p *= 3;
    const euromillions::Crowds after = euromillions::crowds(draws);
    CHECK(after.numbers.at(last) == found.numbers.at(last) && after.stars.at(last) == found.stars.at(last) && after.numbers.at("") != found.numbers.at(""));
}
static void euromillions_finds_planted_numbers(const std::vector<Round>&, const std::string& csv) {
    Config C = small("2018-01-01"); C.csv = csv; C.nulls = 0; C.validate = "1";
    const euromillions::Crowds crowd = euromillions::crowds(euromillions::load_draws(csv));
    const double numbers = planted_score(euro_main::study_pool(C, crowd.numbers)), stars = planted_score(euro_stars::study_pool(C, crowd.stars));
    std::printf("    the mixture's log score with planted numbers twice as likely: %+.1f, stars %+.1f\n", numbers, stars);
    CHECK(numbers > 10 && stars > 5);
}

static void reverse_engineering_finds_a_planted_machine_bias(const std::vector<Round>& R, const std::string&) {
    ThreadsBackend be;
    const Val v = validate(R, small(), be, 1.5, true, 0);
    CHECK(v.machine && v.o.alpha[4] > 0.5 && total(v.o.t[4].diff) > 2);
    const ReverseResult rr = reverse_test(R, 20, 99, be);
    CHECK(rr.nulls == 20);
    for (int h = 0; h < NHYP; h++) CHECK(rr.p[h] > 0 && rr.p[h] <= 1);
}

// A night's contexts with its weekday alone (no machine, ball set or pairing forecast)
static const Dist* day_only(const std::string& date) {
    static Dist cx[XCONTEXTS]; for (auto& d : cx) d.clear();
    cx[X_DAY][DAY_NAMES[weekday(date)]] = 1; return cx;
}

// The fused kernel's forward differentials: the gradient of a night's loss (task, dispersion and, with the scores
// collapsed, the floor; chained back through the 13 quantities) and the pushforward dPhi(v) of every score match
// central finite differences
static void forward_differentials_match_finite_differences(const std::vector<Round>& real, const std::string&) {
    Conditional cond; const int T = 400; cond.learn(real, 0, T);
    ecga::Enc e; ecga::encode(cond, day_only(real[T].date), e);
    ecga::Model m; Rng r{stream(77, 0)};
    for (double& x : m.th) x += 0.3 * (u53(r) - 0.5);
    const std::vector<Mask> draws = {real[T].draw}; const double w[3] = {1, 0.7, 30};
    auto loss = [&](const ecga::Model& mm, std::array<double, ecga::NP>& g) { double L[3]; g.fill(0); mm.night(e, draws, w, g, L); return w[0] * L[0] + w[1] * L[1] + w[2] * L[2]; };
    double worst = 0; int floors = 0;
    for (double s1 : {0.0, -7.0}) {  // as learned, and the scores collapsed below the floor
        ecga::Model mm = m; mm.th[ecga::I_S1] += s1; std::array<double, ecga::NP> g, ga, gb; loss(mm, g);
        double L[3]; mm.night(e, draws, w, ga, L); floors += L[2] > 0;
        for (int j = 0; j < ecga::NP; j++) {
            ecga::Model a = mm, b = mm; a.th[j] += 1e-6; b.th[j] -= 1e-6;
            const double fd = (loss(a, ga) - loss(b, gb)) / 2e-6; worst = std::max(worst, std::abs(fd - g[j]) / (1e-4 + std::abs(fd)));
        }
    }
    // the tangent: at rho 0 the score is Phi; at rho 0.2 it falls by 0.2 |dPhi(v)|, against moving grade 1 by +-h v
    m.avg = m.th; m.avg[ecga::I_R] = 0; ecga::Model mr = m; mr.avg[ecga::I_R] = std::atanh(0.2 / ecga::RHO_MAX);
    std::array<double, POOL> s0, s1; m.scores(e, s0); mr.scores(e, s1); double wt = 0;
    for (int i = 0; i < POOL; i++) {
        ecga::Enc ep = e, em = e; for (int k = 0; k < ecga::D; k++) { ep.x[0][i][k] += 1e-6 * e.v[i][k]; em.x[0][i][k] -= 1e-6 * e.v[i][k]; }
        std::array<double, POOL> sp, sm; m.scores(ep, sp); m.scores(em, sm);
        const double fd = std::abs((sp[i] - sm[i]) / 2e-6), jet = (s0[i] - s1[i]) / 0.2;  // |dPhi(v)|, by the jet (with its 1e-6 floor)
        wt = std::max(wt, std::abs(std::sqrt(fd * fd + 1e-6) - jet) / (1e-6 + jet));
    }
    std::printf("    worst relative error: gradient %.2e (the floor active in %d of 2), pushforward %.2e\n", worst, floors, wt);
    CHECK(floors == 1 && worst < 1e-4 && wt < 1e-4);
}

// The wheel on the real schedule with fair draws, except that six numbers come out half as often again: its 15 for
// the next night hold at least five of them
static void the_wheel_follows_numbers_drawn_more_often(const std::vector<Round>& real, const std::string&) {
    std::vector<Round> R = real; const Mask six = Mask(1) << 4 | Mask(1) << 17 | Mask(1) << 23 | Mask(1) << 31 | Mask(1) << 40 | Mask(1) << 52;
    for (size_t t = 0; t < R.size(); t++) {
        Rng r{stream(41, t)}; Mask got = 0; const double up = 1.5;
        for (int k = 0; k < PICK; k++) {
            double w[POOL], tot = 0; for (int i = 0; i < POOL; i++) tot += w[i] = got >> i & 1 ? 0 : six >> i & 1 ? up : 1;
            double u = u53(r) * tot; int i = 0; while (i < POOL - 1 && (u -= w[i]) >= 0) i++;
            while (got >> i & 1) i--;
            R[t].order[k] = uint8_t(i); got |= Mask(1) << i;
        }
        R[t].draw = got;
    }
    Conditional cond; EcgaWheel geo;
    for (size_t t0 = 0; t0 < R.size();) {
        size_t t1 = t0 + 1; while (t1 < R.size() && R[t1].date == R[t0].date) t1++;
        geo.wheel(cond, day_only(R[t0].date)); geo.learn(R, int(t0), int(t1)); cond.learn(R, int(t0), int(t1)); t0 = t1;
    }
    const Mask w = geo.wheel(cond, day_only(next_draw_date(R.back().date)));
    std::printf("    of the six, the wheel holds %d\n", std::popcount(w & six));
    CHECK(std::popcount(w) == SET && std::popcount(w & six) >= 5);
}

// The conditional part on its own, walk-forward over the real schedule, on draws with a planted event made 1 + d times
// likelier: followers (the number 7j + 3 mod 59 of each number j of the last round before the night), partners (once
// ball j is out, 7j + 3 mod 59 in the same round), neighbours (once ball j is out, j - 1 and j + 1 in the same round)
// or triplets (once balls i and j are out, 7ij + 3 mod 59 in the same round); d = 0 draws fair. Returns each expert's log score against fair: exact set probabilities through the draw map
// at beta = 1, ties included.
enum Planted { FOLLOWERS, PARTNERS, CONSECUTIVE, TRIPLETS };
static std::array<double, CEXPERTS> conditional_on(const std::vector<Round>& real, Planted kind, double d, uint64_t seed) {
    std::vector<Round> R = real; std::array<double, CEXPERTS> score{};
    const double fair_p = 1 / choose(POOL, PICK);
    auto partner = [](int j) { return (7 * j + 3) % POOL; };
    Conditional cond; CpuBackend be; int t0 = 0;
    while (t0 < int(R.size())) {
        int t1 = t0 + 1; while (t1 < int(R.size()) && R[t1].date == R[t0].date) t1++;
        double base[POOL]; std::fill(base, base + POOL, 1.0);
        if (kind == FOLLOWERS && t0 > 0) for (Mask m = R[t0 - 1].draw; m; m &= m - 1) base[partner(std::countr_zero(m))] = 1 + d;
        for (int t = t0; t < t1; t++) {  // the night's rounds, ball by ball
            Rng r{stream(seed, uint64_t(t))}; Mask got = 0;
            for (int k = 0; k < PICK; k++) {
                double w[POOL], tot = 0;
                for (int i = 0; i < POOL; i++) w[i] = base[i];
                for (int a = 0; a < k; a++) {
                    if (kind == PARTNERS) w[partner(R[t].order[a])] *= 1 + d;
                    if (kind == CONSECUTIVE) for (int j : {R[t].order[a] - 1, R[t].order[a] + 1}) if (j >= 0 && j < POOL) w[j] *= 1 + d;
                    if (kind == TRIPLETS) for (int b = 0; b < a; b++) w[(7 * R[t].order[a] * R[t].order[b] + 3) % POOL] *= 1 + d;
                }
                for (int i = 0; i < POOL; i++) if (!(got >> i & 1)) tot += w[i];
                double u = u53(r) * tot; int i = 0;
                for (; i < POOL - 1; i++) { if (got >> i & 1) continue; u -= w[i]; if (u < 0) break; }
                while (got >> i & 1) i--;
                R[t].order[k] = uint8_t(i); got |= Mask(1) << i;
            }
            R[t].draw = got;
        }
        Dist ctx[XCONTEXTS]; for (int x = 1; x < XCONTEXTS; x++) ctx[x][round_group(x, R[t0])] = 1;
        std::vector<Mixture> experts; std::vector<double> lv; double feat[POOL], differ[CRULES];
        cond.forecast(ctx, experts, feat, differ, lv);
        Mixture all; int off[CEXPERTS + 1];
        for (int e = 0; e < CEXPERTS; e++) { off[e] = all.size(); all.add(experts[e], 1.0); }
        off[CEXPERTS] = all.size();
        const Mapped M(all, DrawMap{}, be);
        for (int t = t0; t < t1; t++) for (int e = 0; e < CEXPERTS; e++) {
            double p = 0; for (int c = off[e]; c < off[e + 1]; c++) p += all.w[c] * M.set_prob(c, R[t].draw);
            score[e] += std::log(p / fair_p);
        }
        cond.learn(R, t0, t1);
        t0 = t1;
    }
    for (int r = 0; r < CRULES; r++) {  // each rule's log Bayes factors are its cells', computed afresh
        double s[NA] = {};
        if (!together(r)) for (auto& [key, c] : cond.cells[r]) { Cell fresh{c.n, c.k}; fresh.refresh(Conditional::P, s); }
        else { const Together& t = cond.tog[r - C_TOGETHER]; for (size_t c = 0; c < t.name.size(); c++) for (int j = 0; j < NA; j++) s[j] += cell_lbf(t.n_eff(c), t.k_eff(c), t.p, A_GRID[j]); }
        for (int j = 0; j < NA; j++) CHECK(std::abs(s[j] - cond.lbf[r][j]) < 1e-6 * std::max(1.0, std::abs(s[j])));
    }
    return score;
}
static void conditional_finds_planted_events_and_not_fair_ones(const std::vector<Round>& R, const std::string&) {
    const auto followers = conditional_on(R, FOLLOWERS, 1.0, 31), partners = conditional_on(R, PARTNERS, 3.0, 33), neighbours = conditional_on(R, CONSECUTIVE, 0.5, 35),
               triplets = conditional_on(R, TRIPLETS, 4.0, 34), fair = conditional_on(R, FOLLOWERS, 0.0, 32);
    std::printf("    log score vs fair: planted followers: follower %+.2f, combined %+.2f; partners: pair together %+.2f, combined %+.2f;"
                " neighbours: distance together %+.2f, combined %+.2f; triplets: triplet together %+.2f, combined %+.2f; fair draws: worst rule %+.2f, combined %+.2f\n",
                followers[C_FOLLOWER], followers[CRULES], partners[C_PAIR], partners[CRULES], neighbours[C_PAIR_DISTANCE], neighbours[CRULES],
                triplets[C_TRIPLET], triplets[CRULES], *std::min_element(fair.begin(), fair.begin() + CRULES), fair[CRULES]);
    CHECK(followers[C_FOLLOWER] > 5 && followers[CRULES] > 3);
    CHECK(partners[C_PAIR] > 5 && partners[CRULES] > 3);                   // the same round: planted pairs, found by their rule of ties,
    CHECK(neighbours[C_PAIR_DISTANCE] > 5 && neighbours[CRULES] > 3);      // planted consecutive numbers by theirs,
    CHECK(triplets[C_TRIPLET] > 5 && triplets[CRULES] > 3);                // and planted triplets
    CHECK(fair[CRULES] > -1);  // the learned combination stays near fair when nothing is there (naive Bayes: about -80)
    for (int e = 0; e < CRULES; e++) CHECK(fair[e] > -5);  // and so does every rule (a point estimate of the strength: down to -10)
}

static void sources_are_read_as_the_csv_has_them(const std::vector<Round>&, const std::string& csv) {
    const auto rows = read_csv(csv);
    std::string page; CHECK(read_file("tests/lottery_co_uk_2026-12-19.html", page));
    const auto got = parse_lottery_co_uk(page, "2026-12-19");
    std::vector<Row> want; for (auto& r : rows) if (r[1] == "2026-12-19") want.push_back(r);
    CHECK(got.size() == 2 && want.size() == 2);
    for (size_t i = 0; i < std::min(got.size(), want.size()); i++) CHECK(Row(got[i].begin() + 1, got[i].end()) == Row(want[i].begin() + 1, want[i].end()));
    CHECK(parse_lottery_co_uk("<html>no result yet</html>", "2026-12-23").empty());
    // merseyworld's feed, newest first, written from the CSV's own rows, reads back as those rows
    static const char* MON[12] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    std::vector<Row> old(rows.begin() + 3000, rows.begin() + 3060); std::string feed = "<PRE>\n";
    for (auto it = old.rbegin(); it != old.rend(); ++it) {
        const Row& r = *it; const std::string& dt = r[1];
        feed += "  " + r[0] + ", " + std::string(DAY_NAMES[weekday(dt)]).substr(0, 3) + "," + dt.substr(8, 2) + "," + MON[std::stoi(dt.substr(5, 2)) - 1] + "," + dt.substr(0, 4) + ",";
        for (int k = 14; k < 20; k++) feed += " " + r[k] + ",";
        feed += " " + r[9] + ",   " + r[10] + ", " + r[11] + ",   " + r[12] + "  ," + r[13] + "\n";
    }
    CHECK(parse_merseyworld(feed + "</PRE>\n") == old);
}
static void euromillions_is_read_as_the_csv_has_it(const std::vector<Round>&, const std::string& csv) {
    const auto rows = read_csv(csv); std::string page; CHECK(rows[0] == EURO_HEAD && read_file("tests/euromillions_2026-12-25.html", page));
    const auto got = parse_euromillions(page, "2026-12-25"); const auto want = std::find_if(rows.begin(), rows.end(), [](const Row& r) { return r[1] == "2026-12-25"; });
    CHECK(got.size() == 1 && want != rows.end() && Row(got[0].begin() + 1, got[0].end()) == Row(want->begin() + 1, want->end()));
    CHECK(parse_euromillions("<html>no result yet</html>", "2026-12-29").empty());
    std::string d = BEFORE_EUROMILLIONS; bool every = true;  // the draw nights from the first draw on, none missing, numbered in order
    for (size_t i = 1; i < rows.size(); i++) every &= rows[i][1] == (d = next_euromillions(d)) && rows[i][0] == std::to_string(i);
    CHECK(every && rows.size() > 2010);
}

static void dates_and_exact_tests(const std::vector<Round>&, const std::string&) {
    CHECK(weekday("2026-12-19") == 6 && weekday("1994-11-19") == 6 && DAY_NAMES[weekday("2026-12-23")] == std::string("Wednesday"));
    CHECK(next_draw_date("2026-12-19") == "2026-12-23" && next_draw_date("2026-12-23") == "2026-12-26");
    CHECK(next_draw_date("2024-02-25") == "2024-02-28" && next_draw_date("2024-02-28") == "2024-03-02" && civil_date(civil_days("2000-02-29")) == "2000-02-29");
    CHECK(std::abs(binom_two_sided(10, 0, 0.5) - 2.0 / 1024) < 1e-12 && std::abs(binom_two_sided(10, 5, 0.5) - 1) < 1e-12);
    {  // a large cell against the plain sum of every term
        const int n = 150000, k = 15600; const double p = 6.0 / 59, lk = binom_logpmf(n, k, p) + 1e-9; double s = 0;
        for (int x = 0; x <= n; x++) if (const double l = binom_logpmf(n, x, p); l <= lk) s += std::exp(l);
        CHECK(std::abs(binom_two_sided(n, k, p) - s) < 1e-9 * std::max(1.0, s) && s > 1e-4 && s < 0.01);
    }
    CHECK(std::abs(chi2_sf(3.841459, 1) - 0.05) < 1e-6 && std::abs(chi2_sf(100, 100) - 0.4813) < 1e-3);
    CHECK(bh_q({0.01, 0.04, 0.03}) == std::vector<double>({0.03, 0.04, 0.04}));
}

int main(int argc, char** argv) {
    std::string csv = "data/uk_lotto_full.csv", euro = "data/euromillions_full.csv", results = "results"; std::vector<std::string> only;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--csv" && i + 1 < argc) csv = argv[++i]; else if (a == "--euro-csv" && i + 1 < argc) euro = argv[++i];
        else if (a == "--results" && i + 1 < argc) results = argv[++i]; else only.push_back(a);
    }
    const auto R = load_rounds(csv);
    using Test = std::function<void(const std::vector<Round>&, const std::string&)>;
    const std::vector<std::tuple<const char*, Test, std::string>> tests = {
        {"dates_and_exact_tests", dates_and_exact_tests, ""},
        {"sources_are_read_as_the_csv_has_them", sources_are_read_as_the_csv_has_them, csv},
        {"euromillions_is_read_as_the_csv_has_it", euromillions_is_read_as_the_csv_has_it, euro},
        {"euromillions_play", [&](const std::vector<Round>& r, const std::string& e) { euromillions_play(r, e, results); }, euro},
        {"the_crowd_is_learned_from_the_prizes", the_crowd_is_learned_from_the_prizes, euro},
        {"euromillions_finds_planted_numbers", euromillions_finds_planted_numbers, euro},
        {"conditional_finds_planted_events_and_not_fair_ones", conditional_finds_planted_events_and_not_fair_ones, ""},
        {"forward_differentials_match_finite_differences", forward_differentials_match_finite_differences, ""},
        {"the_wheel_follows_numbers_drawn_more_often", the_wheel_follows_numbers_drawn_more_often, ""},
        {"lock_free_threads_match_one_core", lock_free_threads_match_one_core, ""},
        {"one_fifteen_number_wheel", one_fifteen_number_wheel, results},
        {"reverse_engineering_finds_a_planted_machine_bias", reverse_engineering_finds_a_planted_machine_bias, ""},
        {"finds_a_planted_bias_and_not_a_fair_one", finds_a_planted_bias_and_not_a_fair_one, ""},
    };
    for (auto& [name, test, arg] : tests) {
        if (!only.empty() && std::find(only.begin(), only.end(), name) == only.end()) continue;
        const int before = failed; std::printf("%s\n", name); std::fflush(stdout);
        test(R, arg);
        std::printf("  %s\n", failed == before ? "ok" : "FAILED"); std::fflush(stdout);
    }
    std::printf(failed ? "%d checks failed\n" : "all passed\n", failed);
    return failed ? 1 : 0;
}
