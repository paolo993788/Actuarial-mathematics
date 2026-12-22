// Micro-benchmarks of the C++ mortality engine at the sizes used by the notebooks.
//
//   core_bench           full sizes, 5 repeats per kernel (build with CMAKE_BUILD_TYPE=Release)
//   core_bench --quick   small sizes, 1 repeat (a smoke test for CI; the timings are not meaningful)
//
// Each kernel is timed with std::chrono::steady_clock and the median of the repeats is reported, on one thread and
// on all hardware threads. The model is a Gompertz-like Lee-Carter table for ages 60-120. A checksum of each result
// is printed so that the work cannot be optimised away and runs can be compared.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "mortality.hpp"
#include "parallel.hpp"

namespace {

double median_ms(int repeats, const std::function<double()>& run, double& checksum) {
    std::vector<double> ms;
    for (int r = 0; r < repeats; ++r) {
        const auto start = std::chrono::steady_clock::now();
        checksum = run();
        const auto stop = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

void row(const char* kernel, const std::string& size, int threads, double ms, double checksum) {
    std::printf("| %-22s | %-36s | %7d | %10.3f | %+.6e |\n", kernel, size.c_str(), threads, ms, checksum);
}

double sum(const std::vector<double>& x) { return std::accumulate(x.begin(), x.end(), 0.0); }

lr::LeeCarter gompertz_model() {
    lr::LeeCarter lc;
    lc.age_min = 60;
    for (int age = 60; age <= 120; ++age) {
        lc.ax.push_back(-4.8 + 0.1 * (age - 60));
        lc.bx.push_back(0.02 * std::exp(-0.02 * (age - 60)));
    }
    lc.k_last = -20.0;
    lc.drift = -1.0;
    lc.sigma = 1.0;
    lc.drift_se = 0.2;
    return lc;
}

}  // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
    const int repeats = quick ? 1 : 5;
    const int all = lr::resolve_threads(0);
    const std::vector<int> thread_counts = all > 1 ? std::vector<int>{1, all} : std::vector<int>{1};
    std::printf("hardware threads: %u; %s\n\n", std::thread::hardware_concurrency(), quick ? "quick mode" : "full sizes");
    std::printf("| %-22s | %-36s | %7s | %10s | %-13s |\n", "kernel", "size", "threads", "median ms", "checksum");
    std::printf("|%s|%s|%s|%s|%s|\n", std::string(24, '-').c_str(), std::string(38, '-').c_str(),
                std::string(9, '-').c_str(), std::string(12, '-').c_str(), std::string(15, '-').c_str());

    const lr::LeeCarter lc = gompertz_model();
    const int n_increments = 30;
    const double k_first = lc.k_last - n_increments * lc.drift;
    std::vector<double> discount(80);
    for (std::size_t t = 0; t < discount.size(); ++t) discount[t] = std::pow(1.025, -static_cast<double>(t));
    std::vector<int> ages;
    std::vector<double> pensions;
    for (int i = 0; i < 1500; ++i) {
        ages.push_back(60 + (i * i) % 36);
        pensions.push_back(10000.0 + 10.0 * i);
    }
    double checksum = 0.0, ms = 0.0;

    const long long many = quick ? 1000 : 100000, fewer = quick ? 200 : 20000;
    for (int threads : thread_counts) {
        ms = median_ms(repeats, [&] { return sum(lr::simulate_annuity(lc, 65, discount, many, 0, 1, threads).pv_systematic); }, checksum);
        row("simulate_annuity", std::to_string(many) + " scenarios", threads, ms, checksum);
    }
    for (int threads : thread_counts) {
        ms = median_ms(repeats, [&] { return sum(lr::simulate_annuity(lc, 65, discount, fewer, 1000, 1, threads).pv_portfolio); }, checksum);
        row("simulate_annuity", std::to_string(fewer) + " scenarios x 1000 lives", threads, ms, checksum);
    }
    for (int threads : thread_counts) {
        ms = median_ms(repeats, [&] {
            return sum(lr::simulate_portfolio(lc, ages, pensions, discount, fewer, true, 1, threads).pv_realised);
        }, checksum);
        row("simulate_portfolio", std::to_string(fewer) + " scenarios x 1500 members", threads, ms, checksum);
    }
    for (int threads : thread_counts) {
        ms = median_ms(repeats, [&] {
            return sum(lr::portfolio_one_year(lc, k_first, n_increments, ages, pensions, discount, fewer, 1, threads).value);
        }, checksum);
        row("portfolio_one_year", std::to_string(fewer) + " scenarios x 1500 members", threads, ms, checksum);
    }
    const lr::PortfolioGroups groups = lr::one_year_groups(lc, n_increments, ages, pensions, discount);
    ms = median_ms(repeats, [&] {
        return lr::one_year_value(lc, k_first, n_increments, groups, discount, lc.k_last + lc.drift - 2.6 * lc.sigma);
    }, checksum);
    row("one_year_value", "exact quantile, 1500 members", 1, ms, checksum);
    return 0;
}
