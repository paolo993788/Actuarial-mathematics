// Stochastic mortality engine: Lee-Carter projections, cohort survival and
// life annuity valuation by Monte Carlo.
//
// Lee-Carter model (Lee and Carter, 1992) for the central death rate at age x
// in calendar year t:
//     ln m(x, t) = a_x + b_x k_t,
// with k_t a random walk with drift, k_t = k_{t-1} + d + sigma * eps_t.
// Within each year of age the force of mortality is constant, so the one-year
// death probability is q = 1 - exp(-m). The table is closed at the highest
// age (omega) with q = 1.
//
// Timing: the valuation date is the end of the last calibration year T. A
// policyholder aged x0 at valuation is aged x0 + h - 1 during projection year
// T + h (h = 1, 2, ...), which uses k_{T+h} (cohort, or diagonal, rates).
// A life annuity-due pays 1 at times t = 0, 1, ... while the annuitant is alive.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "parallel.hpp"
#include "random.hpp"

namespace lr {

struct LeeCarter {
    int age_min = 0;          // age of the first element of ax and bx
    std::vector<double> ax;   // ages age_min, ..., omega (already extrapolated)
    std::vector<double> bx;
    double k_last = 0.0;      // k_T, period index of the last calibration year
    double drift = 0.0;       // random walk drift d
    double sigma = 0.0;       // standard deviation of the innovations
    double drift_se = 0.0;    // standard error of d (0 = no parameter uncertainty)

    int omega() const { return age_min + static_cast<int>(ax.size()) - 1; }

    void validate() const {
        if (ax.empty() || ax.size() != bx.size()) throw std::invalid_argument("ax and bx must be non-empty and of equal length");
        for (std::size_t i = 0; i < ax.size(); ++i)
            if (!std::isfinite(ax[i]) || !std::isfinite(bx[i])) throw std::invalid_argument("ax and bx must be finite");
        if (!(sigma >= 0.0) || !(drift_se >= 0.0)) throw std::invalid_argument("sigma and drift_se must be non-negative");
    }

    // One-year survival probability p = exp(-m) at an integer age for period index k; 0 from the closing age.
    double survival_probability(int age, double k) const {
        if (age >= omega()) return 0.0;
        const std::size_t i = static_cast<std::size_t>(age - age_min);
        return std::exp(-std::exp(ax[i] + bx[i] * k));
    }

    double death_probability(int age, double k) const { return 1.0 - survival_probability(age, k); }
};

// Number of projection years until the table closes for a life aged age0.
inline int horizon_for(const LeeCarter& lc, int age0) {
    if (age0 < lc.age_min || age0 > lc.omega()) throw std::invalid_argument("age0 outside the age range of the table");
    return lc.omega() - age0 + 1;
}

// Survival probabilities S[0..H] of a life aged age0 along k_path[0..H-1],
// where k_path[h - 1] is the period index of projection year h.
// For a zero-year projection, only S[0] is needed.
inline void cohort_survival(const LeeCarter& lc, int age0, const double* k_path, int horizon, double* S) {
    if (S == nullptr || (horizon > 0 && k_path == nullptr))
        throw std::invalid_argument("cohort survival requires an output buffer and a period-index path for positive horizons");
    S[0] = 1.0;
    for (int h = 1; h <= horizon; ++h) S[h] = S[h - 1] * lc.survival_probability(age0 + h - 1, k_path[h - 1]);
}

inline double annuity_due(const double* S, const double* discount, int horizon) {
    double value = 0.0;
    for (int t = 0; t < horizon; ++t) value += S[t] * discount[t];
    return value;
}

// Period index of one scenario: the drift is drawn from N(d, drift_se^2) when drift_se > 0 (parameter
// uncertainty), then k follows the random walk.
inline void simulate_period_index(const LeeCarter& lc, Xoshiro256& rng, std::vector<double>& k) {
    const double drift = lc.drift + lc.drift_se * rng.normal();
    double kt = lc.k_last;
    for (double& value : k) value = (kt += drift + lc.sigma * rng.normal());
}

// Curtate lifetimes by inversion of the survival function: K is the number of t in 1..H with S(t) > u, so that
// P(K >= t) = S(t). A guide table (Chen and Asau, 1974) holds the smallest K of each of 64 equal cells of u;
// starting from there, a draw needs about one comparison where a binary search needs six.
class LifetimeSampler {
public:
    // `survival` holds S(0..horizon) with S(horizon) = 0 (closed table) and must outlive the sampler.
    void reset(const double* survival, int horizon) {
        survival_ = survival;
        int k = 0;
        for (std::size_t cell = cells; cell-- > 0;) {
            const double upper = static_cast<double>(cell + 1) / static_cast<double>(cells);
            while (k < horizon && survival[k + 1] >= upper) ++k;
            start_[cell] = k;
        }
    }

    std::size_t operator()(double u) const {
        int k = start_[static_cast<std::size_t>(u * static_cast<double>(cells))];
        while (survival_[k + 1] > u) ++k;  // ends at the latest at the closing age, where S = 0
        return static_cast<std::size_t>(k);
    }

private:
    static constexpr std::size_t cells = 64;
    const double* survival_ = nullptr;
    std::array<int, cells + 1> start_{};  // the last entry serves u = 1, which a rounded uniform variate can reach
};

// Calls fn(s, work) for each scenario s. Scenarios run in blocks that reuse one copy of the work arrays; every
// scenario has its own random stream, so the results depend neither on the blocks nor on the number of threads.
template <class Work, class Fn>
void for_each_scenario(std::size_t n, int n_threads, const Work& prototype, Fn&& fn) {
    constexpr std::size_t block = 128;
    parallel_for((n + block - 1) / block, n_threads, [&](std::size_t b) {
        Work work = prototype;
        for (std::size_t s = b * block, end = std::min(n, s + block); s < end; ++s) fn(s, work);
    });
}

// Present values of an annuity certain: value[k] = sum_{t=0}^{k} v(t), the payments to a life with curtate lifetime k.
inline std::vector<double> cumulative_discount(const std::vector<double>& discount, int horizon) {
    if (static_cast<int>(discount.size()) < horizon) throw std::invalid_argument("discount factors must cover the whole horizon");
    std::vector<double> value(horizon);
    std::partial_sum(discount.begin(), discount.begin() + horizon, value.begin());
    return value;
}

struct AnnuitySimulation {
    int horizon = 0;
    std::vector<double> pv_systematic;    // expected PV per policy in each scenario (infinitely large portfolio)
    std::vector<double> pv_portfolio;     // realised average PV per policy of a portfolio of n_lives
    std::vector<double> life_expectancy;  // curtate cohort life expectancy in each scenario
    std::vector<double> k_paths;          // (scenario, year) if requested
};

// Monte Carlo valuation of a life annuity-due of 1 per year. Scenario s uses its own random stream (seed, s). With
// n_lives > 0 the portfolio PV per policy is the average of sum_{t=0}^{K} v(t) over the simulated lifetimes K.
inline AnnuitySimulation simulate_annuity(const LeeCarter& lc, int age0, const std::vector<double>& discount,
                                          long long n_scenarios, long long n_lives, std::uint64_t seed,
                                          int n_threads = 0, bool keep_paths = false) {
    lc.validate();
    const int H = horizon_for(lc, age0);
    const std::vector<double> cum_v = cumulative_discount(discount, H);
    if (n_scenarios < 1 || n_lives < 0) throw std::invalid_argument("need n_scenarios >= 1 and n_lives >= 0");

    AnnuitySimulation out;
    out.horizon = H;
    const std::size_t n = static_cast<std::size_t>(n_scenarios);
    out.pv_systematic.assign(n, 0.0);
    out.life_expectancy.assign(n, 0.0);
    if (n_lives > 0) out.pv_portfolio.assign(n, 0.0);
    if (keep_paths) out.k_paths.assign(n * H, 0.0);

    struct Work {
        std::vector<double> k, S;
        LifetimeSampler lifetime;
    };
    for_each_scenario(n, n_threads, Work{std::vector<double>(H), std::vector<double>(H + 1), {}}, [&](std::size_t s, Work& w) {
        Xoshiro256 rng(seed, s);
        simulate_period_index(lc, rng, w.k);
        cohort_survival(lc, age0, w.k.data(), H, w.S.data());
        out.pv_systematic[s] = annuity_due(w.S.data(), discount.data(), H);
        out.life_expectancy[s] = std::accumulate(w.S.begin() + 1, w.S.end(), 0.0);
        if (keep_paths) std::copy(w.k.begin(), w.k.end(), out.k_paths.begin() + s * H);
        if (n_lives > 0) {
            w.lifetime.reset(w.S.data(), H);
            double total = 0.0;
            for (long long i = 0; i < n_lives; ++i) total += cum_v[w.lifetime(rng.uniform())];
            out.pv_portfolio[s] = total / static_cast<double>(n_lives);
        }
    });
    return out;
}

// ---------------------------------------------------------------------------
// Portfolios of annuitants with different ages and annual amounts.

struct PortfolioGroups {
    std::vector<int> ages;          // distinct ages, ascending
    std::vector<double> totals;     // total annual amount per distinct age
    std::vector<std::size_t> group; // group index of each member
};

inline PortfolioGroups group_by_age(const LeeCarter& lc, const std::vector<int>& ages, const std::vector<double>& amounts) {
    if (ages.size() != amounts.size() || ages.empty()) throw std::invalid_argument("ages and amounts must be non-empty and of equal length");
    PortfolioGroups g;
    g.ages = ages;
    std::sort(g.ages.begin(), g.ages.end());
    g.ages.erase(std::unique(g.ages.begin(), g.ages.end()), g.ages.end());
    for (int a : g.ages) horizon_for(lc, a);  // range check
    g.totals.assign(g.ages.size(), 0.0);
    g.group.resize(ages.size());
    for (std::size_t i = 0; i < ages.size(); ++i) {
        const std::size_t j = static_cast<std::size_t>(std::lower_bound(g.ages.begin(), g.ages.end(), ages[i]) - g.ages.begin());
        g.group[i] = j;
        g.totals[j] += amounts[i];
    }
    return g;
}

struct PortfolioSimulation {
    std::vector<double> pv_systematic;  // sum_i amount_i * a_{x_i} given the scenario
    std::vector<double> pv_realised;    // with simulated individual lifetimes (if requested)
};

// Scenario s draws the drift and the path of k exactly as simulate_annuity (same random stream), so a single-member
// portfolio reproduces it. Members share the scenario (systematic risk); with `idiosyncratic` each member's curtate
// lifetime is then drawn by inversion.
inline PortfolioSimulation simulate_portfolio(const LeeCarter& lc, const std::vector<int>& ages, const std::vector<double>& amounts,
                                              const std::vector<double>& discount, long long n_scenarios, bool idiosyncratic,
                                              std::uint64_t seed, int n_threads = 0) {
    lc.validate();
    const PortfolioGroups g = group_by_age(lc, ages, amounts);
    const int H_max = horizon_for(lc, g.ages.front());
    const std::vector<double> cum_v = cumulative_discount(discount, H_max);
    if (n_scenarios < 1) throw std::invalid_argument("need n_scenarios >= 1");

    PortfolioSimulation out;
    const std::size_t n = static_cast<std::size_t>(n_scenarios), n_ages = g.ages.size();
    out.pv_systematic.assign(n, 0.0);
    if (idiosyncratic) out.pv_realised.assign(n, 0.0);

    struct Work {
        std::vector<double> k, S;  // S holds one survival curve per age, each of H_max + 1 values
        std::vector<LifetimeSampler> lifetime;
    };
    const std::size_t stride = static_cast<std::size_t>(H_max) + 1;
    const Work prototype{std::vector<double>(H_max), std::vector<double>(n_ages * stride), std::vector<LifetimeSampler>(n_ages)};
    for_each_scenario(n, n_threads, prototype, [&](std::size_t s, Work& w) {
        Xoshiro256 rng(seed, s);
        simulate_period_index(lc, rng, w.k);
        double systematic = 0.0;
        for (std::size_t j = 0; j < n_ages; ++j) {
            const int H = horizon_for(lc, g.ages[j]);
            double* S = w.S.data() + j * stride;
            cohort_survival(lc, g.ages[j], w.k.data(), H, S);
            systematic += g.totals[j] * annuity_due(S, discount.data(), H);
            if (idiosyncratic) w.lifetime[j].reset(S, H);
        }
        out.pv_systematic[s] = systematic;
        if (idiosyncratic) {
            double realised = 0.0;
            for (std::size_t i = 0; i < ages.size(); ++i) realised += amounts[i] * cum_v[w.lifetime[g.group[i]](rng.uniform())];
            out.pv_realised[s] = realised;
        }
    });
    return out;
}

// ---------------------------------------------------------------------------
// One-year view of longevity trend risk (Richards, Currie and Ritchie, 2014): the next year's period index k_{T+1} is
// observed, the random-walk drift is re-estimated with the extra observation, d' = (k_{T+1} - k_first) / (n + 1), and
// the liability is revalued with the updated central projection.

// Value at time 0 of an annuity-due of 1 per year after the observation of k_{T+1} = k_next:
//     X = v(0) + p_{x0}(k_{T+1}) * sum_{j >= 0} S'(j) v(1 + j),
// where S' is the survival of the life aged x0 + 1 under k_{T+1} + h d'. X is a deterministic function of k_next, and
// k_next is normal with mean k_T + d and variance sigma^2 + drift_se^2. Where X falls as k_next rises, which is
// certain when no b_x is negative, its quantiles are exact and need no simulation: the quantile of X at level alpha
// is X at the quantile of k_next at level 1 - alpha.
inline double one_year_value(const LeeCarter& lc, double k_first, int n_increments, int age0,
                             const std::vector<double>& discount, double k_next) {
    const int H = horizon_for(lc, age0);
    const double drift = (k_next - k_first) / (n_increments + 1.0);
    double value = discount[0], survival = 1.0;
    for (int t = 1; t < H; ++t) {
        survival *= lc.survival_probability(age0 + t - 1, k_next + (t - 1) * drift);
        value += survival * discount[static_cast<std::size_t>(t)];
    }
    return value;
}

// The same for a portfolio: sum_i amount_i X_{x_i}(k_next).
inline double one_year_value(const LeeCarter& lc, double k_first, int n_increments, const PortfolioGroups& g,
                             const std::vector<double>& discount, double k_next) {
    double value = 0.0;
    for (std::size_t j = 0; j < g.ages.size(); ++j)
        value += g.totals[j] * one_year_value(lc, k_first, n_increments, g.ages[j], discount, k_next);
    return value;
}

inline PortfolioGroups one_year_groups(const LeeCarter& lc, int n_increments, const std::vector<int>& ages,
                                       const std::vector<double>& amounts, const std::vector<double>& discount) {
    lc.validate();
    PortfolioGroups g = group_by_age(lc, ages, amounts);
    if (g.ages.back() >= lc.omega()) throw std::invalid_argument("ages must be below the closing age");
    if (static_cast<int>(discount.size()) < horizon_for(lc, g.ages.front()))
        throw std::invalid_argument("discount factors must cover the whole horizon");
    if (n_increments < 1) throw std::invalid_argument("need n_increments >= 1");
    return g;
}

struct OneYearRecalibration {
    double best_estimate = 0.0;       // value at time 0 with the central projection k_{T+h} = k_T + h d
    std::vector<double> value;        // value at time 0 after one simulated year and re-estimation of the drift
    std::vector<double> k_next;       // simulated k_{T+1}
    std::vector<double> drift_next;   // re-estimated drift
};

// Simulation of the one-year view for a portfolio; every member shares the scenario.
inline OneYearRecalibration portfolio_one_year(const LeeCarter& lc, double k_first, int n_increments, const std::vector<int>& ages,
                                               const std::vector<double>& amounts, const std::vector<double>& discount,
                                               long long n_scenarios, std::uint64_t seed, int n_threads = 0) {
    const PortfolioGroups g = one_year_groups(lc, n_increments, ages, amounts, discount);
    if (n_scenarios < 1) throw std::invalid_argument("need n_scenarios >= 1");

    OneYearRecalibration out;
    std::vector<double> k(horizon_for(lc, g.ages.front())), S(k.size() + 1);
    for (std::size_t h = 0; h < k.size(); ++h) k[h] = lc.k_last + static_cast<double>(h + 1) * lc.drift;
    for (std::size_t j = 0; j < g.ages.size(); ++j) {
        const int H = horizon_for(lc, g.ages[j]);
        cohort_survival(lc, g.ages[j], k.data(), H, S.data());
        out.best_estimate += g.totals[j] * annuity_due(S.data(), discount.data(), H);
    }
    const std::size_t n = static_cast<std::size_t>(n_scenarios);
    out.value.assign(n, 0.0);
    out.k_next.assign(n, 0.0);
    out.drift_next.assign(n, 0.0);
    struct Work {};
    for_each_scenario(n, n_threads, Work{}, [&](std::size_t s, Work&) {
        Xoshiro256 rng(seed, s);
        const double drift = lc.drift + lc.drift_se * rng.normal();
        const double k_next = lc.k_last + drift + lc.sigma * rng.normal();
        out.value[s] = one_year_value(lc, k_first, n_increments, g, discount, k_next);
        out.k_next[s] = k_next;
        out.drift_next[s] = (k_next - k_first) / (n_increments + 1.0);
    });
    return out;
}

// One-year view of an annuity-due of 1 per year to a life aged age0.
inline OneYearRecalibration one_year_recalibration(const LeeCarter& lc, double k_first, int n_increments, int age0,
                                                   const std::vector<double>& discount, long long n_scenarios,
                                                   std::uint64_t seed, int n_threads = 0) {
    return portfolio_one_year(lc, k_first, n_increments, {age0}, {1.0}, discount, n_scenarios, seed, n_threads);
}

}  // namespace lr
