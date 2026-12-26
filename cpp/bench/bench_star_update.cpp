// Update-throughput benchmark for the 3-star workload.
// Three column streams of 10^6 integer keys each (10^4 distinct values) are
// inserted into, at EQUAL stored state of 4,096 B per column (double counters):
//   (1) CCS         shared (h, g) for the whole star, complex double counters,
//                   width w = 256 (256 x 2 x 8 B), roots from a precomputed table;
//   (2) per-edge    one position hash (shared across columns) and two sign hashes
//                   per item, real double counters, width 512 (512 x 8 B);
//   (3) CountSketch x3 independent (h, g) per column, real double counters,
//                   width 512 (512 x 8 B) -- a throughput reference, since a
//                   single Count Sketch answers no star.
// Five repetitions, median throughput, per-item hash-call counts, and a
// checksum of the final state so the compiler cannot elide the updates.
#include <cstdio>
#include <cstdint>
#include <vector>
#include <chrono>
#include <random>
#include <cmath>
#include <algorithm>
#include "MurmurHash.h"

static inline uint32_t h32(uint32_t key, uint32_t seed) {
    uint32_t out;
    MurmurHash3_x86_32(&key, 4, seed, &out);
    return out;
}

int main() {
    const int W = 256, W2 = 512, P = 3;
    const long long N = 1000000;
    const uint32_t SEED = 42;
    const int REP = 5;

    std::vector<std::vector<uint32_t>> cols(P);
    std::mt19937_64 rng(SEED);
    for (int c = 0; c < P; ++c) {
        cols[c].reserve(N);
        for (long long i = 0; i < N; ++i)
            cols[c].push_back(uint32_t(rng() % 10000));
    }

    // precomputed root table (what an implementation actually uses)
    double RT[P][2];
    for (int r = 0; r < P; ++r) {
        RT[r][0] = std::cos(2.0 * M_PI * r / P);
        RT[r][1] = std::sin(2.0 * M_PI * r / P);
    }

    auto med = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    // (1) CCS: 2 hash calls per item (shared position + shared root index)
    std::vector<double> t_ccs;
    double chk_ccs = 0.0;
    for (int rep = 0; rep < REP; ++rep) {
        std::vector<double> re((size_t)W * P, 0.0), im((size_t)W * P, 0.0);
        auto t0 = std::chrono::steady_clock::now();
        for (int c = 0; c < P; ++c)
            for (uint32_t k : cols[c]) {
                uint32_t hv = h32(k, SEED);
                uint32_t r = h32(k, SEED + 991) % P;
                double* cell_re = &re[(size_t)c * W + (hv % W)];
                double* cell_im = &im[(size_t)c * W + (hv % W)];
                *cell_re += RT[r][0]; *cell_im += RT[r][1];
            }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        t_ccs.push_back(P * N / sec);
        for (double x : re) chk_ccs += x;
        for (double x : im) chk_ccs += x;
    }

    // (2) per-edge: 3 hash calls per item (shared position + two edge signs)
    std::vector<double> t_pe;
    double chk_pe = 0.0;
    for (int rep = 0; rep < REP; ++rep) {
        std::vector<double> cnt((size_t)W2 * P, 0.0);
        auto t0 = std::chrono::steady_clock::now();
        for (int c = 0; c < P; ++c)
            for (uint32_t k : cols[c]) {
                uint32_t hv = h32(k, SEED);          // position shared across columns
                double s01 = 2.0 * (h32(k, SEED + 11) & 1) - 1.0;
                double s02 = 2.0 * (h32(k, SEED + 13) & 1) - 1.0;
                double sign = (c == 0) ? s01 * s02 : (c == 1 ? s01 : s02);
                cnt[(size_t)c * W2 + (hv % W2)] += sign;
            }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        t_pe.push_back(P * N / sec);
        for (double x : cnt) chk_pe += x;
    }

    // (3) three independent CountSketches: 2 hash calls per item
    std::vector<double> t_cs;
    double chk_cs = 0.0;
    for (int rep = 0; rep < REP; ++rep) {
        std::vector<double> cnt((size_t)W2 * P, 0.0);
        auto t0 = std::chrono::steady_clock::now();
        for (int c = 0; c < P; ++c)
            for (uint32_t k : cols[c]) {
                uint32_t hv = h32(k, SEED + c * 17);
                uint32_t sg = h32(k, SEED + c * 31 + 5);
                cnt[(size_t)c * W2 + (hv % W2)] += 2.0 * (sg & 1) - 1.0;
            }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        t_cs.push_back(P * N / sec);
        for (double x : cnt) chk_cs += x;
    }

    std::printf("CCS 3-star      : %8.2f M items/s (median of %d)  hash calls/item = 2 (shared)\n",
                med(t_ccs) / 1e6, REP);
    std::printf("per-edge 3-star : %8.2f M items/s (median of %d)  hash calls/item = 3\n",
                med(t_pe) / 1e6, REP);
    std::printf("CountSketch x3  : %8.2f M items/s (median of %d)  hash calls/item = 2 (independent)\n",
                med(t_cs) / 1e6, REP);
    std::printf("state checksums : CCS=%.4f per-edge=%.4f CSx3=%.4f\n", chk_ccs, chk_pe, chk_cs);
    return 0;
}
