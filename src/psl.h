// SuBPIR 共用层。把列切为块，生成三槽映射与解码计划，构建提示矩阵并执行在线 RLWE 查询与恢复。
// Ospery: PSL (Peelable Superposition Layout) batch PIR, used for BOTH rounds.
//
// Database: C columns of arbitrary byte length. Column c is cut into W-byte blocks (last block zero-padded); blocks get global
// ids g = start[c] .. start[c+1]-1. A public pseudo-random PERMUTATION maps every block id to a DISTINCT 3-subset of the NB
// answer bins (no two blocks share the same 3 bins). The answer has rows = NB * W coefficients (bin b, byte t).
// Query: ONE RLWE ciphertext vector (one coefficient per column), message 1 on the selected columns, 0 elsewhere.
// Server: for every column c with query coefficient k_c and every block g of c: the W bytes of g are multiplied by k_c once and
//         added into the 3 bins of g. Answer y = M c0 (M: rows x C, M[(b,t),c] = sum of byte t of the blocks of c in bin b).
// Client: y + H s = Delta * (M m) + noise, decrypted mod 256 = the sum of the selected blocks of every bin; peeling (IBLT-like)
//         recovers every selected block; if peeling stalls, the stalled core is solved by Gaussian elimination over Z_256
//         (odd pivots). The client runs the same procedure on the public block positions BEFORE it queries (make_plan).
// Ablation: raw byte patterns, no data-dependent mu offset, no query truncation, full-modulus RNS responses.
// The existing int8_t arithmetic representation is retained; decoding is modulo 256.
#pragma once
#ifdef OSPERY_SUBPIR_SEAL
#include "subpir_seal/online_ring.h"
#else
#include "he.h"
#endif
#include <array>
#include <functional>
#include <memory>
#include <random>
#include <unordered_map>
#if defined(__linux__)
#include <sys/random.h>
#endif

constexpr u32 W = 32;            // block size in bytes = answer coefficients per bin
constexpr double SIGMA = 3.2;    // RLWE error standard deviation

inline u64 mix64(u64 x) { x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31); }

// operating-system entropy (rng=os): getrandom on Linux, arc4random_buf on macOS
inline void os_random(void* p, size_t n) {
#if defined(__APPLE__)
    arc4random_buf(p, n);
#elif defined(__linux__)
    u8* b = (u8*)p; while (n) { ssize_t r = getrandom(b, n, 0); if (r <= 0) { fprintf(stderr, "getrandom failed\n"); exit(1); } b += r; n -= (size_t)r; }
#else
    std::random_device rd; u8* b = (u8*)p; for (size_t i = 0; i < n; ++i) b[i] = (u8)rd();
#endif
}
inline u64 os_u64() { u64 x; os_random(&x, 8); return x; }

// client randomness: backend PRG (native AES-CTR or SEAL PRG); ternary secret and rounded Gaussian errors (Box-Muller)
struct Rand {
    PRG g; bool has = false; double spare = 0;
    Rand(u64 k0, u64 k1) : g(k0, k1) {}
    u64 next() { return g.next(); }
    double unif() { return ((double)(next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }   // (0, 1)
    int ternary() { for (;;) { u64 x = next(); for (int i = 0; i < 32; ++i) { u32 b = (u32)(x >> (2 * i)) & 3; if (b < 3) return (int)b - 1; } } }
    i64 gauss() {
        if (has) { has = false; return llround(spare); }
        const double u1 = unif(), u2 = unif(), r = SIGMA * std::sqrt(-2.0 * std::log(u1)), a = 6.283185307179586 * u2;
        spare = r * std::sin(a); has = true; return llround(r * std::cos(a));
    }
};

// Public injective map: block id g (< C(NB,3)) -> distinct 3-subset {a < b < c} of [0, NB).
// 6-round Feistel permutation on 2*hb bits (round function = splitmix64 of the half and a round key derived from the public
// seed), cycle-walking into [0, C(NB,3)), then unranking in the combinatorial number system. Bijective, hence no two blocks
// ever share the same 3 bins.
// 把全局块编号映射到互异的无序三元组，查询和解码均使用这一公共映射。
struct TriplePRP {
    u32 NB = 0; u64 C3 = 0, mask = 0; int hb = 1; u64 key[6] = {0, 0, 0, 0, 0, 0};
    static u64 c3(u64 x) { return x < 3 ? 0 : x * (x - 1) * (x - 2) / 6; }
    static u64 c2(u64 x) { return x < 2 ? 0 : x * (x - 1) / 2; }
    void init(u32 NB_, u64 seed) {
        NB = NB_; C3 = c3(NB); int bits = 2; while (bits < 62 && (1ull << bits) < C3) ++bits; if (bits & 1) ++bits;
        hb = bits / 2; mask = (1ull << hb) - 1; for (int r = 0; r < 6; ++r) key[r] = mix64(seed * 0x9E3779B97F4A7C15ull + 0x5851F42D4C957F2Dull * (r + 1));
    }
    u64 perm(u64 x) const { u64 L = x >> hb, R = x & mask; for (int r = 0; r < 6; ++r) { u64 t = L ^ (mix64(R ^ key[r]) & mask); L = R; R = t; } return (L << hb) | R; }
    u64 index(u64 g) const { u64 x = g; do { x = perm(x); } while (x >= C3); return x; }
    void triple(u64 g, u32 r[3]) const {
        u64 x = index(g);
        u64 c = (u64)std::cbrt(6.0 * (double)x); while (c3(c + 1) <= x) ++c; while (c > 0 && c3(c) > x) --c; x -= c3(c);
        u64 b = (u64)std::sqrt(2.0 * (double)x); while (c2(b + 1) <= x) ++b; while (b > 0 && c2(b) > x) --b; x -= c2(b);
        r[0] = (u32)x; r[1] = (u32)b; r[2] = (u32)c;
    }
};

// ---------------------------------------------------------------- client: decodability plan and decoding ----------------
struct Plan { bool ok = false; std::vector<std::array<u32, 3>> tri; std::vector<std::pair<u32, u32>> order; std::vector<u32> core; };
struct PlanWS { std::vector<u32> deg, touched, stack; std::vector<u64> ids; void init(u32 NB) { deg.assign(NB, 0); ids.assign(NB, 0); } };

// full column rank mod 2 of the core's 0/1 incidence matrix (rows = bins touched by the core) <=> Z_256 elimination succeeds
inline bool gf2_full_rank(const std::vector<std::array<u32, 3>>& tri, const std::vector<u32>& core) {
    std::unordered_map<u32, u32> ri; std::vector<std::vector<u64>> M; const size_t K = core.size(), nw = (K + 63) / 64;
    for (size_t j = 0; j < K; ++j) for (u32 b : tri[core[j]]) { auto it = ri.find(b); u32 r;
        if (it == ri.end()) { r = (u32)M.size(); ri[b] = r; M.emplace_back(nw, 0); } else r = it->second; M[r][j / 64] |= 1ull << (j % 64); }
    size_t rank = 0;
    for (size_t j = 0; j < K; ++j) { size_t p = rank; while (p < M.size() && !((M[p][j / 64] >> (j % 64)) & 1)) ++p; if (p == M.size()) return false;
        std::swap(M[p], M[rank]); for (size_t i = 0; i < M.size(); ++i) if (i != rank && ((M[i][j / 64] >> (j % 64)) & 1)) for (size_t w = 0; w < nw; ++w) M[i][w] ^= M[rank][w];
        ++rank; }
    return true;
}
// blocks: the global ids of all blocks of the selected columns (distinct). Uses only public information.
inline Plan make_plan(const TriplePRP& P, const std::vector<u64>& blocks, u64 budget, PlanWS& ws) {
    Plan pl; if (blocks.size() > budget) return pl; const size_t nb = blocks.size(); pl.tri.resize(nb); ws.touched.clear(); ws.stack.clear();
    for (size_t i = 0; i < nb; ++i) { u32 t[3]; P.triple(blocks[i], t); pl.tri[i] = {t[0], t[1], t[2]};
        for (u32 b : t) { if (ws.deg[b]++ == 0) ws.touched.push_back(b); ws.ids[b] += i; } }
    for (u32 b : ws.touched) if (ws.deg[b] == 1) ws.stack.push_back(b);
    std::vector<char> alive(nb, 1);
    while (!ws.stack.empty()) { const u32 b = ws.stack.back(); ws.stack.pop_back(); if (ws.deg[b] != 1) continue;
        const u32 i = (u32)ws.ids[b]; alive[i] = 0; pl.order.push_back({i, b});
        for (u32 b2 : pl.tri[i]) { --ws.deg[b2]; ws.ids[b2] -= i; if (ws.deg[b2] == 1) ws.stack.push_back(b2); } }
    for (size_t i = 0; i < nb; ++i) if (alive[i]) pl.core.push_back((u32)i);
    for (u32 b : ws.touched) { ws.deg[b] = 0; ws.ids[b] = 0; }
    pl.ok = pl.core.empty() || gf2_full_rank(pl.tri, pl.core);
    return pl;
}
inline u8 inv256(u8 a) { u8 x = a; for (int i = 0; i < 4; ++i) x = (u8)(x * (u8)(2 - (u8)(a * x))); return x; }
// ans: decrypted answer (NB x W bytes, mod 256; consumed). val: the selected blocks in plan order (nb x W, centred bytes).
// Returns false if the answer is not exactly explained by the selected blocks (every bin must end at zero).
inline bool decode(const Plan& pl, std::vector<u8>& ans, std::vector<u8>& val) {
    const size_t nb = pl.tri.size(); val.assign(nb * W, 0);
    auto sub = [&](u32 i) { const u8* v = &val[(size_t)i * W]; for (u32 b : pl.tri[i]) { u8* a = &ans[(size_t)b * W]; for (u32 t = 0; t < W; ++t) a[t] = (u8)(a[t] - v[t]); } };
    for (auto& o : pl.order) { memcpy(&val[(size_t)o.first * W], &ans[(size_t)o.second * W], W); sub(o.first); }
    if (!pl.core.empty()) {   // Gaussian elimination over Z_256 on the stalled core (odd pivots)
        std::unordered_map<u32, u32> ri; std::vector<u32> rb; const size_t K = pl.core.size();
        for (u32 j : pl.core) for (u32 b : pl.tri[j]) if (!ri.count(b)) { ri[b] = (u32)rb.size(); rb.push_back(b); }
        const size_t R = rb.size(); std::vector<u8> A(R * K, 0), B(R * W);
        for (size_t j = 0; j < K; ++j) for (u32 b : pl.tri[pl.core[j]]) A[ri[b] * K + j] = (u8)(A[ri[b] * K + j] + 1);
        for (size_t r = 0; r < R; ++r) memcpy(&B[r * W], &ans[(size_t)rb[r] * W], W);
        std::vector<size_t> pc(K); size_t rank = 0;
        for (size_t j = 0; j < K; ++j) {
            size_t p = rank; while (p < R && !(A[p * K + j] & 1)) ++p; if (p == R) return false;
            if (p != rank) { std::swap_ranges(&A[p * K], &A[p * K] + K, &A[rank * K]); std::swap_ranges(&B[p * W], &B[p * W] + W, &B[rank * W]); }
            const u8 iv = inv256(A[rank * K + j]); for (size_t x = 0; x < K; ++x) A[rank * K + x] = (u8)(A[rank * K + x] * iv); for (u32 t = 0; t < W; ++t) B[rank * W + t] = (u8)(B[rank * W + t] * iv);
            for (size_t i = 0; i < R; ++i) { const u8 f = A[i * K + j]; if (i == rank || !f) continue;
                for (size_t x = 0; x < K; ++x) A[i * K + x] = (u8)(A[i * K + x] - f * A[rank * K + x]); for (u32 t = 0; t < W; ++t) B[i * W + t] = (u8)(B[i * W + t] - f * B[rank * W + t]); }
            pc[j] = rank++;
        }
        for (size_t j = 0; j < K; ++j) memcpy(&val[(size_t)pl.core[j] * W], &B[pc[j] * W], W);
        for (u32 j : pl.core) sub(j);
    }
    for (u8 x : ans) if (x) return false;
    return true;
}

// ---------------------------------------------------------------- one PSL database (server + client) --------------------
using ColStream = std::function<void(const std::function<void(u32, const u8*, size_t)>&)>;   // calls cb(column, bytes, n) in any order

// 一轮 PIR 的库状态，持有布局、块内容、桶表、环参数与服务器工作区。
struct PslDb {
    std::string name; u32 N = 4096, C = 0, NB = 0, nb_floor = 0, rows = 0, TB = 0; u64 TOT = 0, budget = 0; double alpha = 1.4;
    int L = 0, T = -1, ms = 0, shift = 0, mu = 0; u64 a_seed = 0, pos_seed = 0;
    std::vector<u64> start; std::vector<int8_t> X; std::vector<uint16_t> R16; std::vector<u32> R32; TriplePRP P;
    std::unique_ptr<Ring> Rg; std::vector<u32> a_ntt, hint; double Smax = 0, sig_bits = 0, bnd_bits = 0;
    mutable std::vector<std::vector<i64>> acc; double t_fill = 0, t_tab = 0, t_noise = 0, t_hint = 0;

    u64 nblk(u32 c) const { return start[c + 1] - start[c]; }
    u32 bin(u64 g, int k) const { return R16.empty() ? R32[3 * g + k] : R16[3 * g + k]; }
    double table_MB() const { return (R16.size() * 2.0 + R32.size() * 4.0) / 1e6; }
    double store_MB() const { return X.size() / 1e6 + table_MB(); }
    double up_MB() const { return (double)TB * N * (30.0 * L - T) / 8 / 1e6; }   // c0 coefficients, T low bits truncated
    double down_MB() const { return (double)rows * L * 30 / 8 / 1e6; }          // full RNS response, 30 bits per limb

    // lens[c] = bytes of column c; budget = largest number of selected blocks per query (public); NB = ceil(alpha * budget)
    void layout(const std::vector<u64>& lens, u64 budget_, double alpha_, u64 seed) {
        C = (u32)lens.size(); start.assign(C + 1, 0); for (u32 c = 0; c < C; ++c) start[c + 1] = start[c] + (lens[c] + W - 1) / W;
        TOT = start[C]; budget = budget_; alpha = alpha_; NB = std::max<u32>(3, (u32)std::ceil(alpha * (double)budget));
        nb_floor = 3; while (TriplePRP::c3(nb_floor) < TOT) ++nb_floor;   // distinct triples need C(NB,3) >= number of blocks
        if (NB < nb_floor) NB = nb_floor;
        rows = NB * W; TB = (C + N - 1) / N; pos_seed = seed; P.init(NB, seed);
        if (TOT > P.C3) { fprintf(stderr, "%s: %llu blocks exceed the C(NB,3) = %llu distinct bin triples (raise the budget)\n", name.c_str(), (unsigned long long)TOT, (unsigned long long)P.C3); exit(1); }
        if (TOT >= (1ull << 32)) { fprintf(stderr, "%s: more than 2^32 blocks\n", name.c_str()); exit(1); }
    }
    // No mu optimization: store the original byte patterns; empty slots and final-block padding remain zero.
    void fill(const std::vector<u64>& lens, int mu_, const ColStream& stream) {
        (void)mu_; mu = 0;
        double t0 = now(); X.assign((size_t)TOT * W, 0); u8* raw = (u8*)X.data(); std::vector<u64> cur(C, 0);
        stream([&](u32 c, const u8* p, size_t n) { if (c >= C || cur[c] + n > lens[c]) { fprintf(stderr, "%s: column %u overflow\n", name.c_str(), c); exit(1); }
            memcpy(raw + start[c] * W + cur[c], p, n); cur[c] += n; });
        for (u32 c = 0; c < C; ++c) if (cur[c] != lens[c]) { fprintf(stderr, "%s: column %u has %llu of %llu bytes\n", name.c_str(), c, (unsigned long long)cur[c], (unsigned long long)lens[c]); exit(1); }
        t_fill = now() - t0;
    }
    // server: cache of the public block -> bins map (6 or 12 bytes per block; the client recomputes it from the public seed)
    void tables() {
        double t0 = now();
        if (NB <= 65536) { R16.resize(3 * TOT);
#pragma omp parallel for schedule(static) if (omp_top())
            for (long g = 0; g < (long)TOT; ++g) { u32 r[3]; P.triple((u64)g, r); for (int k = 0; k < 3; ++k) R16[3 * g + k] = (uint16_t)r[k]; } }
        else { R32.resize(3 * TOT);
#pragma omp parallel for schedule(static) if (omp_top())
            for (long g = 0; g < (long)TOT; ++g) { u32 r[3]; P.triple((u64)g, r); for (int k = 0; k < 3; ++k) R32[3 * g + k] = r[k]; } }
        t_tab = now() - t0;
    }
    // Smax = max over answer coefficients of sum_c M[(b,t),c]^2 (exact, from the database)
    void noise() {
        double t0 = now(); std::vector<double> S(rows, 0.0);
#pragma omp parallel if (omp_top())
        { std::vector<double> Sl(rows, 0.0); std::vector<std::pair<u32, u64>> v; i64 sum[W];
#pragma omp for schedule(dynamic, 256)
          for (long c = 0; c < (long)C; ++c) { v.clear(); for (u64 g = start[c]; g < start[c + 1]; ++g) for (int k = 0; k < 3; ++k) v.push_back({bin(g, k), g});
              std::sort(v.begin(), v.end());
              for (size_t i = 0; i < v.size();) { size_t j = i; std::fill(sum, sum + W, 0);
                  while (j < v.size() && v[j].first == v[i].first) { const int8_t* x = &X[v[j].second * W]; for (u32 t = 0; t < W; ++t) sum[t] += x[t]; ++j; }
                  double* s = &Sl[(size_t)v[i].first * W]; for (u32 t = 0; t < W; ++t) s[t] += (double)sum[t] * sum[t]; i = j; } }
#pragma omp critical
          for (u32 r = 0; r < rows; ++r) S[r] += Sl[r]; }
        Smax = *std::max_element(S.begin(), S.end()); t_noise = now() - t0;
    }
    // Same 7-sigma rule, one-bit margin, candidate limb counts and rounded-hint bound as V3.
    // Query truncation and response switching are disabled, so no response-rounding term is present.
    // Retain V3's conservative T=0 variance term (1/12), even though the query is transmitted exactly.
    int margin = 1;
    void params(int L_, int T_, int ms_, int lshift, int margin_) {
        if ((L_ != 0 && L_ != 1 && L_ != 2) || (T_ != -1 && T_ != 0) || ms_ != 0) {
            fprintf(stderr, "%s: V3-1 requires T=0 and full-modulus responses (ms override disabled)\n", name.c_str()); exit(1);
        }
        margin = margin_; int bL = 0;
        for (int Lc = (L_ ? L_ : 1); Lc <= (L_ ? L_ : 2); ++Lc) {
            Ring tmp(N, Lc); const double Qd = (double)tmp.Q, bnd = Qd / 512, sh = Lc > 1 ? lshift : 0;
            const double herr = sh ? 7.0 * std::ldexp(1.0, (int)sh - 1) / std::sqrt(3.0) * std::sqrt(2.0 * N / 3) : 0.0, drnd = 128.0 * 64;
            const double sg = 7.0 * std::sqrt((SIGMA * SIGMA + 1.0 / 12.0) * std::max(Smax, 1.0));
            if (std::ldexp(sg + herr + drnd, margin) > bnd) continue;
            bL = Lc; shift = (int)sh; break;
        }
        if (!bL) { fprintf(stderr, "%s: no parameters fit the noise budget (Smax = 2^%.1f)\n", name.c_str(), log2(Smax)); exit(1); }
        L = bL; T = 0; ms = 30 * L; Rg.reset(new Ring(N, L));
        sig_bits = log2(7.0 * std::sqrt((SIGMA * SIGMA + 1.0 / 12.0) * std::max(Smax, 1.0))); bnd_bits = log2((double)Rg->Q / 512);
        a_ntt.assign((size_t)TB * Rg->sz(), 0); PRG pub(a_seed);
        for (u32 g = 0; g < TB; ++g) { Rg->uniform(&a_ntt[(size_t)g * Rg->sz()], pub); Rg->fwd(&a_ntt[(size_t)g * Rg->sz()]); }
    }
    // hint H (rows x L x N): H[(b,t)] = coefficients of sum_G w_{b,t,G} * a_G read backwards, w_{b,t,G}(X) = sum_{c in G} M[(b,t),c] X^{c mod N};
    // then H s = sum_c M[(b,t),c] (a s)_{N-1-c mod N}, which the client adds to the answer (via LinPIR) to remove -a s.
    void make_hint() {
        double t0 = now(); const Ring& R = *Rg; const size_t sz = R.sz();
        std::vector<u64> off(NB + 1, 0); for (u64 g = 0; g < TOT; ++g) for (int k = 0; k < 3; ++k) ++off[bin(g, k) + 1];
        for (u32 b = 0; b < NB; ++b) off[b + 1] += off[b];
        std::vector<u32> lst(3 * TOT), col(TOT); { std::vector<u64> cur(off.begin(), off.end() - 1); for (u64 g = 0; g < TOT; ++g) for (int k = 0; k < 3; ++k) lst[cur[bin(g, k)]++] = (u32)g; }
#pragma omp parallel for schedule(dynamic, 1024) if (omp_top())
        for (long c = 0; c < (long)C; ++c) for (u64 g = start[c]; g < start[c + 1]; ++g) col[g] = (u32)c;
        hint.assign((size_t)rows * sz, 0);
#pragma omp parallel if (omp_top())
        { std::vector<u64> ac((size_t)W * sz); std::vector<u32> v((size_t)W * sz), tmp(N);
#pragma omp for schedule(dynamic, 1)
          for (long b = 0; b < (long)NB; ++b) {
              std::fill(ac.begin(), ac.end(), 0); u64 i = off[b], ng = 0;
              while (i < off[b + 1]) {
                  const u32 G = col[lst[i]] / N; std::fill(v.begin(), v.end(), 0); u64 j = i;
                  for (; j < off[b + 1] && col[lst[j]] / N == G; ++j) { const u64 g = lst[j]; const u32 pos = col[g] % N; const int8_t* x = &X[g * W];
                      for (u32 t = 0; t < W; ++t) for (int li = 0; li < L; ++li) { u32& e = v[(size_t)t * sz + (size_t)li * N + pos]; e = (u32)((e + R.small(x[t], li)) % R.qs[li]); } }
                  for (u32 t = 0; t < W; ++t) for (int li = 0; li < L; ++li) { u32* vv = &v[(size_t)t * sz + (size_t)li * N]; R.ntt[li].fwd(vv);
                      const u32* an = &a_ntt[(size_t)G * sz + (size_t)li * N]; u64* a = &ac[(size_t)t * sz + (size_t)li * N]; for (u32 k = 0; k < N; ++k) a[k] += (u64)vv[k] * an[k]; }
                  if (++ng % 8 == 0) for (u32 t = 0; t < W; ++t) for (int li = 0; li < L; ++li) { u64* a = &ac[(size_t)t * sz + (size_t)li * N]; for (u32 k = 0; k < N; ++k) a[k] %= R.qs[li]; }
                  i = j;
              }
              for (u32 t = 0; t < W; ++t) for (int li = 0; li < L; ++li) { const u64* a = &ac[(size_t)t * sz + (size_t)li * N];
                  for (u32 k = 0; k < N; ++k) tmp[k] = (u32)(a[k] % R.qs[li]); R.ntt[li].inv(tmp.data());
                  u32* h = &hint[((size_t)b * W + t) * sz + (size_t)li * N]; for (u32 k = 0; k < N; ++k) h[k] = tmp[N - 1 - k]; }
          } }
        t_hint = now() - t0;
    }
    // client: RLWE c0 = -a_G s + e + Delta m for every block of N columns (column c at coefficient N-1-(c mod N) of polynomial
    // c / N), Delta = floor(Q / 256). All RNS coefficients are transmitted without truncation.
    std::vector<u32> query(const std::vector<int8_t>& s, const std::vector<u32>& cols, Rand& rnd) const {
        const Ring& R = *Rg; const size_t sz = R.sz(); std::vector<u32> sn(sz), tmp(sz), c0((size_t)TB * sz);
        for (int li = 0; li < L; ++li) for (u32 r = 0; r < N; ++r) sn[(size_t)li * N + r] = R.small(s[r], li);
        R.fwd(sn.data()); const u128 Dl = R.Q / 256; std::vector<std::vector<u32>> sel(TB); for (u32 c : cols) sel[c / N].push_back(c % N);
        for (u32 G = 0; G < TB; ++G) { u32* p = &c0[(size_t)G * sz];
            for (u32 r = 0; r < N; ++r) { const i64 e = rnd.gauss(); for (int li = 0; li < L; ++li) p[(size_t)li * N + r] = R.small(e, li); }
            for (u32 j : sel[G]) for (int li = 0; li < L; ++li) { u32& x = p[(size_t)li * N + N - 1 - j]; x = (u32)((x + (u64)(Dl % R.qs[li])) % R.qs[li]); }
            memcpy(tmp.data(), &a_ntt[(size_t)G * sz], 4 * sz); R.mul(tmp.data(), sn.data()); R.inv(tmp.data()); R.sub(p, tmp.data());
        }
        return c0;
    }
    template <class RT, int LL> void pass(const RT* Rt, const u32* coef) const {
#pragma omp parallel if (omp_top())
        { i64* A = acc[omp_tid()].data(); std::fill(A, A + (size_t)LL * rows, 0); u64 since = 0; const Ring& R = *Rg;
#pragma omp for schedule(dynamic, 64)
          for (long c = 0; c < (long)C; ++c) {
              int32_t k[LL]; for (int li = 0; li < LL; ++li) k[li] = (int32_t)coef[(size_t)c * LL + li];
              for (u64 g = start[c]; g < start[c + 1]; ++g) { const int8_t* x = &X[g * W]; const RT* r = &Rt[3 * g];
                  for (int li = 0; li < LL; ++li) { i64* a0 = A + (size_t)li * rows + (size_t)r[0] * W; i64* a1 = A + (size_t)li * rows + (size_t)r[1] * W; i64* a2 = A + (size_t)li * rows + (size_t)r[2] * W;
                      const i64 kk = k[li];
                      for (u32 t = 0; t < W; ++t) { const i64 v = kk * (i64)x[t]; a0[t] += v; a1[t] += v; a2[t] += v; } } }
              since += start[c + 1] - start[c];
              if (since > (1u << 22)) { since = 0; for (int li = 0; li < LL; ++li) { i64* a = A + (size_t)li * rows; const i64 q = R.qs[li]; for (u32 e = 0; e < rows; ++e) a[e] %= q; } } } }
    }
    // server: one pass over the database; return every full-modulus RNS limb without switching.
    std::vector<u32> server(const std::vector<u32>& c0) const {
        const Ring& R = *Rg; const size_t sz = R.sz(); std::vector<u32> coef((size_t)C * L);
#pragma omp parallel for schedule(static) if (omp_top())
        for (long c = 0; c < (long)C; ++c) for (int li = 0; li < L; ++li) coef[(size_t)c * L + li] = c0[(size_t)(c / N) * sz + (size_t)li * N + (N - 1 - c % N)];
        const int NTH = omp_threads(); if ((int)acc.size() != NTH) acc.assign(NTH, std::vector<i64>((size_t)L * rows));
        if (!R16.empty()) { if (L == 1) pass<uint16_t, 1>(R16.data(), coef.data()); else pass<uint16_t, 2>(R16.data(), coef.data()); }
        else { if (L == 1) pass<u32, 1>(R32.data(), coef.data()); else pass<u32, 2>(R32.data(), coef.data()); }
        std::vector<u32> z((size_t)rows * L);
#pragma omp parallel for schedule(static) if (omp_top())
        for (long e = 0; e < (long)rows; ++e) {
            for (int li = 0; li < L; ++li) { const i64 q = R.qs[li]; i64 v = 0;
                for (int th = 0; th < NTH; ++th) { v += acc[th][(size_t)li * rows + e] % q; v %= q; }
                if (v < 0) v += q; z[(size_t)li * rows + e] = (u32)v; }
        }
        return z;
    }
    // client: CRT the full RNS response, then Y = round(256 (z + Hs) / Q) mod 256.
    void decrypt(const std::vector<u32>& z, const std::vector<u64>& hs, std::vector<u8>& ans, double* noise_bits) const {
        if (z.size() != (size_t)rows * L || hs.size() != rows) {
            fprintf(stderr, "%s: full-RNS response shape mismatch\n", name.c_str()); exit(1);
        }
        const u128 Q = Rg->Q; u128 mx = 0; ans.resize(rows);
        for (u32 e = 0; e < rows; ++e) {
            u128 y = 0;
            for (int li = 0; li < L; ++li) {
                const u32 v = z[(size_t)li * rows + e];
                if (v >= Rg->qs[li]) { fprintf(stderr, "%s: noncanonical RNS response\n", name.c_str()); exit(1); }
                y = (y + (u128)v * Rg->crt[li]) % Q;
            }
            const u128 phase = (y + hs[e]) % Q, mi = (phase * 256 + Q / 2) / Q;
            ans[e] = (u8)(mi & 255);
            const u128 a = phase * 256, b = mi * Q;
            mx = std::max(mx, a > b ? a - b : b - a);
        }
        *noise_bits = mx ? log2((double)mx / 256.0) : 0.0;
    }
};
