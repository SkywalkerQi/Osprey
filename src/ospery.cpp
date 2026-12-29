// 通用正文入口只保留重排前 K 名，不可解时删除末列。论文的完整候选补选路径见 ablation.cpp。
// 完整 Ospery。每次用同一个新秘密为两轮生成恢复材料。先取嵌入并重排，再选取并恢复文档。
// Ospery: private top-k document retrieval in two PIR rounds, both rounds answered by PSL batch PIR (psl.h).
// Same client index, step 1 (bias-corrected PQ column ranking), micro-cluster round-1 columns, RLWE parameters (N = 4096,
// ternary secret, sigma = 3.2, 128-bit security target) and shared-secret / single-LinPIR structure.
//   round 1: the u selected micro-cluster columns (R1 records each) are fetched with ONE PSL query (instead of Vandermonde);
//            if the u columns are not decodable, the client substitutes in rank order (decided locally, before querying).
//   round 2: documents are grouped g per column (id order); the columns of the top-K documents are fetched with ONE PSL
//            query (instead of RW-BPIR). Variable-length documents are concatenated (no per-document padding); their column
//            start / block count / offset / length travel inside the round-1 records (16 bytes), so the client stores nothing.
//   ablation: disable data-dependent mu offset, query truncation and answer modulus switching.
//   Keep automatic limb selection and shared LinPIR; responses use the original full RNS modulus.
// Usage (one process simulates client and server; server steps on `threads`, client steps on `cthreads`):
//   ./build/ospery selftest [threads=T]
//   ./build/ospery data=<dir> [docs=<file> dD=1024 | docs_var=<prefix> | docs=<padded file> dD=<B> var=1 [lens=<u32 file>]]
//               [u=40] [K=10] [g=2] [R1=4] [a1=1.4] [a2=1.4] [b2=0] [nq=100] [threads=32] [cthreads=1] [rng=os|fixed] [plan=0]
// Every retrieved embedding and document is checked against a 64-bit fingerprint of the database record. No network is
// simulated: bytes and rounds are counted, and a 100 Mbps / 50 ms-per-round latency model is printed.
#include "psl.h"
#include <fstream>
#include <map>
#include <string>
#include <sys/resource.h>

static double rss_GB() { struct rusage r; getrusage(RUSAGE_SELF, &r);
#ifdef __APPLE__
    return r.ru_maxrss / 1e9;
#else
    return r.ru_maxrss / 1e6;
#endif
}
template <class T> static std::vector<T> load(const std::string& f, size_t n) { std::vector<T> v(n); std::ifstream in(f, std::ios::binary); in.read((char*)v.data(), n * sizeof(T));
    if (!in) { fprintf(stderr, "read %s failed (need %zu bytes)\n", f.c_str(), n * sizeof(T)); exit(1); } return v; }
static std::map<std::string, std::string> read_meta(const std::string& f) { std::map<std::string, std::string> m; std::ifstream in(f); std::string a, b; while (in >> a >> b) m[a] = b; return m; }
static double median(std::vector<double> v) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); size_t h = v.size() / 2; return v.size() % 2 ? v[h] : (v[h - 1] + v[h]) / 2; }
static double mean(const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0 : s / v.size(); }
static double pct(std::vector<double> v, double p) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1) + 0.5))]; }
static u64 fp(const u8* x, size_t d) { u64 h = 0x9E3779B97F4A7C15ull ^ d; for (size_t i = 0; i < d; ++i) { h ^= x[i]; h *= 0x100000001B3ull; h ^= h >> 29; } return h; }

static int SRV_T = 32, CLI_T = 1;
static void use_threads(int t) {
#ifdef _OPENMP
    if (t > 0) omp_set_num_threads(t);
#else
    (void)t;
#endif
}
static void as_server() { use_threads(SRV_T); }
static void as_client() { use_threads(CLI_T); }

// ---------------------------------------------------------------- shared LinPIR (BFV) ----------------------------------
// BFV encryption with the client's own randomness (rng=os: AES-CTR keyed from the OS)
static Ct bfv_enc(const Bfv& b, const RlweKey& sk, const u32* slots, Rand& rnd) {
    const Ring& R = *b.R; const u32 N = R.N; std::vector<i64> c(N); b.sm.encode(slots, c.data());
    Ct ct; ct.c0.assign(R.sz(), 0); ct.c1.resize(R.sz()); R.uniform(ct.c1.data(), rnd.g);
    std::vector<u32> t(ct.c1); R.fwd(t.data()); R.mul(t.data(), sk.s_ntt.data()); R.inv(t.data());
    for (u32 r = 0; r < N; ++r) { const i64 e = rnd.gauss(); for (int li = 0; li < R.L; ++li) ct.c0[(size_t)li * N + r] = (u32)(((u64)R.small(c[r], li) * b.delta_r[li] + R.small(e, li)) % R.qs[li]); }
    R.sub(ct.c0.data(), t.data()); return ct;
}
// One LinPIR for both rounds: the client's RLWE secret s is shared by the two PSL rounds (different public a), the server
// evaluates [H_1; H_2] s once. Plaintext primes: lnt x 21 bits; a round with Q ~ 2^60 (L = 2) uses the rounded hint
// round(H / 2^shift); with Q ~ 2^30 (L = 1) H s is recovered exactly from 2 primes (|H s| < 2^41 w.o.p.).
// 共享预处理接口，依次执行静态预处理、秘密加密、同态求值和客户端恢复。
struct LinShared {
    u32 N = 4096; std::unique_ptr<Ring> R3; std::unique_ptr<RlweKey> sk; std::vector<u32> ts; std::vector<std::unique_ptr<Bfv>> bfv; std::vector<std::unique_ptr<LinPir>> lp; KSKey rk1, rkg;
    int NT = 2; u32 rows1 = 0, rows1p = 0, rows2 = 0; const PslDb *A = nullptr, *B = nullptr; size_t store = 0; double t_pre = 0;
    void setup(PslDb& a, PslDb& b, int nt, bool osr) {
        double t0 = now(); A = &a; B = &b; NT = nt; rows1 = a.rows; rows1p = (rows1 + N - 1) / N * N; rows2 = b.rows;
        R3.reset(new Ring(N, 3)); sk.reset(new RlweKey(*R3, 777));
        if (osr) { Rand r(os_u64(), os_u64()); for (auto& x : sk->s) x = (int8_t)r.ternary();
            for (int li = 0; li < R3->L; ++li) for (u32 i = 0; i < N; ++i) sk->s_ntt[(size_t)li * N + i] = R3->small(sk->s[i], li);
            R3->fwd(sk->s_ntt.data()); u32 w[8]; os_random(w, sizeof w); std::seed_seq sq(w, w + 8); sk->rng.seed(sq); }
        ts = plaintext_primes(N, NT);
        for (int k = 0; k < NT; ++k) { bfv.emplace_back(new Bfv(*R3, *sk, ts[k])); lp.emplace_back(new LinPir(*R3, ts[k], rows1p + rows2, N)); const u32 t = ts[k];
            lp[k]->preprocess(*bfv[k], [&](u64 r, u64 c) -> u32 {
                const PslDb* D; u64 rr; if (r < rows1) { D = A; rr = r; } else if (r < rows1p) return 0u; else { D = B; rr = r - rows1p; }
                const Ring& Rg = *D->Rg; const u32* hr = &D->hint[rr * Rg.sz()]; u128 x = 0; for (int i = 0; i < Rg.L; ++i) x = (x + (u128)hr[(size_t)i * N + c] * Rg.crt[i]) % Rg.Q;
                i128 xc = x > Rg.Q / 2 ? (i128)x - (i128)Rg.Q : (i128)x;
                if (D->shift) { const i128 h = (i128)1 << (D->shift - 1); xc = (xc >= 0 ? xc + h : xc + h - ((i128)1 << D->shift) + 1) >> D->shift; }
                i64 m = (i64)(xc % (i128)t); return (u32)(m < 0 ? m + t : m); });
            store += lp[k]->storage_bytes(); }
        std::vector<u32>().swap(a.hint); std::vector<u32>().swap(b.hint);
        PRG kgp = osr ? PRG(os_u64(), os_u64()) : PRG(4242); gen_rot_keys(*sk, bfv[0]->sm, lp[0]->g1, kgp, rk1, rkg);
        t_pre = now() - t0;
    }
    std::vector<std::vector<Ct>> query(const std::vector<int8_t>& s, Rand& rnd) const {
        std::vector<std::vector<Ct>> q(NT); const u32 n2 = N / 2;
        for (int k = 0; k < NT; ++k) { const u32 t = ts[k]; for (u32 hh = 0; hh < lp[k]->H; ++hh) { std::vector<u32> sl(N, 0);
            for (u32 r2 = 0; r2 < 2; ++r2) for (u32 i = 0; i < n2; ++i) { const int sv = s[hh * n2 + i]; sl[r2 * n2 + i] = sv < 0 ? t - 1 : (u32)sv; }
            q[k].push_back(bfv_enc(*bfv[k], *sk, sl.data(), rnd)); } }
        return q;
    }
    std::vector<std::vector<Ct>> eval(const std::vector<std::vector<Ct>>& q) const {
        std::vector<std::vector<Ct>> r(NT); const int T = omp_threads(), outer = std::max(1, std::min(NT, T)), inner = std::max(1, T / outer);
#pragma omp parallel for schedule(dynamic, 1) num_threads(outer) if (outer > 1)
        for (int k = 0; k < NT; ++k) r[k] = lp[k]->eval(q[k], rk1, rkg, bfv[k]->sm, inner);
        return r;
    }
    void decrypt(const std::vector<std::vector<Ct>>& r, std::vector<u64>& h1, std::vector<u64>& h2, int* nb) const {
        std::vector<std::vector<u32>> sl(NT, std::vector<u32>((size_t)lp[0]->O * N)); int mx = 0;
        for (int k = 0; k < NT; ++k) for (u32 o = 0; o < lp[k]->O; ++o) { int b; bfv[k]->decrypt(r[k][o], &sl[k][(size_t)o * N], &b); mx = std::max(mx, b); }
        u128 MT = 1; for (int k = 0; k < NT; ++k) MT *= ts[k];
        std::vector<u128> ck(NT); for (int k = 0; k < NT; ++k) { u128 Mk = MT / ts[k]; ck[k] = Mk * powmod((u64)(Mk % ts[k]), ts[k] - 2, ts[k]) % MT; }
        auto get = [&](u64 row, const PslDb& D) -> u64 { u128 xi = 0; for (int k = 0; k < NT; ++k) xi = (xi + (u128)sl[k][row] * ck[k] % MT) % MT;
            i128 in = xi > MT / 2 ? (i128)xi - (i128)MT : (i128)xi; if (D.shift) in *= (i128)1 << D.shift; i128 m = in % (i128)D.Rg->Q; if (m < 0) m += D.Rg->Q; return (u64)m; };
        h1.resize(rows1); for (u32 e = 0; e < rows1; ++e) h1[e] = get(e, *A);
        h2.resize(rows2); for (u32 e = 0; e < rows2; ++e) h2[e] = get(rows1p + e, *B);
        *nb = mx;
    }
    double up_MB() const { double s = 0; for (auto& x : lp) s += x->H * ct_MB(*R3, true); return s; }
    double down_MB() const { double s = 0; for (auto& x : lp) s += x->O * ct_MB(*R3); return s; }
};

// ---------------------------------------------------------------- one PSL round (client -> server -> client) -------------
struct RoundRes { bool ok = false; double nz = 0, tq = 0, ts = 0, td = 0; std::vector<u8> bytes; };
static RoundRes run_round(const PslDb& D, const std::vector<u32>& cols, const Plan& pl, const std::vector<int8_t>& s, const std::vector<u64>& hs, Rand& rnd) {
    RoundRes R; as_client(); double t0 = now(); const auto c0 = D.query(s, cols, rnd); R.tq = now() - t0;
    as_server(); t0 = now(); const auto z = D.server(c0); R.ts = now() - t0;
    as_client(); t0 = now(); std::vector<u8> ans; D.decrypt(z, hs, ans, &R.nz); R.ok = decode(pl, ans, R.bytes); R.td = now() - t0;
    return R;
}
static std::vector<u64> blocks_of(const PslDb& D, const std::vector<u32>& cols) { std::vector<u64> b; for (u32 c : cols) for (u64 g = D.start[c]; g < D.start[c + 1]; ++g) b.push_back(g); return b; }
static void print_db(const PslDb& D) {
    printf("# %s: %u columns, %llu blocks of %u B (%.1f MB) + bin table %.1f MB | budget %llu blocks, alpha %.2f -> %u bins%s, %u answer coefficients | offset mu=%d | "
           "Smax 2^%.1f -> 7 sigma 2^%.2f / bound 2^%.2f (margin %d bit) | limbs %d (Q 2^%.1f), query truncation %d bits, answer %d bits (full RNS, no modulus switch)%s | fill %.1f s, table %.1f s, noise %.1f s, hint %.1f s\n",
           D.name.c_str(), D.C, (unsigned long long)D.TOT, W, D.X.size() / 1e6, D.table_MB(), (unsigned long long)D.budget, D.alpha, D.NB, D.NB == D.nb_floor ? " (raised to the distinct-triple minimum)" : "", D.rows, D.mu,
           log2(std::max(D.Smax, 1.0)), D.sig_bits, D.bnd_bits, D.margin, D.L, log2((double)D.Rg->Q), D.T, D.ms, D.shift ? (" , hint rounded by 2^" + std::to_string(D.shift)).c_str() : "",
           D.t_fill, D.t_tab, D.t_noise, D.t_hint);
    fflush(stdout);
}

// ---------------------------------------------------------------- self-test (synthetic) ---------------------------------
static int selftest() {
    int fails = 0;
    {   // the public map is a bijection onto distinct 3-subsets
        for (u32 NB : {3u, 7u, 20u, 41u}) { TriplePRP P; P.init(NB, 99 + NB); std::vector<char> seen(P.C3, 0); bool ok = true;
            for (u64 g = 0; g < P.C3; ++g) { u32 r[3]; P.triple(g, r); ok &= r[0] < r[1] && r[1] < r[2] && r[2] < NB; const u64 id = TriplePRP::c3(r[2]) + TriplePRP::c2(r[1]) + r[0]; ok &= id < P.C3 && !seen[id]; if (id < P.C3) seen[id] = 1; }
            fails += !ok; printf("[%s] triple map NB=%u: %llu blocks -> %llu distinct triples\n", ok ? "PASS" : "FAIL", NB, (unsigned long long)P.C3, (unsigned long long)P.C3); }
    }
    {   // plaintext decoder: random columns of random length, random selections up to the budget, answer = sum mod 256
        std::mt19937_64 g(5); const u32 C = 4000; std::vector<u64> lens(C); for (auto& l : lens) l = 1 + g() % 400;
        PslDb D; D.name = "decoder"; D.layout(lens, 160, 1.4, 31337);
        D.fill(lens, -1, [&](const std::function<void(u32, const u8*, size_t)>& cb) { std::vector<u8> b; for (u32 c = 0; c < C; ++c) { b.resize(lens[c]); for (auto& x : b) x = (u8)g(); cb(c, b.data(), b.size()); } });
        D.tables(); PlanWS ws; ws.init(D.NB); int dec = 0, exact = 0, trials = 400, ge = 0;
        for (int t = 0; t < trials; ++t) { std::vector<u32> cols; u64 used = 0; for (int k = 0; k < 400; ++k) { u32 c = g() % C; if (std::find(cols.begin(), cols.end(), c) != cols.end() || used + D.nblk(c) > D.budget) continue; cols.push_back(c); used += D.nblk(c); }
            const auto bl = blocks_of(D, cols); Plan pl = make_plan(D.P, bl, D.budget, ws); if (!pl.ok) continue; ++dec; ge += !pl.core.empty();
            std::vector<u8> ans(D.rows, 0); for (u64 x : bl) for (int k = 0; k < 3; ++k) for (u32 tt = 0; tt < W; ++tt) ans[(size_t)D.bin(x, k) * W + tt] = (u8)(ans[(size_t)D.bin(x, k) * W + tt] + (u8)D.X[x * W + tt]);
            std::vector<u8> val; bool ok = decode(pl, ans, val); for (size_t i = 0; i < bl.size(); ++i) ok &= !memcmp(&val[i * W], &D.X[bl[i] * W], W); exact += ok; }
        const bool pass = exact == dec && dec > trials * 9 / 10; fails += !pass;
        printf("[%s] decoder: %d/%d selections decodable (%d via Gaussian elimination), %d/%d decoded exactly\n", pass ? "PASS" : "FAIL", dec, trials, ge, exact, dec);
    }
    // full protocol on synthetic data: round 1 equal columns, round 2 variable columns; shared secret and one LinPIR;
    // second configuration forces two limbs (Q ~ 2^60, rounded hint) in round 2
    for (int forceL2 : {0, 2}) {
        std::mt19937_64 g(17 + forceL2); const u32 C1 = 3000, C2 = 5000, u = 12, k2 = 10;
        std::vector<u64> l1(C1, 4 * 144), l2(C2); for (auto& l : l2) l = 1 + g() % 3000; u64 mx = 0; for (u64 l : l2) mx = std::max(mx, (l + W - 1) / W);
        PslDb A, B; A.name = "round 1"; B.name = "round 2"; A.a_seed = 0xA11CE; B.a_seed = 0xB22DF;
        A.layout(l1, u * ((4 * 144 + W - 1) / W), 1.4, 424242); B.layout(l2, k2 * mx, 1.4, 525252);
        std::vector<std::vector<u8>> d1(C1), d2(C2); for (auto& v : d1) { v.resize(4 * 144); for (auto& x : v) x = (u8)(g() % 200); } for (u32 c = 0; c < C2; ++c) { d2[c].resize(l2[c]); for (auto& x : d2[c]) x = (u8)(32 + g() % 90); }
        A.fill(l1, -1, [&](const std::function<void(u32, const u8*, size_t)>& cb) { for (u32 c = 0; c < C1; ++c) cb(c, d1[c].data(), d1[c].size()); });
        B.fill(l2, -1, [&](const std::function<void(u32, const u8*, size_t)>& cb) { for (u32 c = 0; c < C2; ++c) cb(c, d2[c].data(), d2[c].size()); });
        for (PslDb* D : {&A, &B}) { D->tables(); D->noise(); D->params(D == &B ? forceL2 : 0, -1, 0, 28, 1); D->make_hint(); }
        LinShared Ls; Ls.setup(A, B, 2, false); PlanWS w1, w2; w1.init(A.NB); w2.init(B.NB); int ok = 0, trials = 4; double n1 = 0, n2 = 0;
        for (int t = 0; t < trials; ++t) {
            Rand rnd(1000 + t, 7); std::vector<int8_t> s(4096); for (auto& x : s) x = (int8_t)rnd.ternary();
            std::vector<u64> h1, h2; int nb; Ls.decrypt(Ls.eval(Ls.query(s, rnd)), h1, h2, &nb);
            std::vector<u32> c1; Plan p1; do { c1.clear(); while (c1.size() < u) { u32 c = g() % C1; if (std::find(c1.begin(), c1.end(), c) == c1.end()) c1.push_back(c); } p1 = make_plan(A.P, blocks_of(A, c1), A.budget, w1); } while (!p1.ok);
            std::vector<u32> c2; Plan p2; do { c2.clear(); while (c2.size() < k2) { u32 c = g() % C2; if (std::find(c2.begin(), c2.end(), c) != c2.end()) continue; c2.push_back(c); } p2 = make_plan(B.P, blocks_of(B, c2), B.budget, w2); } while (!p2.ok);
            RoundRes r1 = run_round(A, c1, p1, s, h1, rnd), r2 = run_round(B, c2, p2, s, h2, rnd); bool o = r1.ok && r2.ok;
            size_t off = 0; for (u32 c : c1) { o &= !memcmp(&r1.bytes[off], d1[c].data(), d1[c].size()); off += A.nblk(c) * W; }
            off = 0; for (u32 c : c2) { o &= !memcmp(&r2.bytes[off], d2[c].data(), d2[c].size()); off += B.nblk(c) * W; }
            ok += o; n1 = std::max(n1, r1.nz); n2 = std::max(n2, r2.nz);
        }
        const bool pass = ok == trials; fails += !pass;
        printf("[%s] full protocol (shared secret, one LinPIR%s): round 1 L=%d T=%d ms=%d noise 2^%.1f/2^%.1f, round 2 L=%d T=%d ms=%d noise 2^%.1f/2^%.1f, %d/%d queries exact\n",
               pass ? "PASS" : "FAIL", forceL2 ? ", round 2 forced to 2 limbs" : "", A.L, A.T, A.ms, n1, A.bnd_bits, B.L, B.T, B.ms, n2, B.bnd_bits, ok, trials);
    }
    printf(fails ? "SELFTEST FAILED\n" : "SELFTEST PASSED\n"); return fails ? 1 : 0;
}

// ---------------------------------------------------------------- main ---------------------------------------------------
struct Meta16 { u32 start, nblk, off, len; };   // round-2 location of a document, carried by its round-1 record (var mode)

int main(int argc, char** argv) {
    aes_selftest();
#ifdef _OPENMP
    omp_set_max_active_levels(2);   // nested LinPIR threads
#endif
    std::map<std::string, std::string> A = {{"u", "40"}, {"K", "10"}, {"g", "2"}, {"R1", "4"}, {"a1", "1.4"}, {"a2", "1.4"}, {"b2", "0"}, {"nq", "100"}, {"threads", "32"}, {"cthreads", "1"},
        {"dD", "1024"}, {"docs", ""}, {"docs_var", ""}, {"lens", ""}, {"var", "0"}, {"data", ""}, {"seed", "2027"}, {"probes", "0"}, {"cand", "400"}, {"lnt", "2"}, {"lshift", "28"},
        {"L1", "0"}, {"L2", "0"}, {"T1", "0"}, {"T2", "0"}, {"ms1", "0"}, {"ms2", "0"}, {"rng", "os"}, {"plan", "0"}, {"margin", "1"}};
    bool test = false;
    for (int i = 1; i < argc; ++i) { std::string kv = argv[i]; if (kv == "selftest") { test = true; continue; } auto e = kv.find('=');
        if (e == std::string::npos || !A.count(kv.substr(0, e))) { fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; } A[kv.substr(0, e)] = kv.substr(e + 1); }
    auto I_ = [&](const char* k) { return (u32)std::stoul(A[k]); }; auto Si = [&](const char* k) { return std::stoi(A[k]); };
    SRV_T = (int)I_("threads"); CLI_T = (int)I_("cthreads"); const bool osr = A["rng"] == "os"; if (!osr && A["rng"] != "fixed") { fprintf(stderr, "rng=os|fixed\n"); return 2; }
    printf("# Ospery (PSL batch PIR, both rounds) | AES %s | server threads %d, client threads %d | N = 4096 | rng=%s\n", AES_IMPL, SRV_T, CLI_T, A["rng"].c_str()); fflush(stdout);
    printf("# ablation: mu_offset=disabled query_truncation=disabled answer_modswitch=disabled; shared LinPIR unchanged\n"); fflush(stdout);
    if (test) { as_server(); return selftest(); }
    if (A["data"].empty()) { fprintf(stderr, "usage: %s data=<dir> [docs=<file> dD=1024 | docs_var=<prefix> | docs=<padded> dD=<B> var=1 [lens=<file>]] [u=40] [K=10] [g=2] [nq=100] [threads=32] [rng=os|fixed] [plan=1]\n       %s selftest\n", argv[0], argv[0]); return 2; }

    // ---------------- data ----------------
    const std::string P = A["data"] + "/"; auto M = read_meta(P + "meta.txt");
    const u32 n = std::stoul(M["n"]), d = std::stoul(M["d"]), nqa = std::min<u32>(1000, std::stoul(M["nq"])), k1 = std::stoul(M["k1"]), Mq = std::stoul(M["M"]);
    const u32 TC = I_("probes") ? I_("probes") : (M.count("probes") ? std::stoul(M["probes"]) : 32);
    const u32 u = I_("u"), K = I_("K"), G = I_("g"), R1 = I_("R1"), nq = std::min(I_("nq"), nqa), CAND = std::max(I_("cand"), u); const bool plan_only = I_("plan") != 0;
    auto X8 = load<u8>(P + "db_sq8.u8", (size_t)n * d); auto lo = load<float>(P + "sq8_lo.f32", d), step = load<float>(P + "sq8_step.f32", d);
    auto Qv = load<float>(P + "queries.f32", (size_t)nqa * d); auto GT = load<int>(P + "gt.i32", (size_t)nqa * 100);
    auto mu = load<float>(P + "ours_mu.f32", (size_t)k1 * d);
    auto cent = load<float>(P + "ours_pq_cent.f32", (size_t)Mq * 256 * (d / Mq)); auto codes = load<u8>(P + "ours_codes.u8", (size_t)n * Mq); auto beta = load<float>(P + "ours_beta.f32", n);
    std::vector<int> cbeg(k1 + 1); { std::ifstream f(P + "v2_R" + std::to_string(R1) + "_cbeg.i32", std::ios::binary); f.read((char*)cbeg.data(), (k1 + 1) * 4);
      if (!f) { fprintf(stderr, "missing %sv2_R%u_cbeg.i32 (run scripts/prepare.py)\n", P.c_str(), R1); return 1; } }
    const u32 C1 = cbeg[k1]; const auto slot = load<int>(P + "v2_R" + std::to_string(R1) + "_slot.i32", (size_t)C1 * R1);
    { float bl = *std::min_element(beta.begin(), beta.end()), bh = *std::max_element(beta.begin(), beta.end());
      for (auto& b : beta) b = bl + std::round((b - bl) / (bh - bl) * 255.f) / 255.f * (bh - bl); }   // 8-bit bias factor (client index)
    const double client_index_MB = (k1 * d * 4.0 + Mq * 256.0 * (d / Mq) * 4 + (double)n * Mq + n * 1.0 + (k1 + 1) * 4.0 + 2 * d * 4.0) / 1e6;

    // documents: fixed length (docs= file of n x dD, or docs.u8 in the data directory, or synthetic) or variable length
    u32 dD = I_("dD"); std::string docs = A["docs"]; const std::string dvar = A["docs_var"];
    if (docs.empty() && dvar.empty()) { std::ifstream t(P + "docs.u8"); if (t.good()) { docs = P + "docs.u8"; if (M.count("dD")) dD = std::stoul(M["dD"]); } }
    const bool var = !dvar.empty() || !A["lens"].empty() || I_("var") != 0;
    std::vector<u32> dlen(n, dD); std::vector<u64> voff;
    if (!dvar.empty()) { voff = load<u64>(dvar + ".off", (size_t)n + 1); for (u32 i = 0; i < n; ++i) dlen[i] = (u32)(voff[i + 1] - voff[i]); }
    else if (var) { if (docs.empty()) { fprintf(stderr, "var=1 needs docs=<padded file> dD=<record size>\n"); return 2; }
        if (!A["lens"].empty()) dlen = load<u32>(A["lens"], n);
        else { FILE* f = fopen(docs.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", docs.c_str()); return 1; } std::vector<u8> b(dD);
            for (u32 i = 0; i < n; ++i) { if (fread(b.data(), 1, dD, f) != dD) { fprintf(stderr, "short read %s\n", docs.c_str()); return 1; } u32 e = dD; while (e && !b[e - 1]) --e; dlen[i] = e; } fclose(f); } }
    const u32 C2 = (n + G - 1) / G; std::vector<u64> lens2(C2, 0); std::vector<u32> doff(n);
    for (u32 i = 0; i < n; ++i) { doff[i] = (u32)lens2[i / G]; lens2[i / G] += dlen[i]; }
    u64 maxblk2 = 0; for (u64 l : lens2) maxblk2 = std::max(maxblk2, (l + W - 1) / W);
    const u64 budget2 = I_("b2") ? I_("b2") : (u64)K * maxblk2;
    const u32 rec1 = d + (var ? 16u : 0u), bpc1 = (R1 * rec1 + W - 1) / W; std::vector<u64> lens1(C1, (u64)R1 * rec1);
    { u64 tot = 0; u32 mx = 0; for (u32 l : dlen) { tot += l; mx = std::max(mx, l); }
      printf("# data %s: n=%u d=%u nq=%u (using %u) k1=%u M=%u probes=%u | documents: %s (%s, mean %.1f B, max %u B, total %.1f MB) | u=%u columns x R1=%u, K=%u documents, g=%u documents per round-2 column\n",
             P.c_str(), n, d, nqa, nq, k1, Mq, TC, !dvar.empty() ? (dvar + ".{bin,off}").c_str() : docs.empty() ? "SYNTHETIC" : docs.c_str(), var ? "variable length" : "fixed length",
             (double)tot / n, mx, tot / 1e6, u, R1, K, G); fflush(stdout); }

    // ---------------- offline layout (public) ----------------
    as_server(); double t0 = now();
    PslDb D1, D2; D1.name = "round 1 (embeddings)"; D2.name = "round 2 (documents)"; D1.a_seed = 0xA11CE; D2.a_seed = 0xB22DF;   // different public a per round
    D2.layout(lens2, budget2, std::stod(A["a2"]), 525252); D1.layout(lens1, (u64)u * bpc1, std::stod(A["a1"]), 424242);
    auto meta16 = [&](u32 id) { const u32 c = id / G; return Meta16{(u32)D2.start[c], (u32)D2.nblk(c), doff[id], dlen[id]}; };
    std::vector<u64> FX(n); for (u32 i = 0; i < n; ++i) FX[i] = fp(&X8[(size_t)i * d], d);
    std::vector<float> qrow(d);
    // ---- client step 1: columns ranked by the max bias-corrected PQ score of their records ----
    // 先按质心点积探测粗簇，再用 PQ 查表和列内最大分数确定候选列顺序。
    auto step1 = [&](const float* q, std::vector<u32>& ranked) {
        std::vector<std::pair<float, u32>> cs(k1); for (u32 c = 0; c < k1; ++c) { float s = 0; for (u32 x = 0; x < d; ++x) s += mu[(size_t)c * d + x] * q[x]; cs[c] = {-s, c}; }
        u32 tc = std::min(TC, k1); std::partial_sort(cs.begin(), cs.begin() + tc, cs.end());
        u32 ds = d / Mq; std::vector<float> lut(Mq * 256);
        for (u32 m = 0; m < Mq; ++m) for (u32 c = 0; c < 256; ++c) { float s = 0; for (u32 x = 0; x < ds; ++x) s += cent[((size_t)m * 256 + c) * ds + x] * q[m * ds + x]; lut[m * 256 + c] = s; }
        std::vector<std::pair<float, u32>> cc;
        for (u32 t = 0; t < tc; ++t) { const u32 c1 = cs[t].second;
            for (int col = cbeg[c1]; col < cbeg[c1 + 1]; ++col) { float best = -1e30f;
                for (u32 r = 0; r < R1; ++r) { int i = slot[(size_t)col * R1 + r]; if (i < 0) continue; const u8* cd = &codes[(size_t)i * Mq]; float s = 0;
                    for (u32 m = 0; m < Mq; ++m) s += lut[m * 256 + cd[m]]; best = std::max(best, s / beta[i]); }
                cc.push_back({-best, (u32)col}); } }
        const u32 k = std::min<u32>(CAND, (u32)cc.size()); std::partial_sort(cc.begin(), cc.begin() + k, cc.end());
        ranked.clear(); for (u32 e = 0; e < k; ++e) ranked.push_back(cc[e].second);
    };
    // ---- client: round-1 selection = top u columns; if not decodable, substitute in rank order ----
    PlanWS ws1, ws2; ws1.init(D1.NB); ws2.init(D2.NB);
    // 先检查整批候选。启用替代时，失败后按分数顺序逐列检查。
    auto select1 = [&](const std::vector<u32>& ranked, std::vector<u32>& cols, Plan& pl) -> u32 {
        cols.assign(ranked.begin(), ranked.begin() + std::min<size_t>(u, ranked.size())); pl = make_plan(D1.P, blocks_of(D1, cols), D1.budget, ws1); if (pl.ok) return 0;
        const std::vector<u32> top = cols; cols.clear();
        for (u32 c : ranked) { if (cols.size() == u) break; cols.push_back(c); Plan p = make_plan(D1.P, blocks_of(D1, cols), D1.budget, ws1); if (!p.ok) cols.pop_back(); }
        pl = make_plan(D1.P, blocks_of(D1, cols), D1.budget, ws1); u32 sub = 0; for (u32 c : top) sub += std::find(cols.begin(), cols.end(), c) == cols.end(); return sub;
    };
    // 对取回的 SQ8 向量逐维反量化，并按查询点积排序。
    auto rerank = [&](const float* q, const std::vector<std::pair<u32, const u8*>>& recs, std::vector<u32>& J) {
        std::vector<std::pair<float, u32>> sc; for (auto& r : recs) { float sx = 0; for (u32 x = 0; x < d; ++x) sx += (lo[x] + step[x] * r.second[x]) * q[x]; sc.push_back({-sx, r.first}); }
        std::sort(sc.begin(), sc.end()); J.clear(); for (u32 e = 0; e < std::min<size_t>(K, sc.size()); ++e) J.push_back(sc[e].second);
    };
    // ---- client: round-2 selection: columns of the top-K documents in rank order within the budget, then decodability ----
    struct Sel2 { std::vector<u32> cols, ids; std::vector<u64> blocks; Plan pl; u32 skipped = 0, dropped = 0; u64 need = 0; };
    // 由排名确定文档列，复用已经入选的列并检查块预算与解码条件。
    auto select2 = [&](const std::vector<u32>& J, const std::function<Meta16(u32)>& loc) {
        Sel2 S; std::vector<u32> owner; std::vector<std::vector<u32>> docs_of;
        { std::vector<u32> cs; for (u32 id : J) { u32 c = id / G; if (std::find(cs.begin(), cs.end(), c) == cs.end()) { cs.push_back(c); S.need += loc(id).nblk; } } }
        u64 used = 0;
        for (u32 id : J) { const u32 c = id / G; auto it = std::find(S.cols.begin(), S.cols.end(), c);
            if (it != S.cols.end()) { docs_of[it - S.cols.begin()].push_back(id); continue; }
            const Meta16 m = loc(id); if (used + m.nblk > D2.budget) { ++S.skipped; continue; }
            S.cols.push_back(c); docs_of.push_back({id}); used += m.nblk; }
        auto build = [&]() { S.blocks.clear(); for (size_t j = 0; j < S.cols.size(); ++j) { const Meta16 m = loc(docs_of[j][0]); for (u64 b = 0; b < m.nblk; ++b) S.blocks.push_back(m.start + b); }
            S.pl = make_plan(D2.P, S.blocks, D2.budget, ws2); };
        build(); while (!S.pl.ok && !S.cols.empty()) { S.cols.pop_back(); docs_of.pop_back(); ++S.dropped; build(); }
        for (auto& v : docs_of) for (u32 id : v) S.ids.push_back(id);
        return S;
    };
    auto loc_fixed = [&](u32 id) { return meta16(id); };   // fixed length: computable from public parameters (n, g, dD, W)
    printf("# offline layout: round 1 %u columns x %u B (%u blocks), budget %llu blocks -> %u bins | round 2 %u columns, %llu blocks, budget %llu blocks (%s) -> %u bins%s | %.1f s\n",
           C1, R1 * rec1, bpc1, (unsigned long long)D1.budget, D1.NB, C2, (unsigned long long)D2.TOT, (unsigned long long)budget2, I_("b2") ? "b2=" : "K x largest column", D2.NB, D2.NB == D2.nb_floor ? " (raised to the distinct-triple minimum C(NB,3) >= blocks)" : "", now() - t0); fflush(stdout);

    // ================= plan=1: client-side selection and decodability only (no encryption): recall, budget, decodability =====
    if (plan_only) {
        double rec = 0; u32 sub_q = 0, sub_max = 0, dec_all = 0, delivered = 0, ge1 = 0, ge2 = 0; std::vector<double> need;
        for (u32 qi = 0; qi < nq; ++qi) { const float* q = &Qv[(size_t)qi * d]; std::vector<u32> ranked, cols; Plan pl; step1(q, ranked);
            const u32 sub = select1(ranked, cols, pl); sub_q += sub > 0; sub_max = std::max(sub_max, sub); ge1 += !pl.core.empty();
            std::vector<std::pair<u32, const u8*>> recs; for (u32 c : cols) for (u32 r = 0; r < R1; ++r) { int i = slot[(size_t)c * R1 + r]; if (i >= 0) recs.push_back({(u32)i, &X8[(size_t)i * d]}); }
            std::vector<u32> J; rerank(q, recs, J); double r = 0; for (u32 e = 0; e < std::min<u32>(10, J.size()); ++e) r += std::count(&GT[(size_t)qi * 100], &GT[(size_t)qi * 100 + 10], (int)J[e]) / 10.0; rec += r;
            Sel2 S = select2(J, loc_fixed); dec_all += S.ids.size() == J.size(); delivered += S.ids.size(); ge2 += !S.pl.core.empty(); need.push_back((double)S.need); }
        printf("\n==== Ospery plan (no encryption): %u queries ====\n", nq);
        printf("Recall@10        : %.4f (u = %u columns x R1 = %u, PSL selection)\n", rec / nq, u, R1);
        printf("round 1          : queries with substitution %.4f (max %u columns), Gaussian elimination needed %.4f\n", (double)sub_q / nq, sub_max, (double)ge1 / nq);
        printf("round 2          : all %u documents delivered %.4f, documents per query %.3f, Gaussian elimination needed %.4f | blocks needed for the top-%u columns: p50 %.0f p90 %.0f p99 %.0f max %.0f (budget %llu)\n",
               K, (double)dec_all / nq, (double)delivered / nq, (double)ge2 / nq, K, pct(need, .5), pct(need, .9), pct(need, .99), pct(need, 1), (unsigned long long)D2.budget);
        return 0;
    }

    // ---------------- offline (server threads): databases, bin tables, noise analysis, hints, shared LinPIR ----------------
    t0 = now();
    { const int mu1 = 0; // V3-1: no data-dependent byte offset; zero-filled empty records.
      D1.fill(lens1, mu1, [&](const std::function<void(u32, const u8*, size_t)>& cb) { std::vector<u8> fill(rec1, (u8)mu1);
          for (u32 c = 0; c < C1; ++c) for (u32 r = 0; r < R1; ++r) { const int i = slot[(size_t)c * R1 + r];
              if (i < 0) { cb(c, fill.data(), rec1); continue; } cb(c, &X8[(size_t)i * d], d); if (var) { const Meta16 m = meta16((u32)i); cb(c, (const u8*)&m, 16); } } }); }
    std::vector<u64> FD(n);
    D2.fill(lens2, -1, [&](const std::function<void(u32, const u8*, size_t)>& cb) {
        std::vector<u8> b(std::max<u32>(dD, 1));
        if (!dvar.empty()) { FILE* f = fopen((dvar + ".bin").c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s.bin\n", dvar.c_str()); exit(1); }
            fseeko(f, (off_t)voff[0], SEEK_SET); for (u32 i = 0; i < n; ++i) { b.resize(std::max<size_t>(b.size(), dlen[i])); if (fread(b.data(), 1, dlen[i], f) != dlen[i]) { fprintf(stderr, "short read\n"); exit(1); } FD[i] = fp(b.data(), dlen[i]); cb(i / G, b.data(), dlen[i]); } fclose(f); }
        else if (!docs.empty()) { FILE* f = fopen(docs.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", docs.c_str()); exit(1); }
            for (u32 i = 0; i < n; ++i) { if (fread(b.data(), 1, dD, f) != dD) { fprintf(stderr, "short read %s\n", docs.c_str()); exit(1); }
                if (var) for (u32 x = dlen[i]; x < dD; ++x) if (b[x]) { fprintf(stderr, "document %u: nonzero byte beyond its length\n", i); exit(1); }
                FD[i] = fp(b.data(), dlen[i]); cb(i / G, b.data(), dlen[i]); } fclose(f); }
        else { PRG gg(std::stoull(A["seed"]), 0xD0C); for (u32 i = 0; i < n; ++i) { for (u32 x = 0; x < dD; ++x) b[x] = (u8)gg.next(); FD[i] = fp(b.data(), dD); cb(i / G, b.data(), dD); } } });
    for (PslDb* D : {&D1, &D2}) { D->tables(); D->noise(); D->params(Si(D == &D1 ? "L1" : "L2"), Si(D == &D1 ? "T1" : "T2"), Si(D == &D1 ? "ms1" : "ms2"), Si("lshift"), Si("margin")); D->make_hint(); print_db(*D); }
    LinShared Lin; Lin.setup(D1, D2, Si("lnt"), osr);
    const double offline = now() - t0;
    printf("# offline shared LinPIR: %u + %u rows (%u output blocks), %d plaintext primes: %.1f s, %.1f MB\n", Lin.rows1, Lin.rows2, Lin.lp[0]->O, Lin.NT, Lin.t_pre, Lin.store / 1e6);
    const double st1 = D1.store_MB(), st2 = D2.store_MB(), stL = Lin.store / 1e6;
    printf("# server storage: round 1 %.1f MB, round 2 %.1f MB, shared LinPIR %.1f MB, total %.1f MB | client index %.1f MB | offline %.1f s | peak RSS %.2f GB\n",
           st1, st2, stL, st1 + st2 + stL, client_index_MB, offline, rss_GB()); fflush(stdout);

    // ---------------- online ----------------
    std::map<std::string, std::vector<double>> S; double rec_sum = 0; int all_ok = 1, lin_nb = 0; double nz1 = 0, nz2 = 0; u32 sub_q = 0, ge1 = 0, ge2 = 0, delivered = 0, full2 = 0;
    for (u32 qi = 0; qi < nq; ++qi) {
        const float* q = &Qv[(size_t)qi * d];
        Rand rnd = osr ? Rand(os_u64(), os_u64()) : Rand(mix64(std::stoull(A["seed"]) * 1000003ull + qi), 0x5EC0A6);
        // query-independent part: one secret, one LinPIR for both rounds
        as_client(); double ta = now(); std::vector<int8_t> s(4096); for (auto& x : s) x = (int8_t)rnd.ternary(); const auto lq = Lin.query(s, rnd); const double t_linq = now() - ta;
        as_server(); ta = now(); const auto lr = Lin.eval(lq); const double t_lsrv = now() - ta;
        as_client(); ta = now(); std::vector<u64> h1, h2; int nb; Lin.decrypt(lr, h1, h2, &nb); const double t_ldec = now() - ta; lin_nb = std::max(lin_nb, nb);
        // step 1 + round-1 selection (local)
        ta = now(); std::vector<u32> ranked, cols1; Plan p1; step1(q, ranked); const u32 sub = select1(ranked, cols1, p1); const double t_step1 = now() - ta;
        sub_q += sub > 0; ge1 += !p1.core.empty();
        RoundRes r1 = run_round(D1, cols1, p1, s, h1, rnd);
        // records -> fingerprint check -> exact re-ranking on the retrieved SQ8 embeddings
        as_client(); ta = now(); bool ok1 = r1.ok; std::vector<std::pair<u32, const u8*>> recs; std::map<u32, Meta16> mt;
        for (size_t j = 0; j < cols1.size(); ++j) { const u8* cb = &r1.bytes[j * bpc1 * W];
            for (u32 r = 0; r < R1; ++r) { const int i = slot[(size_t)cols1[j] * R1 + r]; if (i < 0) continue; const u8* x = cb + (size_t)r * rec1;
                ok1 &= fp(x, d) == FX[i]; recs.push_back({(u32)i, x}); if (var) { Meta16 m; memcpy(&m, x + d, 16); mt[(u32)i] = m; } } }
        std::vector<u32> J; rerank(q, recs, J); const double t_rerank = now() - ta;
        double r = 0; for (u32 e = 0; e < std::min<u32>(10, J.size()); ++e) r += std::count(&GT[(size_t)qi * 100], &GT[(size_t)qi * 100 + 10], (int)J[e]) / 10.0; rec_sum += r;
        // round 2: the client locates the documents (var: from the round-1 records; fixed: public arithmetic)
        ta = now(); Sel2 S2 = select2(J, [&](u32 id) { return var ? mt.at(id) : loc_fixed(id); }); const double t_sel2 = now() - ta; ge2 += !S2.pl.core.empty();
        RoundRes r2 = run_round(D2, S2.cols, S2.pl, s, h2, rnd);
        as_client(); ta = now(); bool ok2 = r2.ok; std::map<u32, size_t> cpos; { size_t o = 0; for (u32 c : S2.cols) { cpos[c] = o; o += D2.nblk(c) * W; } }
        for (u32 id : S2.ids) { const Meta16 m = var ? mt.at(id) : loc_fixed(id); const u8* x = &r2.bytes[cpos[id / G] + m.off]; ok2 &= m.len == dlen[id] && fp(x, m.len) == FD[id]; }
        const double t_ext = now() - ta; delivered += S2.ids.size(); full2 += S2.ids.size() == J.size();
        all_ok &= ok1 && ok2; nz1 = std::max(nz1, r1.nz); nz2 = std::max(nz2, r2.nz);
        const double c1 = r1.tq + r1.td, s1 = r1.ts, c2 = t_sel2 + r2.tq + r2.td + t_ext, s2 = r2.ts;
        const double crit = t_step1 + c1 + s1 + t_rerank + c2 + s2, tot = crit + t_linq + t_lsrv + t_ldec;
        std::map<std::string, double> row = {{"step1", t_step1}, {"lin_cli_query", t_linq}, {"lin_srv", t_lsrv}, {"lin_cli_decrypt", t_ldec}, {"r1_cli", c1}, {"r1_srv", s1},
            {"rerank", t_rerank}, {"r2_cli", c2}, {"r2_srv", s2}, {"critical", crit}, {"total", tot}};
        for (auto& kv : row) S[kv.first].push_back(kv.second);
        printf("Q %u recall@10=%.2f ok1=%d ok2=%d docs=%zu/%zu subst=%u core1=%zu core2=%zu noise1=%.2f/%.2f noise2=%.2f/%.2f lin_noise=%d step1=%.4f lin_cli=%.4f lin_srv=%.4f lin_dec=%.4f r1_cli=%.4f r1_srv=%.4f rerank=%.5f r2_cli=%.4f r2_srv=%.4f critical=%.4f total=%.4f\n",
               qi, r, ok1, ok2, S2.ids.size(), J.size(), sub, p1.core.size(), S2.pl.core.size(), r1.nz, D1.bnd_bits, r2.nz, D2.bnd_bits, nb, t_step1, t_linq, t_lsrv, t_ldec, c1, s1, t_rerank, c2, s2, crit, tot);
        fflush(stdout);
    }
    const double u1 = D1.up_MB(), y1 = D1.down_MB(), u2 = D2.up_MB(), y2 = D2.down_MB(), lu = Lin.up_MB(), ld = Lin.down_MB(), cb = u1 + y1 + u2 + y2;
    printf("\n==== Ospery summary: %u queries, server threads %d, client threads %d ====\n", nq, SRV_T, CLI_T);
    printf("correctness      : %s (every retrieved embedding and document matches the 64-bit fingerprint of its database record)\n", all_ok ? "ALL EXACT" : "ERRORS");
    printf("Recall@10        : %.4f (u = %u columns x R1 = %u records, re-ranked on the PIR-retrieved SQ8 embeddings)\n", rec_sum / nq, u, R1);
    printf("selection        : round 1 substitution in %.4f of the queries, Gaussian elimination %.4f | round 2: all %u documents delivered in %.4f of the queries (%.3f per query), Gaussian elimination %.4f\n",
           (double)sub_q / nq, (double)ge1 / nq, K, (double)full2 / nq, (double)delivered / nq, (double)ge2 / nq);
    printf("rounds           : 2 (one PIR query per round; the LinPIR exchange is query-independent)\n");
    printf("communication    : critical path %.4f MB (round 1 up %.4f + down %.4f, round 2 up %.4f + down %.4f) | LinPIR (once for both rounds) up %.4f + down %.4f MB | total %.4f MB\n",
           cb, u1, y1, u2, y2, lu, ld, cb + lu + ld);
    printf("noise            : round 1 max 2^%.2f / bound 2^%.2f (limbs %d, truncation %d, answer %d bits), round 2 max 2^%.2f / bound 2^%.2f (limbs %d, truncation %d, answer %d bits), LinPIR max %d bits\n",
           nz1, D1.bnd_bits, D1.L, D1.T, D1.ms, nz2, D2.bnd_bits, D2.L, D2.T, D2.ms, lin_nb);
    printf("time (s)         :      median      mean\n");
    for (const char* k : {"step1", "lin_cli_query", "lin_srv", "lin_cli_decrypt", "r1_cli", "r1_srv", "rerank", "r2_cli", "r2_srv", "critical", "total"}) printf("  %-15s: %10.4f %10.4f\n", k, median(S[k]), mean(S[k]));
    const double lat = median(S["critical"]) + cb * 8 / 100.0 + 2 * 0.05;
    printf("latency model    : %.3f s = critical computation %.3f s + %.3f MB at 100 Mbps + 2 rounds x 50 ms (LinPIR, query-independent, can run before the question: server %.3f s, %.3f MB)\n",
           lat, median(S["critical"]), cb, median(S["lin_srv"]), lu + ld);
    printf("server storage   : %.1f MB (round 1 %.1f + round 2 %.1f + LinPIR %.1f) | client index %.1f MB | offline %.1f s | peak RSS %.2f GB\n", st1 + st2 + stL, st1, st2, stL, client_index_MB, offline, rss_GB());
    return all_ok ? 0 : 1;
}
