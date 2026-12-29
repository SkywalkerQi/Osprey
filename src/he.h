// 项目原生后端。提供随机流、环运算、BFV 批编码、密钥切换和 LinPIR，供检索与完整两轮入口使用。
// Native single-thread crypto primitives for Ospery.
//   AES-128 (hardware AES on ARMv8 / x86, software fallback) as PRF / CTR-PRG, negacyclic NTT (Harvey + Shoup), RNS RLWE over
//   Q = 3 x 30-bit primes (N = 4096, ~128-bit security for ternary secrets), gadget key switching, automorphisms,
//   BFV SIMD encoding for NTT-friendly plaintext primes t, and LinPIR (encrypted matrix-vector product with
//   Halevi-Shoup diagonals + baby-step/giant-step rotations, as in HintlessPIR's LinPIR).
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
// OpenMP helpers: thread count of parallel regions, and whether a region may start here (no nesting)
inline int omp_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}
inline int omp_tid() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
inline bool omp_top() {
#ifdef _OPENMP
    return !omp_in_parallel() && omp_get_max_threads() > 1;
#else
    return false;
#endif
}

using u8 = uint8_t; using u32 = uint32_t; using u64 = uint64_t; using i64 = int64_t; using u128 = unsigned __int128; using i128 = __int128;
inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline u64 powmod(u64 a, u64 e, u64 m) { u64 r = 1; a %= m; while (e) { if (e & 1) r = (u128)r * a % m; a = (u128)a * a % m; e >>= 1; } return r; }
inline bool is_prime(u64 n) { if (n < 2) return false; for (u64 d = 2; d * d <= n; ++d) if (n % d == 0) return false; return true; }
inline u64 mulhi(u64 a, u64 b) { return (u64)(((u128)a * b) >> 64); }
// Barrett reduction for q < 2^31 and x < 2^62
struct Barrett { u64 q, mu; explicit Barrett(u64 q_ = 1) : q(q_), mu(~0ull / q_) {} inline u64 red(u64 x) const { u64 r = x - mulhi(x, mu) * q; return r >= q ? r - q : r; } };

// ------------------------------------------------------------------ AES-128 -------------------------------
// Hardware AES: ARMv8 crypto extensions (aarch64) or AES-NI (x86-64); portable byte-wise fallback otherwise.
// All three compute standard AES-128, so every PRF / PRG output is identical across platforms.
static const u8 AES_SBOX[256] = {
0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16};
#if defined(__aarch64__) && defined(__ARM_FEATURE_AES) && !defined(AES_SOFT)
#include <arm_neon.h>
#define AES_IMPL "armv8-aes"
using blk = uint8x16_t;
inline blk blk_load(const void* p) { return vld1q_u8((const u8*)p); }
inline void blk_store(void* p, blk b) { vst1q_u8((u8*)p, b); }
#elif defined(__x86_64__) && defined(__AES__) && !defined(AES_SOFT)
#include <immintrin.h>
#define AES_IMPL "aes-ni"
using blk = __m128i;
inline blk blk_load(const void* p) { return _mm_loadu_si128((const __m128i*)p); }
inline void blk_store(void* p, blk b) { _mm_storeu_si128((__m128i*)p, b); }
#else
#define AES_IMPL "software (slow; compile with -march=native / -mcpu=native for hardware AES)"
struct blk { u8 b[16]; };
inline blk blk_load(const void* p) { blk x; memcpy(x.b, p, 16); return x; }
inline void blk_store(void* p, blk b) { memcpy(p, b.b, 16); }
#endif
struct AES128 {
    blk rk[11];
    explicit AES128(u64 k0 = 0, u64 k1 = 0) { u8 key[16]; memcpy(key, &k0, 8); memcpy(key + 8, &k1, 8); setkey(key); }
    void setkey(const u8* key) {
        u8 w[176]; memcpy(w, key, 16); u8 rc = 1;
        for (int i = 16; i < 176; i += 4) {
            u8 t[4] = {w[i - 4], w[i - 3], w[i - 2], w[i - 1]};
            if (i % 16 == 0) { u8 x = t[0]; t[0] = AES_SBOX[t[1]] ^ rc; t[1] = AES_SBOX[t[2]]; t[2] = AES_SBOX[t[3]]; t[3] = AES_SBOX[x]; rc = (u8)((rc << 1) ^ ((rc & 0x80) ? 0x1b : 0)); }
            for (int j = 0; j < 4; ++j) w[i + j] = w[i - 16 + j] ^ t[j];
        }
        for (int r = 0; r < 11; ++r) rk[r] = blk_load(w + 16 * r);
    }
#if defined(__aarch64__) && defined(__ARM_FEATURE_AES) && !defined(AES_SOFT)
    inline blk enc(blk b) const {
        for (int r = 0; r < 9; ++r) b = vaesmcq_u8(vaeseq_u8(b, rk[r]));
        return veorq_u8(vaeseq_u8(b, rk[9]), rk[10]);
    }
#elif defined(__x86_64__) && defined(__AES__) && !defined(AES_SOFT)
    inline blk enc(blk b) const {
        b = _mm_xor_si128(b, rk[0]); for (int r = 1; r < 10; ++r) b = _mm_aesenc_si128(b, rk[r]);
        return _mm_aesenclast_si128(b, rk[10]);
    }
#else
    static inline u8 xt(u8 x) { return (u8)((x << 1) ^ ((x & 0x80) ? 0x1b : 0)); }
    inline blk enc(blk in) const {
        u8* s = in.b; for (int i = 0; i < 16; ++i) s[i] ^= rk[0].b[i];
        for (int r = 1; r <= 10; ++r) {
            u8 t[16]; for (int c = 0; c < 4; ++c) for (int i = 0; i < 4; ++i) t[4 * c + i] = AES_SBOX[s[4 * ((c + i) % 4) + i]];   // SubBytes + ShiftRows
            if (r < 10) for (int c = 0; c < 4; ++c) { u8* a = t + 4 * c; u8 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], x = a0 ^ a1 ^ a2 ^ a3;
                a[0] ^= x ^ xt(a0 ^ a1); a[1] ^= x ^ xt(a1 ^ a2); a[2] ^= x ^ xt(a2 ^ a3); a[3] ^= x ^ xt(a3 ^ a0); }   // MixColumns
            for (int i = 0; i < 16; ++i) s[i] = t[i] ^ rk[r].b[i];
        }
        return in;
    }
#endif
    inline u64 prf(u64 a, u64 b = 0) const { u64 in[2] = {a, b}; u64 out[2]; blk_store(out, enc(blk_load(in))); return out[0]; }
};
struct PRG {   // AES-CTR stream
    AES128 aes; u64 ctr = 0; u64 buf[2]; int pos = 2;
    explicit PRG(u64 seed, u64 domain = 0) : aes(seed, domain ^ 0x9e3779b97f4a7c15ull) {}
    inline u64 next() { if (pos == 2) { u64 in[2] = {ctr++, 0}; blk_store(buf, aes.enc(blk_load(in))); pos = 0; } return buf[pos++]; }
    void fill(u64* out, size_t n) { size_t i = 0; for (; pos < 2 && i < n; ++i) out[i] = buf[pos++];
        for (; i + 2 <= n; i += 2) { u64 in[2] = {ctr++, 0}; blk_store(out + i, aes.enc(blk_load(in))); }
        for (; i < n; ++i) out[i] = next(); }
};

inline void aes_selftest() {   // FIPS-197 appendix C.1
    AES128 a(0x0706050403020100ull, 0x0f0e0d0c0b0a0908ull); u8 pt[16], o[16]; for (int i = 0; i < 16; ++i) pt[i] = (u8)(0x11 * i);
    blk_store(o, a.enc(blk_load(pt))); const u8 ex[16] = {0x69,0xc4,0xe0,0xd8,0x6a,0x7b,0x04,0x30,0xd8,0xcd,0xb7,0x80,0x70,0xb4,0xc5,0x5a};
    if (memcmp(o, ex, 16)) { fprintf(stderr, "FATAL: AES self-test failed (%s)\n", AES_IMPL); exit(2); }
}
// key=value metadata written by export_data.py (data directory: $CMP5_DATA, default cmp5/data/)
inline std::string data_dir() { const char* e = getenv("CMP5_DATA"); std::string p = e ? e : "cmp5/data/"; if (p.back() != '/') p += '/'; return p; }
inline double meta(const std::string& key, double def = NAN) {
    FILE* f = fopen((data_dir() + "meta.txt").c_str(), "r"); if (!f) { fprintf(stderr, "cannot open %smeta.txt\n", data_dir().c_str()); exit(1); }
    char k[128]; double v; double out = def; while (fscanf(f, "%127s %lf", k, &v) == 2) if (key == k) out = v; fclose(f);
    if (std::isnan(out)) { fprintf(stderr, "meta.txt: missing %s\n", key.c_str()); exit(1); } return out;
}

// ------------------------------------------------------------------ NTT -------------------------------------
struct NTT {
    u32 q = 0, N = 0, logN = 0; std::vector<u32> w, ws, iw, iws; u32 ninv = 0, ninvs = 0; u64 psi = 0;
    static u32 shoup(u32 w, u32 q) { return (u32)(((u64)w << 32) / q); }
    static inline u32 mulsh(u32 x, u32 w, u32 ws, u32 q) { u32 hi = (u32)(((u64)x * ws) >> 32); u32 r = x * w - hi * q; return r >= q ? r - q : r; }
    NTT() {}
    NTT(u32 q_, u32 N_) : q(q_), N(N_) {
        while ((1u << logN) < N) ++logN;
        for (u64 g = 2;; ++g) { psi = powmod(g, (q - 1) / (2 * N), q); if (powmod(psi, N, q) == q - 1) break; }
        u64 ipsi = powmod(psi, q - 2, q);
        w.resize(N); iw.resize(N); ws.resize(N); iws.resize(N);
        for (u32 k = 0; k < N; ++k) {
            u32 r = 0; for (u32 b = 0; b < logN; ++b) if (k >> b & 1) r |= 1u << (logN - 1 - b);
            w[k] = powmod(psi, r, q); iw[k] = powmod(ipsi, r, q); ws[k] = shoup(w[k], q); iws[k] = shoup(iw[k], q);
        }
        ninv = powmod(N, q - 2, q); ninvs = shoup(ninv, q);
    }
    void fwd(u32* a) const {
        u32 t = N;
        for (u32 m = 1; m < N; m <<= 1) { t >>= 1;
            for (u32 i = 0; i < m; ++i) { u32 W = w[m + i], Ws = ws[m + i]; u32* x = a + 2 * i * t; u32* y = x + t;
                for (u32 j = 0; j < t; ++j) { u32 U = x[j], V = mulsh(y[j], W, Ws, q); u32 s = U + V; x[j] = s >= q ? s - q : s; y[j] = U >= V ? U - V : U + q - V; } } }
    }
    void inv(u32* a) const {
        u32 t = 1;
        for (u32 m = N; m > 1; m >>= 1) { u32 h = m >> 1;
            for (u32 i = 0; i < h; ++i) { u32 W = iw[h + i], Ws = iws[h + i]; u32* x = a + 2 * i * t; u32* y = x + t;
                for (u32 j = 0; j < t; ++j) { u32 U = x[j], V = y[j]; u32 s = U + V; x[j] = s >= q ? s - q : s; y[j] = mulsh(U >= V ? U - V : U + q - V, W, Ws, q); } }
            t <<= 1; }
        for (u32 j = 0; j < N; ++j) a[j] = mulsh(a[j], ninv, ninvs, q);
    }
};

// ------------------------------------------------------------------ RNS ring --------------------------------
constexpr int L = 3, LMAX = 3, WB = 15, ND = 2;   // L: default limb count (Ring::L is per-ring)      // limbs, gadget sub-digit bits, sub-digits per limb
// 为每个 RNS 素数维护 NTT 运算，并提供跨素数 CRT 重构系数。
struct Ring {
    u32 N = 4096, logN = 12; int L = 3; u32 qs[LMAX]; NTT ntt[LMAX]; Barrett br[LMAX]; u128 Q = 1; u128 crt[LMAX];
    explicit Ring(u32 N_ = 4096, int nl = 3) : N(N_), L(nl) {
        logN = 0; while ((1u << logN) < N) ++logN;
        int k = 0; for (u64 c = ((1ull << 30) - 1) / (2 * N) * 2 * N + 1; k < L; c -= 2 * N) if (is_prime(c)) qs[k++] = (u32)c;
        for (int i = 0; i < L; ++i) { ntt[i] = NTT(qs[i], N); br[i] = Barrett(qs[i]); Q *= qs[i]; }
        for (int i = 0; i < L; ++i) { u128 Qi = Q / qs[i]; crt[i] = Qi * powmod((u64)(Qi % qs[i]), qs[i] - 2, qs[i]) % Q; }
    }
    size_t sz() const { return (size_t)L * N; }
    void fwd(u32* a) const { for (int i = 0; i < L; ++i) ntt[i].fwd(a + (size_t)i * N); }
    void inv(u32* a) const { for (int i = 0; i < L; ++i) ntt[i].inv(a + (size_t)i * N); }
    u32 small(i64 v, int i) const { i64 m = v % (i64)qs[i]; return (u32)(m < 0 ? m + qs[i] : m); }
    void add(u32* a, const u32* b) const { for (int i = 0; i < L; ++i) { u32 q = qs[i]; u32* x = a + (size_t)i * N; const u32* y = b + (size_t)i * N; for (u32 r = 0; r < N; ++r) { u32 s = x[r] + y[r]; x[r] = s >= q ? s - q : s; } } }
    void sub(u32* a, const u32* b) const { for (int i = 0; i < L; ++i) { u32 q = qs[i]; u32* x = a + (size_t)i * N; const u32* y = b + (size_t)i * N; for (u32 r = 0; r < N; ++r) x[r] = x[r] >= y[r] ? x[r] - y[r] : x[r] + q - y[r]; } }
    void mul(u32* a, const u32* b) const { for (int i = 0; i < L; ++i) { const Barrett& B = br[i]; u32* x = a + (size_t)i * N; const u32* y = b + (size_t)i * N; for (u32 r = 0; r < N; ++r) x[r] = B.red((u64)x[r] * y[r]); } }
    // acc += a*b (lazy, u64 accumulators; caller reduces)
    void mac(u64* acc, const u32* a, const u32* b) const { for (size_t r = 0; r < sz(); ++r) acc[r] += (u64)a[r] * b[r]; }
    void reduce(const u64* acc, u32* out) const { for (int i = 0; i < L; ++i) for (u32 r = 0; r < N; ++r) out[(size_t)i * N + r] = acc[(size_t)i * N + r] % qs[i]; }
    void automorph(const u32* a, u32* out, u64 g) const {   // a(X) -> a(X^g), coefficient form
        for (u32 r = 0; r < N; ++r) { u64 t = (u64)r * g % (2 * N); u32 d = t < N ? t : t - N; bool ng = t >= N;
            for (int i = 0; i < L; ++i) { u32 v = a[(size_t)i * N + r]; out[(size_t)i * N + d] = ng && v ? qs[i] - v : v; } }
    }
    void uniform(u32* a, PRG& g) const { for (int i = 0; i < L; ++i) for (u32 r = 0; r < N; ++r) a[(size_t)i * N + r] = (u32)(g.next() % qs[i]); }
    u128 to_int(const u32* a, u32 r) const { u128 x = 0; for (int i = 0; i < L; ++i) x = (x + (u128)a[(size_t)i * N + r] * crt[i]) % Q; return x; }
};

struct RlweKey {
    const Ring* R; std::vector<int8_t> s; std::vector<u32> s_ntt; std::mt19937_64 rng; std::normal_distribution<double> gauss{0.0, 3.2};
    RlweKey(const Ring& R_, u64 seed) : R(&R_), rng(seed) {
        s.resize(R->N); std::uniform_int_distribution<int> t(-1, 1); for (auto& x : s) x = (int8_t)t(rng);
        s_ntt.resize(R->sz()); for (int i = 0; i < R->L; ++i) for (u32 r = 0; r < R->N; ++r) s_ntt[(size_t)i * R->N + r] = R->small(s[r], i);
        R->fwd(s_ntt.data());
    }
    void error(u32* e) { for (u32 r = 0; r < R->N; ++r) { i64 v = llround(gauss(rng)); for (int i = 0; i < R->L; ++i) e[(size_t)i * R->N + r] = R->small(v, i); } }
    // c0 = -a*s + e + m  (a given in NTT form; m, c0 coefficient form; m may be null)
    void enc_c0(const u32* a_ntt, const u32* m, u32* c0) {
        std::vector<u32> t(a_ntt, a_ntt + R->sz()); R->mul(t.data(), s_ntt.data()); R->inv(t.data());
        error(c0); if (m) R->add(c0, m); R->sub(c0, t.data());
    }
    // phase c0 + c1*s (coefficient form in/out)
    void phase(const u32* c0, const u32* c1, u32* out) const {
        std::vector<u32> t(c1, c1 + R->sz()); R->fwd(t.data()); R->mul(t.data(), s_ntt.data()); R->inv(t.data());
        memcpy(out, c0, 4 * R->sz()); R->add(out, t.data());
    }
};

// key switching: KSK (from s' to s) = { (b_k, a_k) } k = limb*ND + digit, NTT form, b = -a s + e + 2^(WB t) [limb i] s'
struct KSKey { std::vector<u32> b, a; };
inline KSKey gen_ksk(RlweKey& K, const u32* sprime_coef, PRG& g) {
    const Ring& R = *K.R; KSKey key; key.b.resize((size_t)R.L * ND * R.sz()); key.a.resize((size_t)R.L * ND * R.sz());
    for (int li = 0; li < R.L; ++li) for (int t = 0; t < ND; ++t) {
        size_t off = (size_t)(li * ND + t) * R.sz(); u32* a = &key.a[off]; u32* b = &key.b[off];
        R.uniform(a, g); R.fwd(a);
        std::vector<u32> m(R.sz(), 0); u64 f = powmod(2, WB * t, R.qs[li]);
        for (u32 r = 0; r < R.N; ++r) m[(size_t)li * R.N + r] = (u64)sprime_coef[(size_t)li * R.N + r] * f % R.qs[li];
        K.enc_c0(a, m.data(), b); R.fwd(b);
    }
    return key;
}
// returns (d0, d1) coefficient form such that d0 + d1 s = c1 s' (+ noise)
inline void key_switch(const Ring& R, const u32* c1, const KSKey& K, u32* d0, u32* d1) {
    std::vector<u64> a0(R.sz(), 0), a1(R.sz(), 0); std::vector<u32> dn(R.sz());
    const u32 mask = (1u << WB) - 1; u32 N = R.N;
    for (int li = 0; li < R.L; ++li) for (int t = 0; t < ND; ++t) {
        for (u32 r = 0; r < N; ++r) { u32 v = (c1[(size_t)li * N + r] >> (WB * t)) & mask; for (int i = 0; i < R.L; ++i) dn[(size_t)i * N + r] = v; }
        R.fwd(dn.data()); size_t off = (size_t)(li * ND + t) * R.sz();
        R.mac(a0.data(), dn.data(), &K.b[off]); R.mac(a1.data(), dn.data(), &K.a[off]);
    }
    R.reduce(a0.data(), d0); R.reduce(a1.data(), d1); R.inv(d0); R.inv(d1);
}
struct Ct { std::vector<u32> c0, c1; };   // coefficient form unless noted
// apply automorphism X->X^g to ct (coefficient form) and key-switch back to s
inline Ct eval_auto(const Ring& R, const Ct& c, u64 g, const KSKey& K) {
    Ct o; o.c0.resize(R.sz()); o.c1.resize(R.sz()); std::vector<u32> c1g(R.sz()), d0(R.sz());
    R.automorph(c.c0.data(), o.c0.data(), g); R.automorph(c.c1.data(), c1g.data(), g);
    key_switch(R, c1g.data(), K, d0.data(), o.c1.data()); R.add(o.c0.data(), d0.data());
    return o;
}

// ------------------------------------------------------------------ BFV SIMD + LinPIR ------------------------
struct Simd {   // slots of R_t = Z_t[X]/(X^N+1), arranged as 2 rows x N/2; rotation by k = automorphism 5^k
    u32 t, N, n2; NTT nt; std::vector<u32> slot2idx;   // slot (r,i) -> index into NTT output
    Simd(u32 t_, u32 N_) : t(t_), N(N_), n2(N_ / 2), nt(t_, N_) {
        std::vector<u32> x(N, 0); x[1] = 1; nt.fwd(x.data());                          // x[k] = psi^{e_k}
        std::unordered_map<u32, u32> lg; u64 p = nt.psi; for (u32 e = 1; e < 2 * N; e += 2) { lg[(u32)powmod(nt.psi, e, t)] = e; } (void)p;
        std::vector<u32> e2k(2 * N, 0); for (u32 k = 0; k < N; ++k) e2k[lg[x[k]]] = k;
        slot2idx.resize(N); u64 g = 1;
        for (u32 i = 0; i < n2; ++i) { slot2idx[i] = e2k[g]; slot2idx[n2 + i] = e2k[2 * N - g]; g = g * 5 % (2 * N); }
    }
    // slots (u32 mod t, length N: row-major 2 x n2) -> centered integer coefficients
    void encode(const u32* slots, i64* coef) const {
        std::vector<u32> v(N); for (u32 s = 0; s < N; ++s) v[slot2idx[s]] = slots[s];
        nt.inv(v.data()); for (u32 r = 0; r < N; ++r) coef[r] = v[r] > t / 2 ? (i64)v[r] - t : v[r];
    }
    void decode(const u32* coef_mod_t, u32* slots) const {
        std::vector<u32> v(coef_mod_t, coef_mod_t + N); nt.fwd(v.data()); for (u32 s = 0; s < N; ++s) slots[s] = v[slot2idx[s]];
    }
    u64 rot_g(u32 k) const { return powmod(5, k, 2 * N); }
};

// 原生 BFV 消息编码、批量加密和解密。这里的噪声计数与 SEAL 剩余预算使用不同口径。
struct Bfv {   // BFV with plaintext modulus t on ring R, long-term key K
    const Ring* R; RlweKey* K; Simd sm; u128 delta; std::vector<u32> delta_r;
    Bfv(const Ring& R_, RlweKey& K_, u32 t) : R(&R_), K(&K_), sm(t, R_.N) { delta = R->Q / t; for (int i = 0; i < R->L; ++i) delta_r.push_back((u32)(delta % R->qs[i])); }
    // plaintext from slots -> RNS NTT form (for ct x pt products)
    void pt_ntt(const u32* slots, u32* out) const {
        std::vector<i64> c(R->N); sm.encode(slots, c.data());
        for (int i = 0; i < R->L; ++i) for (u32 r = 0; r < R->N; ++r) out[(size_t)i * R->N + r] = R->small(c[r], i);
        R->fwd(out);
    }
    Ct encrypt(const u32* slots, PRG& g) {
        std::vector<i64> c(R->N); sm.encode(slots, c.data()); std::vector<u32> m(R->sz());
        for (int i = 0; i < R->L; ++i) for (u32 r = 0; r < R->N; ++r) m[(size_t)i * R->N + r] = (u64)R->small(c[r], i) * delta_r[i] % R->qs[i];
        Ct ct; ct.c1.resize(R->sz()); ct.c0.resize(R->sz()); R->uniform(ct.c1.data(), g); std::vector<u32> an(ct.c1); R->fwd(an.data());
        K->enc_c0(an.data(), m.data(), ct.c0.data()); return ct;
    }
    void decrypt(const Ct& ct, u32* slots, int* noise_bits = nullptr) const {
        std::vector<u32> ph(R->sz()); K->phase(ct.c0.data(), ct.c1.data(), ph.data()); std::vector<u32> m(R->N); u128 mx = 0; u32 t = sm.t;
        for (u32 r = 0; r < R->N; ++r) { u128 x = R->to_int(ph.data(), r); u128 v = ((u128)t * x + R->Q / 2) / R->Q % t; m[r] = (u32)v;
            if (noise_bits) { u128 nz = (x + R->Q - delta * v % R->Q) % R->Q; if (nz > R->Q / 2) nz = R->Q - nz; mx = std::max(mx, nz); } }
        if (noise_bits) { int b = 0; while (mx) { ++b; mx >>= 1; } *noise_bits = b; }
        sm.decode(m.data(), slots);
    }
};

// LinPIR: y = A v over Z_t for a public R x C matrix A (rows <= any, C <= 2*n2*H), v encrypted by the client.
// v is split into H halves of n2 entries, each placed in both slot rows; outputs: blocks of 2*n2 rows.
// 按对角线预处理矩阵，用旋转和明密文乘法计算加密的矩阵向量积。
struct LinPir {
    const Ring* R; u32 t, n2, rows, cols, H, O, g1, g2; std::vector<std::vector<u32>> diag;   // [o][h][a][b] -> L*N (NTT form)
    LinPir(const Ring& R_, u32 t_, u32 rows_, u32 cols_) : R(&R_), t(t_), n2(R_.N / 2), rows(rows_), cols(cols_) {
        H = (cols + n2 - 1) / n2; O = (rows + 2 * n2 - 1) / (2 * n2); g1 = 1; while (g1 * g1 < n2) g1 <<= 1; g2 = n2 / g1;
    }
    size_t idx(u32 o, u32 h, u32 a, u32 b) const { return (((size_t)o * H + h) * g2 + a) * g1 + b; }
    // entry(r, c) -> value mod t
    template <class F> void preprocess(const Bfv& bfv, F entry) {
        diag.assign((size_t)O * H * g2 * g1, {});
        const long tot = (long)O * H * g2 * g1;
#pragma omp parallel for schedule(dynamic, 16) if (omp_top())
        for (long fi = 0; fi < tot; ++fi) {
            const u32 b = fi % g1, a = (fi / g1) % g2, h = (fi / ((long)g1 * g2)) % H, o = fi / ((long)g1 * g2 * H);
            std::vector<u32> sl(R->N);
            u32 k = g1 * a + b;
            for (u32 rr = 0; rr < 2; ++rr) for (u32 i = 0; i < n2; ++i) {
                u32 isrc = (i + n2 - (g1 * a) % n2) % n2;                       // pre-rotation by -g1*a
                u64 row = (u64)o * 2 * n2 + (u64)rr * n2 + isrc, col = (u64)h * n2 + (isrc + k) % n2;
                sl[rr * n2 + i] = (row < rows && col < cols) ? (u32)entry(row, col) : 0;
            }
            auto& d = diag[idx(o, h, a, b)]; d.resize(R->sz()); bfv.pt_ntt(sl.data(), d.data());
        }
    }
    // vin: H ciphertexts (coefficient form); k1 = key for rotation by 1, kg = key for rotation by g1
    // inner > 0: the slice loop runs on `inner` threads even inside an outer parallel region (nested OpenMP)
    std::vector<Ct> eval(const std::vector<Ct>& vin, const KSKey& k1, const KSKey& kg, const Simd& sm, int inner = 0) const {
        const Ring& Rg = *R; size_t S = Rg.sz();
        // baby steps: rot_b(v_h) in NTT form
        std::vector<std::vector<u32>> b0((size_t)H * g1), b1((size_t)H * g1);
        for (u32 h = 0; h < H; ++h) { Ct cur = vin[h];
            for (u32 b = 0; b < g1; ++b) {
                if (b) cur = eval_auto(Rg, cur, sm.rot_g(1), k1);
                b0[h * g1 + b] = cur.c0; b1[h * g1 + b] = cur.c1; Rg.fwd(b0[h * g1 + b].data()); Rg.fwd(b1[h * g1 + b].data());
            } }
        std::vector<Ct> out(O);
        std::vector<u64> a0(S), a1(S); std::vector<u32> s0(S), s1(S);
        for (u32 o = 0; o < O; ++o) {
            Ct acc; bool have = false;
            for (int a = (int)g2 - 1; a >= 0; --a) {                          // Horner over giant steps
                const size_t SL = 512; const long nsl = (long)((S + SL - 1) / SL);   // coefficient slices (never cross a limb)
#pragma omp parallel for schedule(static) num_threads(inner > 0 ? inner : omp_threads()) if (inner > 1 || (inner == 0 && omp_top()))
                for (long sl = 0; sl < nsl; ++sl) { const size_t r0 = (size_t)sl * SL, r1 = std::min(S, r0 + SL); const u64 q = Rg.qs[r0 / Rg.N];
                    for (size_t r = r0; r < r1; ++r) { a0[r] = 0; a1[r] = 0; }
                    for (u32 h = 0; h < H; ++h) for (u32 b = 0; b < g1; ++b) {
                        const u32* dd = diag[idx(o, h, a, b)].data(); const u32* x0 = b0[h * g1 + b].data(); const u32* x1 = b1[h * g1 + b].data();
                        for (size_t r = r0; r < r1; ++r) { a0[r] += (u64)dd[r] * x0[r]; a1[r] += (u64)dd[r] * x1[r]; }
                        if ((b & 7) == 7) for (size_t r = r0; r < r1; ++r) { a0[r] %= q; a1[r] %= q; }
                    }
                    for (size_t r = r0; r < r1; ++r) { s0[r] = (u32)(a0[r] % q); s1[r] = (u32)(a1[r] % q); } }
                Rg.inv(s0.data()); Rg.inv(s1.data());
                if (have) { acc = eval_auto(Rg, acc, sm.rot_g(g1), kg); Rg.add(acc.c0.data(), s0.data()); Rg.add(acc.c1.data(), s1.data()); }
                else { acc.c0 = s0; acc.c1 = s1; have = true; }
            }
            out[o] = acc;
        }
        return out;
    }
    size_t storage_bytes() const { return diag.size() * R->sz() * 4; }
};

// helper: rotation keys (by 1 and by g1) for a Bfv context
inline void gen_rot_keys(RlweKey& K, const Simd& sm, u32 g1, PRG& g, KSKey& k1, KSKey& kg) {
    const Ring& R = *K.R; std::vector<u32> sc(R.sz()), sg(R.sz());
    for (int i = 0; i < R.L; ++i) for (u32 r = 0; r < R.N; ++r) sc[(size_t)i * R.N + r] = R.small(K.s[r], i);
    R.automorph(sc.data(), sg.data(), sm.rot_g(1)); k1 = gen_ksk(K, sg.data(), g);
    R.automorph(sc.data(), sg.data(), sm.rot_g(g1)); kg = gen_ksk(K, sg.data(), g);
}
inline std::vector<u32> plaintext_primes(u32 N, int count, u32 bits = 21) {   // t = 1 mod 2N
    std::vector<u32> out; for (u64 c = ((1ull << bits) - 1) / (2 * N) * 2 * N + 1; (int)out.size() < count; c -= 2 * N) if (is_prime(c)) out.push_back((u32)c);
    return out;
}
inline double ct_MB(const Ring& R, bool seeded = false) { return (seeded ? 1.0 : 2.0) * R.N * R.L * 30 / 8 / 1e6; }
