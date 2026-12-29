// 文档基准的在线 RLWE 后端。封装 SEAL 的 NTT 与模运算，保留 SuBPIR 自有的系数消息格式。
#pragma once

#include <seal/seal.h>
#include <seal/util/ntt.h>
#include <seal/util/polyarithsmallmod.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <omp.h>

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;
using u128 = unsigned __int128;
using i128 = __int128;

inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline int omp_threads() { return omp_get_max_threads(); }
inline int omp_tid() { return omp_get_thread_num(); }
inline bool omp_top() { return !omp_in_parallel() && omp_get_max_threads() > 1; }

// Original N=4096 moduli in their original limb order.
inline constexpr u32 online_primes[] = {1073692673, 1073668097, 1073651713};
inline constexpr u32 auxiliary_plain_primes[] = {2056193, 1990657};

inline u64 inverse_mod(u64 operand, u64 modulus) {
    u64 result;
    if (!seal::util::try_invert_uint_mod(operand, seal::Modulus(modulus), result)) {
        throw std::runtime_error("CRT factors are not coprime");
    }
    return result;
}

class PRG {
public:
    explicit PRG(u64 seed, u64 domain = 0) : generator_(seal::prng_seed_type{seed, domain}) {}
    u64 next() {
        u64 value;
        generator_.generate(sizeof(value), reinterpret_cast<seal::seal_byte*>(&value));
        return value;
    }

private:
    seal::Blake2xbPRNG generator_;
};

// SEAL works on uint64_t buffers. The protocol retains its 32-bit RNS
// representation and 30-bit wire format, so conversions are local to a thread.
class SealNtt {
public:
    SealNtt(u32 size, u32 prime) : size_(size), modulus_(prime), table_(12, modulus_) {}

    void fwd(u32* coefficients) const { transform(coefficients, true); }
    void inv(u32* coefficients) const { transform(coefficients, false); }

    void combine(u32* lhs, const u32* rhs, bool multiply) const {
        thread_local std::vector<u64> left, right;
        left.assign(lhs, lhs + size_);
        right.assign(rhs, rhs + size_);
        if (multiply) {
            seal::util::dyadic_product_coeffmod(left.data(), right.data(), size_, modulus_, left.data());
        } else {
            seal::util::sub_poly_coeffmod(left.data(), right.data(), size_, modulus_, left.data());
        }
        std::copy(left.begin(), left.end(), lhs);
    }

private:
    void transform(u32* coefficients, bool forward) const {
        thread_local std::vector<u64> buffer;
        buffer.assign(coefficients, coefficients + size_);
        if (forward) seal::util::ntt_negacyclic_harvey(buffer.data(), table_);
        else seal::util::inverse_ntt_negacyclic_harvey(buffer.data(), table_);
        std::copy(buffer.begin(), buffer.end(), coefficients);
    }

    u32 size_;
    seal::Modulus modulus_;
    seal::util::NTTTables table_;
};

// Adapter for the coefficient-domain RLWE messages used by SuBPIR. The public
// seed generates the a component, while only the b component goes on the wire.
// 为每个 RNS 素数维护 NTT 运算，并提供跨素数 CRT 重构系数。
struct Ring {
    const u32 N;
    const int L;
    const u32* qs = online_primes;
    u128 Q = 1;
    u128 crt[3]{};
    std::vector<SealNtt> ntt;

    explicit Ring(u32 size, int limbs) : N(size), L(limbs) {
        if (size != 4096 || limbs < 1 || limbs > 3) throw std::invalid_argument("Unsupported SuBPIR ring");
        ntt.reserve(L);
        for (int i = 0; i < L; ++i) {
            Q *= qs[i];
            ntt.emplace_back(N, qs[i]);
        }
        for (int i = 0; i < L; ++i) {
            const auto factor = Q / qs[i];
            crt[i] = factor * inverse_mod(factor % qs[i], qs[i]) % Q;
        }
    }

    size_t sz() const { return size_t(N) * L; }
    u32 small(i64 value, int limb) const {
        const auto residue = value % qs[limb];
        return residue < 0 ? residue + qs[limb] : residue;
    }
    void fwd(u32* data) const {
        for (int i = 0; i < L; ++i) ntt[i].fwd(data + i * N);
    }
    void inv(u32* data) const {
        for (int i = 0; i < L; ++i) ntt[i].inv(data + i * N);
    }
    void mul(u32* lhs, const u32* rhs) const {
        for (int i = 0; i < L; ++i) ntt[i].combine(lhs + i * N, rhs + i * N, true);
    }
    void sub(u32* lhs, const u32* rhs) const {
        for (int i = 0; i < L; ++i) ntt[i].combine(lhs + i * N, rhs + i * N, false);
    }
    void uniform(u32* data, PRG& generator) const {
        for (int i = 0; i < L; ++i) {
            const u64 q = qs[i];
            const u64 cutoff = (u64(0) - q) % q;
            for (u32 j = 0; j < N; ++j) {
                u64 value;
                do { value = generator.next(); } while (value < cutoff);
                data[i * N + j] = value % q;
            }
        }
    }
};
