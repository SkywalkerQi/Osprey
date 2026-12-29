// 官方 SEAL 的 BFV 辅助协议。为两个明文素数建立独立上下文，按对角线执行同态矩阵乘法，再用 CRT 恢复。
#pragma once

// BFV LinPIR using the same two plaintext primes and BSGS layout as Ospery.
// Adapted from document_bench/seal_pilot_20261226/seal_linshared.h.
#include <seal/seal.h>
#include <sstream>
#include <stdexcept>
#include <mutex>

// 每个辅助明文模数各自持有密钥、旋转密钥和预处理后的对角线。
struct SealLinContext {
    std::shared_ptr<seal::SEALContext> context;
    seal::SecretKey key;
    seal::GaloisKeys rotations;
    std::vector<seal::Plaintext> diagonals;
};

// 共享预处理接口，依次执行静态预处理、秘密加密、同态求值和客户端恢复。
struct LinShared {
    using Message=std::vector<std::vector<seal::Ciphertext>>;
    std::vector<std::unique_ptr<SealLinContext>> contexts;
    std::vector<u32> ts;
    u32 N=4096,rows1=0,rows1p=0,rows2=0,H=2,O=0,g1=64,g2=32;
    int NT=2;
    const PslDb *A=nullptr,*B=nullptr;
    size_t store=0,key_wire=0,one_query_wire=0,one_response_wire=0;
    double t_pre=0;

    template<class T> static std::string wire(const T& value) {
        std::ostringstream s(std::ios::binary);
        value.save(s,seal::compr_mode_type::none);
        return s.str();
    }
    size_t index(u32 o,u32 h,u32 a,u32 b) const {
        return (((size_t)o*H+h)*g2+a)*g1+b;
    }
    u32 entry(u64 row,u64 col,u32 t) const {
        const PslDb* D;u64 rr;
        if(row<rows1) {D=A;rr=row;}
        else if(row<rows1p) return 0;
        else {D=B;rr=row-rows1p;}
        const Ring& ring=*D->Rg;
        const u32* hr=&D->hint[rr*ring.sz()];u128 x=0;
        for(int i=0;i<ring.L;++i) x=(x+(u128)hr[(size_t)i*N+col]*ring.crt[i])%ring.Q;
        i128 xc=x>ring.Q/2?(i128)x-(i128)ring.Q:(i128)x;
        if(D->shift) {
            const i128 h=(i128)1<<(D->shift-1);
            xc=(xc>=0?xc+h:xc+h-((i128)1<<D->shift)+1)>>D->shift;
        }
        const i64 m=(i64)(xc%(i128)t);
        return (u32)(m<0?m+t:m);
    }
    void setup(PslDb& a,PslDb& b,int nt,bool osr) {
        (void)osr; // SEAL always uses its native OS-seeded RNG, including synthetic selftests.
        double started=now();A=&a;B=&b;NT=nt;
        rows1=a.rows;rows1p=(rows1+N-1)/N*N;rows2=b.rows;O=(rows1p+rows2+N-1)/N;
        if (NT != 2) throw std::invalid_argument("SuBPIR LinPIR requires two plaintext primes");
        ts.assign(std::begin(auxiliary_plain_primes), std::end(auxiliary_plain_primes));
        auto special=seal::CoeffModulus::Create(N,{19});
        std::vector<seal::Modulus> moduli;
        for(int i=0;i<3;++i)moduli.emplace_back(online_primes[i]);
        moduli.push_back(special[0]);
        for(int k=0;k<NT;++k) {
            auto c=std::make_unique<SealLinContext>();
            seal::EncryptionParameters parms(seal::scheme_type::bfv);
            parms.set_poly_modulus_degree(N);parms.set_coeff_modulus(moduli);parms.set_plain_modulus(ts[k]);
            c->context=std::make_shared<seal::SEALContext>(parms,true,seal::sec_level_type::tc128);
            if(!c->context->parameters_set())throw std::runtime_error(c->context->parameter_error_message());
            const auto& active=c->context->first_context_data()->parms().coeff_modulus();
            if(active.size()!=3)throw std::runtime_error("SEAL must keep three data RNS limbs");
            for(int i=0;i<3;++i)if(active[i].value()!=online_primes[i])throw std::runtime_error("Data modulus changed");
            seal::KeyGenerator keygen(*c->context);c->key=keygen.secret_key();
            keygen.create_galois_keys(std::vector<int>{1,(int)g1},c->rotations);
            key_wire+=wire(c->rotations).size();
            contexts.push_back(std::move(c));
            printf("SEAL_CONTEXT prime=%d version=%s N=%u t=%u key_coeff_bits=%d data_coeff_bits=%d special_prime=%llu tc128_accepted=1 native_error=CENTERED_BINOMIAL\n",k,SEAL_VERSION,N,ts[k],
                contexts[k]->context->key_context_data()->total_coeff_modulus_bit_count(),
                contexts[k]->context->first_context_data()->total_coeff_modulus_bit_count(),
                (unsigned long long)special[0].value());fflush(stdout);
        }
        const long count=(long)O*H*g2*g1;
        for(auto& c:contexts)c->diagonals.resize(count);
        // Each task owns its SEAL objects and writes one independent plaintext.
        // Read-only contexts and original hints may be shared.
        std::exception_ptr failure;std::mutex error_mutex;
#pragma omp parallel for schedule(dynamic,8) if(omp_top())
        for(long task=0;task<(long)NT*count;++task) {
            try {
                const int k=task/count;const long fi=task%count;
                const u32 bb=fi%g1,aa=(fi/g1)%g2,hh=(fi/((long)g1*g2))%H,oo=fi/((long)g1*g2*H);
                auto& c=*contexts[k];const u32 n2=N/2,shift=g1*aa;
                std::vector<uint64_t> slots(N);
                for(u32 rr=0;rr<2;++rr)for(u32 i=0;i<n2;++i) {
                    const u32 src=(i+n2-shift%n2)%n2;
                    const u64 row=(u64)oo*N+(u64)rr*n2+src,col=(u64)hh*n2+(src+shift+bb)%n2;
                    slots[rr*n2+i]=(row<(u64)rows1p+rows2 && col<N)?entry(row,col,ts[k]):0;
                }
                seal::BatchEncoder encoder(*c.context);seal::Evaluator evaluator(*c.context);
                auto& diagonal=c.diagonals[fi];encoder.encode(slots,diagonal);
                if (!diagonal.is_zero()) {
                    evaluator.transform_to_ntt_inplace(diagonal,c.context->first_parms_id(),seal::MemoryPoolHandle::New());
                } else diagonal.release();
            } catch(...) {std::lock_guard<std::mutex> guard(error_mutex);if(!failure)failure=std::current_exception();}
        }
        if(failure)std::rethrow_exception(failure);
        for(auto& c:contexts)for(auto& d:c->diagonals)store+=d.coeff_count()*sizeof(uint64_t);
        seal::Plaintext zero;seal::BatchEncoder encoder(*contexts[0]->context);
        encoder.encode(std::vector<uint64_t>(N),zero);
        seal::Encryptor encryptor(*contexts[0]->context,contexts[0]->key);
        const auto seeded=encryptor.encrypt_symmetric(zero);one_query_wire=wire(seeded).size();
        seal::Ciphertext full;encryptor.encrypt_symmetric(zero,full);one_response_wire=wire(full).size();
        std::vector<u32>().swap(a.hint);std::vector<u32>().swap(b.hint);
        t_pre=now()-started;
    }
    Message query(const std::vector<int8_t>& s,Rand&) const {
        Message out(NT);
        for(int k=0;k<NT;++k) {
            auto& c=*contexts[k];seal::BatchEncoder encoder(*c.context);seal::Encryptor encryptor(*c.context,c.key);
            for(u32 h=0;h<H;++h) {
                std::vector<uint64_t> slots(N);
                for(u32 rr=0;rr<2;++rr)for(u32 i=0;i<N/2;++i) {
                    const int v=s[h*(N/2)+i];slots[rr*(N/2)+i]=v<0?ts[k]-1:v;
                }
                seal::Plaintext plain;encoder.encode(slots,plain);
                const auto seeded=encryptor.encrypt_symmetric(plain);
                std::istringstream input(wire(seeded),std::ios::binary);
                seal::Ciphertext ct;ct.load(*c.context,input);out[k].push_back(std::move(ct));
            }
        }
        return out;
    }
    // 在密文上计算恢复向量，结果仍由客户端解密。
    Message eval(const Message& in) const {
        Message out(NT);for(auto& v:out)v.resize(O);
        std::vector<std::vector<seal::Ciphertext>> baby(NT);
        for(int k=0;k<NT;++k) {
            auto& c=*contexts[k];seal::Evaluator evaluator(*c.context);baby[k].resize(H*g1);
            for(u32 h=0;h<H;++h) {
                auto current=in[k][h];
                for(u32 b=0;b<g1;++b) {
                    if(b)evaluator.rotate_rows_inplace(current,1,c.rotations);
                    baby[k][h*g1+b]=current;evaluator.transform_to_ntt_inplace(baby[k][h*g1+b]);
                }
            }
        }
        std::exception_ptr failure;std::mutex error_mutex;
#pragma omp parallel for schedule(dynamic,1) if(omp_top())
        for(long task=0;task<(long)NT*O;++task) {
            try {
                const int k=task/O;const u32 o=task%O;auto& c=*contexts[k];
                seal::Evaluator evaluator(*c.context);const auto pool=seal::MemoryPoolHandle::New();
                seal::Ciphertext acc;bool have=false;
                for(int a=(int)g2-1;a>=0;--a) {
                    seal::Ciphertext sum;bool any=false;
                    for(u32 h=0;h<H;++h)for(u32 b=0;b<g1;++b) {
                        const auto& diagonal = c.diagonals[index(o,h,a,b)];
                        if (!diagonal.coeff_count()) continue;
                        seal::Ciphertext product;
                        evaluator.multiply_plain(baby[k][h*g1+b],diagonal,product,pool);
                        if(any)evaluator.add_inplace(sum,product);else {sum=std::move(product);any=true;}
                    }
                    if (have) evaluator.rotate_rows_inplace(acc,g1,c.rotations,pool);
                    if (any) {
                        evaluator.transform_from_ntt_inplace(sum);
                        if (have) evaluator.add_inplace(acc,sum);
                        else {acc=std::move(sum);have=true;}
                    }
                }
                if (!have) {
                    throw std::runtime_error("Unexpected wholly zero LinPIR output block");
                }
                out[k][o]=std::move(acc);
            } catch(...) {std::lock_guard<std::mutex> guard(error_mutex);if(!failure)failure=std::current_exception();}
        }
        if(failure)std::rethrow_exception(failure);
        return out;
    }
    // 合并辅助素数下的结果，分离两轮提示向量并跟踪最小剩余预算。
    void decrypt(const Message& response,std::vector<u64>& h1,std::vector<u64>& h2,int* noise_budget_bits) const {
        std::vector<std::vector<uint64_t>> slots(NT,std::vector<uint64_t>((size_t)O*N));
        int min_budget=100000;
        for(int k=0;k<NT;++k) {
            auto& c=*contexts[k];seal::Decryptor decryptor(*c.context,c.key);seal::BatchEncoder encoder(*c.context);
            for(u32 o=0;o<O;++o) {
                const int budget=decryptor.invariant_noise_budget(response[k][o]);min_budget=std::min(min_budget,budget);
                if(budget<=0)throw std::runtime_error("SEAL LinPIR noise budget exhausted; stop without retuning");
                seal::Plaintext plain;decryptor.decrypt(response[k][o],plain);std::vector<uint64_t> decoded;encoder.decode(plain,decoded);
                std::copy(decoded.begin(),decoded.end(),slots[k].begin()+(size_t)o*N);
            }
        }
        u128 modulus=1;for(u32 t:ts)modulus*=t;
        std::vector<u128> crt(NT);
        for(int k=0;k<NT;++k) {const u128 m=modulus/ts[k];crt[k]=m*inverse_mod((u64)(m%ts[k]),ts[k])%modulus;}
        auto get=[&](u64 row,const PslDb& d)->u64 {
            u128 x=0;for(int k=0;k<NT;++k)x=(x+(u128)slots[k][row]*crt[k])%modulus;
            i128 centered=x>modulus/2?(i128)x-(i128)modulus:(i128)x;
            if(d.shift)centered*=((i128)1<<d.shift);
            i128 m=centered%(i128)d.Rg->Q;if(m<0)m+=d.Rg->Q;return (u64)m;
        };
        h1.resize(rows1);for(u32 r=0;r<rows1;++r)h1[r]=get(r,*A);
        h2.resize(rows2);for(u32 r=0;r<rows2;++r)h2[r]=get(rows1p+r,*B);
        *noise_budget_bits=min_budget;
    }
    double up_MB() const{return NT*H*one_query_wire/1e6;}
    double down_MB() const{return NT*O*one_response_wire/1e6;}
    size_t key_bytes() const{return key_wire;}
    size_t expanded_secret_bytes() const {
        size_t bytes = 0;
        for (const auto& context : contexts) bytes += context->key.data().coeff_count() * sizeof(u64);
        return bytes;
    }
};
