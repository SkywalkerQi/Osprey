// 表 1 的单轮加密检索入口。保留第一轮的真实建库、OffPrep、SuBPIR 和本地重排，逐查询输出 R1Q。
// Measurement driver: original cryptographic algorithms remain included verbatim.
#define main original_ospery_main
#include "ospery.cpp"
#undef main
#include <time.h>
int main(int argc,char** argv) {
    aes_selftest();
#ifdef _OPENMP
    omp_set_max_active_levels(2);
#endif
    std::map<std::string, std::string> A = {{"u", "40"}, {"K", "10"}, {"g", "2"}, {"R1", "4"}, {"a1", "1.4"}, {"a2", "1.4"}, {"b2", "0"}, {"nq", "100"}, {"threads", "32"}, {"cthreads", "1"},
        {"dD", "1024"}, {"docs", ""}, {"docs_var", ""}, {"lens", ""}, {"var", "0"}, {"data", ""}, {"seed", "2027"}, {"probes", "0"}, {"cand", "400"}, {"lnt", "2"}, {"lshift", "28"},
        {"L1", "0"}, {"L2", "0"}, {"T1", "0"}, {"T2", "0"}, {"ms1", "0"}, {"ms2", "0"}, {"rng", "os"}, {"plan", "0"}, {"margin", "1"}};
    bool test = false;
    for (int i = 1; i < argc; ++i) { std::string kv = argv[i]; if (kv == "selftest") { test = true; continue; } auto e = kv.find('=');
        if (e == std::string::npos || !A.count(kv.substr(0, e))) { fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; } A[kv.substr(0, e)] = kv.substr(e + 1); }
    auto I_ = [&](const char* k) { return (u32)std::stoul(A[k]); }; auto Si = [&](const char* k) { return std::stoi(A[k]); };
    SRV_T = (int)I_("threads"); CLI_T = (int)I_("cthreads"); const bool osr = A["rng"] == "os"; if (!osr && A["rng"] != "fixed") { fprintf(stderr, "rng=os|fixed\n"); return 2; }
    printf("# Ospery (PSL embedding PIR, retrieval-only driver) | AES %s | server threads %d, client threads %d | N = 4096 | rng=%s\n", AES_IMPL, SRV_T, CLI_T, A["rng"].c_str()); fflush(stdout);
    printf("# ablation: mu_offset=disabled query_truncation=disabled answer_modswitch=disabled; shared LinPIR unchanged\n"); fflush(stdout);
    if (test) { as_server(); return selftest(); }
    if (A["data"].empty()) { fprintf(stderr, "usage: %s data=<dir> [u=40] [K=10] [nq=100] [threads=32] [cthreads=1] [rng=os|fixed]\n       %s selftest\n", argv[0], argv[0]); return 2; }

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


    if (plan_only) { fprintf(stderr,"Use the existing plan driver for quality-only runs.\n"); return 2; }
    const bool var=false;
    const u32 rec1=d,bpc1=(R1*rec1+W-1)/W;
    std::vector<u64> lens1(C1,(u64)R1*rec1);
    as_server(); double t0=now();
    PslDb D1,D2; D1.name="round 1 (embeddings)"; D1.a_seed=0xA11CE;
    D1.layout(lens1,(u64)u*bpc1,std::stod(A["a1"]),424242);
    // Zero second-round rows: the original LinShared callback never accesses D2.
    std::vector<u64> FX(n); for(u32 i=0;i<n;++i) FX[i]=fp(&X8[(size_t)i*d],d);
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
                    for (u32 m = 0; m < Mq; ++m) s += lut[m * 256 + cd[m]];
#ifdef OSPERY_NO_BIAS
                    best = std::max(best, s);
#else
                    best = std::max(best, s / beta[i]);
#endif
                }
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
    { const int mu1 = 0; // V3-1: no data-dependent byte offset; zero-filled empty records.
      D1.fill(lens1, mu1, [&](const std::function<void(u32, const u8*, size_t)>& cb) { std::vector<u8> fill(rec1, (u8)mu1);
          for (u32 c = 0; c < C1; ++c) for (u32 r = 0; r < R1; ++r) { const int i = slot[(size_t)c * R1 + r];
              if (i < 0) { cb(c, fill.data(), rec1); continue; } cb(c, &X8[(size_t)i * d], d); } }); }

    D1.tables(); D1.noise();
    D1.params(Si("L1"),Si("T1"),Si("ms1"),Si("lshift"),Si("margin"));
    D1.make_hint(); print_db(D1);
    LinShared Lin; Lin.setup(D1,D2,Si("lnt"),osr);
    const double offline=now()-t0;
    const double keys_MB=(Lin.rk1.a.size()+Lin.rk1.b.size()+Lin.rkg.a.size()+Lin.rkg.b.size())*30.0/8/1e6;
    const double mapping_B=slot.size()*4.0;
    printf("R1_SETUP n=%u d=%u u=%u R1=%u N=%u L=%d T=%d answer_bits=%d rows=%u offline_s=%.9f client_index_B=%.0f client_slot_mapping_B=%.0f evaluation_keys_B=%.0f lin_up_B=%.0f lin_down_B=%.0f hint_token_B=%zu server_db_MB=%.6f server_lin_MB=%.6f peak_RSS_GB=%.6f\n",
        n,d,u,R1,D1.N,D1.L,D1.T,D1.ms,D1.rows,offline,client_index_MB*1e6,mapping_B,keys_MB*1e6,
        Lin.up_MB()*1e6,Lin.down_MB()*1e6,(size_t)Lin.rows1*8,D1.store_MB(),Lin.store/1e6,rss_GB());
    std::map<std::string,std::vector<double>> S;
    double rec_sum=0,nz1=0;int lin_nb=0;u32 sub_q=0,ge1=0;
    for(u32 qi=0;qi<nq;++qi) {
        const float* q = &Qv[(size_t)qi * d];
        Rand rnd = osr ? Rand(os_u64(), os_u64()) : Rand(mix64(std::stoull(A["seed"]) * 1000003ull + qi), 0x5EC0A6);
        // OffPrep for the embedding database only. The document database is empty here.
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

        const double c1=r1.tq+r1.td,s1=r1.ts;
        const double critical=t_step1+c1+s1+t_rerank;
        bool ids_ok=J.size()==K;
        for(size_t j=0;j<J.size();++j) {
            ids_ok &= J[j]<n;
            for(size_t k=0;k<j;++k) ids_ok &= J[j]!=J[k];
        }
        // Keep the original decrypt/fingerprint checks and stop immediately.
        if(!ok1 || !ids_ok || r1.nz>D1.bnd_bits) {
            fprintf(stderr,"FATAL R1 decrypt/fingerprint/ID/noise failure query=%u exact=%d ids_ok=%d noise=%.9f bound=%.9f\n",qi,ok1,ids_ok,r1.nz,D1.bnd_bits);
            return 1;
        }
        nz1=std::max(nz1,r1.nz);
        for(auto pair:std::map<std::string,double>{{"step1",t_step1},{"lin_cli_query",t_linq},{"lin_srv",t_lsrv},{"lin_cli_decrypt",t_ldec},{"r1_cli",c1},{"r1_srv",s1},{"rerank",t_rerank},{"critical",critical}})
            S[pair.first].push_back(pair.second);
        printf("R1Q %u recall10=%.2f exact=1 subst=%u core1=%zu noise=%.9f bound=%.9f lin_noise=%d step1=%.9f lin_cli=%.9f lin_srv=%.9f lin_dec=%.9f r1_cli=%.9f r1_srv=%.9f rerank=%.9f critical=%.9f ids=",qi,r,sub,p1.core.size(),r1.nz,D1.bnd_bits,nb,t_step1,t_linq,t_lsrv,t_ldec,c1,s1,t_rerank,critical);
        for(u32 id:J) printf("%u,",id);
        printf("\n");fflush(stdout);
    }
    printf("correctness : ALL EXACT\n");
    printf("R1_RESULT queries=%u recall10=%.9f offline_s=%.9f online_median_s=%.9f online_mean_s=%.9f up_B=%.0f down_B=%.0f rounds=1 noise=%.9f bound=%.9f lin_noise=%d peak_RSS_GB=%.6f\n",nq,rec_sum/nq,offline,median(S["critical"]),mean(S["critical"]),D1.up_MB()*1e6,D1.down_MB()*1e6,nz1,D1.bnd_bits,lin_nb,rss_GB());
    return 0;
}
