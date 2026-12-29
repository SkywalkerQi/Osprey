// 独立文档轮。按输入批次取回确定性测试记录，逐字节验收，并分开记录准备、线上计算和收发载荷。
// Standalone document round. The SEAL target builds only the document protocol.
#ifdef OSPERY_SUBPIR_SEAL
#include "psl.h"
#include "subpir_seal/linpir.h"
#include <fstream>
#include <map>
#include <sys/resource.h>

static int SRV_T, CLI_T;
static void as_server() { omp_set_num_threads(SRV_T); }
static void as_client() { omp_set_num_threads(CLI_T); }
static void print_db(const PslDb& db) {
    printf("# SEAL %s, online RNS limbs %d, rows %u, noise bound log2 %.9f\n",
           SEAL_VERSION, db.L, db.rows, db.bnd_bits);
}
static std::vector<u64> blocks_of(const PslDb& db, const std::vector<u32>& columns) {
    std::vector<u64> blocks;
    for (auto column : columns) {
        for (auto block = db.start[column]; block < db.start[column + 1]; ++block) blocks.push_back(block);
    }
    return blocks;
}
#else
#define main ospery_original_main
#include "ospery.cpp"
#undef main
#endif
#include <ctime>
#include <stdexcept>
#include <set>

static double process_cpu_s() {
    timespec t{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t)) throw std::runtime_error("process CPU clock failed");
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// Public, reproducible benchmark data; never used for cryptographic randomness.
static void fixture_record(u32 id, u32 size, std::vector<u8>& out) {
    out.resize(size);
    for (u32 j = 0; j < size; ++j) {
        u64 word = mix64(0x5355425049522027ull ^ ((u64)id << 32) ^ (j / 8));
        out[j] = (u8)(word >> (8 * (j % 8)));
    }
    if (size >= 2) { out[0] = 0; out[1] = 255; }
}

// Actually pack full 30-bit RNS coefficients. No low-bit truncation or modulus switch.
static std::vector<u8> pack30(const std::vector<u32>& values) {
    std::vector<u8> bytes; bytes.reserve((values.size() * 30 + 7) / 8);
    u64 accumulator = 0; unsigned bits = 0;
    for (u32 value : values) {
        if (value >= (1u << 30)) throw std::runtime_error("non-30-bit coefficient");
        accumulator |= (u64)value << bits; bits += 30;
        while (bits >= 8) { bytes.push_back((u8)accumulator); accumulator >>= 8; bits -= 8; }
    }
    if (bits) bytes.push_back((u8)accumulator);
    return bytes;
}

static std::vector<u32> unpack30(const std::vector<u8>& bytes, size_t count) {
    std::vector<u32> values; values.reserve(count);
    u64 accumulator = 0; unsigned bits = 0; size_t cursor = 0;
    while (values.size() < count) {
        while (bits < 30) {
            if (cursor == bytes.size()) throw std::runtime_error("short packed ciphertext");
            accumulator |= (u64)bytes[cursor++] << bits; bits += 8;
        }
        values.push_back((u32)(accumulator & ((1ull << 30) - 1)));
        accumulator >>= 30; bits -= 30;
    }
    if (cursor != bytes.size() || accumulator) throw std::runtime_error("noncanonical ciphertext padding");
    return values;
}

#ifndef OSPERY_SUBPIR_SEAL
static u64 full_cipher_bytes(const std::vector<std::vector<Ct>>& rows) {
    u64 bytes = 0;
    for (const auto& row : rows) for (const auto& ct : row)
        bytes += pack30(ct.c0).size() + pack30(ct.c1).size();
    return bytes;
}
#endif

int main(int argc, char** argv) try {
#ifndef OSPERY_SUBPIR_SEAL
    if (argc > 1 && std::string(argv[1]) == "selftest") return ospery_original_main(argc, argv);
    aes_selftest();
#endif
    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string item = argv[i]; auto p = item.find('=');
        if (p == std::string::npos) throw std::runtime_error("expected key=value");
        args[item.substr(0, p)] = item.substr(p + 1);
    }
    auto value = [&](const char* key) { return (u32)std::stoul(args.at(key)); };
    const u32 n = value("n"), size = value("size"), K = value("K"), G = value("g");
    SRV_T = value("threads"); CLI_T = value("cthreads");
    if (!n || !size || !K || K > n || G < 2 || (G & (G - 1)) || CLI_T != 1)
        throw std::runtime_error("invalid benchmark parameters");
#ifdef _OPENMP
    omp_set_dynamic(0); omp_set_max_active_levels(2);
#endif
    // 独立效率实验按记录数、批大小和记录宽度选择列容量。可扩展性实验固定为 2。
    const double target_g = std::sqrt((double)n / (25.0 * K * size));
    const double lower = std::pow(2.0, std::floor(std::log2(target_g))), upper = 2 * lower;
    const u32 specified_g = std::max<u32>(2, (u32)(target_g - lower < upper - target_g ? lower : upper));
    const bool scalability = args.count("scope") && args.at("scope") == "scalability";
    if ((!scalability && G != specified_g) || (scalability && (G != 2 || size != 1024 || K != 10))) {
        throw std::runtime_error("g differs from the required experiment configuration");
    }
    std::ifstream input(args.at("indices")); u32 trials = 0, file_K = 0;
    input >> trials >> file_K;
    if (!input || !trials || file_K != K) throw std::runtime_error("invalid shared query fixture");
    std::vector<std::vector<u32>> targets(trials, std::vector<u32>(K));
    for (auto& ids : targets) {
        std::set<u32> distinct;
        for (auto& id : ids) { input >> id; if (!input || id >= n) throw std::runtime_error("bad target index"); distinct.insert(id); }
        if (distinct.size() != K) throw std::runtime_error("duplicate target indices");
    }
    as_server(); const double setup_start = now(), setup_cpu_start = process_cpu_s();
    const u32 columns = (n + G - 1) / G;
    std::vector<u64> lengths(columns);
    for (u32 c = 0; c < columns; ++c) lengths[c] = (u64)std::min(G, n - c * G) * size;
    const u64 max_blocks = ((u64)G * size + W - 1) / W;
    PslDb empty, documents; empty.name = "empty embedding round (not run)";
    documents.name = "SuBPIR document round only"; documents.a_seed = 0xB22DF;
    documents.layout(lengths, (u64)K * max_blocks, 1.4, 525252);
    documents.fill(lengths, 0, [&](const std::function<void(u32, const u8*, size_t)>& append) {
        std::vector<u8> record;
        for (u32 id = 0; id < n; ++id) { fixture_record(id, size, record); append(id / G, record.data(), record.size()); }
    });
    documents.tables(); documents.noise();
    documents.params(args.count("test_force_limb") ? value("test_force_limb") : 0, 0, 0, 28, 1);
    documents.make_hint(); print_db(documents);
    LinShared lin; lin.setup(empty, documents, 2, true);
    const double setup_s = now() - setup_start, setup_cpu = process_cpu_s() - setup_cpu_start;
    const u64 evalkey_B =
#ifdef OSPERY_SUBPIR_SEAL
        lin.key_bytes();
#else
        (lin.rk1.a.size() + lin.rk1.b.size() + lin.rkg.a.size() + lin.rkg.b.size()) * 4ull;
#endif
    const u64 public_seed_B = sizeof(documents.a_seed) + sizeof(documents.pos_seed);
    const u64 client_key_B =
#ifdef OSPERY_SUBPIR_SEAL
        lin.expanded_secret_bytes();
#else
        lin.sk->s.size() + lin.sk->s_ntt.size() * 4ull;
#endif
    const u64 prepared_token_B = documents.rows * sizeof(u64) + 4096;
    const u64 server_B = (u64)std::llround(documents.store_MB() * 1e6) + documents.a_ntt.size() * 4ull + lin.store + evalkey_B;
    double lin_bound = 0;
#ifndef OSPERY_SUBPIR_SEAL
    lin_bound = 1e9;
    for (const auto& b : lin.bfv) lin_bound = std::min(lin_bound, std::log2((double)b->delta / 2.0));
#endif
    printf("SETUP {\"scheme\":\"SuBPIR\",\"n\":%u,\"K\":%u,\"record_bytes\":%u,\"g\":%u,\"N\":4096,\"columns\":%u,\"bins\":%u,\"rows\":%u,\"budget_blocks\":%llu,\"L\":%d,\"T\":%d,\"ms\":%d,\"setup_s\":%.9f,\"setup_cpu_s\":%.9f,\"server_persistent_B\":%llu,\"evaluation_key_expanded_B\":%llu,\"public_seed_B\":%llu,\"client_key_arrays_B\":%llu,\"one_prepared_token_B\":%llu,\"setup_scope\":\"document round only; original layout/noise/LinPIR; token generation separately measured\"}\n",
           n, K, size, G, columns, documents.NB, documents.rows, (unsigned long long)documents.budget,
           documents.L, documents.T, documents.ms, setup_s, setup_cpu,
           (unsigned long long)server_B, (unsigned long long)evalkey_B, (unsigned long long)public_seed_B,
           (unsigned long long)client_key_B, (unsigned long long)prepared_token_B);
    fflush(stdout);
    PlanWS workspace; workspace.init(documents.NB);
    for (u32 qi = 0; qi < trials; ++qi) {
        Rand random(os_u64(), os_u64());
        as_client(); double start = now();
        std::vector<int8_t> secret(4096); for (auto& x : secret) x = (int8_t)random.ternary();
        const auto token_query = lin.query(secret, random); const double token_client_query_s = now() - start;
        as_server(); start = now(); double cpu = process_cpu_s();
        const auto token_response = lin.eval(token_query);
        const double token_server_cpu_s = process_cpu_s() - cpu, token_server_s = now() - start;
        as_client(); start = now(); std::vector<u64> unused_hint, hint; int lin_noise = 0;
        lin.decrypt(token_response, unused_hint, hint, &lin_noise);
        const double token_client_decrypt_s = now() - start;
#ifdef OSPERY_SUBPIR_SEAL
        // The SEAL backend checks positive invariant noise budgets inside decrypt.
        const u64 token_up_B = std::llround(lin.up_MB() * 1e6), token_down_B = std::llround(lin.down_MB() * 1e6);
        printf("SEAL_NOISE query=%u invariant_noise_budget_bits=%d\n", qi, lin_noise);
#else
        if (lin_noise > lin_bound) {
            fprintf(stderr, "FATAL LinPIR noise query=%u bits=%d bound=%.9f\n", qi, lin_noise, lin_bound); return 3;
        }
        const u64 token_up_B = full_cipher_bytes(token_query), token_down_B = full_cipher_bytes(token_response);
#endif
        start = now(); std::vector<u32> selected;
        for (u32 id : targets[qi]) if (std::find(selected.begin(), selected.end(), id / G) == selected.end()) selected.push_back(id / G);
        const auto blocks = blocks_of(documents, selected);
        const Plan plan = make_plan(documents.P, blocks, documents.budget, workspace);
        if (!plan.ok) {
            fprintf(stderr, "FATAL SuBPIR target batch not decodable query=%u K=%u columns=%zu blocks=%zu; no targets dropped or resampled\n", qi, K, selected.size(), blocks.size()); return 4;
        }
        const double selection_s = now() - start;
        start = now(); const auto query = documents.query(secret, selected, random);
        const auto request_bytes = scalability ? std::vector<u8>{} : pack30(query);
        const double query_s = now() - start;
        as_server(); start = now(); cpu = process_cpu_s();
        const auto answer = scalability ? documents.server(query) : documents.server(unpack30(request_bytes, query.size()));
        const auto response_bytes = scalability ? std::vector<u8>{} : pack30(answer);
        const double server_cpu_s = process_cpu_s() - cpu, server_s = now() - start;
        as_client(); start = now();
        double noise = 0; std::vector<u8> answer_plaintext, recovered;
        if (scalability) documents.decrypt(answer, hint, answer_plaintext, &noise);
        else documents.decrypt(unpack30(response_bytes, answer.size()), hint, answer_plaintext, &noise);
        bool exact = decode(plan, answer_plaintext, recovered);
        std::map<u32, size_t> column_offset; size_t offset = 0;
        for (u32 c : selected) { column_offset[c] = offset; offset += documents.nblk(c) * W; }
        std::vector<u8> records((size_t)K * size);
        for (u32 j = 0; j < K; ++j) {
            const u32 id = targets[qi][j]; const size_t position = column_offset.at(id / G) + (size_t)(id % G) * size;
            if (position + size > recovered.size()) throw std::runtime_error("document extraction out of range");
            std::memcpy(records.data() + (size_t)j * size, recovered.data() + position, size);
        }
        const double decrypt_extract_s = now() - start;
        std::vector<u8> expected;
        for (u32 j = 0; j < K; ++j) {
            fixture_record(targets[qi][j], size, expected);
            exact = exact && !std::memcmp(records.data() + (size_t)j * size, expected.data(), size);
        }
        if (!exact || noise > documents.bnd_bits) {
            fprintf(stderr, "FATAL SuBPIR decrypt mismatch/noise query=%u exact=%d noise=%.9f bound=%.9f\n", qi, exact, noise, documents.bnd_bits); return 5;
        }
        const size_t upload_bytes = std::llround(documents.up_MB() * 1e6);
        const size_t download_bytes = std::llround(documents.down_MB() * 1e6);
        if (!scalability && (request_bytes.size() != upload_bytes || response_bytes.size() != download_bytes))
            throw std::runtime_error("serialized/native communication count mismatch");
        const double client_s = selection_s + query_s + decrypt_extract_s;
        const double token_s = token_client_query_s + token_server_s + token_client_decrypt_s;
        rusage usage{}; getrusage(RUSAGE_SELF, &usage);
        printf("QUERY {\"query\":%u,\"K\":%u,\"exact\":true,\"client_s\":%.9f,\"server_s\":%.9f,\"server_cpu_s\":%.9f,\"online_compute_s\":%.9f,\"upload_B\":%zu,\"download_B\":%zu,\"rounds\":1,\"token_client_query_s\":%.9f,\"token_server_s\":%.9f,\"token_server_cpu_s\":%.9f,\"token_client_decrypt_s\":%.9f,\"token_upload_B\":%llu,\"token_download_B\":%llu,\"including_token_compute_s\":%.9f,\"noise_bits\":%.9f,\"noise_bound_bits\":%.9f,\"lin_noise_bits\":%d,\"lin_bound_bits\":%.9f,\"peak_rss_B\":%llu}\n",
               qi, K, client_s, server_s, server_cpu_s, client_s + server_s, upload_bytes, download_bytes,
               token_client_query_s, token_server_s, token_server_cpu_s, token_client_decrypt_s,
               (unsigned long long)token_up_B, (unsigned long long)token_down_B,
               client_s + server_s + token_s, noise, documents.bnd_bits,
#ifdef OSPERY_SUBPIR_SEAL
               0, 0.0,  // See the SEAL_NOISE record for the invariant budget.
#else
               lin_noise, lin_bound,
#endif
               (unsigned long long)usage.ru_maxrss * 1024);
        fflush(stdout);
    }
    printf("correctness : ALL EXACT (%u complete batches, %u records per batch, byte-for-byte validation)\n", trials, K);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "FATAL SuBPIR benchmark: %s\n", e.what()); return 1;
}
