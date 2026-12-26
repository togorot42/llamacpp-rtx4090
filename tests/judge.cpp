// judge <model> <answers> [experts-ram]: is each token sent by the server a possible draw of the model alone?
// The answers come from emit.py (temperature 0.6, top_k 20, top_p 0.95): a name, the number of tokens of the question, then all
// the tokens. The model reads each answer again in one go, without a draft. A token is "out of reach" if it is not among the best
// 20, or if those ahead of it exceed 0.985: 0.95 and a margin for rounding.
// Sampling gap: if the tokens are drawn from the probabilities of the model, their surprise is on average equal to the entropy. The
// gap is the difference between the two, in standard deviations: between -3 and 3 if all is well.
// experts-ram: for the models larger than the card, the experts stay in RAM.
#include "ggml-backend.h"
#include "llama-ext.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "judge <model> <answers> [experts-ram]\n");
        return 1;
    }
    llama_log_set([](ggml_log_level level, const char * t, void *) { if (level == GGML_LOG_LEVEL_ERROR) { fputs(t, stderr); } }, nullptr);
    ggml_backend_load_all();

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    const llama_model_tensor_buft_override experts[] = { { "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() }, { nullptr, nullptr } };
    if (argc > 3) {
        mp.tensor_buft_overrides = experts;
    }
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int           V     = llama_vocab_n_tokens(vocab);

    auto cp = llama_context_default_params();
    cp.n_ctx = 16384;
    cp.n_batch = cp.n_ubatch = 1024;
    cp.n_threads = cp.n_threads_batch = std::max(1u, std::thread::hardware_concurrency()/2);
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context *   ctx = llama_init_from_model(model, cp);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    int    n_answers = 0, n_tokens = 0, n_out = 0;
    double gap = 0, variance = 0;
    std::vector<int> order(V);
    std::ifstream f(argv[2]);
    for (std::string line; std::getline(f, line);) {
        std::istringstream s(line);
        std::string name;
        int n_question;
        std::vector<llama_token> t;
        s >> name >> n_question;
        for (llama_token x; s >> x;) {
            t.push_back(x);
        }
        ++n_answers;

        llama_memory_clear(llama_get_memory(ctx), true);
        for (int i = 0; i < (int) t.size(); i += 1024) {
            const int n = std::min<int>(1024, t.size() - i);
            llama_batch_ext_clear(batch);
            for (int j = 0; j < n; ++j) {
                const llama_pos pos[4] = { i + j, i + j, i + j, 0 };
                llama_batch_ext_add_token(batch, 0, t[i + j]);
                llama_batch_ext_set_pos(batch, j, pos);
                llama_batch_ext_set_output_logits(batch, j, i + j >= n_question - 1);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
                fprintf(stderr, "batch refused\n");
                return 1;
            }

            for (int j = 0; j < n; ++j) {
                const int k = i + j + 1; // the judged token
                if (k < n_question || k >= (int) t.size()) {
                    continue;
                }
                const float * x = llama_get_logits_ith(ctx, j);
                for (int q = 0; q < V; ++q) {
                    order[q] = q;
                }
                std::partial_sort(order.begin(), order.begin() + 20, order.end(), [&](int a, int b) { return x[a] > x[b]; });
                double p[20], total = 0, before = 0; // the server applies top_p before the temperature
                int    rank = 20;
                for (int q = 0; q < 20; ++q) {
                    p[q] = exp(x[order[q]] - x[order[0]]);
                    total += p[q];
                    before += x[order[q]] > x[t[k]] ? p[q] : 0;
                    rank = order[q] == t[k] ? q : rank;
                }
                int m = 0; // candidates kept by top_p
                for (double c = 0; m < 20 && c < 0.95; ++m) {
                    c += p[m]/total;
                }
                if (rank < m) {
                    double z = 0, h = 0, h2 = 0, surprise = 0;
                    for (int q = 0; q < m; ++q) {
                        z += pow(p[q], 1/0.6);
                    }
                    for (int q = 0; q < m; ++q) {
                        const double l = log(p[q])/0.6 - log(z);
                        h -= exp(l)*l;
                        h2 += exp(l)*l*l;
                        surprise = q == rank ? -l : surprise;
                    }
                    gap += surprise - h;
                    variance += h2 - h*h;
                }
                ++n_tokens;
                if (rank == 20 || before/total > 0.985) {
                    ++n_out;
                    char a[64] = {}, b[64] = {};
                    llama_token_to_piece(vocab, t[k], a, 63, 0, true);
                    llama_token_to_piece(vocab, order[0], b, 63, 0, true);
                    printf("  %s, token %d: \"%s\" instead of \"%s\"\n", name.c_str(), k - n_question, a, b);
                }
            }
        }
    }
    const double z = gap/sqrt(variance + 1e-9);
    printf("%d answers, %d tokens, %d out of reach, sampling gap %+.1f\n", n_answers, n_tokens, n_out, z);
    return n_out > 0 || fabs(z) > 3;
}
