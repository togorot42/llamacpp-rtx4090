// check-batches <model> <text> [cycles] [seed]: do the tree and the chains give the probabilities of the model?
// Trees, chains of 1 to 65 tokens and single tokens follow one another at random, with rollbacks.
// Each batch carries the real text and fake branches; the best 20 tokens read by the sampling are compared with a reading of the
// same text in one go. Normal divergence: 0.0005 to 0.0013 on average, less than 0.3 at worst.
#include "ggml-backend.h"
#include "llama-ext.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <string>
#include <vector>

static constexpr int N_NODES = 24; // known token + --spec-draft-tree 23
static constexpr int N_CHAIN = 65; // known token + 64 proposals of ngram-mod
static constexpr int N_START = 64; // start of the text, read before the batches
static constexpr int N_TEXT  = 20000;

struct node {
    int         parent;
    llama_token token;
    int         depth;
    bool        real;
};

// depth-first order, largest subtree last
static std::vector<node> sort_tree(const std::vector<node> & a) {
    const int n = a.size();
    std::vector<int> size_of(n, 1);
    std::vector<std::vector<int>> children(n);
    for (int i = n - 1; i > 0; --i) {
        size_of[a[i].parent] += size_of[i];
    }
    for (int i = 1; i < n; ++i) {
        children[a[i].parent].push_back(i);
    }
    std::vector<node> r;
    std::function<void(int, int)> visit = [&](int i, int parent) {
        const int k = r.size();
        r.push_back({ parent, a[i].token, a[i].depth, a[i].real });
        std::stable_sort(children[i].begin(), children[i].end(), [&](int x, int y) { return size_of[x] < size_of[y]; });
        for (int e : children[i]) {
            visit(e, k);
        }
    };
    visit(0, -1);
    return r;
}

static void add(llama_batch_ext * batch, llama_token token, llama_pos p, int parent, bool output) {
    const int i = llama_batch_ext_add_token(batch, 0, token);
    const llama_pos pos[4] = { p, p, p, 0 };
    if (i < 0 || (parent > -2 && !llama_batch_ext_set_parent(batch, i, parent))) {
        fprintf(stderr, "token refused\n");
        exit(1);
    }
    llama_batch_ext_set_pos(batch, i, pos);
    if (output) {
        llama_batch_ext_set_output_logits(batch, i, true);
    }
}

static void process(llama_context * ctx, llama_batch_ext * batch) {
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
        fprintf(stderr, "batch refused\n");
        exit(1);
    }
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "check-batches <model> <text> [cycles] [seed]\n");
        return 1;
    }
    const int    n_cycles = argc > 3 ? atoi(argv[3]) : 600;
    std::mt19937 rng(argc > 4 ? atoi(argv[4]) : 1);

    llama_log_set([](ggml_log_level level, const char * t, void *) { if (level == GGML_LOG_LEVEL_ERROR) { fputs(t, stderr); } }, nullptr);
    ggml_backend_load_all();

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int           V     = llama_vocab_n_tokens(vocab);

    std::ifstream f(argv[2]);
    const std::string text((std::istreambuf_iterator<char>(f)), {});
    std::vector<llama_token> t(text.size() + 16);
    t.resize(std::max(0, llama_tokenize(vocab, text.c_str(), text.size(), t.data(), t.size(), true, true)));

    // the plan: t tree, c chain, s single token; n tokens, the first keep of which are those of the text
    struct step { char type; int n, keep; };
    std::vector<step> plan;
    int n_read = N_START;
    for (int i = 0; i < n_cycles; ++i) {
        const int d = rng() % 10;
        step e = { d < 5 ? 't' : d < 9 ? 'c' : 's', 1, 1 };
        if (e.type == 't') {
            e = { 't', N_NODES, 1 + (int) (rng() % 16) };
        } else if (e.type == 'c') {
            // one in two has the size of a tree, a rollback does not go beyond the last N_NODES tokens
            e.n     = rng() % 2 ? N_NODES : 1 + rng() % N_CHAIN;
            e.keep = e.n > N_NODES || rng() % 3 ? e.n : 1 + rng() % e.n;
        }
        if (n_read + e.keep > std::min<int>(N_TEXT, t.size())) {
            break;
        }
        plan.push_back(e);
        n_read += e.keep;
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = N_TEXT + 480;
    cp.n_batch = cp.n_ubatch = 1024;
    cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    // the reference: the whole text in batches of 1024
    std::vector<float> ref((size_t) n_read*V);
    {
        cp.n_rs_seq = 0;
        llama_context *   ctx = llama_init_from_model(model, cp);
        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        for (int i = 0; i < n_read; i += 1024) {
            const int n = std::min(1024, n_read - i);
            llama_batch_ext_clear(batch);
            for (int j = 0; j < n; ++j) {
                add(batch, t[i + j], i + j, -2, true);
            }
            process(ctx, batch);
            std::copy_n(llama_get_logits(ctx), (size_t) n*V, ref.data() + (size_t) i*V);
        }
        llama_batch_ext_free(batch);
        llama_free(ctx);
    }

    cp.n_rs_seq = N_NODES - 1;
    llama_context *   ctx = llama_init_from_model(model, cp);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!llama_supports_token_tree(ctx)) {
        fprintf(stderr, "this model does not accept trees\n");
        return 1;
    }
    llama_set_logits_top_k(ctx, 20);
    if (!llama_set_output_coarse(ctx, GGML_TYPE_Q3_K)) {
        fprintf(stderr, "copy of the output matrix refused\n");
        return 1;
    }
    for (int i = 0; i < N_START; ++i) {
        add(batch, t[i], i, -2, i == N_START - 1);
    }
    process(ctx, batch);

    int    pos = N_START, n = 0, n_top = 0, n_bad = 0;
    double sum = 0, worst = 0;
    for (const step & e : plan) {
        std::vector<int32_t> path; // indices of the real text in the batch
        const auto fake_token = [&]() { return (llama_token) (rng() % 100000); };

        llama_batch_ext_clear(batch);
        if (e.type == 't') {
            std::vector<node> a = { { -1, t[pos], 0, true } };
            for (int i = 1; i < e.keep; ++i) {
                a.push_back({ i - 1, t[pos + i], i, true });
            }
            while ((int) a.size() < e.n) {
                const int p = rng() % a.size();
                a.push_back({ p, fake_token(), a[p].depth + 1, false });
            }
            a = sort_tree(a);
            for (int i = 0; i < e.n; ++i) {
                add(batch, a[i].token, pos + a[i].depth, a[i].parent, true);
                if (a[i].real) {
                    path.push_back(i);
                }
            }
        } else {
            for (int i = 0; i < e.n; ++i) {
                add(batch, i < e.keep ? t[pos + i] : fake_token(), pos + i, -2, true);
                if (i < e.keep) {
                    path.push_back(i);
                }
            }
        }
        process(ctx, batch);

        double worst_batch = 0;
        for (int i = 0; i < e.keep; ++i) {
            const float *       r = ref.data() + (size_t) (pos + i)*V;
            const llama_token * ids;
            const float *       val;
            const int k = llama_get_logits_top_k_ith(ctx, path[i], &ids, &val);
            const int m = std::max_element(val, val + k) - val;
            double zr = 0, zv = 0, kl = 0;
            for (int j = 0; j < k; ++j) {
                zr += exp(r[ids[j]] - r[ids[m]]);
                zv += exp(val[j] - val[m]);
            }
            for (int j = 0; j < k; ++j) {
                const double lr = r[ids[j]] - r[ids[m]] - log(zr);
                kl += exp(lr)*(lr - (val[j] - val[m] - log(zv)));
            }
            sum += kl;
            worst_batch = std::max(worst_batch, kl);
            n_top += std::max_element(r, r + V) - r == ids[m];
            ++n;
        }
        worst = std::max(worst, worst_batch);
        if (worst_batch > 0.3) {
            ++n_bad;
            printf("  %c of %d tokens (%d kept), position %d: divergence %.2f\n", e.type, e.n, e.keep, pos, worst_batch);
        }

        pos += e.keep;
        llama_memory_t mem = llama_get_memory(ctx);
        if (e.type == 't' ? !llama_memory_seq_keep_path(mem, 0, path.data(), path.size()) : e.keep < e.n && !llama_memory_seq_rm(mem, 0, pos, -1)) {
            fprintf(stderr, "rollback refused\n");
            return 1;
        }
    }
    printf("%zu batches, %d tokens: mean divergence %.1e, worst %.1e, same best token %.2f%%, %d abnormal batches\n",
            plan.size(), n, sum/n, worst, 100.0*n_top/n, n_bad);
    return n_bad > 0;
}
