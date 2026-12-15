// Thin C-ABI bridge over llama.cpp (b13331+) for SALTMERE System-2 inference.
// Exposes zero-overhead C functions for:
//   - CUDA model loading & context creation (embeddings=true, POOLING_TYPE_NONE, optional Q8_0 KV)
//   - PersonaBank residual steering via llama_set_adapter_cvec
//   - Zero-copy KV prefix sharing via llama_memory_seq_cp / llama_memory_seq_rm
//   - Simultaneous logits + 2560-d hidden state (t_embd) extraction per step
//   - Sparse-bitmask C++ XGrammar masking + O(1) repetition penalty + top-p sampling

#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

struct SaltmereLlama {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_batch_ext * batch = nullptr;

    int32_t n_embd = 0;
    int32_t n_layer = 0;
    int32_t n_vocab = 0;
    uint32_t n_ctx = 0;
    uint32_t n_batch = 0;
    uint32_t n_seq_max = 0;

    std::vector<uint32_t> seen_stamp;
    uint32_t cur_stamp = 0;
    std::vector<std::pair<float, int32_t>> cand_buf;
    std::vector<llama_token_data> gram_cands;
    std::mt19937_64 rng;
};

static int g_log_level = GGML_LOG_LEVEL_ERROR;
static bool g_backend_inited = false;

static void saltmere_log_cb(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (static_cast<int>(level) >= g_log_level && text != nullptr) {
        std::fputs(text, stderr);
    }
}

inline float apply_rep(float v, int32_t tid, const uint32_t * seen_stamp, uint32_t stamp, float rep) {
    if (stamp != 0u && seen_stamp[tid] == stamp) {
        return (v < 0.0f) ? (v * rep) : (v / rep);
    }
    return v;
}

}  // namespace

extern "C" {

void sl_set_log_level(int32_t level) {
    g_log_level = level;
    llama_log_set(saltmere_log_cb, nullptr);
}

int32_t sl_backend_init(const char * backend_dir) {
    if (!g_backend_inited) {
        llama_log_set(saltmere_log_cb, nullptr);
        if (backend_dir != nullptr && backend_dir[0] != '\0') {
            ggml_backend_load_all_from_path(backend_dir);
        } else {
            ggml_backend_load_all();
        }
        llama_backend_init();
        g_backend_inited = true;
    }
    return 0;
}

void * sl_create(
    const char * model_path,
    int32_t n_gpu_layers,
    uint32_t n_ctx,
    uint32_t n_batch,
    uint32_t n_seq_max,
    int32_t n_threads,
    int32_t flash_attn,
    int32_t kv_q8,
    uint64_t seed
) {
    if (!g_backend_inited) {
        sl_backend_init(nullptr);
    }
    if (model_path == nullptr) {
        return nullptr;
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        return nullptr;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx > 0 ? n_ctx : 3072;
    cparams.n_batch = n_batch > 0 ? n_batch : 1024;
    cparams.n_ubatch = std::min<uint32_t>(cparams.n_batch, 512);
    cparams.n_seq_max = n_seq_max > 0 ? n_seq_max : 2;
    if (n_threads > 0) {
        cparams.n_threads = n_threads;
        cparams.n_threads_batch = n_threads;
    }
    cparams.embeddings = true;
    cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cparams.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
    cparams.offload_kqv = true;
    cparams.op_offload = true;
    cparams.no_perf = true;
    cparams.kv_unified = true;
    if (flash_attn > 0) {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    } else if (flash_attn == 0) {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    } else {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    }
    if (kv_q8 != 0) {
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        llama_model_free(model);
        return nullptr;
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (batch == nullptr) {
        llama_free(ctx);
        llama_model_free(model);
        return nullptr;
    }

    auto * h = new SaltmereLlama();
    h->model = model;
    h->ctx = ctx;
    h->vocab = llama_model_get_vocab(model);
    h->batch = batch;
    h->n_embd = llama_model_n_embd(model);
    h->n_layer = llama_model_n_layer(model);
    h->n_vocab = llama_vocab_n_tokens(h->vocab);
    h->n_ctx = cparams.n_ctx;
    h->n_batch = cparams.n_batch;
    h->n_seq_max = cparams.n_seq_max;
    h->seen_stamp.assign(static_cast<size_t>(h->n_vocab), 0u);
    h->cur_stamp = 0u;
    h->cand_buf.reserve(8192);
    h->gram_cands.resize(static_cast<size_t>(h->n_vocab));
    h->rng.seed(seed != 0 ? seed : 0x5A173E2EuLL);
    return static_cast<void *>(h);
}

void sl_destroy(void * handle) {
    if (handle == nullptr) {
        return;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    if (h->batch != nullptr) {
        llama_batch_ext_free(h->batch);
    }
    if (h->ctx != nullptr) {
        llama_free(h->ctx);
    }
    if (h->model != nullptr) {
        llama_model_free(h->model);
    }
    delete h;
}

int32_t sl_n_embd(void * handle) {
    return handle ? static_cast<SaltmereLlama *>(handle)->n_embd : 0;
}

int32_t sl_n_layer(void * handle) {
    return handle ? static_cast<SaltmereLlama *>(handle)->n_layer : 0;
}

int32_t sl_n_vocab(void * handle) {
    return handle ? static_cast<SaltmereLlama *>(handle)->n_vocab : 0;
}

uint32_t sl_n_ctx(void * handle) {
    return handle ? static_cast<SaltmereLlama *>(handle)->n_ctx : 0;
}

void sl_set_seed(void * handle, uint64_t seed) {
    if (handle) {
        static_cast<SaltmereLlama *>(handle)->rng.seed(seed);
    }
}

void sl_set_embeddings(void * handle, int32_t enabled) {
    if (handle) {
        llama_set_embeddings(static_cast<SaltmereLlama *>(handle)->ctx, enabled != 0);
    }
}

int32_t sl_set_cvec(
    void * handle,
    const float * data,
    size_t len,
    int32_t il_start,
    int32_t il_end
) {
    if (!handle) {
        return -1;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    return llama_set_adapter_cvec(h->ctx, data, len, h->n_embd, il_start, il_end);
}

void sl_kv_clear(void * handle) {
    if (!handle) {
        return;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    llama_memory_clear(llama_get_memory(h->ctx), false);
}

int32_t sl_kv_seq_rm(void * handle, int32_t seq_id, int32_t p0, int32_t p1) {
    if (!handle) {
        return 0;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    return llama_memory_seq_rm(llama_get_memory(h->ctx), seq_id, p0, p1) ? 1 : 0;
}

void sl_kv_seq_cp(void * handle, int32_t src_seq, int32_t dst_seq, int32_t p0, int32_t p1) {
    if (!handle) {
        return;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    llama_memory_seq_cp(llama_get_memory(h->ctx), src_seq, dst_seq, p0, p1);
}

int32_t sl_kv_seq_pos_max(void * handle, int32_t seq_id) {
    if (!handle) {
        return -1;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    return static_cast<int32_t>(llama_memory_seq_pos_max(llama_get_memory(h->ctx), seq_id));
}

int32_t sl_eval_tokens(
    void * handle,
    const int32_t * tokens,
    int32_t n_tokens,
    int32_t pos_start,
    int32_t seq_id,
    int32_t want_output
) {
    if (!handle || tokens == nullptr || n_tokens <= 0) {
        return -1;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    const int32_t max_chunk = static_cast<int32_t>(h->n_batch);
    int32_t off = 0;
    while (off < n_tokens) {
        const int32_t chunk = std::min(n_tokens - off, max_chunk);
        llama_batch_ext_clear(h->batch);
        for (int32_t i = 0; i < chunk; ++i) {
            const int32_t idx = llama_batch_ext_add_token(h->batch, seq_id, tokens[off + i]);
            if (idx < 0) {
                return -10;
            }
            const llama_pos pos = pos_start + off + i;
            llama_batch_ext_set_pos(h->batch, idx, &pos);
            const bool is_last = (want_output != 0) && (off + i == n_tokens - 1);
            llama_batch_ext_set_output_logits(h->batch, idx, is_last);
        }
        const int32_t rc = llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, h->batch);
        if (rc != 0) {
            return rc;
        }
        off += chunk;
    }
    return 0;
}

int32_t sl_copy_embd(void * handle, float * out_embd) {
    if (!handle || out_embd == nullptr) {
        return -1;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    const float * src = llama_get_embeddings_ith(h->ctx, -1);
    if (src == nullptr) {
        return -2;
    }
    std::memcpy(out_embd, src, static_cast<size_t>(h->n_embd) * sizeof(float));
    return 0;
}

int32_t sl_copy_logits(void * handle, float * out_logits) {
    if (!handle || out_logits == nullptr) {
        return -1;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    const float * src = llama_get_logits_ith(h->ctx, -1);
    if (src == nullptr) {
        return -2;
    }
    std::memcpy(out_logits, src, static_cast<size_t>(h->n_vocab) * sizeof(float));
    return 0;
}

int32_t sl_sample_step(
    void * handle,
    const int32_t * bitmask,
    int32_t bitmask_words,
    const int32_t * gen_ids,
    int32_t n_gen,
    float temperature,
    float top_p,
    float repetition_penalty
) {
    if (!handle) {
        return -1;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    const float * src = llama_get_logits_ith(h->ctx, -1);
    if (src == nullptr) {
        return -1;
    }
    const int32_t n_vocab = h->n_vocab;

    // Stamp seen tokens in O(n_gen) so repetition penalty is O(1) per allowed token.
    uint32_t stamp = 0u;
    if (repetition_penalty != 1.0f && gen_ids != nullptr && n_gen > 0) {
        h->cur_stamp += 1u;
        if (h->cur_stamp == 0u) {
            std::fill(h->seen_stamp.begin(), h->seen_stamp.end(), 0u);
            h->cur_stamp = 1u;
        }
        stamp = h->cur_stamp;
        for (int32_t j = 0; j < n_gen; ++j) {
            const int32_t tid = gen_ids[j];
            if (tid >= 0 && tid < n_vocab) {
                h->seen_stamp[tid] = stamp;
            }
        }
    }
    const uint32_t * seen_ptr = h->seen_stamp.data();

    // Pass 1: find max_val / argmax over allowed tokens only (skipping zero bitmask words!).
    int32_t best_id = 0;
    float max_val = -std::numeric_limits<float>::infinity();
    const bool has_mask = (bitmask != nullptr && bitmask_words > 0);
    const int32_t max_words = has_mask ? std::min(bitmask_words, (n_vocab + 31) / 32) : 0;

    if (has_mask) {
        for (int32_t w = 0; w < max_words; ++w) {
            uint32_t mask = static_cast<uint32_t>(bitmask[w]);
            if (mask == 0u) {
                continue;
            }
            const int32_t base = w * 32;
            const int32_t end = std::min(base + 32, n_vocab);
            if (mask == 0xFFFFFFFFu) {
                for (int32_t i = base; i < end; ++i) {
                    const float v = apply_rep(src[i], i, seen_ptr, stamp, repetition_penalty);
                    if (v > max_val) {
                        max_val = v;
                        best_id = i;
                    }
                }
            } else {
                while (mask != 0u) {
                    const int bit = __builtin_ctz(mask);
                    mask &= (mask - 1u);
                    const int32_t i = base + bit;
                    if (i >= end) {
                        break;
                    }
                    const float v = apply_rep(src[i], i, seen_ptr, stamp, repetition_penalty);
                    if (v > max_val) {
                        max_val = v;
                        best_id = i;
                    }
                }
            }
        }
    } else {
        for (int32_t i = 0; i < n_vocab; ++i) {
            const float v = apply_rep(src[i], i, seen_ptr, stamp, repetition_penalty);
            if (v > max_val) {
                max_val = v;
                best_id = i;
            }
        }
    }

    if (temperature <= 0.0f || !std::isfinite(max_val)) {
        return best_id;
    }

    // Pass 2: collect only tokens within [max_val - 20 * temperature, max_val] (exp(-20) = 2e-9).
    const float temp = std::max(1e-5f, temperature);
    const float inv_t = 1.0f / temp;
    const float cutoff = max_val - 20.0f * temp;
    h->cand_buf.clear();
    double sum_p = 0.0;

    if (has_mask) {
        for (int32_t w = 0; w < max_words; ++w) {
            uint32_t mask = static_cast<uint32_t>(bitmask[w]);
            if (mask == 0u) {
                continue;
            }
            const int32_t base = w * 32;
            const int32_t end = std::min(base + 32, n_vocab);
            if (mask == 0xFFFFFFFFu) {
                for (int32_t i = base; i < end; ++i) {
                    const float v = apply_rep(src[i], i, seen_ptr, stamp, repetition_penalty);
                    if (v > cutoff) {
                        const float p = std::exp((v - max_val) * inv_t);
                        sum_p += static_cast<double>(p);
                        h->cand_buf.emplace_back(p, i);
                    }
                }
            } else {
                while (mask != 0u) {
                    const int bit = __builtin_ctz(mask);
                    mask &= (mask - 1u);
                    const int32_t i = base + bit;
                    if (i >= end) {
                        break;
                    }
                    const float v = apply_rep(src[i], i, seen_ptr, stamp, repetition_penalty);
                    if (v > cutoff) {
                        const float p = std::exp((v - max_val) * inv_t);
                        sum_p += static_cast<double>(p);
                        h->cand_buf.emplace_back(p, i);
                    }
                }
            }
        }
    } else {
        for (int32_t i = 0; i < n_vocab; ++i) {
            const float v = apply_rep(src[i], i, seen_ptr, stamp, repetition_penalty);
            if (v > cutoff) {
                const float p = std::exp((v - max_val) * inv_t);
                sum_p += static_cast<double>(p);
                h->cand_buf.emplace_back(p, i);
            }
        }
    }

    if (h->cand_buf.empty() || sum_p <= 0.0) {
        return best_id;
    }

    if (top_p > 0.0f && top_p < 1.0f && h->cand_buf.size() > 1) {
        std::sort(h->cand_buf.begin(), h->cand_buf.end(),
                  [](const auto & a, const auto & b) { return a.first > b.first; });
        const double inv_sum = 1.0 / sum_p;
        double cum = 0.0;
        size_t keep = 0;
        double kept_sum = 0.0;
        for (size_t i = 0; i < h->cand_buf.size(); ++i) {
            const double p_norm = static_cast<double>(h->cand_buf[i].first) * inv_sum;
            if (i > 0 && cum > static_cast<double>(top_p)) {
                break;
            }
            cum += p_norm;
            kept_sum += static_cast<double>(h->cand_buf[i].first);
            keep = i + 1;
        }
        h->cand_buf.resize(keep);
        sum_p = kept_sum;
    }

    std::uniform_real_distribution<double> dist(0.0, sum_p);
    const double r = dist(h->rng);
    double acc = 0.0;
    for (const auto & item : h->cand_buf) {
        acc += static_cast<double>(item.first);
        if (r <= acc) {
            return item.second;
        }
    }
    return h->cand_buf.back().second;
}

int32_t sl_tokenize(
    void * handle,
    const char * text,
    int32_t text_len,
    int32_t add_special,
    int32_t parse_special,
    int32_t * out_tokens,
    int32_t max_tokens
) {
    if (!handle || text == nullptr) {
        return -1;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    return llama_tokenize(h->vocab, text, text_len, out_tokens, max_tokens, add_special != 0, parse_special != 0);
}

int32_t sl_token_to_piece(
    void * handle,
    int32_t tok,
    char * buf,
    int32_t buf_len,
    int32_t special
) {
    if (!handle || buf == nullptr || buf_len <= 0) {
        return -1;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    return llama_token_to_piece(h->vocab, tok, buf, buf_len, 0, special != 0);
}

int32_t sl_is_eog(void * handle, int32_t tok) {
    if (!handle) {
        return 0;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    return llama_vocab_is_eog(h->vocab, tok) ? 1 : 0;
}

int32_t sl_eos_token(void * handle) {
    if (!handle) {
        return -1;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    return llama_vocab_eos(h->vocab);
}

void * sl_grammar_create(void * handle, const char * grammar_str, const char * root) {
    if (!handle || grammar_str == nullptr || root == nullptr) {
        return nullptr;
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    return static_cast<void *>(llama_sampler_init_grammar(h->vocab, grammar_str, root));
}

void sl_grammar_free(void * grammar) {
    if (grammar != nullptr) {
        llama_sampler_free(static_cast<llama_sampler *>(grammar));
    }
}

void sl_grammar_reset(void * grammar) {
    if (grammar != nullptr) {
        llama_sampler_reset(static_cast<llama_sampler *>(grammar));
    }
}

int32_t sl_sample_step_grammar(
    void * handle,
    void * grammar,
    const int32_t * gen_ids,
    int32_t n_gen,
    float temperature,
    float top_p,
    float repetition_penalty
) {
    if (!handle) {
        return -1;
    }
    if (grammar == nullptr) {
        return sl_sample_step(handle, nullptr, 0, gen_ids, n_gen, temperature, top_p, repetition_penalty);
    }
    auto * h = static_cast<SaltmereLlama *>(handle);
    auto * g = static_cast<llama_sampler *>(grammar);
    const float * src = llama_get_logits_ith(h->ctx, -1);
    if (src == nullptr) {
        return -1;
    }
    const int32_t n_vocab = h->n_vocab;

    uint32_t stamp = 0u;
    if (repetition_penalty != 1.0f && gen_ids != nullptr && n_gen > 0) {
        h->cur_stamp += 1u;
        if (h->cur_stamp == 0u) {
            std::fill(h->seen_stamp.begin(), h->seen_stamp.end(), 0u);
            h->cur_stamp = 1u;
        }
        stamp = h->cur_stamp;
        for (int32_t j = 0; j < n_gen; ++j) {
            const int32_t tid = gen_ids[j];
            if (tid >= 0 && tid < n_vocab) {
                h->seen_stamp[tid] = stamp;
            }
        }
    }
    const uint32_t * seen_ptr = h->seen_stamp.data();

    for (int32_t i = 0; i < n_vocab; ++i) {
        h->gram_cands[static_cast<size_t>(i)] = llama_token_data{
            i,
            apply_rep(src[i], i, seen_ptr, stamp, repetition_penalty),
            0.0f
        };
    }
    llama_token_data_array cur_p = {
        h->gram_cands.data(),
        static_cast<size_t>(n_vocab),
        -1,
        false
    };
    llama_sampler_apply(g, &cur_p);

    int32_t best_id = -1;
    float max_val = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < cur_p.size; ++i) {
        const float v = cur_p.data[i].logit;
        if (std::isfinite(v) && v > max_val) {
            max_val = v;
            best_id = cur_p.data[i].id;
        }
    }
    if (best_id < 0 || !std::isfinite(max_val)) {
        return -1;
    }

    int32_t chosen = best_id;
    if (temperature > 0.0f) {
        const float temp = std::max(1e-5f, temperature);
        const float inv_t = 1.0f / temp;
        const float cutoff = max_val - 20.0f * temp;
        h->cand_buf.clear();
        double sum_p = 0.0;
        for (size_t i = 0; i < cur_p.size; ++i) {
            const float v = cur_p.data[i].logit;
            if (std::isfinite(v) && v > cutoff) {
                const float p = std::exp((v - max_val) * inv_t);
                sum_p += static_cast<double>(p);
                h->cand_buf.emplace_back(p, cur_p.data[i].id);
            }
        }
        if (!h->cand_buf.empty() && sum_p > 0.0) {
            if (top_p > 0.0f && top_p < 1.0f && h->cand_buf.size() > 1) {
                std::sort(h->cand_buf.begin(), h->cand_buf.end(),
                          [](const auto & a, const auto & b) { return a.first > b.first; });
                const double inv_sum = 1.0 / sum_p;
                double cum = 0.0;
                size_t keep = 0;
                double kept_sum = 0.0;
                for (size_t i = 0; i < h->cand_buf.size(); ++i) {
                    const double p_norm = static_cast<double>(h->cand_buf[i].first) * inv_sum;
                    if (i > 0 && cum > static_cast<double>(top_p)) {
                        break;
                    }
                    cum += p_norm;
                    kept_sum += static_cast<double>(h->cand_buf[i].first);
                    keep = i + 1;
                }
                h->cand_buf.resize(keep);
                sum_p = kept_sum;
            }
            std::uniform_real_distribution<double> dist(0.0, sum_p);
            const double r = dist(h->rng);
            double acc = 0.0;
            chosen = h->cand_buf.back().second;
            for (const auto & item : h->cand_buf) {
                acc += static_cast<double>(item.first);
                if (r <= acc) {
                    chosen = item.second;
                    break;
                }
            }
        }
    }

    llama_sampler_accept(g, chosen);
    return chosen;
}

}  // extern "C"
