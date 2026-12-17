// The indexed FA bias gathered into the mask gives the same attention as the bias op itself.
// This is the fallback llama-graph takes on a device without the indexed bias.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static void fill(ggml_tensor * t, std::mt19937 & gen, float lo, float hi) {
    std::uniform_real_distribution<float> dis(lo, hi);
    std::vector<float> f(ggml_nelements(t));
    for (auto & x : f) {
        x = dis(gen);
    }
    if (t->type == GGML_TYPE_F32) {
        memcpy(t->data, f.data(), ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) t->data, f.size());
    } else {
        ggml_quantize_chunk(t->type, f.data(), t->data, 0, ggml_nrows(t), t->ne[0], nullptr);
    }
}

static bool run(int64_t hs, int64_t n_head_kv, int64_t gqa, int64_t n_kv, int64_t n_tokens, int64_t n_stream,
                int64_t n_bins, ggml_type type_kv) {
    ggml_init_params params = { 256u*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(params);

    const int64_t n_head = n_head_kv*gqa;
    std::mt19937 gen(42);

    ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, n_tokens, n_head, n_stream);
    ggml_tensor * k     = ggml_new_tensor_4d(ctx, type_kv, hs, n_kv, n_head_kv, n_stream);
    ggml_tensor * v     = ggml_new_tensor_4d(ctx, type_kv, hs, n_kv, n_head_kv, n_stream);
    ggml_tensor * mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_tokens, 1, n_stream);
    ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
    ggml_tensor * bias  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_bins, n_head, n_tokens*n_stream);
    ggml_tensor * idxs  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, n_tokens*n_stream);

    fill(q, gen, -1.0f, 1.0f);
    fill(k, gen, -1.0f, 1.0f);
    fill(v, gen, -1.0f, 1.0f);
    fill(sinks, gen, -4.0f, 4.0f);
    fill(bias, gen, -4.0f, 4.0f);

    // causal: query j of stream s sees the first n_kv - n_tokens + j + 1 cells, bin = distance (clamped)
    ggml_fp16_t * m = (ggml_fp16_t *) mask->data;
    int32_t     * b = (int32_t *) idxs->data;
    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t j = 0; j < n_tokens; ++j) {
            const int64_t visible = n_kv - n_tokens + j + 1 - 3*s;
            for (int64_t i = 0; i < n_kv; ++i) {
                const int64_t dist = visible - 1 - i;
                m[(s*n_tokens + j)*n_kv + i] = ggml_fp32_to_fp16(dist < 0 ? -INFINITY : 0.0f);
                b[(s*n_tokens + j)*n_kv + i] = dist < 0 ? (int32_t) n_bins - 1 : (int32_t) std::min<int64_t>(dist, n_bins - 1);
            }
        }
    }

    const float scale = 1.0f/sqrtf((float) hs);

    ggml_tensor * ref = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sinks(ref, sinks);
    ggml_flash_attn_ext_set_bias(ref, bias, idxs);
    ggml_prec_set_acc(ref, GGML_PREC_F32);

    // the fold, as in llm_graph_context::build_attn_mha
    ggml_tensor * dense = ggml_get_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, bias, 1, 0, 2, 3)), idxs);
    dense = ggml_reshape_4d(ctx, dense, n_head, n_kv, n_tokens, n_stream);
    dense = ggml_cast(ctx, ggml_permute(ctx, dense, 2, 0, 1, 3), mask->type);
    ggml_tensor * folded_mask = ggml_add(ctx, dense, mask);

    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, folded_mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sinks(out, sinks);
    ggml_prec_set_acc(out, GGML_PREC_F32);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ref);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 4);

    const float * r = (const float *) ref->data;
    const float * o = (const float *) out->data;
    double err = 0.0, nrm = 0.0, max_abs = 0.0;
    for (int64_t i = 0; i < ggml_nelements(ref); ++i) {
        err += (r[i] - o[i])*(r[i] - o[i]);
        nrm += r[i]*r[i];
        max_abs = std::max(max_abs, (double) std::fabs(r[i] - o[i]));
    }
    const double nmse = err/nrm;
    // the only difference is the bias rounded to F16 in the mask
    const bool ok = nmse < 1e-5 && max_abs < 1e-2;
    printf("%s: hs=%lld heads=%lld/%lld n_kv=%lld n_tokens=%lld n_stream=%lld kv=%s nmse=%.3g max_abs=%.3g\n",
            ok ? "OK  " : "FAIL", (long long) hs, (long long) n_head, (long long) n_head_kv, (long long) n_kv,
            (long long) n_tokens, (long long) n_stream, ggml_type_name(type_kv), nmse, max_abs);

    ggml_free(ctx);
    return ok;
}

int main() {
    bool ok = true;
    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        ok &= run(128, 8, 3, 1024, 1, 1, 1025, type); // a decode step, the Inkling 2 head layout
        ok &= run(128, 2, 3,  768, 7, 2,   17, type);
        ok &= run( 64, 2, 2,  512, 1, 2,  129, type);
    }
    return ok ? 0 : 1;
}
