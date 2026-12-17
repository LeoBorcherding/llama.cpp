// test-dspark-anchor.cpp: the DSpark draft block takes the anchor (first) row of every block as a strided view of the
// block's token embeddings and turns it into one row per block. With 2+ blocks of 2+ drafts the view is not contiguous,
// so it has to be copied (ggml_cont_3d), not reshaped: ggml_reshape_3d asserts on it (ggml-org/llama.cpp#34903).
//
// Usage: test-dspark-anchor          checks the anchor rows for several block shapes
//        test-dspark-anchor reshape  uses ggml_reshape_3d unconditionally, the old code; aborts on the strided shapes

#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <vector>

static bool g_reshape_only = false;

// Same construction as build_dspark_inp_block in src/models/dspark.cpp
static ggml_tensor * anchor_rows(ggml_context * ctx, ggml_tensor * embd, int64_t n_blocks, int64_t block_drafts) {
    const int64_t n_embd = embd->ne[0];
    ggml_tensor * anchors = ggml_view_3d(ctx, embd, n_embd, 1, n_blocks, embd->nb[1], (size_t) block_drafts * embd->nb[1], 0);
    if (g_reshape_only || ggml_is_contiguous(anchors)) {
        return ggml_reshape_3d(ctx, anchors, n_embd, 1, n_blocks);
    }
    return ggml_cont_3d(ctx, anchors, n_embd, 1, n_blocks);
}

static int check(int64_t n_embd, int64_t n_blocks, int64_t block_drafts) {
    const int64_t n_tokens = n_blocks * block_drafts;

    ggml_init_params params = { 16 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    float * e = (float *) embd->data;
    for (int64_t t = 0; t < n_tokens; t++) {
        for (int64_t i = 0; i < n_embd; i++) {
            e[t * n_embd + i] = (float) (t * 1000 + i);
        }
    }

    // a real op on top, so the result is computed into its own buffer
    ggml_tensor * out = ggml_scale(ctx, anchor_rows(ctx, embd, n_blocks, block_drafts), 1.0f);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 1);

    int bad = 0;
    const float * o = (const float *) out->data;
    if (out->ne[0] != n_embd || out->ne[1] != 1 || out->ne[2] != n_blocks) {
        bad = 1;
    } else {
        for (int64_t b = 0; b < n_blocks; b++) {
            for (int64_t i = 0; i < n_embd; i++) {
                const float want = (float) (b * block_drafts * 1000 + i);
                if (o[b * n_embd + i] != want) {
                    bad++;
                }
            }
        }
    }
    printf("n_embd=%lld n_blocks=%lld block_drafts=%lld: %s\n", (long long) n_embd, (long long) n_blocks,
           (long long) block_drafts, bad ? "FAIL" : "ok");

    ggml_free(ctx);
    return bad;
}

int main(int argc, char ** argv) {
    g_reshape_only = argc > 1 && strcmp(argv[1], "reshape") == 0;

    int bad = 0;
    // contiguous first (one block, or one draft per block), then the strided shapes of --parallel N drafting
    bad += check(64, 1, 4);
    bad += check(64, 4, 1);
    bad += check(64, 2, 2);
    bad += check(64, 4, 4);
    bad += check(96, 3, 8);

    printf("%s\n", bad ? "FAILED" : "all ok");
    return bad ? 1 : 0;
}
