#pragma once
// batch-invariant RDNA4 table: one nwarps per type at every ncols
static constexpr __host__ __device__ int mmvq_rdna4_tune_nwarps(ggml_type type, int ncols_dst) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS:
            switch (ncols_dst) {
                case 1: return 1;
                case 2: return 1;
                case 3: return 1;
                case 4: return 1;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_IQ4_NL:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 2;
                case 3: return 2;
                case 4: return 2;
                case 5: return 2;
                case 6: return 2;
                case 7: return 2;
                case 8: return 2;
                default: return 0;
            }
        case GGML_TYPE_IQ4_XS:
            switch (ncols_dst) {
                case 1: return 1;
                case 2: return 1;
                case 3: return 1;
                case 4: return 1;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_MXFP4:
            switch (ncols_dst) {
                case 1: return 1;
                case 2: return 1;
                case 3: return 1;
                case 4: return 1;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_Q2_K:
            switch (ncols_dst) {
                case 1: return 1;
                case 2: return 1;
                case 3: return 1;
                case 4: return 1;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_Q3_K:
            switch (ncols_dst) {
                case 1: return 1;
                case 2: return 1;
                case 3: return 1;
                case 4: return 1;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_Q4_0:
            switch (ncols_dst) {
                case 1: return 1;
                case 2: return 1;
                case 3: return 1;
                case 4: return 1;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_Q4_K:
            switch (ncols_dst) {
                case 1: return 1;
                case 2: return 1;
                case 3: return 1;
                case 4: return 1;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_Q5_0:
            switch (ncols_dst) {
                case 1: return 1;
                case 2: return 1;
                case 3: return 1;
                case 4: return 1;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_Q5_K:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 2;
                case 3: return 2;
                case 4: return 2;
                case 5: return 2;
                case 6: return 2;
                case 7: return 2;
                case 8: return 2;
                default: return 0;
            }
        case GGML_TYPE_Q6_K:
            switch (ncols_dst) {
                case 1: return 4;
                case 2: return 4;
                case 3: return 4;
                case 4: return 4;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        case GGML_TYPE_Q8_0:
            switch (ncols_dst) {
                case 1: return 1;
                case 2: return 1;
                case 3: return 1;
                case 4: return 1;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        default: return 0;
    }
}
static constexpr __host__ __device__ int mmvq_rdna4_tune_rpb(ggml_type type, int ncols_dst) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 4;
                case 3: return 2;
                case 4: return 4;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        case GGML_TYPE_IQ4_NL:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 4;
                case 3: return 4;
                case 4: return 4;
                case 5: return 4;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_IQ4_XS:
            switch (ncols_dst) {
                case 1: return 1;
                case 2: return 4;
                case 3: return 2;
                case 4: return 2;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        case GGML_TYPE_MXFP4:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 4;
                case 3: return 4;
                case 4: return 4;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        case GGML_TYPE_Q2_K:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 4;
                case 3: return 4;
                case 4: return 4;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 2;
                default: return 0;
            }
        case GGML_TYPE_Q3_K:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 4;
                case 3: return 4;
                case 4: return 4;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        case GGML_TYPE_Q4_0:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 4;
                case 3: return 4;
                case 4: return 4;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        case GGML_TYPE_Q4_K:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 4;
                case 3: return 2;
                case 4: return 2;
                case 5: return 4;
                case 6: return 1;
                case 7: return 2;
                case 8: return 2;
                default: return 0;
            }
        case GGML_TYPE_Q5_0:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 4;
                case 3: return 2;
                case 4: return 4;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        case GGML_TYPE_Q5_K:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 4;
                case 3: return 1;
                case 4: return 1;
                case 5: return 2;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_Q6_K:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 4;
                case 3: return 4;
                case 4: return 4;
                case 5: return 2;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        case GGML_TYPE_Q8_0:
            switch (ncols_dst) {
                case 1: return 1;
                case 2: return 4;
                case 3: return 4;
                case 4: return 4;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        default: return 0;
    }
}
