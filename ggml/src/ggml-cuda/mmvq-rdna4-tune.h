#pragma once
static constexpr __host__ __device__ int mmvq_rdna4_tune_nwarps(ggml_type type, int ncols_dst) {
    return (void) type, ncols_dst == 1 ? 1 : (ncols_dst <= 8 ? 1 : 0);
}
static constexpr __host__ __device__ int mmvq_rdna4_tune_rpb(ggml_type type, int ncols_dst) {
    return (void) type, ncols_dst == 1 ? 1 : (ncols_dst <= 8 ? 1 : 0);
}
