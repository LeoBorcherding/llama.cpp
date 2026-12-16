# RDNA4 MMVQ sweep harness (not for upstream)

`mmvq.cu` includes `ggml/src/ggml-cuda/mmvq-rdna4-tune.h` when it exists. The header defines two
constexpr functions returning 0 to keep the default, or an override for the RDNA4 table:

    static constexpr __host__ __device__ int mmvq_rdna4_tune_nwarps(ggml_type type, int ncols_dst);
    static constexpr __host__ __device__ int mmvq_rdna4_tune_rpb(ggml_type type, int ncols_dst);

`gen_header.py NW1 RPB1 NWN RPBN` writes a header that applies NW1/RPB1 at ncols_dst == 1 and NWN/RPBN at
2..8, for every type. Each config only recompiles mmvq.cu. Delete the header to get stock behaviour.
