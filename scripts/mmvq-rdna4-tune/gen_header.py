import sys, pathlib
nw1, rpb1, nwn, rpbn = (int(x) for x in sys.argv[1:5])
out = pathlib.Path(__file__).resolve().parents[2] / "ggml/src/ggml-cuda/mmvq-rdna4-tune.h"
out.write_text(f"""#pragma once
static constexpr __host__ __device__ int mmvq_rdna4_tune_nwarps(ggml_type type, int ncols_dst) {{
    return (void) type, ncols_dst == 1 ? {nw1} : (ncols_dst <= 8 ? {nwn} : 0);
}}
static constexpr __host__ __device__ int mmvq_rdna4_tune_rpb(ggml_type type, int ncols_dst) {{
    return (void) type, ncols_dst == 1 ? {rpb1} : (ncols_dst <= 8 ? {rpbn} : 0);
}}
""")
print(out)
