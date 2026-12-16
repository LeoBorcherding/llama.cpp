import sys, os; sys.path.insert(0, os.path.expanduser('~/.claude/skills/thick-charts'))
import thick_charts as tc
G = 'Tesla T4, Qwen4-35B-A3B UD-Q2_K_XL, --cpu-moe'
def rows(b, h, w, m, note=None):
    r = [('llama.cpp today', b, 'base'), ('#268 default', h, 0), ('#268, whole (=1)', w, 1), ('mirror, timed', m, 'new')]
    if note: r[-1] = r[-1] + (note,)
    return r
tc.thick_chart(
    panels=[
        {'title': 'Prompt, ub 512, no MoE cache', 'unit': 'tokens / s', 'groups': [(G, rows(194.3, 194.4, 179.3, 194.8, 'routed'))]},
        {'title': 'Prompt, ub 2048, no MoE cache', 'unit': 'tokens / s', 'groups': [(G, rows(483.6, 485.5, 613.9, 577.1, 'whole, 1.19x'))]},
        {'title': 'Prompt, ub 2048, --moe-cache-mib 6000', 'unit': 'tokens / s', 'groups': [(G, rows(652.6, 816.7, 868.4, 853.9, '1.31x'))]},
        {'title': 'Decode, ub 2048, --moe-cache-mib 6000', 'unit': 'tokens / s', 'groups': [(G, rows(35.2, 35.9, 35.5, 35.8))]},
    ],
    title='#268 on CUDA: llama.cpp today vs #268 vs the timed default',
    subtitle='Timed picks routed at ub 512, whole at ub 2048; prompt never below the #268 default.',
    meta=['=1 is GGML_SCHED_PREFETCH_EXPERTS=1', 'llama-server -c 16384 -fa on', '8K-token prompt, 2nd pass', 'identical output'],
    footnote='2026-12-16, Colab T4 high-RAM (15 GB, CUDA 13.0, 52 GB RAM). Base ade310008, #268 c159c1fac, mirror 0562860e4. '
             '2 fresh launches per arm, rotated, median. Ratios vs llama.cpp today. Timed mode costs +186 MiB VRAM (staging + compute).',
    out='t4_timed_default', ncols=2,
)
