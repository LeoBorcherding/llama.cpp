"""RDNA4 MMVQ sweep driver for Windows HIP (GR33N). Phases: setup, build, perf, sweep, tuned, e2e.

python run.py setup            clone/worktrees + configure hip, pr, vulkan
python run.py build            build every arm's binaries (no GPU)
python run.py perf             stock / pr / vulkan kernel perf
python run.py sweep            12 header configs, kernel perf each
python run.py tuned            build with tuned header, correctness + perf
python run.py e2e              llama-bench + batched-bench, all arms, interleaved
Env: MMVQ_ROOT (default L:\\mmvq-rdna4), HIP_VISIBLE_DEVICES set by the caller.
"""
import os, subprocess, sys, shutil, pathlib, time, json

ROOT = pathlib.Path(os.environ.get("MMVQ_ROOT", r"L:\mmvq-rdna4"))
SRC, SRC_PR = ROOT / "src", ROOT / "src-pr"
HIP = pathlib.Path(os.environ.get("HIP_PATH", r"C:\Program Files\AMD\ROCm\7.1"))
REPO, BRANCH = "https://github.com/LeoBorcherding/llama.cpp", "mmvq-rdna4-tune"
OUT = ROOT / "out"
HEADER = SRC / "ggml/src/ggml-cuda/mmvq-rdna4-tune.h"
JOBS = os.environ.get("MMVQ_JOBS", "8")
TARGETS = ["test-backend-ops", "llama-bench", "llama-batched-bench", "llama-perplexity"]
PERF_P = r"type_b=f32,m=(4096|14336),n=[1-8],k=(4096|14336),"
LOG = ROOT / "log.txt"


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sh(cmd, cwd=None, out=None, check=True, env=None):
    log("$ " + " ".join(str(c) for c in cmd))
    with open(out, "w", encoding="utf-8") if out else open(os.devnull, "w") as f:
        r = subprocess.run([str(c) for c in cmd], cwd=cwd, stdout=f if out else None,
                           stderr=subprocess.STDOUT if out else None, env=env)
    if check and r.returncode:
        log(f"FAILED rc={r.returncode}")
        raise SystemExit(r.returncode)
    return r.returncode


def hip_cfg(src, bdir):
    return ["cmake", "-S", src, "-B", bdir, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_C_COMPILER={HIP / 'bin/clang.exe'}", f"-DCMAKE_CXX_COMPILER={HIP / 'bin/clang++.exe'}",
            "-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1201", "-DGGML_HIP_GRAPHS=ON", "-DGGML_HIP_NO_VMM=ON",
            "-DGGML_NATIVE=ON", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_SERVER=OFF"]


def setup():
    ROOT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if not SRC.exists():
        sh(["git", "clone", "--branch", BRANCH, "--single-branch", REPO, SRC])
    else:
        sh(["git", "-C", SRC, "pull", "--ff-only"])
    if not SRC_PR.exists():
        sh(["git", "-C", SRC, "worktree", "add", "--detach", SRC_PR, "HEAD"])
        sh(["git", "-C", SRC_PR, "apply", ROOT / "pr24386.diff"])
    sh(hip_cfg(SRC, ROOT / "build-hip"))
    sh(hip_cfg(SRC_PR, ROOT / "build-pr"))
    if os.environ.get("VULKAN_SDK"):
        sh(["cmake", "-S", SRC, "-B", ROOT / "build-vk", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_VULKAN=ON", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_SERVER=OFF"], check=False)
    else:
        log("VULKAN_SDK not set: no Vulkan arm")


def build(bdir, targets=TARGETS):
    if not (ROOT / bdir).exists():
        log(f"skip build {bdir}: not configured")
        return False
    return sh(["cmake", "--build", ROOT / bdir, "-j", JOBS, "--target", *targets], check=False) == 0


def set_header(args):
    # ninja can't see a header that didn't exist at the last compile: always force mmvq.cu to rebuild
    os.utime(SRC / "ggml/src/ggml-cuda/mmvq.cu")
    if args is None:
        HEADER.unlink(missing_ok=True)
    elif isinstance(args, str):
        shutil.copy(args, HEADER)
    else:
        sh([sys.executable, SRC / "scripts/mmvq-rdna4-tune/gen_header.py", *map(str, args)])


def perf(bdir, tag, backend="ROCm0", exe_dir=False):
    exe = ROOT / bdir / ("" if exe_dir else "bin") / "test-backend-ops.exe"
    for op in ("MUL_MAT", "MUL_MAT_ID"):
        extra = ["-p", PERF_P] if op == "MUL_MAT" else []
        sh([exe, "perf", "-o", op, "-b", backend, "--output", "sql", *extra],
           out=OUT / f"perf-{tag}-{op}.sql", check=False)


def sweep_configs():
    nw1 = [1, 2, 3, 4, 5, 8]
    cfgs, i = [], 0
    for nwn in (1, 2, 4, 8):
        for rpbn in (1, 2, 4):
            cfgs.append((nw1[i % 6], 1 if i < 6 else 2, nwn, rpbn))
            i += 1
    return cfgs


def main():
    phase = sys.argv[1]
    if phase == "setup":
        setup()
    elif phase == "build":
        set_header(None)
        for b in ("build-hip", "build-pr", "build-vk"):
            log(f"build {b}: {'ok' if build(b) else 'FAILED'}")
    elif phase == "perf":
        perf("build-hip", "stock")
        perf("build-pr", "pr")
        if (ROOT / "build-vk/bin/test-backend-ops.exe").exists():
            perf("build-vk", "vk", backend="Vulkan0")
    elif phase == "prebuild":
        for c in sweep_configs():
            tag = "cfg-" + "-".join(map(str, c))
            if (ROOT / "bins" / tag / "test-backend-ops.exe").exists():
                continue
            set_header(c)
            if build("build-hip", ["test-backend-ops"]):
                shutil.copytree(ROOT / "build-hip/bin", ROOT / "bins" / tag, dirs_exist_ok=True)
            else:
                log(f"{tag}: build failed")
        set_header(None)
        build("build-hip", ["test-backend-ops"])
    elif phase == "sweep":
        for c in sweep_configs():
            tag = "cfg-" + "-".join(map(str, c))
            if (OUT / f"perf-{tag}-MUL_MAT_ID.sql").exists():
                continue
            if (ROOT / "bins" / tag / "test-backend-ops.exe").exists():
                perf(pathlib.Path("bins") / tag, tag, exe_dir=True)
            else:
                log(f"{tag}: no prebuilt binary, skipped")
    elif phase == "tuned":
        set_header(str(ROOT / "tuned.h"))
        build("build-hip")
        exe = ROOT / "build-hip/bin/test-backend-ops.exe"
        for op in ("MUL_MAT", "MUL_MAT_ID"):
            sh([exe, "test", "-o", op, "-b", "ROCm0"], out=OUT / f"correct-tuned-{op}.txt", check=False)
        perf("build-hip", "tuned")
        # keep the tuned binaries for e2e; stock needs its own build dir
        shutil.copytree(ROOT / "build-hip/bin", ROOT / "bin-tuned", dirs_exist_ok=True)
        set_header(None)
        build("build-hip")
        shutil.copytree(ROOT / "build-hip/bin", ROOT / "bin-stock", dirs_exist_ok=True)
    elif phase == "e2e":
        models = json.loads((ROOT / "models.json").read_text())
        arms = {"stock": ROOT / "bin-stock", "pr": ROOT / "build-pr/bin", "tuned": ROOT / "bin-tuned",
                "vk": ROOT / "build-vk/bin"}
        arms = {k: v for k, v in arms.items() if (v / "llama-bench.exe").exists()}
        for rep in range(3):
            for name, path in models.items():
                for arm, b in arms.items():
                    sh([b / "llama-bench.exe", "-m", path, "-ngl", "99", "-fa", "on", "-p", "512", "-n", "128",
                        "-r", "1", "-o", "csv"], out=OUT / f"bench-{arm}-{name}-r{rep}.csv", check=False)
                    if rep == 0:
                        sh([b / "llama-batched-bench.exe", "-m", path, "-ngl", "99", "-fa", "on", "-c", "8192",
                            "-npp", "512", "-ntg", "128", "-npl", "1,2,4,8"],
                           out=OUT / f"batched-{arm}-{name}.txt", check=False)
    log(f"phase {phase} done")


if __name__ == "__main__":
    main()
