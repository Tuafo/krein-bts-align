<#
.SYNOPSIS
Colab L4 launcher for the Track C Public LLM Alignment & Reasoning Benchmark Suite
(Qwen/Qwen2.5-7B-Instruct bf16 + optional Qwen/Qwen2.5-14B-Instruct 4-bit NF4 on ungated public datasets).

.EXAMPLE
pwsh -File scripts/run_colab_public_llm.ps1 -Mode l4 -Gpu L4 -Session krein-pub-7b -MaxMinutes 40 -Stop
pwsh -File scripts/run_colab_public_llm.ps1 -Mode l4 -Gpu L4 -Session krein-pub-math-14b -SkipPart1 -Benchmarks math500 -Run14B -Benchmarks14B mmlu_pro_stem -NTest14B 100 -MaxMinutes 40 -Stop
pwsh -File scripts/run_colab_public_llm.ps1 -Mode smoke -Gpu L4 -Session krein-pub-smoke -MaxMinutes 15 -Stop
#>
param(
    [string]$Gpu = "L4",
    [string]$Session = "krein-bts-public-llm",
    [ValidateSet("smoke", "l4")]
    [string]$Mode = "l4",
    [string]$Model = "Qwen/Qwen2.5-7B-Instruct",
    [string]$Model14B = "Qwen/Qwen2.5-14B-Instruct",
    [switch]$Run14B = $false,
    [switch]$SkipPart1 = $false,
    [string]$Benchmarks = "gsm8k_hard,mmlu_pro_stem",
    [string]$Benchmarks14B = "mmlu_pro_stem",
    [int]$NVal = 60,
    [int]$NTest = 200,
    [int]$NTest14B = 100,
    [int]$MaxMinutes = 40,
    [int]$StallMinutes = 25,
    [int]$Seed = 0,
    [switch]$Stop = $true
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$SafeSess = ($Session -replace '[^a-zA-Z0-9_-]', '_')
$Archive = Join-Path $env:TEMP "krein_pub_llm_${SafeSess}_${PID}_upload.tar.gz"
$RemoteScript = Join-Path $env:TEMP "krein_pub_llm_${SafeSess}_${PID}_remote.py"
$LocalResultsDir = Join-Path $RepoRoot "results"
New-Item -ItemType Directory -Force -Path $LocalResultsDir | Out-Null

function Assert-Ok([string]$Step) {
    if ($LASTEXITCODE -ne 0) {
        throw "Step '$Step' failed with exit code $LASTEXITCODE."
    }
}

$Device = if ($Mode -eq "smoke") { "cpu" } else { "cuda" }
$Run14BFlag = if ($Run14B) { "'--run-14b'," } else { "" }
$SkipP1Flag = if ($SkipPart1) { "'--skip-part1'," } else { "" }
$BnbInstall = if ($Run14B) { "'bitsandbytes'," } else { "" }
$HfTokenEnvLine = if ($env:HF_TOKEN) {
    $cleanHf = $env:HF_TOKEN -replace "['`"\\\r\n]", ""
    "env['HF_TOKEN'] = '$cleanHf'"
} else {
    ""
}

try {
    Write-Host "[1/4] Archiving krein-bts-align HEAD -> $Archive (Mode: $Mode, GPU: $Gpu, Model: $Model, Run14B: $Run14B)" -ForegroundColor Cyan
    git -C $RepoRoot archive --format=tar.gz -o $Archive HEAD
    Assert-Ok "git archive"

    $RemoteCode = @"
import os, signal, subprocess, sys, tarfile, threading, time

def run_live(cmd, env=None, stall_sec=0, max_sec=0):
    print(">>>", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    assert p.stdout is not None
    t0 = time.monotonic()
    last_real = [t0]
    last_ka = [t0]
    done = threading.Event()
    killed = [None]
    def _kill():
        try:
            p.send_signal(signal.SIGABRT) if hasattr(signal, "SIGABRT") and os.name != "nt" else p.kill()
            p.wait(timeout=2.0)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
    def _watch():
        while not done.wait(15.0):
            now = time.monotonic()
            if max_sec > 0 and (now - t0) >= max_sec:
                killed[0] = f"max runtime ({max_sec / 60:.0f}m) exceeded"
                print(f"[WATCHDOG] {killed[0]} -> terminating", flush=True)
                _kill()
                return
            if stall_sec > 0 and (now - last_real[0]) >= stall_sec:
                killed[0] = f"no output for {stall_sec / 60:.0f}m"
                print(f"[WATCHDOG] {killed[0]} -> terminating", flush=True)
                _kill()
                return
            if now - last_ka[0] >= 40.0:
                last_ka[0] = now
                print(f"    [keepalive] elapsed={(now - t0) / 60:.1f}m quiet={(now - last_real[0]) / 60:.1f}m", flush=True)
    th = threading.Thread(target=_watch, daemon=True)
    th.start()
    try:
        for line in p.stdout:
            now = time.monotonic()
            last_real[0] = last_ka[0] = now
            print(line, end="", flush=True)
    finally:
        done.set()
        th.join(timeout=2.0)
    rc = p.wait()
    if killed[0]:
        raise RuntimeError(f"Watchdog terminated ({killed[0]}): {' '.join(cmd)}")
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}")

os.makedirs("/content/krein-bts-align/results", exist_ok=True)
with tarfile.open("/content/krein_bts_align.tar.gz", "r:gz") as tf:
    tf.extractall("/content/krein-bts-align", filter="data")
os.chdir("/content/krein-bts-align")

run_live(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
pip_pkgs = ["transformers", "accelerate", "datasets", "pytest", $BnbInstall]
pip_pkgs = [p for p in pip_pkgs if p]
run_live([sys.executable, "-m", "pip", "install", "-q"] + pip_pkgs)
run_live([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps", "--no-build-isolation"])

env = dict(os.environ, PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
$HfTokenEnvLine
cpu_env = dict(env, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")

# Pre-flight CPU offline smoke tests (zero network/HF downloads)
run_live([sys.executable, "-u", "tests/test_public_llm_smoke.py"], env=cpu_env, stall_sec=300, max_sec=300)

cmd = [
    sys.executable, "-X", "faulthandler", "-u", "experiments/run_public_llm_benchmark.py",
    "--mode", "$Mode",
    "--device", "$Device",
    "--model", "$Model",
    "--model-14b", "$Model14B",
    $Run14BFlag
    $SkipP1Flag
    "--benchmarks", "$Benchmarks",
    "--benchmarks-14b", "$Benchmarks14B",
    "--n-val", "$NVal",
    "--n-test", "$NTest",
    "--n-test-14b", "$NTest14B",
    "--max-minutes", "$MaxMinutes",
    "--seed", "$Seed",
    "--out", "/content/krein-bts-align/results/public_llm_benchmark_results.json",
]
run_live(
    cmd,
    env=env,
    stall_sec=max(0, int($StallMinutes)) * 60,
    max_sec=max(0, int($MaxMinutes) + 5) * 60,
)
"@
    [System.IO.File]::WriteAllText($RemoteScript, $RemoteCode, (New-Object System.Text.UTF8Encoding($false)))

    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $statusOut = (colab status -s $Session 2>&1 | Out-String)
    $statusRc = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    $hasSession = ($statusRc -eq 0) -and ($statusOut -match "Status:") -and ($statusOut -notmatch "not found")

    if ($hasSession) {
        Write-Host "[2/4] Reusing live Colab session '$Session': $($statusOut.Trim())" -ForegroundColor Green
    } else {
        Write-Host "[2/4] Provisioning Colab $Gpu session '$Session'..." -ForegroundColor Cyan
        colab new -s $Session --gpu $Gpu
        Assert-Ok "colab new"
    }

    Write-Host "[3/4] Uploading archive & executing pre-flight smoke + '$Mode' public LLM benchmark..." -ForegroundColor Cyan
    colab upload -s $Session $Archive /content/krein_bts_align.tar.gz
    Assert-Ok "colab upload"

    $execFailed = $false
    colab exec -s $Session --timeout 0 -f $RemoteScript
    if ($LASTEXITCODE -ne 0) {
        $execFailed = $true
        Write-Host "[WARN] colab exec exited with code $LASTEXITCODE; attempting best-effort results download..." -ForegroundColor Yellow
    }

    $LocalOut = Join-Path $LocalResultsDir "public_llm_benchmark_results.json"
    Write-Host "[4/4] Downloading /content/krein-bts-align/results/public_llm_benchmark_results.json -> $LocalOut" -ForegroundColor Cyan
    colab download -s $Session "/content/krein-bts-align/results/public_llm_benchmark_results.json" $LocalOut
    $dlRc = $LASTEXITCODE

    if ($execFailed) {
        throw "Step 'colab exec' failed (partial results download attempted -> $LocalOut)."
    }
    if ($dlRc -ne 0) {
        throw "Step 'colab download' failed with exit code $dlRc."
    }
    Write-Host "Done! Public LLM benchmark results saved to: $LocalOut" -ForegroundColor Green
} finally {
    if ($Stop) {
        Write-Host "Stopping Colab session '$Session' (-Stop guaranteed cleanup)..." -ForegroundColor Yellow
        $prevStopEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        colab stop -s $Session 2>&1 | Out-Host
        $ErrorActionPreference = $prevStopEap
    } else {
        Write-Host "Keeping GPU session '$Session' alive (run 'colab stop -s $Session' when done)." -ForegroundColor Yellow
    }
    Remove-Item -Force -ErrorAction SilentlyContinue $RemoteScript, $Archive
}
