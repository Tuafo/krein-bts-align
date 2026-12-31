<#
.SYNOPSIS
Colab L4 launcher for the krein-bts-align v3 kill-test suite (Krein-KV-Latch x Hodge-Truth on Qwen/Qwen2.5-3B-Instruct, bf16).

.EXAMPLE
pwsh -File scripts/run_colab.ps1 -Mode l4 -Gpu L4 -Session krein-bts-v3 -MaxMinutes 35 -Stop
pwsh -File scripts/run_colab.ps1 -Mode smoke -Gpu L4 -Session krein-bts-smoke -MaxMinutes 15 -Stop
#>
param(
    [string]$Gpu = "L4",
    [string]$Session = "krein-bts-align",
    [ValidateSet("smoke", "l4")]
    [string]$Mode = "l4",
    [int]$MaxMinutes = 45,
    [int]$StallMinutes = 25,
    [int]$Layer = 21,
    [int]$Seed = 0,
    [switch]$Stop = $true
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$SafeSess = ($Session -replace '[^a-zA-Z0-9_-]', '_')
$Archive = Join-Path $env:TEMP "krein_bts_align_${SafeSess}_${PID}_upload.tar.gz"
$RemoteScript = Join-Path $env:TEMP "krein_bts_align_${SafeSess}_${PID}_remote.py"
$LocalResultsDir = Join-Path $RepoRoot "results"
New-Item -ItemType Directory -Force -Path $LocalResultsDir | Out-Null

function Assert-Ok([string]$Step) {
    if ($LASTEXITCODE -ne 0) {
        throw "Step '$Step' failed with exit code $LASTEXITCODE."
    }
}

$Device = if ($Mode -eq "smoke") { "cpu" } else { "cuda" }
$InternalMaxSec = if ($Mode -eq "smoke") { 120 } else { 1980 }  # Hard internal cap <= 33 min
$HfTokenEnvLine = if ($env:HF_TOKEN) {
    $cleanHf = $env:HF_TOKEN -replace "['`"\\\r\n]", ""
    "env['HF_TOKEN'] = '$cleanHf'"
} else {
    ""
}

try {
    Write-Host "[1/4] Archiving krein-bts-align HEAD -> $Archive (Mode: $Mode, GPU: $Gpu)" -ForegroundColor Cyan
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
run_live([sys.executable, "-m", "pip", "install", "-q", "transformers", "accelerate", "pytest"])
run_live([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps", "--no-build-isolation"])

env = dict(os.environ, PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
$HfTokenEnvLine
cpu_env = dict(env, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
run_live([sys.executable, "-u", "tests/test_smoke.py"], env=cpu_env, stall_sec=300, max_sec=300)
run_live(
    [
        sys.executable, "-X", "faulthandler", "-u", "experiments/run_kill_test.py",
        "--mode", "$Mode", "--device", "$Device", "--layer", "$Layer", "--seed", "$Seed",
        "--max-seconds", "$InternalMaxSec",
        "--out", "/content/krein-bts-align/results/kill_test_v3_results.json",
    ],
    env=env,
    stall_sec=max(0, int($StallMinutes)) * 60,
    max_sec=max(0, int($MaxMinutes)) * 60,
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

    Write-Host "[3/4] Uploading archive & executing smoke + '$Mode' v3 kill test..." -ForegroundColor Cyan
    colab upload -s $Session $Archive /content/krein_bts_align.tar.gz
    Assert-Ok "colab upload"

    $execFailed = $false
    colab exec -s $Session --timeout 0 -f $RemoteScript
    if ($LASTEXITCODE -ne 0) {
        $execFailed = $true
        Write-Host "[WARN] colab exec exited with code $LASTEXITCODE; attempting best-effort results download..." -ForegroundColor Yellow
    }

    $LocalOut = Join-Path $LocalResultsDir "kill_test_v3_results.json"
    Write-Host "[4/4] Downloading /content/krein-bts-align/results/kill_test_v3_results.json -> $LocalOut" -ForegroundColor Cyan
    colab download -s $Session "/content/krein-bts-align/results/kill_test_v3_results.json" $LocalOut
    $dlRc = $LASTEXITCODE

    if ($execFailed) {
        throw "Step 'colab exec' failed (partial results download attempted -> $LocalOut)."
    }
    if ($dlRc -ne 0) {
        throw "Step 'colab download' failed with exit code $dlRc."
    }
    Write-Host "Done! v3 results saved to: $LocalOut (v1 & v2 results preserved untouched)" -ForegroundColor Green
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
