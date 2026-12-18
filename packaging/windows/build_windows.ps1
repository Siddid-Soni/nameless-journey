<#
.SYNOPSIS
  Native Windows build + package of SALTMERE: CURFEW BELL (llama.cpp DLLs + MSVC exe + portable zip).

.DESCRIPTION
  Prerequisites (on the Windows build box):
    - Visual Studio 2022 Build Tools ("Desktop development with C++") - run from a normal PowerShell;
      CMake's VS generator finds the compiler itself.
    - Rust (rustup, default host x86_64-pc-windows-msvc), CMake >= 3.21, Git.
    - -Gpu vulkan : Vulkan SDK (VULKAN_SDK env var set by the installer).
    - -Gpu cuda   : CUDA Toolkit 12.x (CUDA_PATH env var). The CUDA runtime DLLs are copied into the bundle.

  The checkpoints/ folder is not in git: copy checkpoints/exp_qwen3_4b_v4_cal/s2_dpo_v4_cal_q4km.gguf
  (and optionally checkpoints/exp_s1_v3/s1_winner_v3.onnx) over before using -WithModel.

.EXAMPLE
  .\packaging\windows\build_windows.ps1 -Gpu vulkan                 # exe + DLLs, model not bundled
  .\packaging\windows\build_windows.ps1 -Gpu cuda -WithModel        # fully offline NVIDIA build
  .\packaging\windows\build_windows.ps1 -Gpu vulkan -DllsOnly       # just build/llama-win/bin (for Linux packaging)
#>
[CmdletBinding()]
param(
  [ValidateSet("cpu", "vulkan", "cuda")] [string] $Gpu = "vulkan",
  [switch] $DllsOnly,
  [switch] $WithModel,
  [string] $ModelPath = "",
  [string] $Version = "",
  [string] $OutDir = "",
  [switch] $NoZip
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $OutDir) { $OutDir = Join-Path $Repo "dist" }
if (-not $ModelPath) { $ModelPath = Join-Path $Repo "checkpoints\exp_qwen3_4b_v4_cal\s2_dpo_v4_cal_q4km.gguf" }
function Log($m) { Write-Host "[package] $m" }
function Run($exe, [string[]] $argv) { & $exe @argv; if ($LASTEXITCODE -ne 0) { throw "$exe failed ($LASTEXITCODE)" } }

# ------------------------------------------------------------------ llama.cpp + bridge DLLs
$Build = Join-Path $Repo "build\llama-win-$Gpu"
Log "building llama.cpp ($Gpu) + saltmere_llama.dll in $Build"
Run cmake @("-S", (Join-Path $Repo "packaging\windows"), "-B", $Build, "-G", "Visual Studio 17 2022", "-A", "x64", "-DSALTMERE_GPU=$Gpu")
Run cmake @("--build", $Build, "--config", "Release", "--target", "saltmere_llama", "--parallel")
# Backend DLLs (ggml-cpu-*.dll, ggml-vulkan.dll, ggml-cuda.dll) are separate targets: build everything.
Run cmake @("--build", $Build, "--config", "Release", "--parallel")
$DllDir = Join-Path $Build "bin\Release"
if (-not (Test-Path (Join-Path $DllDir "saltmere_llama.dll"))) { $DllDir = Join-Path $Build "bin" }
foreach ($f in "llama.dll", "ggml.dll", "ggml-base.dll", "saltmere_llama.dll") {
  if (-not (Test-Path (Join-Path $DllDir $f))) { throw "missing $f in $DllDir" }
}
if ($Gpu -eq "cuda") {
  $cudaBin = Join-Path $env:CUDA_PATH "bin"
  foreach ($pat in "cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll") {
    Get-ChildItem $cudaBin -Filter $pat | Copy-Item -Destination $DllDir
  }
}
Log "DLLs ready: $DllDir"
if ($DllsOnly) { return }

# ------------------------------------------------------------------ exe
Log "building nameless-journey.exe (x86_64-pc-windows-msvc)"
Push-Location (Join-Path $Repo "game\bevy_client")
try { Run cargo @("build", "--release", "--target", "x86_64-pc-windows-msvc") } finally { Pop-Location }
$Exe = Join-Path $Repo "game\bevy_client\target\x86_64-pc-windows-msvc\release\nameless-journey.exe"

# ------------------------------------------------------------------ stage
if (-not $Version) {
  $cargoVer = (Select-String -Path (Join-Path $Repo "game\bevy_client\Cargo.toml") -Pattern '^version = "(.*)"').Matches[0].Groups[1].Value
  $sha = (git -C $Repo rev-parse --short HEAD 2>$null); if (-not $sha) { $sha = "nogit" }
  $dirty = (git -C $Repo status --porcelain -- game npc_bench/_llama_bridge.cpp 2>$null)
  $Version = "$cargoVer-$sha" + ($(if ($dirty) { "-dirty" } else { "" }))
}
$Name = "saltmere-win64-$Version-$Gpu"
$Stage = Join-Path $OutDir $Name
Log "staging $Stage"
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
$rt = Join-Path $Stage "game\assets\runtime"
New-Item -ItemType Directory -Force $rt, (Join-Path $Stage "llama") | Out-Null
Copy-Item $Exe $Stage
Copy-Item -Recurse (Join-Path $Repo "game\assets\nameless") (Join-Path $Stage "game\assets\nameless")
Copy-Item -Recurse (Join-Path $Repo "game\content") (Join-Path $Stage "game\content")
foreach ($f in "s1_v3_bridged.bin", "bridge_v3_s3b.bin", "persona_bank_v4.bin") {
  Copy-Item (Join-Path $Repo "game\assets\runtime\$f") $rt
}
$s1v3 = Join-Path $Repo "checkpoints\exp_s1_v3\s1_winner_v3.onnx"
if (Test-Path $s1v3) { Copy-Item $s1v3 (Join-Path $rt "s1_winner_v3.onnx") }
Copy-Item (Join-Path $DllDir "*.dll") (Join-Path $Stage "llama")
foreach ($f in "Play.bat", "Play-Mock.bat", "Play-Endpoint.bat", "README-TESTERS.txt") {
  Copy-Item (Join-Path $PSScriptRoot "launchers\$f") $Stage
}
$modelLine = "not bundled (live S2 falls back to mock unless --model PATH is given)"
if ($WithModel) {
  if (-not (Test-Path $ModelPath)) { throw "GGUF not found: $ModelPath" }
  Copy-Item $ModelPath (Join-Path $rt "s2_dpo_v4_cal_q4km.gguf")
  $modelLine = "$(Split-Path $ModelPath -Leaf) sha256=$((Get-FileHash $ModelPath -Algorithm SHA256).Hash.Substring(0,16).ToLower())"
}
@"
SALTMERE: CURFEW BELL - Windows test build
version     : $Version
built       : $((Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")) on Windows $([Environment]::OSVersion.Version)
target      : x86_64-pc-windows-msvc
gpu backend : $Gpu
s2 model    : $modelLine
"@ | Set-Content -Encoding ascii (Join-Path $Stage "BUILD_INFO.txt")

if (-not $NoZip) {
  $Zip = Join-Path $OutDir "$Name.zip"
  if (Test-Path $Zip) { Remove-Item $Zip }
  Log "zipping $Zip"
  # Compress-Archive caps at 2 GB per file; tar.exe (bsdtar, built into Windows 10+) handles the GGUF.
  Push-Location $OutDir
  try { Run tar @("-a", "-c", "-f", "$Name.zip", $Name) } finally { Pop-Location }
  Log "done: $Zip"
} else { Log "done: $Stage" }
