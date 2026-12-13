# UnbiasedStrata 2 build on Windows: the Makefile's targets with the same CMake flags, for PowerShell 5.1 or 7+.
# Needs Visual Studio 2022 or newer with the C++ workload, a CUDA 12.x/13.x toolkit (for `build`), and Python 3
# (for `test`). Nothing is downloaded: ggml, llama, common and mtmd come from the third_party/llama.cpp submodule.
#
#   git clone <repo>; Set-Location <repo>
#   git submodule update --init
#   .\make.ps1 build                 # build\bin\{strata,strata-poly,strata-dsv41,unbiased-strata}.exe, strata_kq.dll
#   .\make.ps1 test                  # the front end against a fake engine; no GPU needed
#   .\make.ps1 frontend              # the front end alone, without CUDA
#   .\make.ps1 clean
#
# Variables as in the Makefile, as parameters: -CudaArchs "86" builds for one card (several times faster);
# -Nvcc C:\path\nvcc.exe; -Jobs N; -Portable (AVX2 baseline, to run on another PC); -BuildDir; -CmakeExtra "...".
param(
    [Parameter(Position = 0)][ValidateSet('build', 'configure', 'frontend', 'test', 'clean')][string]$Target = 'build',
    [string]$BuildDir = 'build',
    # CUDA archs: GTX 10 (61), RTX 20 / GTX 16 (75), RTX 30 (86), RTX 40 (89). Any arch below 75 turns on upstream's
    # STRATA_EXPERIMENTAL_SM60. An arch the installed nvcc cannot compile is dropped with a note.
    [string]$CudaArchs = '61;75;86;89',
    [string]$Nvcc = '',
    [int]$Jobs = 0,
    [switch]$Portable,
    [string]$CmakeExtra = ''
)
# Every native call is checked by its exit code; 'Stop' would turn a compiler's stderr into an error (PowerShell 5.1).
$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Targets = @('strata', 'strata-poly', 'strata-dsv41', 'strata_kq', 'unbiased-strata')

function Fail($msg) { Write-Host "make.ps1: $msg" -ForegroundColor Red; exit 1 }

function Run($exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { Fail "$exe failed (exit $LASTEXITCODE)" }
}

if ($Target -eq 'clean') {
    if (Test-Path $BuildDir) { Remove-Item -Recurse -Force $BuildDir }
    exit 0
}

# ---- Visual Studio: newest install with C++ x64 tools --------------------------------------------------------
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path $vswhere)) { Fail 'Visual Studio not found (no vswhere.exe); install VS 2022+ with "Desktop development with C++"' }
$vs = & $vswhere -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { Fail 'no Visual Studio with the C++ x64 tools' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$vsCmake = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake'

# nvcc: -Nvcc, else on PATH, else CUDA_PATH
if (-not $Nvcc) {
    $c = Get-Command nvcc.exe -ErrorAction SilentlyContinue
    if ($c) { $Nvcc = $c.Source } elseif ($env:CUDA_PATH -and (Test-Path "$env:CUDA_PATH\bin\nvcc.exe")) { $Nvcc = "$env:CUDA_PATH\bin\nvcc.exe" }
}
$needCuda = $Target -in @('build', 'configure')
if ($needCuda -and -not $Nvcc) { Fail 'nvcc not found on PATH or in CUDA_PATH; install a CUDA toolkit or pass -Nvcc C:\path\nvcc.exe' }

function Use-Toolset($ver) {
    $arg = if ($ver) { "-vcvars_ver=$ver" } else { '' }
    $lines = & cmd.exe /c "`"$vcvars`" $arg >nul 2>&1 && set"
    if ($LASTEXITCODE -ne 0) { return $false }
    foreach ($l in $lines) { if ($l -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] } }
    return $true
}

# Probe installed MSVC toolsets newest-first until nvcc accepts one (mirrors Makefile's g++ probe).
$toolsets = @(Get-ChildItem (Join-Path $vs 'VC\Tools\MSVC') -Directory | Sort-Object { [version]$_.Name } -Descending | ForEach-Object Name)
$saved = @{}; Get-ChildItem env: | ForEach-Object { $saved[$_.Name] = $_.Value }
$chosen = $null
foreach ($t in $toolsets) {
    foreach ($k in @(Get-ChildItem env: | ForEach-Object Name)) { if (-not $saved.ContainsKey($k)) { Remove-Item "env:$k" } }
    foreach ($k in $saved.Keys) { Set-Item "env:$k" $saved[$k] }
    if (-not (Use-Toolset $t)) { continue }
    if (-not $needCuda) { $chosen = $t; break }
    $probe = Join-Path $env:TEMP "strata-hc-$PID.cu"
    Set-Content -Path $probe -Value 'int main(){return 0;}' -Encoding ASCII
    & $Nvcc -c $probe -o "$probe.obj" 2>&1 | Out-Null
    $ok = $LASTEXITCODE -eq 0
    Remove-Item $probe, "$probe.obj" -ErrorAction SilentlyContinue
    if ($ok) { $chosen = $t; break }
    Write-Host "make.ps1: nvcc does not accept MSVC $t; trying an older toolset"
}
if (-not $chosen) { Fail "no MSVC toolset that $Nvcc accepts (installed: $($toolsets -join ', ')); install the VS 2022 v143 build tools" }

# Prepend VS-bundled CMake/Ninja when present so it works out of the box even without standalone Ninja on PATH.
if (Test-Path "$vsCmake\CMake\bin") { $env:PATH = "$vsCmake\CMake\bin;$env:PATH" }
if (Test-Path "$vsCmake\Ninja")     { $env:PATH = "$vsCmake\Ninja;$env:PATH" }
if (-not (Get-Command cmake.exe -ErrorAction SilentlyContinue)) { Fail 'cmake.exe not found; install CMake or the VS CMake tools component' }
if (-not (Get-Command ninja.exe -ErrorAction SilentlyContinue)) { Fail 'ninja.exe not found; install Ninja or the VS CMake tools component' }
Write-Host "make.ps1: MSVC $chosen$(if ($needCuda) { ", $Nvcc" })"

if ($Jobs -le 0) { $Jobs = [Math]::Min([int]$env:NUMBER_OF_PROCESSORS, 16) }
$abs = Join-Path $Root $BuildDir
$common = @('-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DSTRATA_BUILD_TESTS=OFF', '-Wno-dev')
$extra = if ($CmakeExtra) { $CmakeExtra -split ' ' | Where-Object { $_ } } else { @() }

function Reset-MovedCache($dir) {
    $cache = Join-Path $Root "$dir\CMakeCache.txt"
    if (-not (Test-Path $cache)) { return }
    $line = Select-String -Path $cache -Pattern '^CMAKE_CACHEFILE_DIR:INTERNAL=(.*)$' | Select-Object -First 1
    if (-not $line) { return }
    $was = $line.Matches[0].Groups[1].Value -replace '/', '\'
    $now = (Join-Path $Root $dir) -replace '/', '\'
    if ($was.TrimEnd('\') -ne $now.TrimEnd('\')) {
        Write-Host "make.ps1: $dir was configured at $was; configuring it again here"
        Remove-Item $cache -Force
        Remove-Item (Join-Path $Root "$dir\CMakeFiles") -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Configure {
    if (-not (Test-Path 'third_party\llama.cpp\ggml\CMakeLists.txt')) { Fail "third_party/llama.cpp is empty: run 'git submodule update --init' first" }
    Reset-MovedCache $BuildDir
    $have = @(& $Nvcc --list-gpu-arch 2>$null | ForEach-Object { $_ -replace 'compute_', '' })
    $want = $CudaArchs -split ';' | Where-Object { $_ }
    if ($have.Count) {
        $dropped = @($want | Where-Object { $have -notcontains ($_ -split '-')[0] })
        if ($dropped.Count) { Write-Host "make.ps1: nvcc cannot compile CUDA arch(s) $($dropped -join ' '); building without them" }
        $want = @($want | Where-Object { $have -contains ($_ -split '-')[0] })
    }
    $archs = $want -join ';'
    $sm60 = @($want | Where-Object { [int](($_ -split '-')[0]) -lt 75 }).Count -gt 0
    $argv = @('-S', '.', '-B', $BuildDir) + $common + @(
        '-DSTRATA_ENABLE_CUDA=ON', '-DSTRATA_NATIVE_EXPERTS=ON', '-DSTRATA_MMQ_KQUANTS=ON', '-DSTRATA_Q6K_EXPERTS=ON', '-DSTRATA_BUILD_DSV41=ON',
        "-DCMAKE_CUDA_ARCHITECTURES=$archs", "-DCMAKE_CUDA_COMPILER=$($Nvcc -replace '\\','/')",
        # Shared CUDA runtime avoids duplicate-symbol LNK1169 with MSVC + CUDA 12.x beside CUDA::cudart.
        '-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared',
        '-DCMAKE_C_COMPILER=cl', '-DCMAKE_CXX_COMPILER=cl',
        "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$($abs -replace '\\','/')/bin",
        "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$($abs -replace '\\','/')/bin")
    if ($sm60) { $argv += '-DSTRATA_EXPERIMENTAL_SM60=ON' }
    if ($Portable) { $argv += '-DSTRATA_PORTABLE=ON' }
    Run cmake ($argv + $extra)
}

function Copy-CudaDlls {
    $bin = Join-Path (Split-Path -Parent $Nvcc) ''
    foreach ($p in @('cudart64_*.dll', 'cublas64_*.dll', 'cublasLt64_*.dll')) {
        Get-ChildItem $bin -Filter $p | ForEach-Object { Copy-Item $_.FullName (Join-Path $abs 'bin') -Force }
    }
}

switch ($Target) {
    'configure' { Configure }
    'build' {
        Configure
        Run cmake (@('--build', $BuildDir, '-j', "$Jobs", '--target') + $Targets)
        Copy-CudaDlls
        Write-Host 'built:'
        foreach ($f in @('strata.exe', 'strata-poly.exe', 'strata-dsv41.exe', 'strata_kq.dll', 'unbiased-strata.exe')) { Write-Host "  $BuildDir\bin\$f" }
    }
    'frontend' {
        Reset-MovedCache "$BuildDir-frontend"
        Run cmake (@('-S', '.', '-B', "$BuildDir-frontend") + $common + @('-DSTRATA_ENABLE_CUDA=OFF',
            "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$($abs -replace '\\','/')-frontend/bin", '-DCMAKE_C_COMPILER=cl', '-DCMAKE_CXX_COMPILER=cl') + $extra)
        Run cmake @('--build', "$BuildDir-frontend", '-j', "$Jobs", '--target', 'unbiased-strata')
    }
    'test' {
        Reset-MovedCache "$BuildDir-frontend"
        Run cmake (@('-S', '.', '-B', "$BuildDir-frontend") + $common + @('-DSTRATA_ENABLE_CUDA=OFF',
            "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$($abs -replace '\\','/')-frontend/bin", '-DCMAKE_C_COMPILER=cl', '-DCMAKE_CXX_COMPILER=cl') + $extra)
        Run cmake @('--build', "$BuildDir-frontend", '-j', "$Jobs", '--target', 'unbiased-strata', 'engine_test', 'hy4_sampling_test', 'literals_test', 'picture_cache_test')
        Run "$abs-frontend\bin\engine_test.exe" @('frontend\tests\fake-engine.py')
        Run "$abs-frontend\bin\hy4_sampling_test.exe" @()
        Run "$abs-frontend\bin\literals_test.exe" @()
        Run "$abs-frontend\bin\picture_cache_test.exe" @()
        $py = Get-Command python -ErrorAction SilentlyContinue
        if (-not $py) { $py = Get-Command python3 -ErrorAction SilentlyContinue }
        if (-not $py) { Fail 'python not found on PATH; install Python 3 to run frontend/tests/e2e.py' }
        Run $py.Source @('frontend\tests\e2e.py', "$abs-frontend\bin\unbiased-strata.exe")
    }
}
