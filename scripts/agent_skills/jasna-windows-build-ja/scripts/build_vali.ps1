# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

#Requires -Version 5.1
<#
.SYNOPSIS
  Build the VALI fork wheel as in Section 5.2 of docs/en/building_windows.md.
  A fallback for the guide's own Section 5.2 block: use it when vcvars64.bat
  is not where the block expects it, or when the block itself fails for a
  reason that is not a missing prerequisite (and report that as a deviation).
.DESCRIPTION
  Clones or updates <Workspace>\vali, checks out -Commit, and runs the guide's
  batch file (vcvars64, CL=/utf-8, CUDA_PATH, setup.py bdist_wheel) in cmd.
  Succeeds only when dist\python_vali-*.whl exists.

  When the checkout moves to another commit, _skbuild\ and the old wheels in
  dist\ are deleted (the guide requires the first; the second keeps
  --find-links from picking up a stale wheel with the same version).

  The Section 5.1 packages (cmake ninja scikit-build "setuptools<81") must be
  in the jasna venv already. Take -Commit from the guide; the default is the
  pin at 0.13.0+modi (the same commit as at 0.12.4+modi).
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Workspace,
    [string]$JasnaRoot,
    [Parameter(Mandatory = $true)][string]$Vcvars64,
    [Parameter(Mandatory = $true)][string]$CudaPath,
    [string]$Commit = 'fc39271',
    [string]$Repo = 'https://codeberg.org/Kruk2/vali.git',
    [switch]$Force
)

$ErrorActionPreference = 'Continue'

function Stop-Build {
    param([string]$Message)
    Write-Output "[FAIL] $Message"
    exit 1
}

function Invoke-Git {
    & git @args
    if ($LASTEXITCODE -ne 0) { Stop-Build "git $($args -join ' ') exited with $LASTEXITCODE" }
}

if (-not $JasnaRoot) { $JasnaRoot = Join-Path $Workspace 'jasna' }
$py = Join-Path $JasnaRoot '.venv\Scripts\python.exe'
$vali = Join-Path $Workspace 'vali'
$dist = Join-Path $vali 'dist'
$bat = Join-Path $Workspace '_build_vali.bat'
$log = Join-Path $Workspace '_build_vali.log'
$errLog = Join-Path $Workspace '_build_vali.err.log'

foreach ($p in @($Workspace, $JasnaRoot, $Vcvars64, $CudaPath)) {
    if ($p -match '[^\x20-\x7E]') { Stop-Build "non-ASCII path: $p" }
}
if (-not (Test-Path $py)) { Stop-Build "venv python not found: $py (Section 3)" }
if (-not (Test-Path $Vcvars64)) { Stop-Build "vcvars64.bat not found: $Vcvars64" }
if (-not (Test-Path $CudaPath)) { Stop-Build "CUDA Toolkit folder not found: $CudaPath" }

& $py -c "import skbuild, cmake, ninja, pkg_resources" 2>$null
if ($LASTEXITCODE -ne 0) {
    Stop-Build 'the build packages are missing from the venv. Run the Section 5.1 block of the guide (uv pip install --python .venv\Scripts\python.exe cmake ninja scikit-build "setuptools<81")'
}

# --- checkout ---------------------------------------------------------------
if (-not (Test-Path (Join-Path $vali '.git'))) {
    Invoke-Git clone $Repo $vali
}

$head = (& git -C $vali rev-parse HEAD 2>$null)
$target = (& git -C $vali rev-parse --verify --quiet "$Commit^{commit}" 2>$null)
if (-not $target) {
    Invoke-Git -C $vali fetch origin
    $target = (& git -C $vali rev-parse --verify --quiet "$Commit^{commit}" 2>$null)
    if (-not $target) { Stop-Build "commit $Commit not found in $Repo" }
}

$moved = $head -ne $target
if ($moved) {
    Write-Output "checkout: $head -> $target"
    Invoke-Git -C $vali checkout $target
    $skbuild = Join-Path $vali '_skbuild'
    if (Test-Path $skbuild) { Remove-Item -Recurse -Force $skbuild }
    Get-ChildItem -Path $dist -Filter 'python_vali-*.whl' -ErrorAction SilentlyContinue | Remove-Item -Force
}
Invoke-Git -C $vali submodule update --init --recursive

$existing = @(Get-ChildItem -Path $dist -Filter 'python_vali-*.whl' -ErrorAction SilentlyContinue)
if ($existing.Count -gt 0 -and -not $moved -and -not $Force) {
    Write-Output "[SKIP] already built at ${target}: $($existing[0].FullName) (use -Force to rebuild)"
    Write-Output "WHEEL=$($existing[0].FullName)"
    exit 0
}
if ($Force) {
    $existing | Remove-Item -Force
}

# --- build (the guide's batch file, run in cmd) --------------------------------
$lines = @(
    '@echo off',
    "call `"$Vcvars64`"",
    'if errorlevel 1 exit /b 1',
    'set "CL=/utf-8"',
    "set `"CUDA_PATH=$CudaPath`"",
    'set "PATH=%CUDA_PATH%\bin;%PATH%"',
    "cd /d `"$vali`"",
    "`"$py`" setup.py bdist_wheel",
    'exit /b %errorlevel%'
)
Set-Content -Path $bat -Value $lines -Encoding ASCII

Write-Output "building python_vali at $target; log: $log (several minutes, no output until it ends)"
$proc = Start-Process -FilePath $env:ComSpec -ArgumentList @('/d', '/c', "`"$bat`"") `
    -NoNewWindow -Wait -PassThru -RedirectStandardOutput $log -RedirectStandardError $errLog
if (Test-Path $errLog) {
    Add-Content -Path $log -Value '', '----- stderr -----'
    Get-Content $errLog | Add-Content -Path $log
    Remove-Item $errLog -Force
}

$wheel = Get-ChildItem -Path $dist -Filter 'python_vali-*.whl' -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1

if ($wheel) {
    Write-Output "[PASS] $($wheel.FullName)"
    Write-Output "WHEEL=$($wheel.FullName)"
    Write-Output 'Generator-probing errors early in the log (MSB8020, "Configuring incomplete") are expected.'
    exit 0
}

Write-Output "[FAIL] no wheel in $dist (cmd exit code $($proc.ExitCode)). Last 40 log lines:"
Get-Content $log -Tail 40
Write-Output ''
Write-Output 'Known causes (guide, Troubleshooting): pkg_resources missing -> setuptools<81; FTK1011 -> path too long; avcodec.h / FFMPEG_ROOT -> C:\Program Files\ffmpeg8 missing.'
exit 1
