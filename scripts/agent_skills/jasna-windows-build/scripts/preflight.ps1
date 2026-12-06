#Requires -Version 5.1
<#
.SYNOPSIS
  Read-only check of the Section 1 prerequisites (step S1) of
  docs/en/building_windows.md.
.DESCRIPTION
  Changes nothing. Prints one [PASS]/[WARN]/[FAIL] line per check, then the
  resolved values (VCVARS64, CUDA_PATH, GNU_PATCH).
  Exit code 0 when there is no FAIL, 1 otherwise.

  The guide's code blocks write two locations literally (vcvars64.bat of the
  VS 2022 Build Tools in Section 5.2, patch.exe of Git for Windows in
  Section 5.4) and read the CUDA Toolkit folder from the environment variable
  CUDA_PATH. A [WARN] here says where this machine differs, so the line of the
  block that has to change is known before the block runs.

  Defaults mirror the guide at 0.13.0+modi; when the guide says otherwise,
  pass the guide's value.
#>
[CmdletBinding()]
param(
    [string]$Workspace = 'C:\jasna-dev',
    [string]$FfmpegRoot = 'C:\Program Files\ffmpeg8',
    [int]$MinDriver = 610,
    [int]$FfmpegMajor = 8,
    [int]$CudaMajor = 13,
    [int]$MinFreeGB = 30,
    [string]$GuideVcvars64 = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat',
    [string]$GuidePatch = 'C:\Program Files\Git\usr\bin\patch.exe'
)

$ErrorActionPreference = 'Continue'
$script:Fails = 0
$script:Warns = 0
$facts = [ordered]@{}

function Report {
    param([string]$Status, [string]$Name, [string]$Detail)
    if ($Status -eq 'FAIL') { $script:Fails++ }
    if ($Status -eq 'WARN') { $script:Warns++ }
    Write-Output ('{0,-6} {1,-18} {2}' -f "[$Status]", $Name, $Detail)
}

function Find-Tool {
    param([string]$Name)
    $cmd = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return $cmd.Source }
    return $null
}

# --- OS -----------------------------------------------------------------
if ([Environment]::Is64BitOperatingSystem) {
    Report 'PASS' 'os' ([Environment]::OSVersion.VersionString)
} else {
    Report 'FAIL' 'os' '64-bit Windows is required'
}

# --- PowerShell 7 (the guide's code blocks are written for it) -----------------
$pwsh = Find-Tool 'pwsh'
if ($pwsh) {
    Report 'PASS' 'powershell 7' $pwsh
} else {
    Report 'WARN' 'powershell 7' 'pwsh not on PATH; the guide is written for PowerShell 7 (winget install --id Microsoft.PowerShell -e --source winget). Windows PowerShell 5.1 misreads UTF-8 script files without a BOM, so under 5.1 take the code blocks from docs/en (ASCII only)'
}

# --- workspace path -------------------------------------------------------
if ($Workspace -match '[^\x20-\x7E]') {
    Report 'FAIL' 'workspace' "$Workspace contains non-ASCII characters (Jasna refuses to start from such a path)"
} elseif ($Workspace.Length -gt 40) {
    Report 'WARN' 'workspace' "$Workspace is $($Workspace.Length) chars; deep paths fail the VALI build with FTK1011. Prefer something like C:\jasna-dev"
} else {
    Report 'PASS' 'workspace' $Workspace
}

$driveName = $Workspace.Substring(0, 1)
$drive = Get-PSDrive -Name $driveName -ErrorAction SilentlyContinue
if ($drive -and $null -ne $drive.Free) {
    $freeGB = [math]::Round($drive.Free / 1GB, 1)
    if ($freeGB -lt $MinFreeGB) {
        Report 'WARN' 'disk' "$freeGB GB free on ${driveName}: (rough guide: $MinFreeGB GB for the venv, the build and engine caches)"
    } else {
        Report 'PASS' 'disk' "$freeGB GB free on ${driveName}:"
    }
} else {
    Report 'WARN' 'disk' "drive ${driveName}: not found"
}

# --- git, GNU patch, uv -----------------------------------------------------
$git = Find-Tool 'git'
if ($git) {
    Report 'PASS' 'git' $git
    $gitRoot = Split-Path (Split-Path $git -Parent) -Parent
    $patchCandidates = @(
        (Join-Path $gitRoot 'usr\bin\patch.exe'),
        'C:\Program Files\Git\usr\bin\patch.exe'
    )
    $gnuPatch = $patchCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($gnuPatch) {
        if ($gnuPatch -eq $GuidePatch) {
            Report 'PASS' 'gnu patch' $gnuPatch
        } else {
            Report 'WARN' 'gnu patch' "$gnuPatch (the Section 5.4 block writes $GuidePatch; use this path in that line)"
        }
        $facts['GNU_PATCH'] = $gnuPatch
    } else {
        Report 'FAIL' 'gnu patch' 'usr\bin\patch.exe of Git for Windows not found (needed for the mmengine patch, Section 5.4)'
    }
} else {
    Report 'FAIL' 'git' 'not on PATH (winget install --id Git.Git -e --source winget)'
    Report 'FAIL' 'gnu patch' 'ships with Git for Windows'
}

$uv = Find-Tool 'uv'
if ($uv) {
    Report 'PASS' 'uv' ((& $uv --version 2>$null | Select-Object -First 1))
} else {
    Report 'FAIL' 'uv' 'not on PATH (winget install --id astral-sh.uv -e --source winget)'
}

# --- NVIDIA driver ------------------------------------------------------------
$smi = Find-Tool 'nvidia-smi'
if ($smi) {
    $rows = @(& $smi --query-gpu=name,driver_version --format=csv,noheader 2>$null)
    if ($rows.Count -gt 0 -and $rows[0] -match '^(?<name>.+),\s*(?<ver>\d+)\.(\d+)') {
        $major = [int]$Matches['ver']
        $line = ($rows -join ' | ')
        if ($major -ge $MinDriver) {
            Report 'PASS' 'nvidia driver' $line
        } else {
            Report 'FAIL' 'nvidia driver' "$line (the startup check requires $MinDriver or newer)"
        }
    } else {
        Report 'FAIL' 'nvidia driver' 'nvidia-smi returned no GPU'
    }
} else {
    Report 'FAIL' 'nvidia driver' 'nvidia-smi not found (install the NVIDIA driver)'
}

# --- ffmpeg / ffprobe on PATH -------------------------------------------------
foreach ($tool in 'ffmpeg', 'ffprobe') {
    $path = Find-Tool $tool
    if (-not $path) {
        Report 'FAIL' $tool "not on PATH (add the bin\ of an FFmpeg $FfmpegMajor shared build, Section 1.1)"
        continue
    }
    $first = (& $path -version 2>$null | Select-Object -First 1)
    if ($first -match 'version\s+n?(\d+)') {
        if ([int]$Matches[1] -eq $FfmpegMajor) {
            Report 'PASS' $tool "$first [$path]"
        } else {
            Report 'FAIL' $tool "major $($Matches[1]), need $FfmpegMajor [$path]"
        }
    } else {
        Report 'WARN' $tool "could not read a major version from: $first [$path]"
    }
}

# --- FFmpeg shared build for the VALI build -----------------------------------
$missing = @('include', 'lib', 'bin') | Where-Object { -not (Test-Path (Join-Path $FfmpegRoot $_)) }
if ($missing.Count -eq 0) {
    $hasHeader = Test-Path (Join-Path $FfmpegRoot 'include\libavcodec\avcodec.h')
    if ($hasHeader) {
        Report 'PASS' 'ffmpeg root' $FfmpegRoot
    } else {
        Report 'FAIL' 'ffmpeg root' "$FfmpegRoot has no include\libavcodec\avcodec.h (not a shared/dev build?)"
    }
} else {
    Report 'FAIL' 'ffmpeg root' "$FfmpegRoot is missing: $($missing -join ', '). vali's CMake hardcodes this path; copy a shared build there or create a junction from an elevated shell (Section 1.1)"
}

# --- MSVC ---------------------------------------------------------------------
$vcvars = $null
$vcNote = ''
$pf86 = ${env:ProgramFiles(x86)}
if ($pf86) {
    $vswhere = Join-Path $pf86 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path $vswhere) {
        $common = @('-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath')
        $inst = & $vswhere -version '[17.0,18.0)' @common 2>$null | Select-Object -First 1
        if (-not $inst) {
            $inst = & $vswhere @common 2>$null | Select-Object -First 1
            if ($inst) { $vcNote = ' (not VS 2022; the guide is verified with 2022)' }
        }
        if ($inst) {
            $candidate = Join-Path $inst 'VC\Auxiliary\Build\vcvars64.bat'
            if (Test-Path $candidate) { $vcvars = $candidate }
        }
    }
    if (-not $vcvars) {
        $candidate = Join-Path $pf86 'Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
        if (Test-Path $candidate) { $vcvars = $candidate; $vcNote = '' }
    }
}
if ($vcvars) {
    $status = 'PASS'
    if ($vcNote) { $status = 'WARN' }
    if ($vcvars -ne $GuideVcvars64) {
        $status = 'WARN'
        $vcNote = "$vcNote (the Section 5.2 block writes the Build Tools 2022 path; use this path in its call line, or build with build_vali.ps1 -Vcvars64)"
    }
    Report $status 'msvc' "$vcvars$vcNote"
    $facts['VCVARS64'] = $vcvars
} else {
    Report 'FAIL' 'msvc' 'vcvars64.bat not found (VS Build Tools 2022 with the C++ workload, Section 1.1)'
}

# --- CUDA Toolkit -------------------------------------------------------------
$cudaBase = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'
$cudaDirs = @(Get-ChildItem -Path $cudaBase -Directory -Filter "v$CudaMajor.*" -ErrorAction SilentlyContinue |
    Sort-Object -Property @{ Expression = { [version]($_.Name.TrimStart('v')) } } -Descending)
if ($cudaDirs.Count -gt 0) {
    $cuda = $cudaDirs[0].FullName
    $facts['CUDA_PATH'] = $cuda
    if (Test-Path (Join-Path $cuda 'bin\nvcc.exe')) {
        Report 'PASS' 'cuda toolkit' $cuda
    } else {
        Report 'WARN' 'cuda toolkit' "$cuda found but bin\nvcc.exe is missing (the guide puts %CUDA_PATH%\bin on PATH for nvcc)"
    }
    if (-not $env:CUDA_PATH) {
        Report 'WARN' 'CUDA_PATH env' ('not set in this process; the Section 5.2 block reads it. Start a new shell after the CUDA install, or write {0} into the CudaPath line of the block' -f $cuda)
    } elseif ($env:CUDA_PATH.TrimEnd('\') -ne $cuda) {
        Report 'WARN' 'CUDA_PATH env' ('is {0}, not {1}; the Section 5.2 block builds against whatever CUDA_PATH names' -f $env:CUDA_PATH, $cuda)
    } else {
        Report 'PASS' 'CUDA_PATH env' $env:CUDA_PATH
    }
} else {
    Report 'FAIL' 'cuda toolkit' "no v$CudaMajor.x folder under $cudaBase (install CUDA Toolkit $CudaMajor.x with NVIDIA's installer)"
}

# --- summary --------------------------------------------------------------------
Write-Output ''
foreach ($key in $facts.Keys) { Write-Output "$key=$($facts[$key])" }
Write-Output "RESULT: $script:Fails fail, $script:Warns warn"
if ($script:Fails -gt 0) { exit 1 }
exit 0
