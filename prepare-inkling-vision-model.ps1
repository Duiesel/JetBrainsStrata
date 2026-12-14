<#
.SYNOPSIS
    Download or pack an Inkling-2-Mini Vision shard (.strata) and write dist\Inkling-2-Mini-Vision-v2.strata.

.DESCRIPTION
    Zero-setup wrapper around tools/junie/package_inkling_vision_hf.py. Automatically handles
    Python and zstandard (via uv if available, else a local venv in build\prepare-venv), caches
    resumable downloads in build\hf-cache, verifies LFS SHA-256 digests and .strata Vision shard
    structure (header layout, zstd manifest, required model.visual.* tensors, section SHA-256s),
    and writes the prepared .strata + .strata.sha256 into dist\ (or a .zip + .zip.sha256 with --zip).

    Defaults to https://huggingface.co/strata-engine/Inkling-2-Mini-Strata at the pinned commit
    5623ceb47d7a01db827460ce1c23e7818a75661b (Inkling-2-Mini-Vision-v2.strata, 636.6 MB).
    Pass a Hugging Face safetensors repo (e.g. thinkingmachines/Inkling-2-Mini) or --local-dir
    to pack the 422 model.visual.* tensors directly from safetensors instead.

.EXAMPLE
    .\prepare-inkling-vision-model.ps1

.EXAMPLE
    .\prepare-inkling-vision-model.ps1 https://huggingface.co/thinkingmachines/Inkling-2-Mini

.EXAMPLE
    .\prepare-inkling-vision-model.ps1 --local-dir D:\models\Inkling-2-Mini --force

.EXAMPLE
    .\prepare-inkling-vision-model.ps1 --verify dist\Inkling-2-Mini-Vision-v2.strata
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RawArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = $PSScriptRoot
$pyScript = Join-Path $repoRoot 'tools\junie\package_inkling_vision_hf.py'
if (-not (Test-Path -LiteralPath $pyScript -PathType Leaf)) {
    throw "Packager script not found: $pyScript"
}

$defaultHf = 'https://huggingface.co/strata-engine/Inkling-2-Mini-Strata'

function Show-Usage {
    @"
Usage:
  .\prepare-inkling-vision-model.ps1 [HF_URL_OR_REPO] [options]
  .\prepare-inkling-vision-model.ps1 --hf <HF_URL_OR_REPO> [options]
  .\prepare-inkling-vision-model.ps1 --local-dir <DIR> [options]
  .\prepare-inkling-vision-model.ps1 --verify <STRATA_PATH>

Examples:
  .\prepare-inkling-vision-model.ps1
  .\prepare-inkling-vision-model.ps1 --dry-run
  .\prepare-inkling-vision-model.ps1 https://huggingface.co/thinkingmachines/Inkling-2-Mini
  .\prepare-inkling-vision-model.ps1 --local-dir D:\models\Inkling-2-Mini --layout 16k
  .\prepare-inkling-vision-model.ps1 --verify dist\Inkling-2-Mini-Vision-v2.strata
  .\prepare-inkling-vision-model.ps1 --zip --keep-work

Default source:
  $defaultHf (pinned commit 5623ceb47d7a01db827460ce1c23e7818a75661b, Inkling-2-Mini-Vision-v2.strata)

Output:
  dist\Inkling-2-Mini-Vision-v2.strata and dist\Inkling-2-Mini-Vision-v2.strata.sha256
  (downloads cached in build\hf-cache).
  Pass --zip for dist\<name>.zip + .sha256 (add --keep-work to keep the .strata beside it).
  Extra flags (--layout 16k|4k, --vision-file, --force, --dry-run, --out, --out-dir, --token, etc.) are forwarded.
"@ | Write-Host
}

$forward = [System.Collections.Generic.List[string]]::new()
$hasHf = $false
$hasLocalDir = $false
$hasVerify = $false
$hasOut = $false
$hasOutDir = $false
$hasCacheDir = $false

for ($i = 0; $i -lt $RawArgs.Count; $i++) {
    $arg = $RawArgs[$i]
    switch -Regex ($arg) {
        '^(-h|--help|-\?)$' {
            Show-Usage
            exit 0
        }
        '^(--hf|-hf|--model|-model)$' {
            if (($i + 1) -lt $RawArgs.Count -and $RawArgs[$i + 1] -match '^(--hf|-hf|--model|-model)$') {
                continue
            }
            if (($i + 1) -ge $RawArgs.Count) {
                throw "Missing value after $arg"
            }
            $forward.Add('--hf')
            $forward.Add($RawArgs[++$i])
            $hasHf = $true
        }
        '^(--local-dir|-localdir)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add('--local-dir')
            $forward.Add($RawArgs[++$i])
            $hasLocalDir = $true
        }
        '^(--verify|-verify)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add('--verify')
            $forward.Add($RawArgs[++$i])
            $hasVerify = $true
        }
        '^(--layout|-layout)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add('--layout')
            $forward.Add($RawArgs[++$i])
        }
        '^(--out|-out)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add('--out')
            $forward.Add($RawArgs[++$i])
            $hasOut = $true
        }
        '^(--out-dir|-outdir)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add('--out-dir')
            $forward.Add($RawArgs[++$i])
            $hasOutDir = $true
        }
        '^(--cache-dir|-cachedir)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add('--cache-dir')
            $forward.Add($RawArgs[++$i])
            $hasCacheDir = $true
        }
        '^(--revision|--name|--model-name|--vision-file|--config-file|--zip-root|--token)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add($arg)
            $forward.Add($RawArgs[++$i])
        }
        default {
            if (-not $hasHf -and -not $hasLocalDir -and -not $hasVerify -and -not $arg.StartsWith('-')) {
                $forward.Add('--hf')
                $forward.Add($arg)
                $hasHf = $true
            } else {
                $forward.Add($arg)
            }
        }
    }
}

if (-not $hasVerify) {
    if (-not $hasHf -and -not $hasLocalDir) {
        $forward.Add('--hf')
        $forward.Add($defaultHf)
    }
    if (-not $hasOut -and -not $hasOutDir) {
        $forward.Add('--out-dir')
        $forward.Add((Join-Path $repoRoot 'dist'))
    }
    if (-not $hasCacheDir -and -not $hasLocalDir) {
        $forward.Add('--cache-dir')
        $forward.Add((Join-Path $repoRoot 'build\hf-cache'))
    }
}

function Find-Uv {
    $cmd = Get-Command -Name 'uv' -ErrorAction SilentlyContinue
    if ($null -ne $cmd) { return $cmd.Source }
    $bundled = Join-Path $HOME '.local\share\junie-local\tools\uv.exe'
    if (Test-Path -LiteralPath $bundled -PathType Leaf) { return $bundled }
    return $null
}

function Find-Python {
    foreach ($candidate in @(
        @{ Exe = 'python'; Prefix = @() },
        @{ Exe = 'py'; Prefix = @('-3') },
        @{ Exe = 'python3'; Prefix = @() }
    )) {
        $cmd = Get-Command -Name $candidate.Exe -ErrorAction SilentlyContinue
        if ($null -eq $cmd) { continue }
        $prev = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            $null = & $cmd.Source @($candidate.Prefix) --version 2>$null
            if ($LASTEXITCODE -eq 0) {
                return @{ Exe = $cmd.Source; Prefix = $candidate.Prefix }
            }
        } finally {
            $ErrorActionPreference = $prev
        }
    }
    throw 'Python 3 or uv not found on PATH. Install Python 3.10+ or uv.'
}

$uv = Find-Uv
$argArray = $forward.ToArray()
$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    if ($null -ne $uv) {
        & $uv run --no-project --with zstandard python $pyScript @argArray
        $exitCode = $LASTEXITCODE
    } else {
        $py = Find-Python
        $null = & $py.Exe @($py.Prefix) -c 'import zstandard' 2>$null
        if ($LASTEXITCODE -eq 0) {
            & $py.Exe @($py.Prefix) $pyScript @argArray
            $exitCode = $LASTEXITCODE
        } else {
            $venvDir = Join-Path $repoRoot 'build\prepare-venv'
            $venvPy = Join-Path $venvDir 'Scripts\python.exe'
            if (-not (Test-Path -LiteralPath $venvPy -PathType Leaf)) {
                Write-Host "[prepare-inkling-vision-model] Creating helper venv in $venvDir (zstandard)..."
                & $py.Exe @($py.Prefix) -m venv $venvDir
                if ($LASTEXITCODE -ne 0) { throw "Failed to create venv in $venvDir" }
            }
            $null = & $venvPy -c 'import zstandard' 2>$null
            if ($LASTEXITCODE -ne 0) {
                & $venvPy -m pip install --quiet zstandard
                if ($LASTEXITCODE -ne 0) { throw 'Failed to install zstandard' }
            }
            & $venvPy $pyScript @argArray
            $exitCode = $LASTEXITCODE
        }
    }
} finally {
    $ErrorActionPreference = $prevEap
}
exit $exitCode
