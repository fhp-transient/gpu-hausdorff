$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Get-Sha256Hex {
    param([Parameter(Mandatory = $true)][string]$Path)

    $hasher = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($Path)
    try {
        return (($hasher.ComputeHash($stream) | ForEach-Object { $_.ToString('x2') }) -join '').ToUpperInvariant()
    }
    finally {
        $stream.Dispose()
        $hasher.Dispose()
    }
}

function Assert-ExpectedHash {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$ExpectedHash
    )

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Required representative input is missing: $Path"
    }
    $actualHash = Get-Sha256Hex -Path $Path
    if (-not $actualHash.Equals($ExpectedHash, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Checksum mismatch for $Path. Expected $ExpectedHash, got $actualHash."
    }
    return $actualHash
}

$repositoryRoot = Split-Path -Parent $PSScriptRoot
$referencePath = Join-Path $repositoryRoot 'data\representative-inputs\decimation-97674\reference.json'
$reference = Get-Content -LiteralPath $referencePath -Raw | ConvertFrom-Json
$sourcePath = Join-Path $repositoryRoot $reference.source_mesh
$targetPath = Join-Path $repositoryRoot $reference.target_mesh

$sourceHash = Assert-ExpectedHash -Path $sourcePath -ExpectedHash $reference.source_sha256
$targetHash = Assert-ExpectedHash -Path $targetPath -ExpectedHash $reference.target_sha256

$buildDirectory = Join-Path $repositoryRoot 'build'
& cmake -S $repositoryRoot -B $buildDirectory
if ($LASTEXITCODE -ne 0) {
    throw "CMake configuration failed with exit code $LASTEXITCODE."
}
& cmake --build $buildDirectory --config Release
if ($LASTEXITCODE -ne 0) {
    throw "Release build failed with exit code $LASTEXITCODE."
}

$executable = @(
    (Join-Path $buildDirectory 'Release\gpu_certified_hausdorff.exe'),
    (Join-Path $buildDirectory 'gpu_certified_hausdorff.exe')
) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $executable) {
    throw "Could not find gpu_certified_hausdorff.exe under $buildDirectory after a successful build."
}

$culture = [System.Globalization.CultureInfo]::InvariantCulture
$queueFraction = [string]::Format($culture, '{0}', [double]$reference.queue_memory_fraction)
$tolerance = [string]::Format($culture, '{0}', [double]$reference.normalized_tolerance)
$runOutput = & $executable $sourcePath $targetPath $queueFraction $tolerance 2>&1
$solverExitCode = $LASTEXITCODE
$runText = $runOutput | Out-String
Write-Host $runText
if ($solverExitCode -ne 0) {
    throw "Solver exited with code $solverExitCode."
}

$match = [regex]::Match($runText, '(?s)---PERFORMANCE_DATA_START---\s*(\{.*?\})\s*---PERFORMANCE_DATA_END---')
if (-not $match.Success) {
    throw 'The solver did not emit a complete PERFORMANCE_DATA block.'
}
$performance = $match.Groups[1].Value | ConvertFrom-Json
if ([int]$performance.outOfMemory -ne 0) {
    throw 'Representative run reported outOfMemory != 0.'
}
if ([double]$performance.NormDiff -gt [double]$reference.normalized_tolerance) {
    throw "Representative run reported NormDiff=$($performance.NormDiff), above $($reference.normalized_tolerance)."
}
if ([double]$performance.Final_Lower_HD -gt [double]$performance.Final_Upper_HD) {
    throw "Representative run reported lower bound $($performance.Final_Lower_HD) above upper bound $($performance.Final_Upper_HD)."
}

$artifactDirectory = Join-Path $repositoryRoot 'artifacts\representative-case'
New-Item -ItemType Directory -Force -Path $artifactDirectory | Out-Null
$resultPath = Join-Path $artifactDirectory 'result.json'
$tablePath = Join-Path $artifactDirectory 'result.md'
$result = [ordered]@{
    case_name = $reference.case_name
    generated_utc = (Get-Date).ToUniversalTime().ToString('o')
    source_path = $reference.source_mesh
    target_path = $reference.target_mesh
    source_sha256 = $sourceHash
    target_sha256 = $targetHash
    queue_memory_fraction = [double]$reference.queue_memory_fraction
    normalized_tolerance = [double]$reference.normalized_tolerance
    performance = $performance
}
$result | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $resultPath -Encoding utf8

$table = @"
# Representative solver result

| Field | Value |
| --- | --- |
| Case | $($reference.case_name) |
| Source SHA-256 | $sourceHash |
| Target SHA-256 | $targetHash |
| Queue-memory fraction | $queueFraction |
| Normalized tolerance | $tolerance |
| Final lower HD | $($performance.Final_Lower_HD) |
| Final upper HD | $($performance.Final_Upper_HD) |
| Normalized gap | $($performance.NormDiff) |
| Out of memory | $($performance.outOfMemory) |
| Main-loop time (ms) | $($performance.MainLoopTime_ms) |
| Total time (ms) | $($performance.TotalRuntime_ms) |
"@
$table | Set-Content -LiteralPath $tablePath -Encoding utf8
Write-Host "Validated representative run and wrote $resultPath and $tablePath."
