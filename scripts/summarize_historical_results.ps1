[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$dataRoot = Join-Path $repoRoot 'data\historical-benchmarks'
$artifactRoot = Join-Path $repoRoot 'artifacts\historical-benchmarks'

$expectedFiles = @(
    '3060/thinking10k_gpu_tetwild_1216_3060 (2).csv',
    '3060/tk_gpu_obj_dec_1216_3060 (2).csv',
    '4070/0111_comparison_dec.csv',
    '4070/cmp_tetwild_0111_4070_new.csv',
    '4070/thinking10k_gpu_dec_0111_mixed_4070.csv',
    '4070/thinking10k_gpu_tetwild_0111_4070.csv',
    '5090/thinking10k_gpu_tetwild_1216_5090 (3).csv',
    '5090/tk_gpu_obj_dec_1216_5090 (3).csv',
    'cpu/tk_cpu_obj_dec_new.csv',
    'cpu/tk_cpu_tetwild_1213.csv'
)

if (-not (Test-Path -LiteralPath $dataRoot -PathType Container)) {
    throw "Historical benchmark directory is missing: $dataRoot"
}

$inventory = foreach ($relativePath in $expectedFiles) {
    $nativeRelativePath = $relativePath.Replace('/', [System.IO.Path]::DirectorySeparatorChar)
    $path = Join-Path $dataRoot $nativeRelativePath
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Required historical record is missing: $relativePath"
    }

    $records = @(Import-Csv -LiteralPath $path)
    if ($records.Count -eq 0) {
        throw "Historical record has no data rows: $relativePath"
    }

    [PSCustomObject]@{
        File    = $relativePath
        Rows    = $records.Count
        Bytes   = (Get-Item -LiteralPath $path).Length
        Columns = (($records[0].PSObject.Properties.Name) -join ', ')
    }
}

function Get-RequiredRecord {
    param(
        [Parameter(Mandatory = $true)][string]$RelativePath,
        [Parameter(Mandatory = $true)][string]$ModelName
    )

    $path = Join-Path $dataRoot $RelativePath.Replace('/', [System.IO.Path]::DirectorySeparatorChar)
    $record = Import-Csv -LiteralPath $path | Where-Object { $_.ModelName -eq $ModelName } | Select-Object -First 1
    if ($null -eq $record) {
        throw "Model $ModelName was not found in $RelativePath"
    }
    return $record
}

function Convert-RecordFieldsToMarkdown {
    param(
        [Parameter(Mandatory = $true)][object]$Record,
        [Parameter(Mandatory = $true)][string[]]$Fields
    )

    $lines = foreach ($field in $Fields) {
        if ($Record.PSObject.Properties.Name -contains $field) {
            "| $field | $($Record.$field) |"
        }
    }
    return ($lines -join [Environment]::NewLine)
}

$figure9Record = Get-RequiredRecord -RelativePath '4070/0111_comparison_dec.csv' -ModelName '97674'
$figure10Record = Get-RequiredRecord -RelativePath '5090/thinking10k_gpu_tetwild_1216_5090 (3).csv' -ModelName '1087144'

$inventoryMarkdown = ($inventory | ForEach-Object {
    "| ``$($_.File)`` | $($_.Rows) | $($_.Bytes) |"
}) -join [Environment]::NewLine

$figure9Markdown = Convert-RecordFieldsToMarkdown -Record $figure9Record -Fields @(
    'ModelName', 'outOfMemory', 'NormDiff', 'Speedup', 'MainLoopTime_ms_cpu',
    'MainLoopTime_ms_gpu', 'Final_Lower_HD_gpu', 'Final_Upper_HD_gpu'
)

$figure10Markdown = Convert-RecordFieldsToMarkdown -Record $figure10Record -Fields @(
    'ModelName', 'Platform', 'TotalRuntime_ms', 'MainLoopTime_ms', 'Final_Lower_HD',
    'Final_Upper_HD', 'NormDiff', 'outOfMemory'
)

New-Item -ItemType Directory -Force -Path $artifactRoot | Out-Null
$reportPath = Join-Path $artifactRoot 'summary.md'
$generatedAt = Get-Date -Format 'yyyy-MM-dd HH:mm:ss K'

$report = @"
# Historical Benchmark Data Summary

Generated: $generatedAt

This report was generated from checked-in historical CSV files.  It did not build or run the CUDA solver.

## Inventory

| File | Rows | Bytes |
| --- | ---: | ---: |
$inventoryMarkdown

## Representative archived records

### Model 97674

Source: ``data/historical-benchmarks/4070/0111_comparison_dec.csv``

| Field | Value |
| --- | --- |
$figure9Markdown

### Model 1087144

Source: ``data/historical-benchmarks/5090/thinking10k_gpu_tetwild_1216_5090 (3).csv``

| Field | Value |
| --- | --- |
$figure10Markdown

## Scope reminder

The archived CSVs do not include every original input OBJ pair and may not match every number from a later paper revision.  They must not be presented as an automatic, exact final-paper reproduction without reconciling input assets, configuration, hardware, and aggregation rules.
"@

Set-Content -LiteralPath $reportPath -Value $report -Encoding utf8
Write-Output "Validated $($inventory.Count) historical CSV files."
Write-Output "Wrote $reportPath"
