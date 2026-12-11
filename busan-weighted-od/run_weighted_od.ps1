param(
    [Parameter(Mandatory)][string] $Output,
    [ValidateRange(1, 256)][int] $Threads = 8
)

$ErrorActionPreference = 'Stop'
Add-Type -Path (Join-Path $PSScriptRoot 'busan_od_engine.cs') -CompilerOptions '/optimize'
[BusanOdEngine]::Run(
    (Join-Path $Output 'graph.tsv'),
    (Join-Path $Output 'weighted.tsv'),
    (Join-Path $Output 'weighted_engine_edges.csv'),
    (Join-Path $Output 'weighted_engine_od.csv'),
    $Threads
)
