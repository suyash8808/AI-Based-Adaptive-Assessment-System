# Windows PowerShell script to compile and benchmark irt.c (Appendix A)
# Requires MinGW-w64 / MSYS2 GCC on PATH
param(
    [int]$N = 200000,
    [int]$Runs = 3
)

Write-Host "Compiling irt.c with OpenMP..." -ForegroundColor Cyan
gcc -O2 -fopenmp irt.c -o irt.exe -lm
if ($LASTEXITCODE -ne 0) {
    Write-Error "Compilation failed. Ensure GCC with OpenMP support (e.g., MSYS2 MinGW64) is installed."
    exit 1
}

$ThreadsList = @(1, 2, 4, 8, 16)
$Results = @()
$T1Total = $null

foreach ($T in $ThreadsList) {
    $ing = 0.0; $est = 0.0; $red = 0.0; $pre = 0.0; $tot = 0.0
    for ($r = 1; $r -le $Runs; $r++) {
        $out = & .\irt.exe $N $T
        $line = $out[-1]
        if ($line -match 'ingest=([0-9.]+)\s+estimate=([0-9.]+)\s+reduce=([0-9.]+)\s+prefix=([0-9.]+)\s+total=([0-9.]+)') {
            $ing += [double]$Matches[1]
            $est += [double]$Matches[2]
            $red += [double]$Matches[3]
            $pre += [double]$Matches[4]
            $tot += [double]$Matches[5]
        }
    }
    $ing /= $Runs; $est /= $Runs; $red /= $Runs; $pre /= $Runs; $tot /= $Runs
    if ($null -eq $T1Total) { $T1Total = $tot }

    $speedup = $T1Total / $tot
    $eff = ($speedup / $T) * 100.0
    $thru = ($N / $tot) / 1000.0

    $Results += [PSCustomObject]@{
        threads                 = $T
        ingest_s                = [math]::Round($ing, 4)
        estimate_s              = [math]::Round($est, 4)
        reduce_s                = [math]::Round($red, 4)
        prefix_s                = [math]::Round($pre, 4)
        total_s                 = [math]::Round($tot, 4)
        speedup                 = [math]::Round($speedup, 2)
        efficiency_pct          = [math]::Round($eff, 1)
        throughput_k_learners_s = [math]::Round($thru, 1)
    }
}

$Results | Format-Table -AutoSize
$Results | Export-Csv -Path "benchmark_results.csv" -NoTypeInformation
Write-Host "Saved benchmark results to benchmark_results.csv" -ForegroundColor Green
