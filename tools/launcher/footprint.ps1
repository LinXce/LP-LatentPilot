# Measure the shell and its WebView2 tree only, excluding Python and training workers.
param([Parameter(Mandatory=$true)][int]$WindowProcess)
$ErrorActionPreference = 'Stop'
$providers = Get-CimInstance Win32_Process -Property Name,ProcessId,ParentProcessId
$ids = @([uint32]$WindowProcess)
do {
    $count = $ids.Count
    $children = $providers | Where-Object {
        $_.ParentProcessId -in $ids -and $_.ProcessId -notin $ids
    }
    foreach ($child in $children) {
        if ($child.Name -in @('msedge.exe', 'chrome.exe', 'firefox.exe')) {
            throw 'Unexpected browser child'
        }
        if ($child.Name -eq 'msedgewebview2.exe') {
            $ids += $child.ProcessId
        }
    }
} while ($count -ne $ids.Count)

$cpu = @(Get-CimInstance Win32_PerfFormattedData_PerfProc_Process | Where-Object { $_.IDProcess -in $ids })
if ($cpu.Count -ne $ids.Count) { throw 'Window process list changed during measurement' }
$gpu = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | Where-Object {
    $_.Name -match '^pid_(\d+)_' -and [uint32]$Matches[1] -in $ids
})
function Get-SumMiB($rows, $property) {
    $total = ($rows | Measure-Object -Property $property -Sum).Sum
    return [math]::Round($total / 1MB, 2)
}
[pscustomobject]@{
    webview = $ids.Count - 1
    privateWorkingSetMiB = Get-SumMiB $cpu 'WorkingSetPrivate'
    dedicatedGPUMiB = Get-SumMiB $gpu 'DedicatedUsage'
    sharedGPUMiB = Get-SumMiB $gpu 'SharedUsage'
    gpuCounterRows = $gpu.Count
} | ConvertTo-Json -Compress
