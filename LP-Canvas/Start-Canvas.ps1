[CmdletBinding()]
param(
    [string]$Python,
    [string]$ServiceHome,
    [ValidateRange(1, 65535)][int]$Port = 7357,
    [switch]$NoOpen,
    [switch]$NoPicker
)
$ErrorActionPreference = 'Stop'
if (-not $PSBoundParameters.ContainsKey('Python')) {
    $Python = Join-Path $PSScriptRoot '..\LP-Trainer\.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath (Join-Path $PSScriptRoot '..\local\runtime\lp-runtime.json') -PathType Leaf) {
        $Python = Join-Path $PSScriptRoot '..\local\runtime\python.exe'
    }
}
if (($PSBoundParameters.ContainsKey('ServiceHome') -and [string]::IsNullOrWhiteSpace($ServiceHome)) -or
    [string]::IsNullOrWhiteSpace($Python)) {
    throw '请指定引擎解释器和独立的服务目录。'
}
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw '找不到 LP-Trainer 的 Python。请先安装服务依赖，或使用 -Python 指定其解释器。'
}
$executable = (Resolve-Path -LiteralPath $Python).Path
if (-not $PSBoundParameters.ContainsKey('ServiceHome')) {
    # Use the same installed workspace as the EXE, CLI and Agent, including standalone installs.
    # Windows PowerShell can read stdout under the OEM code page. Pass ASCII JSON for Unicode paths.
    $homeJson = & $executable -I -B -X utf8 -c 'import json; from lp_service.paths import default_home; print(json.dumps(str(default_home())))'
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($homeJson)) {
        throw '无法确定本机服务目录。请检查引擎环境或使用 -ServiceHome 指定独立目录。'
    }
    $ServiceHome = $homeJson | ConvertFrom-Json
}
$canvas = Join-Path $PSScriptRoot 'dist'
if (-not (Test-Path -LiteralPath (Join-Path $canvas 'index.html') -PathType Leaf)) {
    throw '缺少 dist 目录。请先构建前端，或使用完整的静态包。'
}
$directory = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ServiceHome)
if ($directory.Contains('"') -or $directory -eq [System.IO.Path]::GetPathRoot($directory)) {
    throw '请为本地服务选择单独的目录。'
}
$directory = $directory.TrimEnd('\')
# An existing LP service also answers /session. Never treat that reply as a
# successful launch or reuse someone else's queue when the port is occupied.
$probe = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port)
try {
    $probe.ExclusiveAddressUse = $true
    $probe.Start()
} catch {
    throw "本机端口 $Port 已占用或不可用。已有的服务和训练会继续运行。"
} finally {
    $probe.Stop()
}
$null = [System.IO.Directory]::CreateDirectory($directory)
$id = [System.Guid]::NewGuid().ToString('N')
$trace = Join-Path $directory "startup-$id.log"
$options = @('-I', '-B', '-X', 'utf8', '-m', 'lp_trainer', 'serve', '--port', "$Port",
    '--home', ('"{0}"' -f $directory), '--canvas', ('"{0}"' -f $canvas))
if (-not $NoOpen) { $options += '--open' }
if ($NoPicker) { $options += '--no-picker' }
$task = Start-Process -FilePath $executable -ArgumentList $options -WindowStyle Hidden -PassThru `
    -WorkingDirectory $directory -RedirectStandardOutput "$trace.out" -RedirectStandardError $trace
$url = "http://127.0.0.1:$Port/"
for ($i = 0; $i -lt 100; $i++) {
    Start-Sleep -Milliseconds 150
    if ($task.HasExited) {
        $message = (Get-Content -LiteralPath $trace, "$trace.out" -Encoding UTF8 -Tail 5 -ErrorAction SilentlyContinue) -join ' '
        throw "引擎启动失败。请检查端口、服务目录和依赖。$message"
    }
    try {
        $info = Invoke-RestMethod -Uri ($url + 'api/v1/session') -Headers @{'X-LP-Canvas'='1'} -TimeoutSec 1
        if ($info.api -eq 1 -and $info.token) {
            # The engine opens the browser only after its own listener starts.
            Write-Output "LP Canvas  $url"
            return
        }
    } catch {
        continue
    }
}
throw "尚未确认引擎已就绪。请查看 $trace 和 $trace.out"
