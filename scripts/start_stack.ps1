<#
.SYNOPSIS
    Starts the Atenxion Bank demo stack: Chroma (Docker) + adk web.

.DESCRIPTION
    1. Starts Docker Desktop if the daemon is not running.
    2. Starts (or creates) the chroma-atenxion container and waits for heartbeat.
    3. Runs adk web in THIS terminal so you see the logs.

.EXAMPLE
    .\scripts\start_stack.ps1

.EXAMPLE
    .\scripts\start_stack.ps1 -Port 8001
#>
param(
    [int]$Port = 8000,
    [string]$ChromaContainer = 'chroma-atenxion',
    [int]$ChromaPort = 8010
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$env:PYTHONUTF8 = '1'

# ---------- 1. Docker daemon ----------
$chan = Get-Command docker -ErrorAction SilentlyContinue
if (-not $chan) {
    Write-Warning 'Docker CLI not found. The agent will use VECTOR_BACKEND from .env.'
} else {
    $daemonUp = $false
    try { docker info *> $null; $daemonUp = $true } catch { $daemonUp = $false }

    if (-not $daemonUp) {
        $desktop = 'C:\Program Files\Docker\Docker\Docker Desktop.exe'
        if (Test-Path $desktop) {
            Write-Host 'Starting Docker Desktop...'
            Start-Process $desktop | Out-Null
            for ($i = 0; $i -lt 60; $i++) {
                Start-Sleep -Seconds 2
                try { docker info *> $null; $daemonUp = $true; break } catch { }
            }
        }
    }

    if (-not $daemonUp) {
        Write-Warning 'Docker daemon not reachable - the agent will fail to reach Chroma.'
    } else {
        # ---------- 2. Chroma container ----------
        $running = @(docker ps --filter "name=$ChromaContainer" --format '{{.Names}}')
        if ($running -contains $ChromaContainer) {
            Write-Host "Chroma already running ($ChromaContainer)."
        } else {
            $existing = @(docker ps -a --filter "name=$ChromaContainer" --format '{{.Names}}')
            if ($existing -contains $ChromaContainer) {
                Write-Host "Starting existing container $ChromaContainer..."
                docker start $ChromaContainer | Out-Null
            } else {
                Write-Host 'Creating Chroma container via docker compose...'
                docker compose up -d chroma | Out-Null
            }
        }

        $ok = $false
        for ($i = 0; $i -lt 30; $i++) {
            try {
                Invoke-RestMethod "http://127.0.0.1:$ChromaPort/api/v2/heartbeat" -TimeoutSec 3 *> $null
                $ok = $true
                break
            } catch { Start-Sleep -Seconds 2 }
        }
        if ($ok) { Write-Host "Chroma heartbeat OK on port $ChromaPort." }
        else { Write-Warning "Chroma did not answer on port $ChromaPort." }
    }
}

# ---------- 3. adk web ----------
$busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($busy) {
    Write-Error ("Port $Port is already in use (PID " + $busy[0].OwningProcess + '). Stop it or pass -Port <other>.')
    return
}

Write-Host ""
Write-Host "Starting adk web on http://127.0.0.1:$Port  (Ctrl+C to stop)"
Write-Host "Pick the 'bank_agent' app in the UI."
Write-Host ""

& (Join-Path $ProjectRoot '.venv\Scripts\adk.exe') web --port $Port
