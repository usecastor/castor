<#
.SYNOPSIS
    Hot-swap the release castor binary without restarting the MCP server.

.DESCRIPTION
    On Windows a running executable cannot be deleted or overwritten, so a
    plain `cargo build --release` fails to link while `castor.exe` is live.
    This script performs the dev dogfood swap:

      1. Removes a stale `target/release/castor.exe.prev` if it is unlocked
         (best effort; a locked .prev is simply skipped).
      2. Renames the locked `target/release/castor.exe` to
         `target/release/castor.exe.prev`. If even the rename fails (both
         files locked), falls back to a timestamped copy name
         `castor.exe.<epoch>.prev` so the build still gets a fresh target.
      3. Renames locked Cargo hardlink copies aside
         (`target\release\build\castor\*\out\castor.exe` and
         `target\release\deps\castor*.exe`) to `*.<epoch>.prev` when locked,
         so `rust-lld` never fails with permission denied on a hardlinked
         inode held by a live `castor.exe` process; unlocked `*.prev` files
         in those dirs are cleaned up.
      4. Runs `cargo build --release`, writing a fresh
         `target/release/castor.exe` live.

    Dispatched tasks run as in-process workers inside the MCP server, so
    the fresh binary is picked up on the next MCP server restart.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/dev_swap_binary.ps1
#>

[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

# Resolve repo root relative to this script so the swap works from any cwd.
$repoRoot = Split-Path -Parent $PSScriptRoot
$releaseDir = Join-Path $repoRoot 'target\release'
$bin = Join-Path $releaseDir 'castor.exe'
$prev = Join-Path $releaseDir 'castor.exe.prev'

if (-not (Test-Path $releaseDir)) {
    Write-Error "release dir not found: $releaseDir (run a release build first)"
    exit 1
}

function Test-FileLocked([string]$Path) {
    if (-not (Test-Path $Path)) { return $false }
    try {
        $fs = [System.IO.File]::Open(
            $Path,
            [System.IO.FileMode]::Open,
            [System.IO.FileAccess]::ReadWrite,
            [System.IO.FileShare]::None)
        $fs.close()
        return $false
    } catch {
        return $true
    }
}

function Get-CastorHardlinkDirs {
    $dirs = @()
    $depsDir = Join-Path $releaseDir 'deps'
    if (Test-Path $depsDir) { $dirs += $depsDir }
    $buildCastor = Join-Path $releaseDir 'build\castor'
    if (Test-Path $buildCastor) {
        Get-ChildItem -Path $buildCastor -Directory -ErrorAction SilentlyContinue |
            ForEach-Object {
                $outDir = Join-Path $_.FullName 'out'
                if (Test-Path $outDir) { $dirs += $outDir }
            }
    }
    return $dirs
}

function Clean-UnlockedPrevInDir([string]$Dir) {
    Get-ChildItem -Path (Join-Path $Dir '*.prev') -File -ErrorAction SilentlyContinue |
        ForEach-Object {
            if (Test-FileLocked $_.FullName) {
                Write-Host "[swap] $($_.FullName) is locked; leaving it in place"
            } else {
                Remove-Item $_.FullName -Force
                Write-Host "[swap] removed stale $($_.FullName)"
            }
        }
}

function Move-LockedHardlinkAside([string]$Path) {
    if (Test-FileLocked $Path) {
        $stamp = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        $leaf = [System.IO.Path]::GetFileName($Path)
        $aside = Join-Path (Split-Path -Parent $Path) "$leaf.$stamp.prev"
        try {
            Move-Item -Force $Path $aside
            Write-Host "[swap] locked hardlink $Path renamed aside to $(Split-Path -Leaf $aside)"
        } catch {
            Write-Host "[swap] hardlink rename failed ($($_.Exception.Message)); copying $Path to $(Split-Path -Leaf $aside) and unlinking the original"
            Copy-Item $Path $aside -Force
            try {
                [System.IO.File]::Delete($Path)
                Write-Host "[swap] copied $Path -> $(Split-Path -Leaf $aside) and unlinked the original"
            } catch {
                Write-Error "$Path is locked AND cannot be unlinked; stop the running instance and retry: $($_.Exception.Message)"
                exit 1
            }
        }
    }
}

# 1. Clean an unlocked stale .prev.
if (Test-Path $prev) {
    if (Test-FileLocked $prev) {
        Write-Host "[swap] $prev is locked; leaving it in place"
    } else {
        Remove-Item $prev -Force
        Write-Host "[swap] removed stale $prev"
    }
}

# 2. Move the live binary aside.
if (Test-Path $bin) {
    if (Test-FileLocked $bin) {
        Write-Host "[swap] $bin is locked (a running instance); renaming aside"
        try {
            Move-Item -Force $bin $prev
            Write-Host "[swap] renamed castor.exe -> castor.exe.prev"
        } catch {
            $stamp = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
            $fallback = Join-Path $releaseDir "castor.exe.$stamp.prev"
            Write-Host "[swap] .prev rename failed ($($_.Exception.Message)); using timestamped fallback $(Split-Path -Leaf $fallback)"
            # A locked source cannot be renamed; copy-then-unlink is the only
            # way to free the path so cargo can link a fresh castor.exe.
            Copy-Item $bin $fallback -Force
            try {
                [System.IO.File]::Delete($bin)
                Write-Host "[swap] copied castor.exe -> $(Split-Path -Leaf $fallback) and unlinked the original"
            } catch {
                Write-Error "castor.exe is locked AND cannot be unlinked; stop the running instance and retry: $($_.Exception.Message)"
                exit 1
            }
        }
    } else {
        Remove-Item $bin -Force
        Write-Host "[swap] removed unlocked $bin"
    }
} else {
    Write-Host "[swap] no existing $bin; building fresh"
}

# 3. Move locked Cargo hardlink copies aside (and clean unlocked *.prev).
$hardlinkDirs = Get-CastorHardlinkDirs
foreach ($dir in $hardlinkDirs) { Clean-UnlockedPrevInDir $dir }
$hardlinkCandidates = @()
foreach ($dir in $hardlinkDirs) {
    if ($dir -like '*\deps') {
        $hardlinkCandidates += Get-ChildItem -Path (Join-Path $dir 'castor*.exe') -File -ErrorAction SilentlyContinue
    } else {
        $hardlinkCandidates += Get-ChildItem -Path (Join-Path $dir 'castor.exe') -File -ErrorAction SilentlyContinue
    }
}
foreach ($candidate in $hardlinkCandidates) {
    # Only move locked copies aside; unlocked copies are left for cargo to
    # overwrite, and the `*.prev` cleanup above already ran.
    if (Test-FileLocked $candidate.FullName) { Move-LockedHardlinkAside $candidate.FullName }
}

# 4. Fresh release build.
Write-Host '[swap] cargo build --release ...'
Push-Location $repoRoot
try {
    cargo build --release
    if ($LASTEXITCODE -ne 0) {
        Write-Error "cargo build --release failed with exit code $LASTEXITCODE"
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}

if (Test-Path $bin) {
    $info = Get-Item $bin
    Write-Host ("[swap] fresh binary live: {0} ({1:u})" -f $info.FullName, $info.LastWriteTime)
} else {
    Write-Error "build reported success but $bin is missing"
    exit 1
}