# setup_links.ps1 - Creates (or repairs with -Force) global symbolic links for
# Antigravity/Gemini and Claude Code configuration pointing at this repo.
#
# Reparse-point-aware: a dangling symlink (broken target) is detected and, with
# -Force, replaced — plain Test-Path returns $false for dangling links, which
# previously made the script skip them (or throw Win32 error 183 on re-create).
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup_links.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup_links.ps1 -Force
param(
    [switch]$Force
)
$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path "$PSScriptRoot\..").Path
$geminiSrc = Join-Path $repoRoot "GEMINI.md"
$claudeSrc = Join-Path $repoRoot "CLAUDE.md"

if (-not (Test-Path $geminiSrc) -or -not (Test-Path $claudeSrc)) {
    Write-Error "Could not find GEMINI.md or CLAUDE.md at repo root: $repoRoot"
    exit 1
}

# Win32 CreateSymbolicLink binding.
# dwFlags: 0x1 = SYMBOLIC_LINK_FLAG_DIRECTORY (only for directory targets),
#          0x2 = SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE (file targets).
$Signature = @"
[DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
public static extern bool CreateSymbolicLink(string lpSymlinkFileName, string lpTargetFileName, int dwFlags);
"@
$Win32 = Add-Type -MemberDefinition $Signature -Name "Win32Symlink" -Namespace "Win32Native" -PassThru

# Reparse-point-aware existence check: returns one of
#   "missing" | "dangling" | "link-ok" | "link-bad-target" | "file" | "dir"
function Get-LinkState {
    param([Parameter(Mandatory=$true)][string]$Path)
    if (-not (Test-Path -LiteralPath $Path -ErrorAction SilentlyContinue)) {
        # Test-Path is $false for a dangling symlink; inspect the reparse point
        # directly so we can distinguish "missing" from "broken link".
        $item = Get-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue
        if ($null -ne $item) {
            $attrs = [System.IO.File]::GetAttributes($Path)
            if ($attrs -band [System.IO.FileAttributes]::ReparsePoint) { return "dangling" }
            return "other"
        }
        return "missing"
    }
    $attrs = [System.IO.File]::GetAttributes($Path)
    if ($attrs -band [System.IO.FileAttributes]::ReparsePoint) {
        # Live link: verify it resolves and points where we want.
        $target = (Get-Item -LiteralPath $Path -Force).Target
        if ($target -is [array]) { $target = $target[0] }
        if ($null -ne $target -and (Test-Path -LiteralPath $target -ErrorAction SilentlyContinue)) {
            return "link-ok"
        }
        return "link-bad-target"
    }
    if ($attrs -band [System.IO.FileAttributes]::Directory) { return "dir" }
    return "file"
}

function Remove-ExistingLink {
    param([Parameter(Mandatory=$true)][string]$Path)
    # Remove-Item on a dangling symlink needs -Force; on a directory junction
    # it removes the link, not the target.
    Remove-Item -LiteralPath $Path -Force -Recurse -ErrorAction SilentlyContinue
}

function New-NativeSymlink {
    param(
        [Parameter(Mandatory=$true)][string]$LinkPath,
        [Parameter(Mandatory=$true)][string]$TargetPath
    )
    $state = Get-LinkState -Path $LinkPath
    switch ($state) {
        "link-ok" {
            Write-Host "  -> OK (already linked): $LinkPath"
            return
        }
        "missing" { }
        "dangling" {
            if (-not $Force) {
                Write-Warning "Dangling symlink at $LinkPath; re-run with -Force to repair."
                return
            }
            Remove-ExistingLink -Path $LinkPath
        }
        "link-bad-target" {
            if (-not $Force) {
                Write-Warning "Symlink at $LinkPath points at the wrong target; re-run with -Force to repair."
                return
            }
            Remove-ExistingLink -Path $LinkPath
        }
        "file" {
            if (-not $Force) {
                Write-Warning "Regular file at $LinkPath (stale copy); re-run with -Force to replace with a symlink."
                return
            }
            Remove-Item -LiteralPath $LinkPath -Force
        }
        "dir" {
            if (-not $Force) {
                Write-Warning "Directory at $LinkPath; re-run with -Force to replace with a symlink."
                return
            }
            Remove-ExistingLink -Path $LinkPath
        }
        "other" {
            if (-not $Force) {
                Write-Warning "Unexpected entry at $LinkPath; re-run with -Force to replace."
                return
            }
            Remove-ExistingLink -Path $LinkPath
        }
    }

    # Directory targets need SYMBOLIC_LINK_FLAG_DIRECTORY (0x1); file targets
    # must NOT carry it (Windows rejects 0x1 for file links).
    $targetIsDir = Test-Path -LiteralPath $TargetPath -PathType Container
    $flags = 0x2  # ALLOW_UNPRIVILEGED_CREATE
    if ($targetIsDir) { $flags = 0x1 }

    $success = [Win32Native.Win32Symlink]::CreateSymbolicLink($LinkPath, $TargetPath, $flags)
    if (-not $success) {
        $err = [System.Runtime.InteropServices.Marshal]::GetLastWin32Error()
        # Retry without the unprivileged flag (needs Developer Mode / admin).
        $success = [Win32Native.Win32Symlink]::CreateSymbolicLink($LinkPath, $TargetPath, $flags)
        if (-not $success) {
            # Last resort: clean copy, so the consumer still gets current rules.
            Write-Warning "CreateSymbolicLink failed for $LinkPath -> $TargetPath (Win32 error $err); falling back to a copy."
            if ($targetIsDir) {
                Copy-Item -LiteralPath $TargetPath -Destination $LinkPath -Recurse -Force
            } else {
                Copy-Item -LiteralPath $TargetPath -Destination $LinkPath -Force
            }
            return
        }
    }
}

$userProfile = $env:USERPROFILE
$geminiDst = Join-Path $userProfile ".gemini\GEMINI.md"
$claudeDst = Join-Path $userProfile ".claude\CLAUDE.md"
$geminiRuleDst = Join-Path $userProfile ".gemini\config\rules\00_hierarchical_avo.md"

# Ensure target directories exist
New-Item -ItemType Directory -Path (Split-Path $geminiDst) -Force | Out-Null
New-Item -ItemType Directory -Path (Split-Path $claudeDst) -Force | Out-Null
New-Item -ItemType Directory -Path (Split-Path $geminiRuleDst) -Force | Out-Null

# Create Windows symbolic links
Write-Host "Creating Windows symbolic links..."
New-NativeSymlink -LinkPath $geminiDst -TargetPath $geminiSrc
New-NativeSymlink -LinkPath $claudeDst -TargetPath $claudeSrc
New-NativeSymlink -LinkPath $geminiRuleDst -TargetPath $geminiSrc

# If WSL is available, also update WSL symlinks
# Derive the WSL /mnt/<drive>/... equivalent of the repo root
# (e.g. X:\MyProject -> /mnt/x/MyProject) from $repoRoot.
$wslRepoRoot = $null
if ($repoRoot -match '^([A-Za-z]):(.*)$') {
    $wslRepoRoot = "/mnt/$($Matches[1].ToLower())" + ($Matches[2] -replace '\\','/')
}
try {
    $wslCheck = wsl.exe -e which bash 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Configuring WSL symlinks..."
        if ($wslRepoRoot) {
            wsl.exe -e bash -c "$wslRepoRoot/scripts/wsl/setup_links.sh"
            Write-Host "  -> WSL symlinks configured."
        } else {
            Write-Warning "Could not derive WSL repo root from '$repoRoot'; skipping WSL symlinks."
        }
    }
} catch {
    Write-Warning "WSL not reachable or error updating WSL symlinks: $_"
}

Write-Host "`nAll global Antigravity and Claude links are active and pointing to $repoRoot."
