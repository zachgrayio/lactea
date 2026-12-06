#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Example launcher for Lactea in gallery mode using local preset directories.
.EXAMPLE
    .\run-lactea.ps1
    .\run-lactea.ps1 --grid 6 --fullscreen
    .\run-lactea.ps1 --audio-file path\to\song.flac
#>

$ErrorActionPreference = "Stop"

$PresetDirs = @(
    (Join-Path $PSScriptRoot "examples\web\presets"),
    (Join-Path $PSScriptRoot "presets\cream-of-the-crop"),
    (Join-Path $PSScriptRoot "presets\milkdrop-original"),
    (Join-Path $PSScriptRoot "presets\projectm-classic"),
    (Join-Path $PSScriptRoot "presets\stims")
) | Where-Object { Test-Path $_ }

$TextureDirs = @(
    (Join-Path $PSScriptRoot "presets\textures\textures"),
    (Join-Path $PSScriptRoot "presets\textures")
) | Where-Object { Test-Path $_ }

$LacteaArgs = @("--gallery")
foreach ($dir in $PresetDirs)  { $LacteaArgs += @("--dir", $dir) }
foreach ($dir in $TextureDirs) { $LacteaArgs += @("--texture-dir", $dir) }
if ($args.Count -gt 0)         { $LacteaArgs += $args }

$ReleaseBin = Join-Path $PSScriptRoot "target\release\lactea"
if ($IsWindows -or $env:OS -eq "Windows_NT") { $ReleaseBin += ".exe" }

if (Test-Path $ReleaseBin) {
    $Bin = $ReleaseBin
} elseif (Get-Command lactea -ErrorAction SilentlyContinue) {
    $Bin = (Get-Command lactea).Source
} else {
    & cargo build --release -p lactea-app
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $Bin = $ReleaseBin
}

& $Bin @LacteaArgs
