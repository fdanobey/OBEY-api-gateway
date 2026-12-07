# Packages the headless Linux portable release artifact:
#   ai-gateway-linux-x86_64.tar.gz
# Layout mirrors the Windows portable zip (same relative paths) but
# excludes user-mutable files: no config.yaml, logs.db, secrets or data
# directories ever enter the archive (requirement 2.2).
#
# Expected invocation (ubuntu runner, pwsh):
#   pwsh scripts/package-linux.ps1
# Produces ./ai-gateway-linux-x86_64.tar.gz from ./dist.

param(
    [string]$Name = "ai-gateway",
    [string]$BinaryPath = "target/x86_64-unknown-linux-gnu/release/$Name",
    [string]$OutDir = "dist",
    [string]$ArchivePath = "$Name-linux-x86_64.tar.gz"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $BinaryPath)) {
    Write-Host "::error::Release binary not found at '$BinaryPath' (did the build step run?)"
    exit 1
}

# Stable inner layout: ai-gateway, README.md, config.example.yaml,
# Assets/icon.ico, Assets/logo.jpg, SHA256SUMS.txt. config.yaml is
# deliberately absent — operators create it next to the binary.
New-Item -ItemType Directory -Path "$OutDir/Assets" -Force | Out-Null

Copy-Item $BinaryPath                          "$OutDir/$Name"
Copy-Item "crates/$Name/README.md"              "$OutDir/README.md"
Copy-Item "crates/$Name/config.example.yaml"    "$OutDir/config.example.yaml"
Copy-Item "Assets/icon.ico"                     "$OutDir/Assets/icon.ico"
Copy-Item "Assets/logo.jpg"                     "$OutDir/Assets/logo.jpg"

$hash = (Get-FileHash "$OutDir/$Name" -Algorithm SHA256).Hash.ToLower()
"$hash  $Name" | Set-Content "$OutDir/SHA256SUMS.txt" -NoNewline

if (Test-Path -LiteralPath $ArchivePath) {
    Remove-Item -LiteralPath $ArchivePath -Force
}

# GNU tar: -C so entries have stable relative paths without ./ prefixes.
& tar -czf $ArchivePath -C $OutDir `
    $Name README.md config.example.yaml Assets SHA256SUMS.txt
if ($LASTEXITCODE -ne 0) { throw "tar packaging failed with exit code $LASTEXITCODE" }

# Fail closed if any user-mutable file leaked into the archive.
$entries = @(& tar -tzf $ArchivePath)
if ($LASTEXITCODE -ne 0) { throw "tar listing failed with exit code $LASTEXITCODE" }
$forbidden = $entries | Where-Object { $_ -match '(^|/)(config\.yaml|logs\.db|data|secrets)(/|$)' }
if ($forbidden) {
    Write-Host "::error::User-mutable file(s) leaked into the archive: $($forbidden -join ', ')"
    exit 1
}

$archiveHash = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLower()
Write-Host "Packaged $ArchivePath (sha256=$archiveHash)"
$entries | ForEach-Object { Write-Host "  $_" }
