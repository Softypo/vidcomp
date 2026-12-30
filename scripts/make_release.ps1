# Builds dist\vidcomp-<version>.zip with only the files needed to install
# vidcomp on another computer (no environments, models or personal data).
#   powershell -ExecutionPolicy Bypass -File scripts\make_release.ps1

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$version = (Select-String -Path (Join-Path $Root 'vidcomp\__init__.py') -Pattern '__version__ = "(.+)"').Matches[0].Groups[1].Value
$dist = Join-Path $Root 'dist'
New-Item -ItemType Directory -Force $dist | Out-Null
$zipPath = Join-Path $dist "vidcomp-$version.zip"
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }

$include = @(
    'install.bat', 'start.bat', 'README.md', 'LICENSE', 'THIRD_PARTY_NOTICES.md', '.gitignore',
    'pyproject.toml', 'uv.lock', 'config.default.yaml', 'docs\user_manual.html',
    'scripts\install.ps1', 'scripts\setup_tasks.py', 'scripts\make_release.ps1',
    'engines\ditto\pyproject.toml', 'engines\ditto\uv.lock', 'engines\ditto\ditto_server.py',
    'engines\ditto\accel.py', 'engines\ditto\compat.py',
    'engines\omnivoice\pyproject.toml', 'engines\omnivoice\uv.lock', 'engines\omnivoice\omnivoice_server.py',
    'engines\flashhead\pyproject.toml', 'engines\flashhead\uv.lock', 'engines\flashhead\flashhead_server.py',
    'engines\motion\pyproject.toml', 'engines\motion\uv.lock', 'engines\motion\motion_engine.py',
    'engines\motion\prompts.safetensors', 'engines\motion\LTX-Video-Open-Weights-License-0.X.txt',
    'engines\motion\config\transformer\config.json', 'engines\motion\config\vae\config.json'
)
$globs = @('docs\screencaps\*.png', 'vidcomp\*.py', 'vidcomp\tts\*.py', 'web\*.html', 'web\*.js', 'web\*.css', 'web\*.svg')

$files = New-Object System.Collections.Generic.List[string]
foreach ($f in $include) {
    if (-not (Test-Path (Join-Path $Root $f))) { throw "missing $f" }
    $files.Add($f)
}
foreach ($g in $globs) {
    Get-ChildItem -Path (Join-Path $Root $g) -File | ForEach-Object { $files.Add($_.FullName.Substring($Root.Length + 1)) }
}

Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::Open($zipPath, 'Create')
try {
    foreach ($f in $files) {
        $entry = "vidcomp/" + ($f -replace '\\', '/')
        [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, (Join-Path $Root $f), $entry, 'Optimal')
    }
} finally { $zip.Dispose() }
$kb = [math]::Round((Get-Item $zipPath).Length / 1KB)
Write-Host "Created $zipPath ($($files.Count) files, $kb KB)"
Write-Host 'On the other computer: extract it (e.g. to C:\), open the vidcomp folder, double-click install.bat.'
