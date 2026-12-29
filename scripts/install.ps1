# vidcomp installer for Windows 10/11 + NVIDIA GPU.
#
# Everything (Python, packages, models, settings) is installed inside this
# folder; nothing is installed system-wide and no admin rights are needed.
# Safe to run again: finished steps are skipped, so it also repairs/updates.
#
#   install.bat                 normal install (asks about optional parts)
#   install.bat -OmniVoice      also install OmniVoice (voice cloning)
#   install.bat -FlashHead      also install FlashHead (alternative avatar renderer)
#   install.bat -Aura           also install AURA (alternative avatar renderer, Kyutai AURA-1.3B)
#   install.bat -Aura5B         also download AURA-5B (implies -Aura; about 27 GB more)
#   install.bat -Ditto          install DITTO again after it was uninstalled in Settings > Status
#   install.bat -BodyAI         also install AI body movement (LTX-Video, 6 GB)
#   install.bat -Unattended     no questions (optional parts skipped unless named)

param(
    [switch]$OmniVoice,
    [switch]$FlashHead,
    [switch]$Aura,
    [switch]$Aura5B,
    [switch]$Ditto,
    [switch]$BodyAI,
    [switch]$Unattended,
    [switch]$NoShortcut,
    [switch]$NoStart
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$UvVersion = '0.13.7'
$UvSha256 = '0cdc5b38fe5a8168ed6a25814f5ba43c21d313dd3187314fccb37b7cec46e021'
$Steps = 7

New-Item -ItemType Directory -Force (Join-Path $Root 'data\logs') | Out-Null
try { Start-Transcript -Path (Join-Path $Root 'data\logs\install.log') -Append | Out-Null } catch {}

function Write-Step($n, $msg) {
    Write-Host ''
    Write-Host ("[{0}/{1}] {2}" -f $n, $Steps, $msg) -ForegroundColor Cyan
}
function Write-Note($msg) { Write-Host "      $msg" -ForegroundColor DarkGray }
function Write-Warn($msg) { Write-Host "      WARNING: $msg" -ForegroundColor Yellow }
function Stop-Install($msg) {
    Write-Host ''
    Write-Host "ERROR: $msg" -ForegroundColor Red
    Write-Host "The full log is in data\logs\install.log. Fix the problem and run install.bat again;" -ForegroundColor Red
    Write-Host "finished steps are skipped." -ForegroundColor Red
    try { Stop-Transcript | Out-Null } catch {}
    exit 1
}
# Run a program, showing its output; stop on failure. (Output goes to
# Out-Host so it never becomes part of a function's return value.)
function Invoke-Tool([string]$what, [string]$exe, [string[]]$argv) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $exe @argv | Out-Host
    $code = $LASTEXITCODE
    $ErrorActionPreference = $old
    if ($code -ne 0) { Stop-Install "$what failed (exit code $code)." }
}
# Run an avatar renderer self-test: full output to a log file, only its own
# status lines on screen. Returns $true on success.
function Test-Renderer([string[]]$argv, [string]$py = $DittoPy, [string]$tag = 'ditto') {
    $logFile = Join-Path $Root "data\logs\$tag-selftest.log"
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $py @argv 2>&1 | ForEach-Object {
        $s = "$_"
        Add-Content -Path $logFile -Value $s
        if ($s -match "\[$tag\] (.*)$") { Write-Host "      $($Matches[1])" }
    }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $old
    return ($code -eq 0)
}

Write-Host ''
Write-Host '  vidcomp installer' -ForegroundColor White
Write-Host "  Installing into $Root"
Write-Host '  This downloads about 10 GB and takes 10-40 minutes depending on your connection.'

# ---------------------------------------------------------------------------
Write-Step 1 'Checking this computer'

if (-not [Environment]::Is64BitOperatingSystem) { Stop-Install 'vidcomp needs 64-bit Windows 10 or 11.' }
$build = [Environment]::OSVersion.Version.Build
if ($build -lt 17763) { Stop-Install "Windows build $build is too old; vidcomp needs Windows 10 (1809 or newer) or Windows 11." }

$smi = $null
$cmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($cmd) { $smi = $cmd.Source }
elseif (Test-Path "$env:SystemRoot\System32\nvidia-smi.exe") { $smi = "$env:SystemRoot\System32\nvidia-smi.exe" }
if (-not $smi) {
    Stop-Install ('No NVIDIA graphics driver found. vidcomp needs an NVIDIA graphics card (RTX 20xx or newer, 6 GB+) ' +
        'with a current driver: https://www.nvidia.com/drivers')
}
$q = & $smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1
if (-not $q) { Stop-Install 'nvidia-smi did not report a GPU. Reinstall or update the NVIDIA driver: https://www.nvidia.com/drivers' }
$parts = $q.Split(',') | ForEach-Object { $_.Trim() }
$GpuName = $parts[0]; $Driver = $parts[1]; $VramMb = [int]$parts[2]
Write-Note "GPU: $GpuName, $([math]::Round($VramMb / 1024, 1)) GB, driver $Driver"

$cc = & $smi --query-gpu=compute_cap --format=csv,noheader 2>$null | Select-Object -First 1
if ($cc -and $cc -match '^\s*(\d+)\.(\d+)') {
    $ccv = [int]$Matches[1] * 10 + [int]$Matches[2]
    if ($ccv -lt 75) { Stop-Install "$GpuName is too old (compute capability $cc). vidcomp needs an RTX 20xx / GTX 16xx or newer." }
}
$drvMajor = [int]($Driver.Split('.')[0])
if ($drvMajor -lt 528) { Stop-Install "NVIDIA driver $Driver is too old. Update it from https://www.nvidia.com/drivers and run install.bat again." }
if ($drvMajor -lt 570) { Write-Warn "driver $Driver is older than recommended (570+). If the avatar fails to start, update the driver." }
if ($VramMb -lt 5800) { Write-Warn 'less than 6 GB of GPU memory: the avatar may not fit. Use cloud speech recognition and voices to save memory.' }

$drive = (Get-Item $Root).PSDrive
$freeGb = [math]::Round($drive.Free / 1GB, 1)
Write-Note "Free space on drive $($drive.Name): $freeGb GB"
if ($freeGb -lt 15) { Stop-Install "Not enough disk space: $freeGb GB free, about 15 GB needed (20 GB with OmniVoice)." }
if ($Root -match '[^\x20-\x7E]') { Write-Warn 'the folder path contains non-English characters, which some components cannot handle. If something fails, move the folder to e.g. C:\vidcomp.' }
if ($Root -match 'OneDrive') { Write-Warn 'this folder is inside OneDrive, which will try to upload ~15 GB of models. A folder like C:\vidcomp is better.' }
if ($Root.Length -gt 90) { Write-Warn 'the folder path is long; if installing fails with path errors, move the folder to e.g. C:\vidcomp.' }

# Files from a downloaded zip are marked as "from the internet"; clear that so
# Windows does not prompt for every script.
foreach ($pattern in @('*.bat', 'scripts\*', 'vidcomp\*.py', 'vidcomp\tts\*.py', 'engines\*\*.py')) {
    Get-ChildItem -Path (Join-Path $Root $pattern) -File -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue
}

# Use the system proxy (if any) for downloads.
if (-not $env:HTTPS_PROXY) {
    try {
        $p = [System.Net.WebRequest]::GetSystemWebProxy().GetProxy([Uri]'https://pypi.org/')
        if ($p -and $p.Host -ne 'pypi.org') {
            $env:HTTPS_PROXY = $p.AbsoluteUri
            if (-not $env:NO_PROXY) { $env:NO_PROXY = 'localhost,127.0.0.1,::1' }
            Write-Note "Using the system proxy $($p.Authority)"
        }
    } catch {}
}

# Keep uv, Python and every download inside this folder.
$env:UV_CACHE_DIR = Join-Path $Root '.cache\uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Root '.tools\python'
$env:UV_PYTHON_PREFERENCE = 'only-managed'
$env:UV_SYSTEM_CERTS = '1'          # trust company certificates in the Windows store
$env:UV_HTTP_TIMEOUT = '300'
$env:UV_LINK_MODE = 'hardlink'      # PyTorch is shared between environments, not copied
$env:HF_HOME = Join-Path $Root 'models\hf'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$env:PYTHONUTF8 = '1'
Remove-Item Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue

# ---------------------------------------------------------------------------
Write-Step 2 'Getting the Python package manager (uv)'

$UvDir = Join-Path $Root '.tools\uv'
$Uv = Join-Path $UvDir 'uv.exe'
$haveUv = $false
if (Test-Path $Uv) {
    $v = (& $Uv --version 2>$null) -join ''
    $haveUv = $v -match [regex]::Escape($UvVersion)
}
if (-not $haveUv) {
    $zip = Join-Path $env:TEMP "uv-$UvVersion.zip"
    $url = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
    Write-Note "Downloading uv $UvVersion"
    $ok = $false
    for ($i = 1; $i -le 3 -and -not $ok; $i++) {
        try { Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing; $ok = $true }
        catch { Write-Note "download failed ($($_.Exception.Message)); retrying"; Start-Sleep -Seconds (5 * $i) }
    }
    if (-not $ok) { Stop-Install "Could not download uv from $url. Check the internet connection." }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $fs = [System.IO.File]::OpenRead($zip)
    try { $hash = -join ($sha.ComputeHash($fs) | ForEach-Object { $_.ToString('x2') }) } finally { $fs.Close() }
    if ($hash -ne $UvSha256) { Remove-Item $zip -Force; Stop-Install 'The uv download is corrupted (checksum mismatch). Run install.bat again.' }
    if (Test-Path $UvDir) { Remove-Item $UvDir -Recurse -Force }
    New-Item -ItemType Directory -Force $UvDir | Out-Null
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($zip, $UvDir)
    Remove-Item $zip -Force
}
Write-Note ((& $Uv --version) -join '')

# ---------------------------------------------------------------------------
Write-Step 3 'Installing the app (Python 3.12, PyTorch with CUDA, Whisper, Kokoro)'
Write-Note 'PyTorch is a 2.5 GB download; this is the longest step on a slow connection.'
Invoke-Tool 'Installing the app packages' $Uv @('sync', '--frozen', '--project', $Root)
$Py = Join-Path $Root '.venv\Scripts\python.exe'

# ---------------------------------------------------------------------------
Write-Step 4 'Installing the avatar renderer (DITTO)'
$DittoDir = Join-Path $Root 'engines\ditto'
$DittoPy = Join-Path $DittoDir '.venv\Scripts\python.exe'
# DITTO uninstalled in Settings > Status stays out, as long as another renderer is installed
$dittoMarker = Join-Path $DittoDir 'uninstalled.txt'
$otherRenderer = (Test-Path (Join-Path $Root 'engines\flashhead\.venv\Scripts\python.exe')) -or
                 (Test-Path (Join-Path $Root 'engines\aura\.venv\Scripts\python.exe'))
$skipDitto = (Test-Path $dittoMarker) -and $otherRenderer -and -not $Ditto.IsPresent
if ((Test-Path $dittoMarker) -and -not $skipDitto) { Remove-Item $dittoMarker }
if ($skipDitto) {
    Write-Note 'Skipped: DITTO was uninstalled in Settings > Status (install.bat -Ditto installs it again).'
} else {
    Invoke-Tool 'Downloading the DITTO source' $Py @((Join-Path $Root 'scripts\setup_tasks.py'), 'ditto-src')
    Invoke-Tool 'Installing the DITTO packages' $Uv @('sync', '--frozen', '--project', $DittoDir)
}

# ---------------------------------------------------------------------------
Write-Step 5 'Downloading the AI models (about 4 GB)'
Invoke-Tool 'Downloading models' $Py @((Join-Path $Root 'scripts\setup_tasks.py'), 'models')

# ---------------------------------------------------------------------------
Write-Step 6 'Optimizing the avatar renderer for your GPU'
$marker = Join-Path $DittoDir 'trt_cache\selftest.ok'
$sig = "$GpuName|$Driver"
if ($skipDitto) {
    Write-Note 'Skipped: DITTO is not installed.'
} elseif ((Test-Path $marker) -and ((Get-Content $marker -Raw).Trim() -eq $sig)) {
    Write-Note 'Already done for this GPU and driver.'
} else {
    Write-Note 'Building a TensorRT engine for your GPU and rendering a test clip (2-6 minutes).'
    New-Item -ItemType Directory -Force (Join-Path $DittoDir 'trt_cache') | Out-Null
    # (not $ditto: PowerShell names ignore case, so that is the -Ditto switch, which cannot hold a path)
    $dittoServer = Join-Path $DittoDir 'ditto_server.py'
    if (Test-Renderer @($dittoServer, '--selftest')) {
        Set-Content -Path $marker -Value $sig
        Invoke-Tool 'Saving settings' $Py @((Join-Path $Root 'scripts\setup_tasks.py'), 'set', 'avatar.decoder', 'auto')
    } else {
        Write-Warn 'the optimized (TensorRT) renderer failed; testing the standard one.'
        if (Test-Renderer @($dittoServer, '--selftest', '--decoder', 'pytorch')) {
            Set-Content -Path $marker -Value $sig
            Invoke-Tool 'Saving settings' $Py @((Join-Path $Root 'scripts\setup_tasks.py'), 'set', 'avatar.decoder', 'pytorch')
            Write-Warn 'using the standard renderer: it works, but is slower.'
        } else {
            Stop-Install 'The avatar renderer test failed (details in data\logs\ditto-selftest.log). Update the NVIDIA driver and run install.bat again.'
        }
    }
}

# ---------------------------------------------------------------------------
Write-Step 7 'Finishing'

$wantOmni = $OmniVoice.IsPresent
$OmniDir = Join-Path $Root 'engines\omnivoice'
$omniInstalled = Test-Path (Join-Path $OmniDir '.venv\Scripts\python.exe')
if (-not $wantOmni -and -not $Unattended -and -not $omniInstalled) {
    Write-Host ''
    Write-Host '      Optional: OmniVoice lets you clone a voice from a short recording or design one'
    Write-Host '      from a description, running on your GPU. About 6 GB more; you can also add it'
    Write-Host '      later from Settings > Status. Note: the OmniVoice model is licensed for'
    Write-Host '      non-commercial use only (CC BY-NC 4.0).'
    $a = Read-Host '      Install OmniVoice now? [y/N]'
    $wantOmni = $a -match '^(y|yes)$'
}
if ($wantOmni -or $omniInstalled) {
    Invoke-Tool 'Installing OmniVoice' $Uv @('sync', '--frozen', '--project', $OmniDir)
    Invoke-Tool 'Downloading the OmniVoice model' $Py @((Join-Path $Root 'scripts\setup_tasks.py'), 'omnivoice-model')
}

$wantFlash = $FlashHead.IsPresent
$FlashDir = Join-Path $Root 'engines\flashhead'
$FlashPy = Join-Path $FlashDir '.venv\Scripts\python.exe'
$flashInstalled = Test-Path $FlashPy
if (-not $wantFlash -and -not $Unattended -and -not $flashInstalled) {
    Write-Host ''
    Write-Host '      Optional: FlashHead is a second avatar renderer with a livelier face (more mouth'
    Write-Host '      shapes, natural blinks) than DITTO. It needs about 6 GB of GPU memory and a fast'
    Write-Host '      card for real time (RTX 4070 or better). About 8 GB more; you can also add it later'
    Write-Host '      from Settings > Status, and switch renderers in Settings > Avatars.'
    $a = Read-Host '      Install FlashHead now? [y/N]'
    $wantFlash = $a -match '^(y|yes)$'
}
if ($wantFlash -or $flashInstalled) {
    Invoke-Tool 'Downloading the FlashHead source' $Py @((Join-Path $Root 'scripts\setup_tasks.py'), 'flashhead-src')
    Invoke-Tool 'Installing FlashHead' $Uv @('sync', '--frozen', '--project', $FlashDir)
    Invoke-Tool 'Downloading the FlashHead model' $Py @((Join-Path $Root 'scripts\setup_tasks.py'), 'flashhead-models')
    $fmarker = Join-Path $FlashDir 'compile_cache\selftest.ok'
    if ((Test-Path $fmarker) -and ((Get-Content $fmarker -Raw).Trim() -eq $sig)) {
        Write-Note 'FlashHead is already compiled for this GPU and driver.'
    } else {
        Write-Note 'Compiling FlashHead for your GPU and rendering a test clip (3-8 minutes).'
        New-Item -ItemType Directory -Force (Join-Path $FlashDir 'compile_cache') | Out-Null
        if (Test-Renderer @((Join-Path $FlashDir 'flashhead_server.py'), '--selftest') $FlashPy 'flashhead') {
            Set-Content -Path $fmarker -Value $sig
        } else {
            Write-Warn 'the FlashHead test failed (details in data\logs\flashhead-selftest.log); DITTO still works. Choose the renderer in Settings > Avatars.'
        }
    }
}

$AuraDir = Join-Path $Root 'engines\aura'
$AuraPy = Join-Path $AuraDir '.venv\Scripts\python.exe'
$auraInstalled = Test-Path $AuraPy
if ($Aura.IsPresent -or $Aura5B.IsPresent -or $auraInstalled) {
    # no question here: AURA is a niche choice (slow below an RTX 4090); Settings > Status installs it too
    Invoke-Tool 'Downloading the AURA source' $Py @((Join-Path $Root 'scripts\setup_tasks.py'), 'aura-src')
    Invoke-Tool 'Installing AURA' $Uv @('sync', '--frozen', '--project', $AuraDir)
    Invoke-Tool 'Downloading AURA-1.3B' $Py @((Join-Path $Root 'scripts\setup_tasks.py'), 'aura-models', '1.3b')
    Invoke-Tool 'Downloading the light video decoder' $Py @((Join-Path $Root 'scripts\setup_tasks.py'), 'aura-taehv')
    if ($Aura5B.IsPresent -or (Test-Path (Join-Path $AuraDir 'checkpoints\aura-5b.safetensors'))) {
        Invoke-Tool 'Downloading AURA-5B' $Py @((Join-Path $Root 'scripts\setup_tasks.py'), 'aura-models', '5b')
    }
}

$MotionDir = Join-Path $Root 'engines\motion'
$motionInstalled = Test-Path (Join-Path $MotionDir '.venv\Scripts\python.exe')
$wantMotion = $BodyAI.IsPresent
if (-not $wantMotion -and -not $Unattended -and -not $motionInstalled) {
    Write-Host ''
    Write-Host '      Optional: AI body movement makes the body around the talking face breathe and move'
    Write-Host '      naturally (LTX-Video 2B, made once per avatar in one to a few minutes). About 6 GB;'
    Write-Host '      you can also add it later from Settings > Status.'
    $a = Read-Host '      Install AI body movement now? [y/N]'
    $wantMotion = $a -match '^(y|yes)$'
}
if ($wantMotion -or $motionInstalled) {
    Invoke-Tool 'Installing AI body movement' $Uv @('sync', '--frozen', '--project', $MotionDir)
    Invoke-Tool 'Downloading the AI body movement model' $Py @((Join-Path $Root 'scripts\setup_tasks.py'), 'motion-model')
}

$info = & $Py (Join-Path $Root 'scripts\setup_tasks.py') password
if ($LASTEXITCODE -ne 0) { Stop-Install 'Could not write the settings file.' }
$Pw = (($info | Where-Object { $_ -like 'PASSWORD=*' }) -replace '^PASSWORD=', '')
$User = (($info | Where-Object { $_ -like 'USERNAME=*' }) -replace '^USERNAME=', '')
$Port = (($info | Where-Object { $_ -like 'PORT=*' }) -replace '^PORT=', '')

Invoke-Tool 'Creating the icon' $Py @((Join-Path $Root 'scripts\setup_tasks.py'), 'icon')
if (-not $NoShortcut) {
    try {
        $shell = New-Object -ComObject WScript.Shell
        foreach ($dir in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {
            if (-not $dir) { continue }
            $lnk = $shell.CreateShortcut((Join-Path $dir 'vidcomp.lnk'))
            $lnk.TargetPath = Join-Path $Root 'start.bat'
            $lnk.WorkingDirectory = $Root
            $lnk.IconLocation = (Join-Path $Root 'web\icon.ico')
            $lnk.Description = 'vidcomp - talking avatar assistant'
            $lnk.Save()
        }
        Write-Note 'Created "vidcomp" shortcuts on the desktop and in the Start menu.'
    } catch { Write-Warn "could not create shortcuts: $($_.Exception.Message)" }
}

Write-Host ''
Write-Host '  ================================================================' -ForegroundColor Green
Write-Host '   vidcomp is installed.' -ForegroundColor Green
Write-Host ''
Write-Host '   Start it with the "vidcomp" shortcut on the desktop (or start.bat).'
Write-Host "   It opens http://localhost:$Port in your browser."
Write-Host ''
Write-Host '   You also need a language model: install LM Studio (lmstudio.ai) or'
Write-Host '   Ollama and load a model, or add a cloud API key in Settings.'
Write-Host ''
Write-Host '   Other devices on your network can sign in with:'
Write-Host "     username: $User"
Write-Host "     password: $Pw" -ForegroundColor White
Write-Host '   (also stored in data\config.yaml; change it in Settings > Security)'
Write-Host '  ================================================================' -ForegroundColor Green
try { Stop-Transcript | Out-Null } catch {}

if (-not $NoStart -and -not $Unattended) {
    $a = Read-Host '  Start vidcomp now? [Y/n]'
    if ($a -notmatch '^(n|no)$') { Start-Process -FilePath (Join-Path $Root 'start.bat') -WorkingDirectory $Root }
}
exit 0
