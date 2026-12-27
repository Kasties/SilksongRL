param(
    [string]$GameDir = 'E:\steam\steamapps\common\Hollow Knight Silksong',
    [ValidateRange(1, 8)][int]$Instances = 2,
    [ValidateRange(1.0, 8.0)][double]$Speed = 2.0,
    [string]$SaveDataSource = (Join-Path $env:USERPROFILE 'AppData\LocalLow\Team Cherry\Hollow Knight Silksong'),
    # Goes from the main menu into the fight and starts the agent.
    [switch]$AutoStart,
    # Boss to fight this time; without it, TargetBoss in silksongrl.cfg decides.
    [ValidateSet('Lace_1', 'Lace_2', 'Savage_Beastfly', 'Karmelita')][string]$Boss,
    # DebugMod savestate to reset to (page * 10 + slot), overriding silksongrl.cfg. -1 picks automatically.
    [ValidateRange(-1, 999)][int]$Savestate,
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'

# -------------------------------------------------------------
# 1. Environment & Path Setup
# -------------------------------------------------------------
$clientDir = Join-Path $PSScriptRoot 'python-client'
$pythonExe = Join-Path $clientDir '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw "Python environment missing: $pythonExe"
}
# Optional second environment with PyTorch for an AMD card (see README.md).
$gpuPythonExe = Join-Path $clientDir '.venv-gpu\Scripts\python.exe'

$config = Get-Content (Join-Path $clientDir 'server_config.json') -Raw | ConvertFrom-Json
$gameRunning = Get-Process -Name 'Hollow Knight Silksong' -ErrorAction SilentlyContinue

# -------------------------------------------------------------
# 2. Auto-Rebuild C# Unity Mod (Release Mode)
# -------------------------------------------------------------
$csproj = Join-Path $PSScriptRoot 'unity-mod\SilksongRL\SilksongRL.csproj'
if (Test-Path -LiteralPath $csproj) {
    Write-Host 'Rebuilding SilksongRL mod (Release)...' -ForegroundColor Cyan

    # Auto-generate / update SilksongRL.csproj.user with the correct GameDir path
    $userProps = Join-Path (Split-Path $csproj) 'SilksongRL.csproj.user'
    $userContent = @"
<?xml version="1.0" encoding="utf-8"?>
<Project ToolsVersion="Current" xmlns="http://schemas.microsoft.com/developer/msbuild/2003">
  <PropertyGroup>
    <GameDir>$GameDir</GameDir>
  </PropertyGroup>
</Project>
"@
    Set-Content -Path $userProps -Value $userContent -Encoding UTF8

    $builtSuccessfully = $false

    # Try 'dotnet' CLI (Restore + Build with GameDir property)
    if (Get-Command dotnet -ErrorAction SilentlyContinue) {
        # Restore NuGet packages if needed
        & dotnet restore $csproj "/p:GameDir=$GameDir" --nologo -v q 2>$null
        # Build solution
        & dotnet build $csproj -c Release "/p:GameDir=$GameDir" --nologo -v m
        if ($LASTEXITCODE -eq 0) { $builtSuccessfully = $true }
    }

    # Fallback to MSBuild via vswhere if dotnet CLI fails or is missing
    if (-not $builtSuccessfully) {
        $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
        if (Test-Path $vswhere) {
            $msbuildPath = & $vswhere -latest -requires Microsoft.Component.MSBuild -find "MSBuild\**\Bin\MSBuild.exe" | Select-Object -First 1
            if ($msbuildPath -and (Test-Path $msbuildPath)) {
                & $msbuildPath $csproj /t:Restore "/p:GameDir=$GameDir" /nologo /v:q 2>$null
                & $msbuildPath $csproj /p:Configuration=Release "/p:GameDir=$GameDir" /nologo /v:m
                if ($LASTEXITCODE -eq 0) { $builtSuccessfully = $true }
            }
        }
    }

    if (-not $builtSuccessfully) {
        throw "Failed to build $csproj. Please check compiler errors or build manually in Visual Studio."
    }
}

# -------------------------------------------------------------
# 3. Check for Pending Mod / Server Updates
# -------------------------------------------------------------
$builtMod = Join-Path $PSScriptRoot 'unity-mod\SilksongRL\bin\Release\SilksongRL.dll'
$installedMod = Join-Path $GameDir 'BepInEx\plugins\SilksongRL.dll'

# The shipped savestates go in a folder next to the DLL.
$savestateSource = Join-Path $PSScriptRoot 'savestates'
$savestateTarget = Join-Path (Split-Path $installedMod) 'savestates'
$installPairs = @([pscustomobject]@{ Source = $builtMod; Target = $installedMod })
$installPairs += Get-ChildItem -LiteralPath $savestateSource -Filter '*.json' | ForEach-Object {
    [pscustomobject]@{ Source = $_.FullName; Target = (Join-Path $savestateTarget $_.Name) } }
$modNeedsUpdate = (Test-Path -LiteralPath $builtMod) -and @($installPairs | Where-Object {
    -not (Test-Path -LiteralPath $_.Target) -or
    (Get-FileHash -LiteralPath $_.Source).Hash -ne (Get-FileHash -LiteralPath $_.Target).Hash }).Count -gt 0

$listener = Get-NetTCPConnection -LocalPort $config.port -State Listen -ErrorAction SilentlyContinue
$serverNeedsUpdate = $false

if ($listener) {
    $listenerProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $($listener[0].OwningProcess)"
    $parentProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $($listenerProcess.ParentProcessId)"
    $isOurServer = ($listenerProcess.CommandLine -match 'launch\.py') -and `
        (($listenerProcess.ExecutablePath -in $pythonExe, $gpuPythonExe) -or ($parentProcess.ExecutablePath -in $pythonExe, $gpuPythonExe))
    
    $latestSource = Get-ChildItem -LiteralPath $clientDir -File | `
        Where-Object { $_.Extension -eq '.py' -or $_.Name -eq 'server_config.json' } | `
        Sort-Object LastWriteTime -Descending | `
        Select-Object -First 1

    $requestedServerArgs = "--num-envs $Instances"
    $serverNeedsUpdate = $isOurServer -and (
        ($latestSource.LastWriteTime -gt $listenerProcess.CreationDate) -or
        ($listenerProcess.CommandLine -notlike "*$requestedServerArgs*") -or
        (-not $gameRunning))
    
    if (-not $isOurServer) { 
        throw "Port $($config.port) is occupied by another process; refusing to reuse or stop it." 
    }
}

if ($gameRunning -and ($modNeedsUpdate -or $serverNeedsUpdate)) {
    throw 'Updates are waiting. Close Silksong, then run this launcher again. The trainer will restart from its saved checkpoint.'
}

# -------------------------------------------------------------
# 4. Apply Mod Updates
# -------------------------------------------------------------
if ($modNeedsUpdate) {
    $backupDir = Join-Path $PSScriptRoot '.setup'
    New-Item -ItemType Directory -Path $backupDir -Force | Out-Null
    
    if (Test-Path -LiteralPath $installedMod) {
        $timestamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        Copy-Item -LiteralPath $installedMod -Destination (Join-Path $backupDir "SilksongRL-backup-$timestamp.dll")
    }

    New-Item -ItemType Directory -Path $savestateTarget -Force | Out-Null
    foreach ($pair in $installPairs) { Copy-Item -LiteralPath $pair.Source -Destination $pair.Target -Force }
    Write-Host 'Installed updated SilksongRL mod.' -ForegroundColor Green
}

# Prepare separate writable folders; large game assets and BepInEx core are
# read-only junctions to the installation. Never remove or move their targets.
$trainingRoot = Join-Path $PSScriptRoot '.training'
$workerFolders = @()
# Start only the workers that are not running, so one crashed game can be
# relaunched while the others wait. A game outside these folders is left alone.
$runningPaths = @($gameRunning | Where-Object { $_ } | ForEach-Object { $_.Path })
$workersRoot = Join-Path $trainingRoot 'workers\'
$otherGameRunning = @($runningPaths | Where-Object {
    -not $_ -or -not $_.StartsWith($workersRoot, [StringComparison]::OrdinalIgnoreCase) }).Count -gt 0
if ($otherGameRunning) {
    Write-Host 'Silksong is already running outside the worker folders; not starting more games.' -ForegroundColor Yellow
} else {
    if (-not (Test-Path -LiteralPath $SaveDataSource -PathType Container)) {
        throw "Save-data source missing: $SaveDataSource"
    }
    for ($workerIndex = 0; $workerIndex -lt $Instances; $workerIndex++) {
        $workerDir = Join-Path $trainingRoot "workers\$workerIndex"
        $profileDir = Join-Path $trainingRoot "profiles\$workerIndex"
        if ($runningPaths -contains (Join-Path $workerDir 'Hollow Knight Silksong.exe')) {
            Write-Host "Worker ${workerIndex}: already running" -ForegroundColor Cyan
            continue
        }
        New-Item -ItemType Directory -Path $workerDir -Force | Out-Null
        foreach ($rootFile in Get-ChildItem -LiteralPath $GameDir -File) {
            if ($rootFile.Extension -in @('.exe', '.dll', '.ini') -or $rootFile.Name -eq '.doorstop_version') {
                Copy-Item -LiteralPath $rootFile.FullName -Destination $workerDir -Force
            }
        }
        $workerBep = Join-Path $workerDir 'BepInEx'
        New-Item -ItemType Directory -Path $workerBep -Force | Out-Null
        $junctions = @{
            (Join-Path $workerDir 'Hollow Knight Silksong_Data') = (Join-Path $GameDir 'Hollow Knight Silksong_Data')
            (Join-Path $workerDir 'MonoBleedingEdge') = (Join-Path $GameDir 'MonoBleedingEdge')
            (Join-Path $workerBep 'core') = (Join-Path $GameDir 'BepInEx\core')
        }
        foreach ($linkPath in $junctions.Keys) {
            $targetPath = [IO.Path]::GetFullPath($junctions[$linkPath])
            if (Test-Path -LiteralPath $linkPath) {
                $existingLink = Get-Item -LiteralPath $linkPath
                if ($existingLink.LinkType -ne 'Junction' -or
                    [IO.Path]::GetFullPath($existingLink.Target[0]) -ne $targetPath) {
                    throw "Unexpected existing directory at $linkPath; expected a junction to $targetPath"
                }
            } else {
                New-Item -ItemType Junction -Path $linkPath -Target $targetPath | Out-Null
            }
        }
        foreach ($folder in @('plugins', 'config', 'patchers')) {
            $sourceFolder = Join-Path $GameDir "BepInEx\$folder"
            if (Test-Path -LiteralPath $sourceFolder) {
                Copy-Item -LiteralPath $sourceFolder -Destination $workerBep -Recurse -Force
            }
        }
        # Clone once. Subsequent launches retain each worker's own saves/states.
        if (-not (Test-Path -LiteralPath $profileDir)) {
            New-Item -ItemType Directory -Path $profileDir -Force | Out-Null
            foreach ($saveItem in Get-ChildItem -LiteralPath $SaveDataSource) {
                if ($saveItem.Name -notlike 'Player*.log') {
                    Copy-Item -LiteralPath $saveItem.FullName -Destination $profileDir -Recurse
                }
            }
        }
        $workerFolders += [pscustomobject]@{ Directory = $workerDir; Profile = $profileDir; Id = $workerIndex }
    }
}
if ($PrepareOnly) {
    Write-Host "Prepared $Instances worker folder(s) in $trainingRoot. No games or trainer started." -ForegroundColor Green
    return
}

# -------------------------------------------------------------
# 5. Apply Python Server Updates
# -------------------------------------------------------------
if ($serverNeedsUpdate) {
    Stop-Process -Id $listenerProcess.ProcessId
    Wait-Process -Id $listenerProcess.ProcessId -Timeout 10 -ErrorAction SilentlyContinue
    $listener = $null
    Write-Host 'Restarting the trainer with the updated configuration (from its saved checkpoint).' -ForegroundColor Yellow
}

# -------------------------------------------------------------
# 6. Start Server if Not Running
# -------------------------------------------------------------
if (-not $listener) {
    $logsDir = Join-Path $clientDir 'logs'
    New-Item -ItemType Directory -Path $logsDir -Force | Out-Null
    
    # Lace 1's small network is not played from the screen and is fastest on the processor.
    $targetBoss = $Boss
    if (-not $targetBoss) {
        $modConfigFile = Join-Path $GameDir 'BepInEx\config\silksongrl.cfg'
        if ((Test-Path -LiteralPath $modConfigFile) -and
            (Get-Content -LiteralPath $modConfigFile -Raw) -match '(?m)^TargetBoss\s*=\s*(\S+)') { $targetBoss = $Matches[1] }
        else { $targetBoss = 'Lace_1' }
    }
    $serverPython = $pythonExe
    if ($targetBoss -ne 'Lace_1' -and (Test-Path -LiteralPath $gpuPythonExe)) {
        # Really use the card: a driver problem can show up only then.
        $probe = Start-Process -FilePath $gpuPythonExe -WindowStyle Hidden -PassThru -ArgumentList '-c',
            '"import torch; a = torch.ones(64, 64, device=''cuda''); assert (a @ a).sum().item() == 262144"'
        $null = $probe.Handle  # keeps ExitCode readable
        if ($probe.WaitForExit(60000) -and $probe.ExitCode -eq 0) {
            $serverPython = $gpuPythonExe
            Write-Host 'Training on the graphics card.' -ForegroundColor Green
        } else {
            if (-not $probe.HasExited) { $probe.Kill() }
            Write-Host 'The graphics card is not usable right now; training on the processor instead.' -ForegroundColor Yellow
        }
    }

    $server = Start-Process -FilePath $serverPython -ArgumentList '-u', 'launch.py', '--no-game', '--num-envs', $Instances `
        -WorkingDirectory $clientDir -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logsDir 'server.log') `
        -RedirectStandardError (Join-Path $logsDir 'server-error.log')

    $ready = $false
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        Start-Sleep -Seconds 1
        if ($server.HasExited) { 
            throw "Server failed. Check $logsDir\server-error.log" 
        }
        if (Get-NetTCPConnection -LocalPort $config.port -State Listen -ErrorAction SilentlyContinue) {
            $ready = $true
            break
        }
    }
    if (-not $ready) { 
        throw "Server has not started listening. Check $logsDir\server.log" 
    }
}

# -------------------------------------------------------------
# 7. Launch Game
# -------------------------------------------------------------
if ($workerFolders) {
    foreach ($worker in $workerFolders) {
        $startInfo = New-Object System.Diagnostics.ProcessStartInfo
        $startInfo.FileName = Join-Path $worker.Directory 'Hollow Knight Silksong.exe'
        $startInfo.WorkingDirectory = $worker.Directory
        $startInfo.UseShellExecute = $false
        # Explicit log path also keeps Unity's own logs separate.
        $startInfo.Arguments = '-screen-fullscreen 0 -logFile "' + (Join-Path $worker.Directory 'Player.log') + '"'
        $modConfig = Get-Content (Join-Path $worker.Directory 'BepInEx\config\silksongrl.cfg') -Raw
        # Lace 1 is not played from the screen, so its window can be small.
        if ($Boss -eq 'Lace_1' -or (-not $Boss -and $modConfig -match '(?m)^TargetBoss\s*=\s*Lace_1\s*$')) {
            $startInfo.Arguments += ' -screen-width 960 -screen-height 540'
        } else {
            # Unity would otherwise reuse the size of the last game started.
            $startInfo.Arguments += ' -screen-width 1280 -screen-height 720'
        }
        $startInfo.EnvironmentVariables['SILKSONGRL_WORKER_ID'] = [string]$worker.Id
        $startInfo.EnvironmentVariables['SILKSONGRL_DATA_DIR'] = $worker.Profile
        $startInfo.EnvironmentVariables['SILKSONGRL_PORT'] = [string]$config.port
        $startInfo.EnvironmentVariables['SILKSONGRL_SPEED'] = $Speed.ToString([Globalization.CultureInfo]::InvariantCulture)
        $startInfo.EnvironmentVariables['SILKSONGRL_AUTO_START'] = $(if ($AutoStart) { '1' } else { '0' })
        if ($Boss) { $startInfo.EnvironmentVariables['SILKSONGRL_BOSS'] = $Boss }
        if ($PSBoundParameters.ContainsKey('Savestate')) { $startInfo.EnvironmentVariables['SILKSONGRL_SAVESTATE'] = [string]$Savestate }
        $startInfo.EnvironmentVariables['SteamAppId'] = '1030300'
        $startInfo.EnvironmentVariables['SteamGameId'] = '1030300'
        $gameProcess = [Diagnostics.Process]::Start($startInfo)
        Write-Host "Worker $($worker.Id): PID $($gameProcess.Id), saves $($worker.Profile)" -ForegroundColor Cyan
    }
}

Write-Host "Shared trainer: port $($config.port), $Instances worker(s), target speed $($Speed)x. Logs: $clientDir\logs" -ForegroundColor Green
if ($AutoStart) { Write-Host 'Each new game goes straight into the fight and starts the agent by itself.' }
else { Write-Host 'In each window, load any save and press P; the mod loads the fight itself (or use -AutoStart).' }
Write-Host 'P pauses that game''s agent; press P again to resume. If a game closes, run this launcher again to restart just that one.'
Write-Host "TensorBoard: & '$clientDir\.venv\Scripts\tensorboard.exe' --logdir '$clientDir\logs\training'  then open http://localhost:6006"
