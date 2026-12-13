
#Requires -Version 7.0

[CmdletBinding()]
param(
    [string]$BasaltRoot = $PSScriptRoot,
    [string]$ModelDir = "",
    [string]$Exe = ""
)

$ErrorActionPreference = "Stop"

# ============================================================
# Configuration
# ============================================================

$BasaltRoot = (Resolve-Path $BasaltRoot).Path

if (-not $ModelDir) {
    $ModelDir = Join-Path $BasaltRoot "models"
}

$ProfileDir = Join-Path $BasaltRoot ".basalt-wizard"
$LastConfig = Join-Path $ProfileDir "last.json"
$PythonExe = Join-Path $BasaltRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        throw "Python 3.12 or newer is required to read serving profiles."
    }
    $PythonExe = $pythonCommand.Source
}

New-Item -ItemType Directory -Path $ProfileDir -Force |
    Out-Null

# Conservative defaults for an 8 GiB GPU / 64 GiB RAM system.
$Defaults = @{
    Context       = 8192
    Port          = 8080
    VramReserve   = 1024
    RamReserve    = 8192
    MaxRunning    = 1
    RamCache      = 0
    DiskCache     = 0
}

# ============================================================
# Terminal UI helpers
# ============================================================

function Show-Header {
    param([string]$Title)

    Write-Host ""
    Write-Host ("=" * 64) -ForegroundColor DarkCyan
    Write-Host " BASALT-86 / $Title" -ForegroundColor Cyan
    Write-Host ("=" * 64) -ForegroundColor DarkCyan
    Write-Host ""
}

function Show-Section {
    param([string]$Title)

    Write-Host ""
    Write-Host "  $Title" -ForegroundColor Cyan
    Write-Host ("  " + "-" * 48) -ForegroundColor DarkGray
}

function Read-Value {
    param(
        [string]$Label,
        [string]$Default = ""
    )

    $prompt = $Label

    if ($Default -ne "") {
        $prompt += " [$Default]"
    }

    $value = Read-Host $prompt

    if ([string]::IsNullOrWhiteSpace($value)) {
        return $Default
    }

    return $value.Trim()
}

function Read-Number {
    param(
        [string]$Label,
        [int]$Default,
        [int]$Min = 0,
        [int]$Max = [int]::MaxValue
    )

    while ($true) {
        $value = Read-Value $Label "$Default"
        $number = 0

        if (
            [int]::TryParse($value, [ref]$number) -and
            $number -ge $Min -and
            $number -le $Max
        ) {
            return $number
        }

        Write-Host "Enter a number from $Min to $Max." `
            -ForegroundColor Yellow
    }
}

function Read-Menu {
    param(
        [string]$Title,
        [string[]]$Options,
        [int]$Default = 0
    )

    Write-Host ""
    Write-Host $Title -ForegroundColor Cyan

    for ($i = 0; $i -lt $Options.Count; $i++) {
        $marker = if ($i -eq $Default) { "*" } else { " " }

        Write-Host (
            " {0} [{1}] {2}" -f $marker, ($i + 1), $Options[$i]
        )
    }

    $choice = Read-Number `
        "Selection" ($Default + 1) 1 $Options.Count

    return ($choice - 1)
}

function Read-YesNo {
    param(
        [string]$Label,
        [bool]$Default = $false
    )

    $hint = if ($Default) { "Y/n" } else { "y/N" }

    while ($true) {
        $value = (Read-Host "$Label [$hint]").Trim()

        if (-not $value) {
            return $Default
        }

        switch ($value.ToLowerInvariant()) {
            "y"   { return $true }
            "yes" { return $true }
            "n"   { return $false }
            "no"  { return $false }
        }
    }
}

function Read-Choice {
    param(
        [string]$Label,
        [string[]]$Options
    )

    $choice = Read-Menu $Label $Options
    return $Options[$choice]
}

function Format-Argument {
    param([string]$Value)

    # PowerShell-safe quoting for the command preview.
    return "'" + $Value.Replace("'", "''") + "'"
}

# ============================================================
# Executable discovery
# ============================================================

function Find-Basalt {
    if ($Exe) {
        return (Resolve-Path -LiteralPath $Exe).Path
    }

    $candidates = @(
        (Join-Path $BasaltRoot "bin\basalt.exe")
        (Join-Path $BasaltRoot "build\bin\basalt.exe")
        (Join-Path $BasaltRoot "build\Release\basalt.exe")
        (Join-Path $BasaltRoot "build\basalt.exe")
        (Join-Path $BasaltRoot "basalt.exe")
    )

    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }

    $command = Get-Command basalt.exe -ErrorAction SilentlyContinue

    if ($command) {
        return $command.Source
    }

    while ($true) {
        $path = (Read-Host "Path to basalt.exe").Trim('"')

        if (Test-Path -LiteralPath $path -PathType Leaf) {
            return (Resolve-Path -LiteralPath $path).Path
        }

        Write-Host "Executable not found." -ForegroundColor Yellow
    }
}

$BasaltExe = Find-Basalt

# ============================================================
# Hardware information
# ============================================================

function Show-Hardware {
    Show-Section "Hardware"

    $smi = Get-Command nvidia-smi.exe `
        -ErrorAction SilentlyContinue

    if ($smi) {
        & $smi.Source `
            "--query-gpu=index,name,memory.total,memory.free,driver_version" `
            "--format=csv" 2>$null
    }
    else {
        Write-Host "nvidia-smi not found." -ForegroundColor Yellow
    }

    try {
        $system = Get-CimInstance Win32_ComputerSystem
        $ram = [math]::Round($system.TotalPhysicalMemory / 1GB, 1)

        Write-Host "System RAM: $ram GiB"
    }
    catch {
        Write-Host "System RAM could not be queried."
    }

    Write-Host "Executable: $BasaltExe"
}

# ============================================================
# Model selection
# ============================================================

function Select-Model {
    $files = @()

    if (Test-Path -LiteralPath $ModelDir -PathType Container) {
        $files = @(
            Get-ChildItem -LiteralPath $ModelDir `
                -Filter "*.basalt" -File -Recurse `
                -ErrorAction SilentlyContinue |
                Sort-Object Name, FullName
        )
    }

    $options = @(
        foreach ($file in $files) {
            $size = "{0:N1}" -f ($file.Length / 1GB)
            $relative = [IO.Path]::GetRelativePath(
                $ModelDir, $file.FullName
            )

            "$relative ($size GiB)"
        }
    )

    $options += "Enter a model path manually"

    $index = Read-Menu "Select model" $options

    if ($index -lt $files.Count) {
        return $files[$index].FullName
    }

    while ($true) {
        $path = (Read-Host "Model file path").Trim('"')

        if (Test-Path -LiteralPath $path -PathType Leaf) {
            return (Resolve-Path -LiteralPath $path).Path
        }

        Write-Host "Model file not found." -ForegroundColor Yellow
    }
}

# ============================================================
# Advanced JSON overrides
# ============================================================

function Add-JsonOverrides {
    param(
        [System.Collections.IDictionary]$Target,
        [string]$Label
    )

    if (-not (Read-YesNo "Add custom $Label settings?")) {
        return
    }

    Write-Host "Enter a one-line JSON object."
    Write-Host 'Example: {"pool-workers":8,"spec":4}'
    Write-Host "Existing keys will be overridden."

    while ($true) {
        $raw = Read-Host "JSON"

        if (-not $raw.Trim()) {
            return
        }

        try {
            $extra = ConvertFrom-Json $raw -AsHashtable

            if ($extra -isnot [System.Collections.IDictionary]) {
                throw "Expected a JSON object."
            }

            foreach ($key in $extra.Keys) {
                $Target[$key] = $extra[$key]
            }

            return
        }
        catch {
            Write-Host "Invalid JSON: $_" -ForegroundColor Yellow
        }
    }
}

# ============================================================
# Model configuration wizard
# ============================================================

function New-ModelConfig {

    Show-Section "Model selection"

    $modelPath = Select-Model

    $model = [ordered]@{
        model = $modelPath
        alias = Read-Value "API model alias" (
            [IO.Path]::GetFileNameWithoutExtension($modelPath)
        )
    }

    Show-Section "GPU allocation"

    $model["gpu"] = Read-Value "GPU index or indices" "0"

    if (
        $model["gpu"] -eq "all" -or
        $model["gpu"].Contains(",")
    ) {
        $model["gpu-mode"] = Read-Choice "Multi-GPU mode" @(
            "peer", "split", "tensor", "pool"
        )

        $share = Read-Value "GPU share (blank = automatic)"

        if ($share) {
            $model["gpu-share"] = $share
        }
    }

    Show-Section "Context and KV cache"

    $model["max-context"] = Read-Number `
        "Maximum context tokens" $Defaults.Context 512

    $kv = Read-Choice "KV cache format" @(
        "default",
        "int8",
        "fp16",
        "fp8",
        "q4_0",
        "k8v4",
        "k8v5",
        "nvfp4"
    )

    if ($kv -ne "default") {
        $model["kv"] = $kv
    }

    Show-Section "Speculative decoding"

    $spec = Read-Choice "Speculative decoding" @(
        "Model default",
        "Disabled",
        "Custom window"
    )

    switch ($spec) {
        "Disabled" {
            $model["spec"] = 0
        }

        "Custom window" {
            $model["spec"] = Read-Number "Draft window" 8 1
        }
    }

    if ($spec -ne "Disabled") {
        $drafter = Read-Choice "Drafter" @(
            "Model default",
            "mtp",
            "dflash2"
        )

        if ($drafter -ne "Model default") {
            $model["drafter"] = $drafter
        }
    }

    Show-Section "Concurrency and vision"

    $slots = Read-Number `
        "Maximum concurrent requests" $Defaults.MaxRunning 1 64

    # Leaving the default unset also accommodates single-slot models.
    if ($slots -gt 1) {
        $model["max-running"] = $slots
    }

    $vision = Read-Choice "Vision encoder" @(
        "off",
        "dynamic",
        "cpu",
        "GPU index"
    )

    if ($vision -eq "GPU index") {
        $model["vision"] = Read-Number "Vision GPU" 0
    }
    elseif ($vision -ne "off") {
        $model["vision"] = $vision
    }

    Show-Section "Optional model-specific settings"

    if (Read-YesNo "Configure expert caching and PLE?") {

        $experts = Read-Value `
            "GPU expert cache (auto or integer)" "auto"

        if ($experts -ne "auto") {
            $count = 0

            if (
                -not [int]::TryParse($experts, [ref]$count) -or
                $count -lt 0
            ) {
                throw "Invalid expert cache count: $experts"
            }

            $model["expert-cache"] = $count
        }

        $resident = Read-Choice "Resident experts" @(
            "Model default", "Enabled", "Disabled"
        )

        if ($resident -ne "Model default") {
            $model["resident-experts"] = ($resident -eq "Enabled")
        }

        $budget = Read-Number `
            "Resident expert budget GiB (0 = automatic)" 0

        if ($budget -gt 0) {
            $model["resident-budget-gib"] = $budget
        }

        $ple = Read-Choice "PLE / n-gram table storage" @(
            "Model default", "direct", "ram"
        )

        if ($ple -ne "Model default") {
            $model["ple-io"] = $ple
        }
    }

    Add-JsonOverrides $model "model"

    return $model
}

# ============================================================
# Server and engine configuration
# ============================================================

function New-ServingConfig {

    $models = [System.Collections.Generic.List[object]]::new()

    do {
        $models.Add((New-ModelConfig))
    }
    while (Read-YesNo "Add another model to this server?")

    Show-Section "Shared engine settings"

    $engine = [ordered]@{
        "vram-reserve-mib" = Read-Number `
            "VRAM reserve MiB" $Defaults.VramReserve

        "ram-reserve-mib" = Read-Number `
            "RAM reserve MiB" $Defaults.RamReserve
    }

    Show-Section "Conversation caching"

    $ramCache = Read-Number `
        "RAM conversation cache MiB" $Defaults.RamCache

    $diskCache = Read-Number `
        "SSD conversation cache MiB" $Defaults.DiskCache

    if ($ramCache -gt 0) {
        $engine["conversation-cache-mib"] = $ramCache

        $engine["conversation-cache-slots"] = Read-Number `
            "Maximum parked conversations" 4 1
    }

    if ($diskCache -gt 0) {
        $engine["conversation-cache-disk-mib"] = $diskCache

        $engine["conversation-cache-disk-queue-mib"] = Read-Number `
            "Disk cache staging RAM MiB" 4096 1

        $cacheDir = Read-Value "Cache directory (blank = default)"

        if ($cacheDir) {
            $engine["conversation-cache-dir"] =
                [IO.Path]::GetFullPath($cacheDir)
        }
    }

    Add-JsonOverrides $engine "shared engine"

    Show-Section "HTTP API server"

    $server = [ordered]@{
        host = Read-Value "Listen address" "127.0.0.1"
        port = Read-Number "HTTP port" $Defaults.Port 1 65535
    }

    if (Read-YesNo "Lazy model loading?") {
        $server["lazy"] = $true
    }

    Add-JsonOverrides $server "server"

    return [ordered]@{
        version = 2
        models  = $models.ToArray()
        engine  = $engine
        server  = $server
    }
}

# ============================================================
# Profile management
# ============================================================

function Save-Config {
    param(
        [System.Collections.IDictionary]$Config,
        [string]$Path
    )

    $Config |
        ConvertTo-Json -Depth 32 |
        Set-Content -LiteralPath $Path -Encoding utf8NoBOM

    Write-Host "Saved: $Path" -ForegroundColor DarkGray
}

function Read-ServingProfile {
    param([string]$Path)

    Push-Location $BasaltRoot
    try {
        $output = @(& $PythonExe -m serve.config_cli --config $Path 2>&1)
        $exitCode = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }

    $text = $output -join [Environment]::NewLine
    if ($exitCode -ne 0) {
        throw $text.Trim()
    }

    return ConvertFrom-Json -InputObject $text -AsHashtable
}

function Select-Profile {

    $profiles = @(
        Get-ChildItem -LiteralPath $ProfileDir `
            -File |
            Where-Object {
                $_.Extension -in @(".json", ".jsonc") -and (
                    $_.Name -in @("last.json", "last.jsonc") -or
                    $_.Name -like "*.profile.json" -or
                    $_.Name -like "*.profile.jsonc"
                )
            } |
            Sort-Object Name
    )

    $options = @(
        "Create a new serving configuration"
    )

    foreach ($profile in $profiles) {
        $options += "Load: $($profile.BaseName -replace '\.profile$','')"
    }

    $options += "Exit"

    $selection = Read-Menu "Serving profiles" $options

    if ($selection -eq 0) {
        return New-ServingConfig
    }

    if ($selection -eq ($options.Count - 1)) {
        return $null
    }

    $path = $profiles[$selection - 1].FullName

    $config = Read-ServingProfile $path

    Write-Host "Loaded $path" -ForegroundColor Green

    if (Read-YesNo "Change settings before serving?") {

        $config.server["port"] = Read-Number `
            "HTTP port" $config.server.port 1 65535

        foreach ($model in $config.models) {

            Show-Section "Edit $($model.alias)"

            $context = if ($model["max-context"]) {
                $model["max-context"]
            }
            else {
                $Defaults.Context
            }

            $model["max-context"] = Read-Number `
                "Maximum context" $context 512

            Add-JsonOverrides $model "model"
        }

        Add-JsonOverrides $config.engine "shared engine"
        Add-JsonOverrides $config.server "server"
    }

    return $config
}

# ============================================================
# Additional CLI arguments
# ============================================================

function Read-ExtraArguments {

    if (-not (Read-YesNo "Supply additional CLI arguments?")) {
        return
    }

    Write-Host "Enter arguments as a JSON string array."
    Write-Host 'Example: ["--spec","4","--pool-workers","8"]'
    Write-Host "CLI arguments override JSON settings globally."

    while ($true) {
        $raw = Read-Host "Arguments"

        if (-not $raw.Trim()) {
            return
        }

        try {
            $parsed = ConvertFrom-Json $raw -NoEnumerate

            if ($parsed -isnot [array]) {
                throw "Expected a JSON array."
            }

            foreach ($value in $parsed) {
                if ($value -isnot [string]) {
                    throw "Every argument must be a string."
                }
            }

            # Return individual arguments without shell evaluation.
            return $parsed
        }
        catch {
            Write-Host "Invalid arguments: $_" `
                -ForegroundColor Yellow
        }
    }
}

# ============================================================
# Server launcher
# ============================================================

function Start-BasaltServer {
    param([System.Collections.IDictionary]$Config)

    Show-Section "Configuration preview"

    $Config | ConvertTo-Json -Depth 32 | Write-Host

    $extraArgs = @(Read-ExtraArguments)

    $listenAddress = [string]$Config.server.host
    $port = $Config.server.port

    $arguments = @(
        "serve",
        "--config",
        $LastConfig
    )

    # Prevent accidental unauthenticated network exposure.
    # Also require authentication if raw arguments are supplied,
    # because those arguments can override the configured address.
    if (
        $listenAddress -notin @("127.0.0.1", "::1", "localhost") -or
        $extraArgs.Count -gt 0
    ) {
        Write-Host ""
        Write-Host "API authentication required." `
            -ForegroundColor Yellow

        $keyFile = (Read-Host "Path to API key file").Trim('"')

        if (-not (Test-Path -LiteralPath $keyFile -PathType Leaf)) {
            throw "API key file not found."
        }

        $arguments += @(
            "--api-key-file",
            (Resolve-Path -LiteralPath $keyFile).Path
        )
    }

    $arguments += $extraArgs

    Show-Section "Launch command"

    $command = "& " + (Format-Argument $BasaltExe)

    foreach ($argument in $arguments) {
        $command += " " + (Format-Argument $argument)
    }

    Write-Host $command -ForegroundColor Green

    $displayHost = if (
        $listenAddress -in @("0.0.0.0", "::")
    ) {
        "127.0.0.1"
    }
    elseif ($listenAddress.Contains(":")) {
        "[$listenAddress]"
    }
    else {
        $listenAddress
    }

    $baseUrl = "http://${displayHost}:${port}"

    Write-Host ""
    Write-Host "Web UI:    $baseUrl"
    Write-Host "OpenAI:    $baseUrl/v1"
    Write-Host "Anthropic: $baseUrl"
    Write-Host "Health:    $baseUrl/health"
    Write-Host "Metrics:   $baseUrl/metrics"

    if ($extraArgs.Count -gt 0) {
        Write-Host "CLI overrides may change these endpoints." `
            -ForegroundColor Yellow
    }

    $action = Read-Menu "Action" @(
        "Launch",
        "Save named profile and launch",
        "Save named profile only",
        "Cancel"
    )

    if ($action -eq 3) {
        return
    }

    if ($action -in @(1, 2)) {
        $name = Read-Value "Profile name" "default"

        $safeName = $name -replace '[^a-zA-Z0-9_-]', '_'

        $profilePath = Join-Path `
            $ProfileDir "$safeName.profile.json"

        if (
            (Test-Path -LiteralPath $profilePath) -and
            -not (Read-YesNo "Overwrite existing profile?")
        ) {
            return
        }

        Save-Config $Config $profilePath
    }

    Save-Config $Config $LastConfig

    if ($action -eq 2) {
        return
    }

    Show-Section "Starting server - Ctrl+C to stop"

    Push-Location $BasaltRoot

    try {
        & $BasaltExe @arguments

        Write-Host ""
        Write-Host "Basalt exited with code $LASTEXITCODE." `
            -ForegroundColor Yellow
    }
    finally {
        Pop-Location
    }
}

# ============================================================
# Main loop
# ============================================================

while ($true) {

    Clear-Host
    Show-Header "Serving Wizard"
    Show-Hardware

    try {
        $config = Select-Profile

        if ($null -eq $config) {
            break
        }

        Start-BasaltServer $config
    }
    catch {
        Write-Host ""
        Write-Host "Error: $_" -ForegroundColor Red
    }

    Write-Host ""
    [void](Read-Host "Press Enter to return to the menu")
}
