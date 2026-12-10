[CmdletBinding()]
param(
    [string] $RepoPath,
    [ValidatePattern('^build-[a-zA-Z0-9_-]+$')]
    [string] $BuildName = 'build-sm86-first-run-msvc',
    [ValidateRange(1, 256)]
    [int] $Jobs = 6,
    [switch] $Clean,
    [switch] $SkipTests,
    [switch] $ConfigureOnly
)

$ErrorActionPreference = 'Stop'

function Find-Tool {
    param([string] $Name, [string[]] $FallbackPaths)
    $command = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($command) { return $command.Source }
    foreach ($path in $FallbackPaths) {
        if (Test-Path -LiteralPath $path -PathType Leaf) { return $path }
    }
}

function Invoke-Checked {
    param([string] $Program, [string[]] $Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$(Split-Path -Leaf $Program) exited with code $LASTEXITCODE."
    }
}

function Test-SamePath {
    param([string] $Left, [string] $Right)
    return $Left.Replace('/', '\') -ieq $Right.Replace('/', '\')
}

function Test-CachedCompiler {
    param([string] $Cached, [string] $Compiler)
    return $Cached -iin @('cl', 'cl.exe') -or (Test-SamePath $Cached $Compiler)
}

function Get-StaleCacheReason {
    param([string] $Build, [string] $Repo, [string] $Cl, [string] $Nvcc, [string] $Ninja)

    $cacheFile = Join-Path $Build 'CMakeCache.txt'
    if (!(Test-Path -LiteralPath $cacheFile -PathType Leaf)) {
        return 'CMakeCache.txt is missing'
    }
    $cache = @{}
    foreach ($line in Get-Content -LiteralPath $cacheFile) {
        if ($line -match '^([A-Za-z_][A-Za-z0-9_]*):[^=]+=(.*)$') {
            $cache[$Matches[1]] = $Matches[2]
        }
    }
    if ($cache['CMAKE_GENERATOR'] -ne 'Ninja') { return 'the cached generator is incompatible' }
    if (!(Test-CachedCompiler $cache['CMAKE_C_COMPILER'] $Cl) -or
        !(Test-CachedCompiler $cache['CMAKE_CXX_COMPILER'] $Cl)) {
        return "the cached C/C++ compilers are '$($cache['CMAKE_C_COMPILER'])' and '$($cache['CMAKE_CXX_COMPILER'])'"
    }
    if ($cache['CMAKE_CUDA_HOST_COMPILER'] -and !(Test-CachedCompiler $cache['CMAKE_CUDA_HOST_COMPILER'] $Cl)) {
        return 'the cached CUDA host compiler is incompatible'
    }
    if (!(Test-SamePath $cache['CMAKE_CUDA_COMPILER'] $Nvcc) -or
        !(Test-SamePath $cache['CMAKE_MAKE_PROGRAM'] $Ninja)) {
        return 'the cached CUDA or Ninja executable has changed'
    }
    if (!(Test-SamePath $cache['CMAKE_HOME_DIRECTORY'] $Repo) -or
        !(Test-SamePath $cache['CMAKE_CACHEFILE_DIR'] $Build)) {
        return 'the cached source or build directory has moved'
    }
    if ($cache['CMAKE_TOOLCHAIN_FILE'] -or $cache['CMAKE_CUDA_ARCHITECTURES'] -ne '86') {
        return 'the cache was configured with a different toolchain or GPU target'
    }
}

$mutex = $null
$locked = $false
$locationPushed = $false
$phase = 'Setup'
try {
    if (!$RepoPath) {
        $RepoPath = if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'docs\ampere\first-run.md') -PathType Leaf) {
            $PSScriptRoot
        } else {
            Join-Path (Split-Path -Parent $PSScriptRoot) 'basalt-86'
        }
    }
    $repo = (Resolve-Path -LiteralPath $RepoPath).ProviderPath
    if (!(Test-Path -LiteralPath (Join-Path $repo 'docs\ampere\first-run.md') -PathType Leaf)) {
        throw "No Basalt-86 checkout found at '$repo'. Use -RepoPath to select it."
    }

    $build = Join-Path $repo $BuildName
    if ((Split-Path -Parent ([IO.Path]::GetFullPath($build))) -ine $repo) {
        throw 'The build directory must be a direct child of the Basalt-86 checkout.'
    }
    $mutexName = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($repo.ToUpperInvariant())).Replace('/', '_')
    $mutex = [Threading.Mutex]::new($false, "Local\Basalt86Build-$mutexName")
    try { $locked = $mutex.WaitOne(0) }
    catch [Threading.AbandonedMutexException] { $locked = $true }
    if (!$locked) { throw "Another launcher build is in progress for '$repo'." }
    Push-Location -LiteralPath $repo
    $locationPushed = $true

    $vswhere = Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (!(Test-Path -LiteralPath $vswhere -PathType Leaf)) {
        throw 'Visual Studio Installer was not found. Install Visual Studio 2022 Build Tools with Desktop development with C++ and a Windows SDK.'
    }
    $vs = & $vswhere -latest -products '*' -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($LASTEXITCODE -ne 0 -or !$vs) {
        throw 'Visual Studio 2022 x64 C++ build tools were not found. Enable Desktop development with C++ in Visual Studio Installer.'
    }
    & (Join-Path $vs 'Common7\Tools\Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
    $cl = Find-Tool 'cl.exe'
    if (!$cl -or $cl -notmatch '\\Host(?:X64|amd64)\\x64\\cl\.exe$' -or !$env:WindowsSdkDir) {
        throw 'An x64 MSVC compiler and Windows SDK are required. Check the C++ workload in Visual Studio Installer.'
    }

    $nvcc = Find-Tool 'nvcc.exe'
    if (!$nvcc -and $env:CUDA_PATH) { $nvcc = Find-Tool 'nvcc.exe' @((Join-Path $env:CUDA_PATH 'bin\nvcc.exe')) }
    if (!$nvcc) { throw 'NVIDIA CUDA Toolkit 13 or newer is required. Install it and reopen the launcher.' }
    $cudaVersion = (& $nvcc --version) -join ' '
    if ($LASTEXITCODE -ne 0 -or $cudaVersion -notmatch 'release (\d+)\.' -or [int]$Matches[1] -lt 13) {
        throw "CUDA Toolkit 13 or newer is required. Found '$nvcc'."
    }

    $uv = Find-Tool 'uv.exe' @((Join-Path $env:USERPROFILE '.local\bin\uv.exe'))
    if (!$uv) { throw 'uv was not found. Install it with winget install --id astral-sh.uv -e, then reopen the launcher.' }
    $venv = Join-Path $repo '.venv'
    $python = Join-Path $venv 'Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
        if (Test-Path -LiteralPath $venv) {
            throw "The virtual environment at '$venv' is incomplete. Move it aside and relaunch to recreate it."
        }
        Invoke-Checked $uv @('venv', '--python', '3.12', $venv)
    }
    Invoke-Checked $python @('-c', 'import sys; assert sys.version_info >= (3, 12), "Basalt needs Python 3.12 or newer"')
    Write-Host 'Installing or checking Python dependencies...'
    Invoke-Checked $uv @('pip', 'install', '--python', $python, '-r', (Join-Path $repo 'requirements.txt'))

    $venvScripts = Split-Path -Parent $python
    $localBin = Join-Path $env:USERPROFILE '.local\bin'
    $cmake = Find-Tool 'cmake.exe' @((Join-Path $venvScripts 'cmake.exe'))
    $ninja = Find-Tool 'ninja.exe' @((Join-Path $localBin 'ninja.exe'), (Join-Path $venvScripts 'ninja.exe'))
    $buildDeps = @()
    if (!$cmake) { $buildDeps += 'cmake>=3.24' }
    if (!$ninja) { $buildDeps += 'ninja' }
    if ($buildDeps.Count) {
        Invoke-Checked $uv (@('pip', 'install', '--python', $python) + $buildDeps)
        if (!$cmake) { $cmake = Join-Path $venvScripts 'cmake.exe' }
        if (!$ninja) { $ninja = Join-Path $venvScripts 'ninja.exe' }
    }
    $ctest = Join-Path (Split-Path -Parent $cmake) 'ctest.exe'
    if (!$SkipTests -and !$ConfigureOnly -and !(Test-Path -LiteralPath $ctest -PathType Leaf)) {
        throw "CTest was not found beside '$cmake'. Reinstall CMake with CTest."
    }

    $existingBuild = Get-Item -LiteralPath $build -ErrorAction SilentlyContinue
    if ($existingBuild) {
        if (!$existingBuild.PSIsContainer -or ($existingBuild.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Expected an ordinary directory at '$build'."
        }
        $reason = if ($Clean) { 'a clean build was requested' }
                  else { Get-StaleCacheReason $build $repo $cl $nvcc $ninja }
        if ($reason) {
            $saved = "$build.saved-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')"
            if (Test-Path -LiteralPath $saved) { throw "Cannot archive the build because '$saved' already exists." }
            Write-Host "Saving old build because $reason."
            Move-Item -LiteralPath $build -Destination $saved
            Write-Host "Saved at $saved"
        }
    }

    $testing = if ($SkipTests) { 'OFF' } else { 'ON' }
    $phase = 'Configure'
    Write-Host "Configuring $build"
    Invoke-Checked $cmake @(
        '-S', $repo, '-B', $build, '-G', 'Ninja',
        "-DCMAKE_MAKE_PROGRAM:FILEPATH=$ninja",
        '-DCMAKE_C_COMPILER=cl', '-DCMAKE_CXX_COMPILER=cl',
        "-DCMAKE_CUDA_COMPILER:FILEPATH=$nvcc",
        '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CUDA_ARCHITECTURES=86',
        '-DBASALT_MODELS=qwen4exp;inkling2', "-DBUILD_TESTING=$testing", '-DWERROR=OFF',
        "-DPython3_EXECUTABLE:FILEPATH=$python"
    )
    if ($ConfigureOnly) { return }

    $phase = 'Build'
    Write-Host "Building with $Jobs parallel jobs..."
    Invoke-Checked $cmake @('--build', $build, '--parallel', "$Jobs")
    $phase = 'Binary check'
    $binary = Join-Path $repo 'bin\basalt.exe'
    Invoke-Checked $binary @('--version')
    Write-Host "Built $binary" -ForegroundColor Green

    if (!$SkipTests) {
        $phase = 'Tests'
        Write-Host 'Running CPU tests...'
        Invoke-Checked $ctest @('--test-dir', $build, '-L', 'cpu', '-LE', 'avx512', '--parallel', "$Jobs", '--timeout', '300', '--output-on-failure')
    }
}
catch {
    Write-Host "$($phase) failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
finally {
    if ($locationPushed) { Pop-Location }
    if ($locked) { $mutex.ReleaseMutex() }
    if ($mutex) { $mutex.Dispose() }
}
