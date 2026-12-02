param(
    [string]$JavaHomePath = $env:JAVA_HOME,
    [string]$PythonPath = "python",
    [switch]$Volume,
    [switch]$HalfDiameter
)
$ErrorActionPreference = 'Stop'
$tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
$work = Join-Path $tempRoot ("jdll-proposals-" + [Guid]::NewGuid().ToString("N"))
$classes = New-Item -ItemType Directory -Path (Join-Path $work "classes") -Force
$raw = New-Item -ItemType Directory -Path (Join-Path $work "raw") -Force
$java = Join-Path $JavaHomePath "bin/java.exe"
$sources = @((Join-Path $PSScriptRoot "ProposalBenchmark.java"))
$entry = 'ProposalBenchmark'
$reportRoot = $PSScriptRoot
if ($Volume) {
    $reportRoot = Join-Path $PSScriptRoot 'volume'
    $sources += Join-Path $reportRoot 'VolumeBenchmark.java'
    $entry = 'VolumeBenchmark'
}
$jvmOptions = @()
$reportOptions = @()
$resultRoot = $reportRoot
if ($HalfDiameter) {
    $jvmOptions += '-Djdll.halfDiameter=true'
    $reportOptions += '--half-diameter'
    $resultRoot = Join-Path $reportRoot 'half-diameter'
}
& (Join-Path $JavaHomePath "bin/javac.exe") -d $classes.FullName @sources
if ($LASTEXITCODE) { throw "Compilation failed. See $work" }
foreach ($variant in 'E-greedy','H-swap','C-swap','F-greedy','D-swap','A-greedy','K-greedy','B-greedy','C-greedy','E-swap','A-swap','D-greedy','K-swap','H-greedy','B-swap') {
    $method, $selector = $variant.Split('-')
    & $java @jvmOptions -Xms32m -Xmx256m -XX:+UseSerialGC -cp $classes.FullName $entry $method $selector $raw.FullName
    if ($LASTEXITCODE) { throw "Variant $variant failed. See $work" }
}
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
$javaRelease = Get-Content -LiteralPath (Join-Path $JavaHomePath "release") -Raw | ConvertFrom-StringData
$machine = "Windows $env:PROCESSOR_ARCHITECTURE, $cpu, $($javaRelease.IMPLEMENTOR.Trim([char]34)) JDK $($javaRelease.JAVA_VERSION.Trim([char]34))"
& $PythonPath (Join-Path $reportRoot "report.py") $raw.FullName (Join-Path $resultRoot "results") --machine $machine @reportOptions
if ($LASTEXITCODE) { throw "Report generation failed. See $work" }
$resolved = (Resolve-Path -LiteralPath $work).Path
if ([IO.Path]::GetDirectoryName($resolved).TrimEnd('\') -ne $tempRoot.TrimEnd('\') -or
        [IO.Path]::GetFileName($resolved) -notmatch '^jdll-proposals-[0-9a-f]{32}$') {
    throw "Unexpected scratch directory $resolved"
}
Remove-Item -LiteralPath $resolved -Recurse -Force
