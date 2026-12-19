[CmdletBinding()]
param(
    [switch]$DryRun,
    [int]$QuietSeconds = -1,
    [int]$PollSeconds = -1,
    [switch]$Once,
    [string]$ConfigPath = ''
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$StateDir = Join-Path $RepoRoot '.auto-git'
$StopFile = Join-Path $StateDir 'STOP'
$CompleteFile = Join-Path $StateDir 'TASK-COMPLETE'
$TaskPathsFile = Join-Path $StateDir 'TASK-PATHS'
$LogFile = Join-Path $StateDir 'auto-git.log'
$Config = [ordered]@{
    quietSeconds = 20; pollSeconds = 2; branch = 'main'; remote = 'origin'
    backendTest = @{ executable = $(if ($IsWindows) { 'python' } else { './backend/.venv/bin/python' }); arguments = @('-m','pytest','backend/tests','-q') }
    frontendLint = @{ executable = 'npm'; arguments = @('run','lint') }
    frontendBuild = @{ executable = 'npm'; arguments = @('run','build') }
}
if (-not $ConfigPath) { $ConfigPath = Join-Path $PSScriptRoot 'auto-git-config.json' }
if (Test-Path -LiteralPath $ConfigPath) {
    try { $loaded = Get-Content -LiteralPath $ConfigPath -Raw | ConvertFrom-Json; foreach ($p in $loaded.PSObject.Properties) { $Config[$p.Name] = $p.Value } }
    catch { Write-Error 'Configuration could not be parsed.'; exit 2 }
}
if ($QuietSeconds -ge 0) { $Config.quietSeconds = $QuietSeconds }
if ($PollSeconds -ge 0) { $Config.pollSeconds = $PollSeconds }
$TargetBranch = [string]$Config.branch
$RemoteName = [string]$Config.remote
$Excluded = @('^\.auto-git/', '(^|/)\.git/', '(^|/)node_modules/', '(^|/)\.next/', '(^|/)(\.venv|venv)/', '(^|/)(__pycache__|\.pytest_cache)/', '(^|/)(dist|build|out|coverage|\.turbo)/')
$SecretName = '(?i)(^|/)(\.env(?:\..*)?|[^/]*(credential|secret|token|private[-_]?key|id_rsa|id_ed25519)[^/]*)(/|$)|\.(pem|p12|pfx|key|keystore)$'
$PrivateName = '(?i)(^|/)(private|personal|dataset|datasets|photos?|images?)(/|$)|\.(jpg|jpeg|png|webp|heic|raw|tif|tiff|bmp|gif|avif|dng|zip|7z|rar|tar|gz|parquet|h5|hdf5|pt|pth|ckpt|npz|npy)$'
$SecretContent = '(?i)(-----BEGIN ([A-Z ]+ )?PRIVATE KEY-----|\b(api[_-]?key|client[_-]?secret|access[_-]?token|refresh[_-]?token|auth[_-]?token|password)\s*[:=]\s*["''][^"'']{6,})'
New-Item -ItemType Directory -Path $StateDir -Force | Out-Null
$MonitorLock = $null
try {
    $MonitorLock = [System.IO.File]::Open((Join-Path $StateDir 'monitor.lock'), [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
} catch [System.IO.IOException] {
    Write-Host 'Auto Git monitor is already running for this repository; this instance will exit without processing markers.'
    exit 0
}

function Write-Log([string]$Message) {
    # Never log tool output or file contents; messages contain fixed text and hashes only.
    $line = '{0} {1}' -f (Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK'), $Message
    Add-Content -LiteralPath $LogFile -Value $line
    Write-Host $line
}
function Invoke-Git([string[]]$GitArgs, [switch]$AllowFailure) {
    $bytes = Invoke-GitBytes (@('-C',$RepoRoot) + $GitArgs) $null -AllowFailure:$AllowFailure
    $code = $script:LastGitExitCode
    return ,@{ Code = $code; Output = @([Text.Encoding]::UTF8.GetString($bytes) -split "`r?`n" | Where-Object { $_ -ne '' }) }
}
function Start-ProcessCapture([string]$Executable, [string[]]$Arguments, [string]$WorkingDirectory, [switch]$Stdin) {
    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $resolved = Get-Command -Name $Executable -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    $psi.FileName = if ($resolved) { [string]$resolved.Source } else { $Executable }
    foreach ($argument in $Arguments) { [void]$psi.ArgumentList.Add([string]$argument) }
    $psi.WorkingDirectory = $WorkingDirectory
    $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true; $psi.RedirectStandardInput = $Stdin
    $proc = [System.Diagnostics.Process]::new(); $proc.StartInfo = $psi; [void]$proc.Start()
    return $proc
}
function Invoke-GitBytes([string[]]$GitArgs, [byte[]]$InputBytes = $null, [switch]$AllowFailure) {
    $psiProc = Start-ProcessCapture 'git' $GitArgs $RepoRoot -Stdin:($null -ne $InputBytes)
    $proc = $psiProc
    if ($null -ne $InputBytes) { $proc.StandardInput.BaseStream.Write($InputBytes,0,$InputBytes.Length); $proc.StandardInput.Close() }
    $outTask=$proc.StandardOutput.BaseStream; $mem = [System.IO.MemoryStream]::new(); $outTask.CopyTo($mem)
    $stderr = $proc.StandardError.ReadToEnd(); $proc.WaitForExit(); $script:LastGitExitCode=$proc.ExitCode
    if ($proc.ExitCode -ne 0 -and -not $AllowFailure) { throw "Git command failed (exit $($proc.ExitCode)): git $($GitArgs -join ' ')" }
    return ,$mem.ToArray()
}
function Invoke-GitPathspec([string[]]$Paths) {
    $encoded = [System.Text.Encoding]::UTF8.GetBytes(($Paths -join [char]0) + [char]0)
    $null = Invoke-GitBytes @('add','-A','--pathspec-from-file=-','--pathspec-file-nul') $encoded
}
function Parse-Status([byte[]]$Bytes) {
    $items = New-Object System.Collections.Generic.List[object]
    $text = [System.Text.Encoding]::UTF8.GetString($Bytes)
    $records = $text.Split([char]0, [StringSplitOptions]::RemoveEmptyEntries)
    for ($i=0; $i -lt $records.Length; $i++) {
        $record = $records[$i]
        if ([string]::IsNullOrEmpty($record)) { continue }
        if ($record.Length -lt 4) { throw 'Could not parse Git status record.' }
        $xy = $record.Substring(0,2); $path = $record.Substring(3)
        if ($xy -match '[RC]' -and $i + 1 -lt $records.Length) { $i++ }
        $items.Add([pscustomobject]@{ Path = $path.Replace('\','/'); XY = $xy })
    }
    return ,$items.ToArray()
}
function Get-Status { return ,(Parse-Status (Invoke-GitBytes @('status','--porcelain=v1','-z','--untracked-files=all'))) }
function Is-Excluded([string]$Path) { foreach ($p in $Excluded) { if ($Path -match $p) { return $true } }; return $false }
function Get-Eligible([object[]]$Status) { return ,@($Status | Where-Object { -not (Is-Excluded $_.Path) }) }
function Get-ContentSnapshot([object[]]$Status) {
    $rows = @()
    foreach ($item in $Status) {
        $path = $item.Path; $full = Join-Path $RepoRoot $path
        if (Test-Path -LiteralPath $full -PathType Leaf) { $hash = (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash }
        elseif (Test-Path -LiteralPath $full -PathType Container) { $hash = 'directory' }
        else { $hash = 'deleted' }
        $rows += "$path=$hash"
    }
    return ($rows -join "`n")
}
function Test-IndexEmpty {
    $r = Invoke-Git @('diff','--cached','--quiet') -AllowFailure
    if ($r.Code -eq 1) { return $false }
    if ($r.Code -ne 0) { throw 'Unable to verify that the Git index is empty.' }
    return $true
}
function Assert-SafeNames([string[]]$Paths) {
    foreach ($path in $Paths) {
        if ($path -match $SecretName) { throw 'Secret-like filename rejected.' }
        if ($path -match $PrivateName) { throw 'Private image, archive, or dataset path rejected.' }
    }
}
function Assert-SafeBlobs([string[]]$ExpectedPaths) {
    $stagedBytes = Invoke-GitBytes @('diff','--cached','--name-only','-z')
    $staged = @([System.Text.Encoding]::UTF8.GetString($stagedBytes).Split([char]0,[StringSplitOptions]::RemoveEmptyEntries) | Where-Object { -not [string]::IsNullOrEmpty($_) } | ForEach-Object { $_.Replace('\','/') })
    $actualSorted = [string[]]$staged; $expectedSorted = [string[]]$ExpectedPaths
    [Array]::Sort($actualSorted,[StringComparer]::Ordinal); [Array]::Sort($expectedSorted,[StringComparer]::Ordinal)
    $actualSet = [string]::Join([string][char]0,$actualSorted); $expectedSet = [string]::Join([string][char]0,$expectedSorted)
    if (-not [string]::Equals($actualSet,$expectedSet,[StringComparison]::Ordinal)) {
        $actualHash = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($actualSet)))
        $expectedHash = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($expectedSet)))
        throw "Staged path set mismatch (expectedCount=$($expectedSorted.Count), actualCount=$($actualSorted.Count), expectedDigest=$expectedHash, actualDigest=$actualHash)."
    }
    Assert-SafeNames $staged
    foreach ($path in $staged) {
        $blob = Invoke-GitBytes @('show',":$path")
        if ($blob.Length -gt 0 -and $blob[0] -eq 0) { throw 'Binary staged content rejected because it cannot be safely scanned.' }
        $content = [System.Text.Encoding]::UTF8.GetString($blob)
        if ($content.IndexOf([char]0) -ge 0) { throw 'Non-text staged content rejected because it cannot be safely scanned.' }
        if ($content -match $SecretContent) { throw 'Credential-like content detected in a staged blob.' }
        if ($content -match '(?i)(AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,})') { throw 'Token-like content detected in a staged blob.' }
    }
}
function Test-Stop { return (Test-Path -LiteralPath $StopFile) }
function Invoke-ConfiguredCommand($Command, [string]$Label) {
    if (Test-Stop) { throw 'Emergency stop detected.' }
    $outFile = Join-Path $StateDir 'command.stdout.tmp'; $errFile = Join-Path $StateDir 'command.stderr.tmp'
    Remove-Item $outFile,$errFile -Force -ErrorAction SilentlyContinue
    $workingDirectory = [string](Get-Location).Path
    $arguments = @($Command.arguments | ForEach-Object { [string]$_ })
    $resolved = Get-Command -Name ([string]$Command.executable) -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    $executable = if ($resolved) { [string]$resolved.Source } else { [string]$Command.executable }
    $display = $executable + ' ' + ($arguments -join ' ')
    Write-Log "COMMAND start label=$Label command=$display cwd=$workingDirectory"
    $proc = Start-ProcessCapture $executable $arguments $workingDirectory
    $stdoutTask = $proc.StandardOutput.ReadToEndAsync(); $stderrTask = $proc.StandardError.ReadToEndAsync()
    while (-not $proc.HasExited) {
        if (Test-Stop) { try { Stop-Process -Id $proc.Id -Force -ErrorAction Stop } catch {}; $proc.WaitForExit(); Remove-Item $outFile,$errFile -Force -ErrorAction SilentlyContinue; throw 'Emergency stop detected; running check was interrupted.' }
        Start-Sleep -Milliseconds 250; $proc.Refresh()
    }
    $proc.WaitForExit(); $exitCode = $proc.ExitCode; $stdout = $stdoutTask.Result; $stderr = $stderrTask.Result
    if ($stdout) { [IO.File]::WriteAllText($outFile,$stdout) }
    if ($stderr) { [IO.File]::WriteAllText($errFile,$stderr) }
    $redact = '(?im)(api[_-]?key|client[_-]?secret|access[_-]?token|refresh[_-]?token|password)\s*[:=]\s*[^\s,;]+'
    $safeOut = ($stdout -replace $redact,'$1=[REDACTED]')
    $safeErr = ($stderr -replace $redact,'$1=[REDACTED]')
    if ($safeOut.Length -gt 6000) { $safeOut = $safeOut.Substring(0,6000) + '...[truncated]' }
    if ($safeErr.Length -gt 6000) { $safeErr = $safeErr.Substring(0,6000) + '...[truncated]' }
    Write-Log "COMMAND exit label=$Label code=$exitCode stdout=$safeOut stderr=$safeErr"
    if ($exitCode -ne 0) {
        $safe = if ($stderr) { 'stderr captured; contents withheld from log' } else { 'no stderr output' }
        Remove-Item $outFile,$errFile -Force -ErrorAction SilentlyContinue
        throw "$Label failed (exit $exitCode; $safe)."
    }
    Remove-Item $outFile,$errFile -Force -ErrorAction SilentlyContinue
}
function Invoke-Checks([string[]]$Paths) {
    if (@($Paths | Where-Object { $_ -like 'backend/*' }).Count) { Write-Log 'CHECK backend pytest started'; Invoke-ConfiguredCommand $Config.backendTest 'Backend tests'; Write-Log 'CHECK backend pytest passed' }
    if (@($Paths | Where-Object { $_ -like 'frontend/*' }).Count) {
        $old = Get-Location
        try {
            Set-Location (Join-Path $RepoRoot 'frontend')
            Write-Log 'CHECK frontend lint started'; Invoke-ConfiguredCommand $Config.frontendLint 'Frontend lint'; Write-Log 'CHECK frontend lint passed'
            Write-Log 'CHECK frontend build started'; Invoke-ConfiguredCommand $Config.frontendBuild 'Frontend build'; Write-Log 'CHECK frontend build passed'
        } finally { Set-Location $old }
    }
    $null = Invoke-Git @('diff','--check'); $null = Invoke-Git @('diff','--cached','--check'); Write-Log 'CHECK git diff --check passed'
}
function Process-Batch {
    if (Test-Stop) { throw 'Emergency stop detected before processing.' }
    if (-not (Test-IndexEmpty)) { throw 'Pre-existing staged changes found; refusing to process.' }
    if (-not (Test-Path -LiteralPath $TaskPathsFile -PathType Leaf)) { throw 'Task path manifest is required; refusing to include unscoped changes.' }
    $eligible = Get-Eligible (Get-Status)
    $eligibleByPath = @{}; foreach ($item in $eligible) { $eligibleByPath[$item.Path] = $item }
    $paths = @(Get-Content -LiteralPath $TaskPathsFile | Where-Object { $_ -ne '' } | ForEach-Object { $_.Replace('\','/') })
    if (-not $paths.Count -or @($paths | Select-Object -Unique).Count -ne $paths.Count) { throw 'Task path manifest is empty or contains duplicate paths.' }
    foreach ($path in $paths) { if (-not $eligibleByPath.ContainsKey($path)) { throw 'Task path manifest contains a path that is not an eligible working-tree change.' } }
    $status = @($paths | ForEach-Object { $eligibleByPath[$_] })
    Assert-SafeNames $paths
    $stable = Get-ContentSnapshot $status
    Write-Log ("Batch accepted: $($paths.Count) paths")
    $branch = (Invoke-Git @('branch','--show-current')).Output -join ''
    if ($branch -ne $TargetBranch) { throw 'Current branch does not match configured target.' }
    $null = Invoke-Git @('remote','get-url',$RemoteName)
    Invoke-Checks $paths
    if (Test-Stop) { throw 'Emergency stop detected after checks.' }
    if ((Get-ContentSnapshot @($paths | ForEach-Object { [pscustomobject]@{ Path = $_ } })) -cne $stable) { throw 'Working tree changed during checks.' }
    $marker = Get-Content -LiteralPath $CompleteFile -Raw
    if ($marker -notmatch '^TASK-COMPLETE\s+([A-Za-z0-9._:-]{8,128})\s*$') { throw 'Completion marker must contain TASK-COMPLETE and a task ID/nonce.' }
    if ($DryRun) { Write-Log 'DRY RUN passed; no index, commit, or push changes made'; return }
    if (Test-Stop) { throw 'Emergency stop detected while staging.' }; Invoke-GitPathspec $paths
    Assert-SafeBlobs $paths
    $afterStageSnapshot = Get-ContentSnapshot @($paths | ForEach-Object { [pscustomobject]@{ Path = $_ } })
    if (-not [string]::Equals($afterStageSnapshot,$stable,[StringComparison]::Ordinal)) {
        $beforeDigest = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($stable)))
        $afterDigest = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($afterStageSnapshot)))
        throw "Working tree changed after staging (beforeDigest=$beforeDigest, afterDigest=$afterDigest)."
    }
    if (Test-Stop) { throw 'Emergency stop detected before commit.' }
    $headBefore = (Invoke-Git @('rev-parse','HEAD')).Output -join ''
    $null = Invoke-Git @('fetch','--no-tags',$RemoteName,$TargetBranch)
    $remoteRef = "FETCH_HEAD"
    $relation = Invoke-Git @('merge-base','--is-ancestor',$remoteRef,'HEAD') -AllowFailure
    if ($relation.Code -ne 0) { throw 'Remote advanced or history diverged; push blocked.' }
    $null = Invoke-Git @('diff','--cached','--check')
    if (Test-Stop) { throw 'Emergency stop detected immediately before commit.' }
    if ((Get-ContentSnapshot @($paths | ForEach-Object { [pscustomobject]@{ Path = $_ } })) -cne $stable) { throw 'Working tree changed immediately before commit.' }
    Assert-SafeBlobs $paths
    $staged = (Invoke-GitBytes @('diff','--cached','--name-only','-z'))
    $stagedPaths = @([System.Text.Encoding]::UTF8.GetString($staged).Split([char]0,[StringSplitOptions]::RemoveEmptyEntries) | Where-Object { -not [string]::IsNullOrEmpty($_) } | ForEach-Object { $_.Replace('\','/') })
    if (@(Compare-Object ($stagedPaths | Sort-Object) ($paths | Sort-Object)).Count) { throw 'Staged path set changed before commit.' }
    $summary = (($paths | ForEach-Object { [IO.Path]::GetFileName($_) } | Select-Object -Unique) -join ', ')
    if ($summary.Length -gt 55) { $summary = $summary.Substring(0,52) + '...' }
    if (Test-Stop) { throw 'Emergency stop detected before commit.' }
    $null = Invoke-Git @('commit','-m',"chore: update $summary")
    $hash = (Invoke-Git @('rev-parse','--short','HEAD')).Output -join ''
    Write-Log "COMMIT created $hash"
    if (Test-Stop) { throw "Emergency stop detected after commit; local commit $hash retained and not pushed." }
    $null = Invoke-Git @('fetch','--no-tags',$RemoteName,$TargetBranch)
    $localAhead = Invoke-Git @('merge-base','--is-ancestor','FETCH_HEAD','HEAD') -AllowFailure
    if ($localAhead.Code -ne 0) { throw "Remote moved after commit; local commit $hash retained and not pushed." }
    $null = Invoke-Git @('push',$RemoteName,"HEAD:$TargetBranch")
    Write-Log "PUSH succeeded for $hash"
}

$failed = $false
Write-Log "Monitor started; branch=$TargetBranch remote=$RemoteName dryRun=$DryRun"
$last = Get-ContentSnapshot (Get-Eligible (Get-Status)); $lastChange = Get-Date
while ($true) {
    if (Test-Stop) { Write-Log 'Emergency stop marker detected; monitor exiting'; break }
    $now = Get-ContentSnapshot (Get-Eligible (Get-Status))
    if ($now -cne $last) { $last = $now; $lastChange = Get-Date; Write-Log 'Changes detected; quiet timer reset' }
    if ((Get-Date) - $lastChange -ge [TimeSpan]::FromSeconds([int]$Config.quietSeconds) -and (Test-Path -LiteralPath $CompleteFile)) {
        try { Process-Batch }
        catch { $failed = $true; Write-Log "BATCH REJECTED: $($_.Exception.Message)" }
        Remove-Item -LiteralPath $CompleteFile -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $TaskPathsFile -Force -ErrorAction SilentlyContinue
        Write-Log 'Completion marker consumed'
        $last = Get-ContentSnapshot (Get-Eligible (Get-Status)); $lastChange = Get-Date
        if ($Once) { break }
    }
    if ($Once -and -not (Test-Path -LiteralPath $CompleteFile)) { break }
    Start-Sleep -Seconds ([int]$Config.pollSeconds)
}
Write-Log 'Monitor stopped'
$MonitorLock.Dispose()
if ($Once -and $failed) { exit 1 }
if ($Once) { exit 0 }
