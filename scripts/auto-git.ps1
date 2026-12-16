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
$LogFile = Join-Path $StateDir 'auto-git.log'
$Config = [ordered]@{
    quietSeconds = 20; pollSeconds = 2; branch = 'main'; remote = 'origin'
    backendTest = @{ executable = 'python'; arguments = @('-m','pytest','backend/tests','-q') }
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

function Write-Log([string]$Message) {
    # Never log tool output or file contents; messages contain fixed text and hashes only.
    $line = '{0} {1}' -f (Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK'), $Message
    Add-Content -LiteralPath $LogFile -Value $line
    Write-Host $line
}
function Invoke-Git([string[]]$GitArgs, [switch]$AllowFailure) {
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $out = & git -C $RepoRoot @GitArgs 2>$null; $code = $LASTEXITCODE
    $ErrorActionPreference = $old
    if ($code -ne 0 -and -not $AllowFailure) { throw "Git command failed (exit $code): git $($GitArgs -join ' ')" }
    return ,@{ Code = $code; Output = @($out | ForEach-Object { [string]$_ }) }
}
function Invoke-GitBytes([string[]]$GitArgs, [byte[]]$InputBytes = $null) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = 'git.exe'; $psi.Arguments = (($GitArgs | ForEach-Object { Quote-Arg $_ }) -join ' ')
    $psi.WorkingDirectory = $RepoRoot; $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true; $psi.RedirectStandardInput = ($null -ne $InputBytes)
    $proc = New-Object System.Diagnostics.Process; $proc.StartInfo = $psi; $null = $proc.Start()
    if ($null -ne $InputBytes) { $proc.StandardInput.BaseStream.Write($InputBytes,0,$InputBytes.Length); $proc.StandardInput.Close() }
    $mem = New-Object System.IO.MemoryStream; $proc.StandardOutput.BaseStream.CopyTo($mem)
    $stderr = $proc.StandardError.ReadToEnd(); $proc.WaitForExit()
    if ($proc.ExitCode -ne 0) { throw "Git command failed (exit $($proc.ExitCode)): git $($GitArgs -join ' ')" }
    return ,$mem.ToArray()
}
function Quote-Arg([string]$Value) {
    $escaped = $Value -replace '(\\*)"', '$1$1\"'
    $escaped = $escaped -replace '(\\+)$', '$1$1'
    return '"' + $escaped + '"'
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
    $argsText = @($Command.arguments | ForEach-Object { Quote-Arg ([string]$_) }) -join ' '
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = [string]$Command.executable; $psi.Arguments = $argsText; $psi.WorkingDirectory = $RepoRoot
    $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true; $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true
    $proc = New-Object System.Diagnostics.Process; $proc.StartInfo = $psi; $null = $proc.Start()
    $stdoutTask = $proc.StandardOutput.ReadToEndAsync(); $stderrTask = $proc.StandardError.ReadToEndAsync()
    while (-not $proc.HasExited) {
        if (Test-Stop) { try { Stop-Process -Id $proc.Id -Force -ErrorAction Stop } catch {}; $proc.WaitForExit(); Remove-Item $outFile,$errFile -Force -ErrorAction SilentlyContinue; throw 'Emergency stop detected; running check was interrupted.' }
        Start-Sleep -Milliseconds 250; $proc.Refresh()
    }
    $proc.WaitForExit(); $exitCode = $proc.ExitCode; $stdout = $stdoutTask.Result; $stderr = $stderrTask.Result
    if ($stdout) { [IO.File]::WriteAllText($outFile,$stdout) }
    if ($stderr) { [IO.File]::WriteAllText($errFile,$stderr) }
    if ($exitCode -ne 0) {
        $safe = if ($stderr) { 'stderr captured; contents withheld from log' } else { 'no stderr output' }
        Remove-Item $outFile,$errFile -Force -ErrorAction SilentlyContinue
        throw "$Label failed (exit $exitCode; $safe)."
    }
    Remove-Item $outFile,$errFile -Force -ErrorAction SilentlyContinue
}
function Invoke-Checks([string[]]$Paths) {
    if (@($Paths | Where-Object { $_ -like 'backend/*' }).Count) { Write-Log 'CHECK backend pytest started'; Invoke-ConfiguredCommand $Config.backendTest 'Backend tests'; Write-Log 'CHECK backend pytest passed' }
    if (@($Paths | Where-Object { $_ -like 'frontend/*' }).Count) { Write-Log 'CHECK frontend build started'; $cmd = $Config.frontendBuild; $old = Get-Location; try { Set-Location (Join-Path $RepoRoot 'frontend'); Invoke-ConfiguredCommand $cmd 'Frontend build' } finally { Set-Location $old }; Write-Log 'CHECK frontend build passed' }
    $null = Invoke-Git @('diff','--check'); $null = Invoke-Git @('diff','--cached','--check'); Write-Log 'CHECK git diff --check passed'
}
function Process-Batch {
    if (Test-Stop) { throw 'Emergency stop detected before processing.' }
    if (-not (Test-IndexEmpty)) { throw 'Pre-existing staged changes found; refusing to process.' }
    $status = Get-Eligible (Get-Status)
    if (-not $status.Count) { throw 'Completion marker has no eligible changes.' }
    $paths = @($status | ForEach-Object { $_.Path })
    Assert-SafeNames $paths
    $stable = Get-ContentSnapshot $status
    Write-Log ("Batch accepted: $($paths.Count) paths")
    $branch = (Invoke-Git @('branch','--show-current')).Output -join ''
    if ($branch -ne $TargetBranch) { throw 'Current branch does not match configured target.' }
    $null = Invoke-Git @('remote','get-url',$RemoteName)
    Invoke-Checks $paths
    if (Test-Stop) { throw 'Emergency stop detected after checks.' }
    if ((Get-ContentSnapshot (Get-Eligible (Get-Status))) -cne $stable) { throw 'Working tree changed during checks.' }
    $marker = Get-Content -LiteralPath $CompleteFile -Raw
    if ($marker -notmatch '^TASK-COMPLETE\s+([A-Za-z0-9._:-]{8,128})\s*$') { throw 'Completion marker must contain TASK-COMPLETE and a task ID/nonce.' }
    if ($DryRun) { Write-Log 'DRY RUN passed; no index, commit, or push changes made'; return }
    if (Test-Stop) { throw 'Emergency stop detected while staging.' }; Invoke-GitPathspec $paths
    Assert-SafeBlobs $paths
    $afterStageSnapshot = Get-ContentSnapshot (Get-Eligible (Get-Status))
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
    if ((Get-ContentSnapshot (Get-Eligible (Get-Status))) -cne $stable) { throw 'Working tree changed immediately before commit.' }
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
        Write-Log 'Completion marker consumed'
        $last = Get-ContentSnapshot (Get-Eligible (Get-Status)); $lastChange = Get-Date
        if ($Once) { break }
    }
    if ($Once -and -not (Test-Path -LiteralPath $CompleteFile)) { break }
    Start-Sleep -Seconds ([int]$Config.pollSeconds)
}
Write-Log 'Monitor stopped'
if ($Once -and $failed) { exit 1 }
if ($Once) { exit 0 }
