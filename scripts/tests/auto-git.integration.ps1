[CmdletBinding()]
param()
$ErrorActionPreference = 'Continue'
$ScriptUnderTest = (Resolve-Path (Join-Path $PSScriptRoot '../auto-git.ps1')).Path
$HookUnderTest = (Resolve-Path (Join-Path $PSScriptRoot '../auto-git-stop-hook.ps1')).Path
$InstallerUnderTest = (Resolve-Path (Join-Path $PSScriptRoot '../install-auto-git-hook.ps1')).Path
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$TempRoot = Join-Path ([IO.Path]::GetTempPath()) ('faceshield-auto-git-tests-' + [guid]::NewGuid().ToString('N'))
$passed = 0; $failed = 0
New-Item -ItemType Directory -Path $TempRoot -Force | Out-Null
function Get-ProcessPath { (Get-Process -Id $PID).Path }

function Assert([bool]$Condition, [string]$Name, [string]$Expected, [string]$Actual) {
    if (-not $Condition) { $script:failed++; Write-Host "FAIL $Name`n  EXPECTED: $Expected`n  ACTUAL: $Actual" }
    else { $script:passed++; Write-Host "PASS $Name" }
}
function Test-Git($RepoPath, [string[]]$GitArgs) {
    $result = & git -C $RepoPath @GitArgs 2>$null
    $code = $LASTEXITCODE
    if ($code -ne 0) { throw "Test Git failed (exit $code): git -C <isolated-repo> $($GitArgs -join ' ')" }
    return ,@($result | ForEach-Object { [string]$_ })
}
function New-Repo([string]$Name) {
    $dir = Join-Path $TempRoot $Name
    $bare = Join-Path $TempRoot ($Name + '-origin.git')
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    $null = & git init --bare $bare 2>$null
    $null = & git -C $dir init -b main 2>$null
    $null = & git -C $dir config user.name 'Integration Test'
    $null = & git -C $dir config user.email 'integration@example.invalid'
    Set-Content -LiteralPath (Join-Path $dir 'base.txt') 'baseline' -Encoding UTF8
    $null = & git -C $dir add -- base.txt
    $null = & git -C $dir commit -m baseline 2>$null
    $null = & git -C $dir remote add origin $bare
    $null = & git -C $dir push -u origin main 2>$null
    New-Item -ItemType Directory -Path (Join-Path $dir 'scripts') -Force | Out-Null
    Copy-Item -LiteralPath $ScriptUnderTest -Destination (Join-Path $dir 'scripts/auto-git.ps1')
    Copy-Item -LiteralPath $HookUnderTest -Destination (Join-Path $dir 'scripts/auto-git-stop-hook.ps1')
    Copy-Item -LiteralPath (Join-Path $RepoRoot 'scripts/auto-git-config.json') -Destination (Join-Path $dir 'scripts/auto-git-config.json')
    $null = & git -C $dir add -- scripts/auto-git.ps1
    $null = & git -C $dir add -- scripts/auto-git-stop-hook.ps1
    $null = & git -C $dir add -- scripts/auto-git-config.json
    $null = & git -C $dir commit -m 'monitor fixture' 2>$null
    $null = & git -C $dir push origin main 2>$null
    New-Item -ItemType Directory -Path (Join-Path $dir '.auto-git') -Force | Out-Null
    return @{ Dir=$dir; Bare=$bare }
}
function Run-Monitor($Repo, [switch]$DryRun, [switch]$Async, [switch]$UseNpm, [switch]$EarlyExitGitShim, [switch]$ContinuousCheckpoints, [int]$CheckpointQuietSeconds=150, [int]$PushRetries=3, [int]$RetryDelaySeconds=5) {
    $config = Join-Path $TempRoot ('config-' + [guid]::NewGuid().ToString('N') + '.json')
    $lintCommand = if ($UseNpm) { @{ executable='npm'; arguments=@('run','lint') } } else { @{ executable=(Get-ProcessPath); arguments=@('-NoProfile','-File',(Join-Path $Repo.Dir 'check.ps1')) } }
    $buildCommand = if ($UseNpm) { @{ executable='npm'; arguments=@('run','build') } } else { @{ executable=(Get-ProcessPath); arguments=@('-NoProfile','-File',(Join-Path $Repo.Dir 'check.ps1')) } }
    $cfg = @{
        quietSeconds=0; checkpointQuietSeconds=$CheckpointQuietSeconds; pollSeconds=1; branch='main'; remote='origin'; completionSource='codex-stop-hook'; pushRetries=$PushRetries; retryDelaySeconds=$RetryDelaySeconds
        backendTest=@{ executable=(Get-ProcessPath); arguments=@('-NoProfile','-File',(Join-Path $Repo.Dir 'check.ps1')) }
        frontendLint=$lintCommand
        frontendBuild=$buildCommand
    } | ConvertTo-Json -Depth 6
    Set-Content -LiteralPath $config -Value $cfg -Encoding UTF8
    $stdout = Join-Path $TempRoot 'monitor.stdout.log'; $stderr = Join-Path $TempRoot 'monitor.stderr.log'
    $monitorArgs = @('-NoProfile','-File',(Join-Path $Repo.Dir 'scripts/auto-git.ps1'),'-QuietSeconds','0','-PollSeconds','1','-ConfigPath',$config)
    if (-not $ContinuousCheckpoints) { $monitorArgs += '-Once' }
    else { $monitorArgs += @('-ContinuousCheckpoints','-CheckpointQuietSeconds',[string]$CheckpointQuietSeconds) }
    if ($DryRun) { $monitorArgs += '-DryRun' }
    $psi=[System.Diagnostics.ProcessStartInfo]::new(); $psi.FileName=(Get-ProcessPath); foreach($a in $monitorArgs){[void]$psi.ArgumentList.Add([string]$a)}; $psi.WorkingDirectory=$Repo.Dir; $psi.UseShellExecute=$false; $psi.CreateNoWindow=$true; $psi.RedirectStandardOutput=$true; $psi.RedirectStandardError=$true
    if ($EarlyExitGitShim) {
        if ($IsWindows) { throw 'Early-exit stdin regression shim is Linux-only.' }
        $shimDir=Join-Path $TempRoot ('early-exit-git-' + [guid]::NewGuid().ToString('N')); New-Item -ItemType Directory -Path $shimDir -Force|Out-Null
        $realGit=(Get-Command git -CommandType Application|Select-Object -First 1).Source
        $quotedGit="'" + $realGit + "'"
        $shimBody="#!/bin/sh`ncase `"`$*`" in`n  *'add -A --pathspec-from-file=- --pathspec-file-nul'*)`n    sleep 0.5`n    echo 'simulated Git failure before reading pathspec stdin' >&2`n    exit 73`n    ;;`nesac`nexec $quotedGit `"`$@`"`n"
        $shimPath=Join-Path $shimDir 'git'; [IO.File]::WriteAllText($shimPath,$shimBody,[Text.UTF8Encoding]::new($false)); $null=& chmod +x $shimPath
        $psi.Environment['PATH']=$shimDir + [IO.Path]::PathSeparator + $psi.Environment['PATH']
    }
    $proc=[System.Diagnostics.Process]::new(); $proc.StartInfo=$psi; $null=$proc.Start(); $outTask=$proc.StandardOutput.ReadToEndAsync(); $errTask=$proc.StandardError.ReadToEndAsync()
    if ($Async) {
        if ($ContinuousCheckpoints) {
            $startupLog=Wait-ForLog (Join-Path $Repo.Dir '.auto-git/auto-git.log') 'Monitor started;.*continuousCheckpoints=True' 15
            if ($startupLog -notmatch 'continuousCheckpoints=True') { throw 'Continuous checkpoint monitor did not report startup.' }
        }
        return [pscustomobject]@{ Process=$proc; StdoutPath=$stdout; StderrPath=$stderr; Repo=$Repo; OutTask=$outTask; ErrTask=$errTask }
    }
    $proc.WaitForExit(); $proc.Refresh(); $outText=$outTask.Result; $errText=$errTask.Result
    [IO.File]::WriteAllText($stdout,$outText); [IO.File]::WriteAllText($stderr,$errText)
    $monitorLog = Get-Content -LiteralPath (Join-Path $Repo.Dir '.auto-git/auto-git.log') -Raw -ErrorAction SilentlyContinue
    return [pscustomobject]@{ ExitCode=[int]$proc.ExitCode; Stdout=$outText; Stderr=$errText; Log=$monitorLog }
}
function Head($Repo) { return ((Test-Git $Repo.Dir @('rev-parse','HEAD')) -join '').Trim() }
function Staged($Repo) { return ((Test-Git $Repo.Dir @('diff','--cached','--name-only')) -join "`n") }
function Wait-ForCheckpoint($Repo, [string]$Before, [int]$TimeoutSeconds=20) {
    $until=(Get-Date).AddSeconds($TimeoutSeconds)
    do { if ((Head $Repo) -ne $Before) { return $true }; Start-Sleep -Milliseconds 250 } while ((Get-Date) -lt $until)
    return $false
}
function Wait-ForLog([string]$Path, [string]$Pattern, [int]$TimeoutSeconds=20) {
    $until=(Get-Date).AddSeconds($TimeoutSeconds)
    do { $content=Get-Content -LiteralPath $Path -Raw -ErrorAction SilentlyContinue; if ($content -match $Pattern) { return $content }; Start-Sleep -Milliseconds 200 } while ((Get-Date) -lt $until)
    return (Get-Content -LiteralPath $Path -Raw -ErrorAction SilentlyContinue)
}
function Stop-ContinuousMonitor($Monitor) {
    New-Item -ItemType File -Path (Join-Path $Monitor.Repo.Dir '.auto-git/STOP') -Force|Out-Null
    if (-not $Monitor.Process.WaitForExit(15000)) { throw 'Continuous checkpoint monitor did not stop after STOP marker.' }
    $Monitor.Process.Refresh()
    $null=$Monitor.OutTask.GetAwaiter().GetResult(); $null=$Monitor.ErrTask.GetAwaiter().GetResult()
}
function Complete($Repo) {
    $records = ((& git -C $Repo.Dir status --porcelain=v1 -z --untracked-files=all) -join "`n").Split([char]0,[StringSplitOptions]::RemoveEmptyEntries)
    $paths = @($records | ForEach-Object { if ($_.Length -ge 4) { $_.Substring(3).Replace('\','/') } } | Where-Object { $_ })
    Set-Content -LiteralPath (Join-Path $Repo.Dir '.auto-git/TASK-PATHS') -Value $paths -Encoding UTF8
    Set-Content -LiteralPath (Join-Path $Repo.Dir '.auto-git/TASK-COMPLETE') 'TASK-COMPLETE test-nonce-12345678' -Encoding ASCII
}
function Invoke-StopHook($Repo, [string]$LastAssistantMessage, [string]$EventName='Stop', [string]$SessionId='integration-session') {
    $eventJson = @{ hook_event_name=$EventName; session_id=$SessionId; turn_id='integration-turn'; cwd=$Repo.Dir; last_assistant_message=$LastAssistantMessage } | ConvertTo-Json -Compress
    $psi=[System.Diagnostics.ProcessStartInfo]::new(); $psi.FileName=(Get-ProcessPath)
    foreach($arg in @('-NoProfile','-File',(Join-Path $Repo.Dir 'scripts/auto-git-stop-hook.ps1'))){[void]$psi.ArgumentList.Add($arg)}
    $psi.WorkingDirectory=$Repo.Dir; $psi.UseShellExecute=$false; $psi.CreateNoWindow=$true; $psi.RedirectStandardInput=$true; $psi.RedirectStandardOutput=$true; $psi.RedirectStandardError=$true
    $proc=[System.Diagnostics.Process]::new(); $proc.StartInfo=$psi; $null=$proc.Start()
    $proc.StandardInput.WriteLine($eventJson); $proc.StandardInput.Close()
    $outTask=$proc.StandardOutput.ReadToEndAsync(); $errTask=$proc.StandardError.ReadToEndAsync(); $proc.WaitForExit()
    return [pscustomobject]@{ ExitCode=[int]$proc.ExitCode; Stdout=$outTask.Result; Stderr=$errTask.Result }
}
function Invoke-HookInstaller([string]$CodexHome) {
    $psi=[System.Diagnostics.ProcessStartInfo]::new(); $psi.FileName=(Get-ProcessPath)
    foreach($arg in @('-NoProfile','-File',$InstallerUnderTest)){[void]$psi.ArgumentList.Add($arg)}
    $psi.WorkingDirectory=$RepoRoot; $psi.UseShellExecute=$false; $psi.CreateNoWindow=$true; $psi.RedirectStandardOutput=$true; $psi.RedirectStandardError=$true
    $psi.Environment['CODEX_HOME']=$CodexHome
    $proc=[System.Diagnostics.Process]::new(); $proc.StartInfo=$psi; $null=$proc.Start(); $outTask=$proc.StandardOutput.ReadToEndAsync(); $errTask=$proc.StandardError.ReadToEndAsync(); $proc.WaitForExit()
    return [pscustomobject]@{ ExitCode=[int]$proc.ExitCode; Stdout=$outTask.Result; Stderr=$errTask.Result }
}
function Check([string]$Name, [bool]$Condition, [string]$Expected, [string]$Actual) { Assert $Condition $Name $Expected $Actual }

try {
    # Installation merges the Stop hook without replacing other user-level Codex hooks.
    $codexHome=Join-Path $TempRoot 'codex-home'; New-Item -ItemType Directory -Path $codexHome -Force|Out-Null
    $existing='{"hooks":{"Stop":[{"hooks":[{"type":"command","command":"echo preserve"}]}],"SessionStart":[{"hooks":[{"type":"command","command":"echo start"}]}]}}'
    Set-Content -LiteralPath (Join-Path $codexHome 'hooks.json') -Value $existing -Encoding UTF8
    $install1=Invoke-HookInstaller $codexHome; $installed1=Get-Content (Join-Path $codexHome 'hooks.json') -Raw|ConvertFrom-Json -AsHashtable
    $content1=Get-Content (Join-Path $codexHome 'hooks.json') -Raw; $install2=Invoke-HookInstaller $codexHome; $content2=Get-Content (Join-Path $codexHome 'hooks.json') -Raw
    $hasBackup=@(Get-ChildItem -LiteralPath $codexHome -Filter 'hooks.json.backup.*' -ErrorAction SilentlyContinue).Count -gt 0
    Check 'Codex hook installer preserves existing hooks and is idempotent' ($install1.ExitCode -eq 0 -and $install2.ExitCode -eq 0 -and $content1 -eq $content2 -and $installed1['hooks']['Stop'].Count -eq 2 -and $installed1['hooks']['SessionStart'].Count -eq 2 -and $installed1['hooks']['UserPromptSubmit'].Count -eq 1 -and $installed1['hooks']['SessionEnd'].Count -eq 1 -and $hasBackup) 'existing hooks retained; lifecycle guards installed; repeated install unchanged' "install1=$($install1.Stdout); install2=$($install2.Stdout); hooks=$content1"

    # The Codex Stop hook is the explicit task boundary. Quiet time alone never queues a batch.
    $r=New-Repo 'hook-no-signal'; Set-Content -LiteralPath (Join-Path $r.Dir 'partial.txt') 'still working'; $before=Head $r
    $hook=Invoke-StopHook $r 'I have more work to do before this task is complete.'
    Check 'automatic completion detection ignores incomplete turns' ($hook.ExitCode -eq 0 -and -not (Test-Path (Join-Path $r.Dir '.auto-git/TASK-COMPLETE')) -and (Head $r) -eq $before) 'no completion signal and no queued marker' "exit=$($hook.ExitCode); stdout=$($hook.Stdout); log=$(Get-Content (Join-Path $r.Dir '.auto-git/auto-git.log') -Raw -ErrorAction SilentlyContinue)"

    # A reviewed file list excludes unrelated changes and runs through the real monitor.
    $r=New-Repo 'automatic-hook-publish'; $path="task space quote ' unicode $([char]0x00FC) [brackets] &.txt"; Set-Content -LiteralPath (Join-Path $r.Dir $path) 'task change'; Set-Content -LiteralPath (Join-Path $r.Dir 'unrelated.txt') 'keep out'
    $message="Implemented and verified this task.`nAUTOGIT-COMMIT: BEGIN`n$path`nAUTOGIT-COMMIT: END"
    $hook=Invoke-StopHook $r $message
    if (-not (Test-Path (Join-Path $r.Dir '.auto-git/TASK-PATHS'))) { throw "Automatic Stop hook did not queue the path: stdout=$($hook.Stdout), stderr=$($hook.Stderr), log=$(Get-Content (Join-Path $r.Dir '.auto-git/auto-git.log') -Raw)" }
    $manifest=Get-Content -LiteralPath (Join-Path $r.Dir '.auto-git/TASK-PATHS') -Raw
    $run=Run-Monitor $r; $committed=Test-Git $r.Dir @('diff-tree','--no-commit-id','--name-only','-r','HEAD'); $trackedTask=Test-Git $r.Dir @('ls-files','--error-unmatch','--',$path); $remote=(& git "--git-dir=$($r.Bare)" rev-parse refs/heads/main 2>$null | Select-Object -Last 1)
    Check 'Codex Stop handoff automatically commits and pushes only its task paths' ($hook.ExitCode -eq 0 -and $manifest.Trim() -eq $path -and $run.ExitCode -eq 0 -and $remote -eq (Head $r) -and $committed.Count -eq 1 -and $trackedTask.Count -eq 1 -and (Test-Path (Join-Path $r.Dir 'unrelated.txt')) -and (Test-Git $r.Dir @('status','--porcelain','--','unrelated.txt')).Count -eq 1) "task-only commit and push for $path" "hook=$($hook.Stdout); monitor=$($run.Log); committed=$($committed -join ','); tracked=$($trackedTask -join ','); remote=$remote"

    $r=New-Repo 'hook-duplicate'; Set-Content (Join-Path $r.Dir 'task.txt') 'task'; $message="Done.`nAUTOGIT-COMMIT: BEGIN`ntask.txt`nAUTOGIT-COMMIT: END"
    $first=Invoke-StopHook $r $message; $markerBefore=Get-Content -LiteralPath (Join-Path $r.Dir '.auto-git/TASK-COMPLETE') -Raw; $second=Invoke-StopHook $r $message; $markerAfter=Get-Content -LiteralPath (Join-Path $r.Dir '.auto-git/TASK-COMPLETE') -Raw
    Check 'duplicate Codex Stop handoff cannot replace pending batch' ($first.ExitCode -eq 0 -and $second.Stdout -match 'pending Auto Git handoff' -and $markerBefore -eq $markerAfter) 'second signal rejected without marker mutation' "first=$($first.Stdout); second=$($second.Stdout)"

    $r=New-Repo 'active-codex-guard'; Set-Content (Join-Path $r.Dir 'task.txt') 'task'; $before=Head $r
    $active=Invoke-StopHook $r '' 'UserPromptSubmit' 'still-working-session'
    $handoff=Invoke-StopHook $r "Done.`nAUTOGIT-COMMIT: BEGIN`ntask.txt`nAUTOGIT-COMMIT: END" 'Stop' 'completion-session'
    $deferred=Run-Monitor $r; $pendingBeforeEnd=Test-Path (Join-Path $r.Dir '.auto-git/TASK-COMPLETE'); $unchangedBeforeEnd=(Head $r) -eq $before
    $stopped=Invoke-StopHook $r '' 'Stop' 'still-working-session'; $guardAfterStop=@(Get-ChildItem (Join-Path $r.Dir '.auto-git/active-sessions') -Filter '*.active' -ErrorAction SilentlyContinue).Count; $resumed=Run-Monitor $r; $remoteActive=(& git "--git-dir=$($r.Bare)" rev-parse refs/heads/main 2>$null | Select-Object -Last 1)
    Check 'active Codex turn defers publishing and ordinary Stop releases its stale guard' ($active.ExitCode -eq 0 -and $handoff.ExitCode -eq 0 -and $pendingBeforeEnd -and $unchangedBeforeEnd -and $deferred.ExitCode -eq 0 -and $stopped.ExitCode -eq 0 -and $guardAfterStop -eq 0 -and $resumed.ExitCode -eq 0 -and $remoteActive -eq (Head $r)) 'no commit during active turn; ordinary Stop clears the guard and pending batch publishes' "deferred=$($deferred.Log); stop=$($stopped.Stdout); guardAfterStop=$guardAfterStop; resumed=$($resumed.Log); remote=$remoteActive"

    $r=New-Repo 'session-end-clears-stale-guard'; $started=Invoke-StopHook $r '' 'SessionStart' 'interrupted-session'; $activePath=@(Get-ChildItem (Join-Path $r.Dir '.auto-git/active-sessions') -Filter '*.active' -ErrorAction SilentlyContinue); $ended=Invoke-StopHook $r '' 'SessionEnd' 'interrupted-session'; $remaining=@(Get-ChildItem (Join-Path $r.Dir '.auto-git/active-sessions') -Filter '*.active' -ErrorAction SilentlyContinue).Count
    Check 'SessionEnd clears a marker left by an interrupted Codex session' ($started.ExitCode -eq 0 -and $activePath.Count -eq 1 -and $ended.ExitCode -eq 0 -and $remaining -eq 0) 'session teardown removes the per-session marker' "start=$($started.Stdout); end=$($ended.Stdout); remaining=$remaining"

    $r=New-Repo 'model-exclusion'; New-Item -ItemType Directory (Join-Path $r.Dir 'backend/models') -Force|Out-Null; Set-Content (Join-Path $r.Dir 'backend/models/checkpoint.task') 'weights'; $hook=Invoke-StopHook $r "Done.`nAUTOGIT-COMMIT: BEGIN`nbackend/models/checkpoint.task`nAUTOGIT-COMMIT: END"
    Check 'model weights are excluded from automatic task handoffs' ($hook.Stdout -match 'not an eligible working-tree change' -and -not (Test-Path (Join-Path $r.Dir '.auto-git/TASK-COMPLETE'))) 'model path rejected before queuing' $hook.Stdout

    # Reproduce Git closing the pathspec stdin pipe before consuming the batch.
    # A large manifest forces the monitor's ArgumentList pathspec write to block
    # until the shim exits, exercising the real child-process stream handling.
    if (-not $IsWindows) {
        $r=New-Repo 'git-early-stdin-exit'; $manyFiles=Join-Path $r.Dir 'batch-input'; New-Item -ItemType Directory -Path $manyFiles -Force|Out-Null
        for ($i=0; $i -lt 5000; $i++) { [IO.File]::WriteAllText((Join-Path $manyFiles ('file-{0:D5}-pathspec-entry.txt' -f $i)), 'safe') }
        Complete $r; $before=Head $r; $run=Run-Monitor $r -EarlyExitGitShim; $after=Head $r; $stagedAfter=Staged $r
        Check 'early Git stdin close drains output and reports child failure without staging' ($run.ExitCode -ne 0 -and $after -eq $before -and -not $stagedAfter -and $run.Log -match 'Git stdin write failed' -and $run.Log -match 'exit 73' -and $run.Log -match 'simulated Git failure before reading pathspec stdin') 'nonzero; no stage/commit; stdin failure includes child exit and stderr' "exit=$($run.ExitCode); head=$after; staged=$stagedAfter; log=$($run.Log); stderr=$($run.Stderr)"
    } else { Write-Host 'SKIP early Git stdin close regression case on Windows (shell shim)' }

    # An index lock makes real Git reject `git add` with exit 128. Verify the
    # monitor surfaces the actual Git diagnostic and leaves the batch unstaged.
    $r=New-Repo 'git-add-exit-128'; Set-Content (Join-Path $r.Dir 'locked-batch.txt') 'safe content'; Complete $r
    [IO.File]::WriteAllText((Join-Path $r.Dir '.git/index.lock'),'temporary test lock')
    $before=Head $r; $run=Run-Monitor $r; $after=Head $r; $stagedAfter=Staged $r
    Check 'Git add exit 128 reports actual stderr and preserves unstaged batch' ($run.ExitCode -ne 0 -and $after -eq $before -and -not $stagedAfter -and $run.Log -match 'exit 128' -and $run.Log -match 'stderr=fatal: Unable to create' -and $run.Log -match 'index\.lock.*File exists') 'actual Git fatal diagnostic logged; no stage/commit' "exit=$($run.ExitCode); head=$after; staged=$stagedAfter; log=$($run.Log)"

    # Pending completion survives monitor exit/restart; only the restarted monitor publishes it.
    $r=New-Repo 'monitor-restart'; Set-Content (Join-Path $r.Dir 'restart.txt') 'persisted task'; $hook=Invoke-StopHook $r "Done.`nAUTOGIT-COMMIT: BEGIN`nrestart.txt`nAUTOGIT-COMMIT: END"
    New-Item -ItemType File -Path (Join-Path $r.Dir '.auto-git/STOP') -Force|Out-Null; $stopped=Run-Monitor $r; Remove-Item -LiteralPath (Join-Path $r.Dir '.auto-git/STOP')
    $pending=Test-Path (Join-Path $r.Dir '.auto-git/TASK-COMPLETE'); $restarted=Run-Monitor $r; $remoteRestart=(& git "--git-dir=$($r.Bare)" rev-parse refs/heads/main 2>$null | Select-Object -Last 1)
    Check 'monitor restart safely processes a pending Codex handoff exactly once' ($hook.ExitCode -eq 0 -and $stopped.ExitCode -eq 0 -and $pending -and $restarted.ExitCode -eq 0 -and -not (Test-Path (Join-Path $r.Dir '.auto-git/TASK-COMPLETE')) -and $remoteRestart -eq (Head $r)) 'pending marker survives stop and one commit is pushed after restart' "stopped=$($stopped.Log); restarted=$($restarted.Log); remote=$remoteRestart"

    # Successful push with Windows-valid path characters, including UTF-8.
    $r = New-Repo 'success'
    $path = "space quote ' unicode $([char]0x00FC) [brackets] &.txt"
    Set-Content -LiteralPath (Join-Path $r.Dir $path) 'safe content' -Encoding UTF8
    Complete $r; $before=Head $r; $run=Run-Monitor $r; $after=Head $r
    $remote = (& git "--git-dir=$($r.Bare)" rev-parse refs/heads/main 2>$null | Select-Object -Last 1)
    Check 'safe special path commits and pushes to temporary bare remote' ($run.ExitCode -eq 0 -and $after -ne $before -and $remote -eq $after) "commit/push; remote=$after" "exit=$($run.ExitCode), remote=$remote, head=$after, log=$($run.Log), stderr=$($run.Stderr)"

    # Reject secret-like names and content without changing HEAD.
    $secretCases = @(
        @{ Name='environment file'; Path='.env'; Content='PRIVATE_ENV_VALUE' },
        @{ Name='API token'; Path='config.txt'; Content=('api' + '_key="EXAMPLE_TOKEN_VALUE_123456789"') },
        @{ Name='GitHub token'; Path='config.txt'; Content=('ghp_' + 'abcdefghijklmnopqrstuvwxyz0123456789') },
        @{ Name='private key content'; Path='key.txt'; Content=('-----BEGIN ' + 'PRIVATE KEY-----') }
    )
    foreach ($case in $secretCases) {
        $r=New-Repo ('secret-'+[guid]::NewGuid().ToString('N').Substring(0,7)); Set-Content (Join-Path $r.Dir $case.Path) $case.Content -Encoding UTF8; Complete $r; $before=Head $r; $run=Run-Monitor $r; $after=Head $r
        Check "reject $($case.Name)" ($run.ExitCode -ne 0 -and $after -eq $before) "nonzero; HEAD=$before" "exit=$($run.ExitCode); HEAD=$after; log=$($run.Log)"
    }

    $r=New-Repo 'binary'; [IO.File]::WriteAllBytes((Join-Path $r.Dir 'opaque.dat'),[byte[]](0,1,2,3,255)); Complete $r; $before=Head $r; $run=Run-Monitor $r; $after=Head $r
    Check 'binary blob fails closed' ($run.ExitCode -ne 0 -and $after -eq $before) "nonzero; HEAD=$before" "exit=$($run.ExitCode); HEAD=$after; log=$($run.Log)"
    $r=New-Repo 'private-dataset'; New-Item -ItemType Directory (Join-Path $r.Dir 'research/datasets') -Force|Out-Null; Set-Content (Join-Path $r.Dir 'research/datasets/index.csv') 'subject,image'; Complete $r; $before=Head $r; $run=Run-Monitor $r
    Check 'private dataset directory rejected' ($run.ExitCode -ne 0 -and (Head $r) -eq $before) "nonzero; HEAD=$before" "exit=$($run.ExitCode); HEAD=$(Head $r); log=$($run.Log)"

    $r=New-Repo 'pre-staged'; Set-Content (Join-Path $r.Dir 'held.txt') 'held'; $null=Test-Git $r.Dir @('add','held.txt'); Set-Content (Join-Path $r.Dir 'batch.txt') 'batch'; Complete $r; $run=Run-Monitor $r
    Check 'pre-staged index preserved and batch refused' ($run.ExitCode -ne 0 -and (Staged $r) -eq 'held.txt') 'exit nonzero; held.txt remains staged' "exit=$($run.ExitCode); staged=$(Staged $r); log=$($run.Log)"

    $r=New-Repo 'dry-run'; Set-Content (Join-Path $r.Dir 'safe.txt') 'safe'; Complete $r; $beforeHead=Head $r; $beforeStatus=(Test-Git $r.Dir @('status','--porcelain=v1')) -join "`n"; $beforeIndex=(Test-Git $r.Dir @('diff','--cached','--binary')) -join "`n"; $beforeContent=(Get-FileHash (Join-Path $r.Dir 'safe.txt')).Hash; $run=Run-Monitor $r -DryRun; $afterHead=Head $r; $afterStatus=(Test-Git $r.Dir @('status','--porcelain=v1')) -join "`n"; $afterIndex=(Test-Git $r.Dir @('diff','--cached','--binary')) -join "`n"; $afterContent=(Get-FileHash (Join-Path $r.Dir 'safe.txt')).Hash
    Check 'dry run preserves HEAD, index, status and content' ($run.ExitCode -eq 0 -and $beforeHead -eq $afterHead -and $beforeStatus -eq $afterStatus -and $beforeIndex -eq $afterIndex -and $beforeContent -eq $afterContent) "head=$beforeHead status=$beforeStatus index=$beforeIndex content=$beforeContent" "exit=$($run.ExitCode) head=$afterHead status=$afterStatus index=$afterIndex content=$afterContent log=$($run.Log)"

    $r=New-Repo 'failed-check'; New-Item -ItemType Directory (Join-Path $r.Dir 'backend')|Out-Null; Set-Content (Join-Path $r.Dir 'backend/source.py') 'preserve me'; Set-Content (Join-Path $r.Dir 'check.ps1') 'exit 7'; Complete $r; $beforeHead=Head $r; $beforeContent=(Get-FileHash (Join-Path $r.Dir 'backend/source.py')).Hash; $run=Run-Monitor $r; $afterHead=Head $r; $afterContent=(Get-FileHash (Join-Path $r.Dir 'backend/source.py')).Hash
    Check 'failed check reports exact child failure and preserves file/index' ($run.ExitCode -ne 0 -and $run.Log -match 'Backend tests failed \(exit 7;' -and $afterHead -eq $beforeHead -and $afterContent -eq $beforeContent -and -not (Staged $r)) "child exit=7; monitor nonzero; HEAD=$beforeHead; index empty; content=$beforeContent" "monitor=$($run.ExitCode); childResult=$($run.Log); HEAD=$afterHead; index=$(Staged $r); content=$afterContent; stderr=$($run.Stderr)"

    $r=New-Repo 'frontend-checks'; New-Item -ItemType Directory (Join-Path $r.Dir 'frontend')|Out-Null; Set-Content (Join-Path $r.Dir 'frontend/source.ts') 'source'; Set-Content (Join-Path $r.Dir 'check.ps1') 'exit 0'; Complete $r; $run=Run-Monitor $r
    Check 'frontend lint and production build run successfully from frontend directory' ($run.ExitCode -eq 0 -and $run.Log -match 'CHECK frontend lint passed' -and $run.Log -match 'CHECK frontend build passed') 'both frontend checks passed' "exit=$($run.ExitCode); log=$($run.Log)"

    $r=New-Repo 'npm-command'; New-Item -ItemType Directory (Join-Path $r.Dir 'frontend')|Out-Null; Set-Content (Join-Path $r.Dir 'frontend/source.ts') 'source'; Set-Content (Join-Path $r.Dir 'frontend/package.json') '{"scripts":{"lint":"node -e ''process.exit(0)''","build":"node -e ''process.exit(0)''"}}'; Complete $r; $run=Run-Monitor $r -UseNpm
    Check 'configured npm resolves, runs in frontend directory, and is waited for' ($run.ExitCode -eq 0 -and $run.Log -match 'COMMAND exit label=Frontend lint code=0' -and $run.Log -match 'COMMAND exit label=Frontend build code=0') 'npm checks exit 0 in frontend directory' "exit=$($run.ExitCode); log=$($run.Log); stderr=$($run.Stderr)"

    $r=New-Repo 'npm-lint-failure'; New-Item -ItemType Directory (Join-Path $r.Dir 'frontend')|Out-Null; Set-Content (Join-Path $r.Dir 'frontend/source.ts') 'source'; Set-Content (Join-Path $r.Dir 'frontend/package.json') '{"scripts":{"lint":"node -e ''console.error(\"intentional lint failure\");process.exit(254)''","build":"node -e ''process.exit(0)''"}}'; Complete $r; $before=Head $r; $run=Run-Monitor $r -UseNpm
    Check 'real npm lint exit 254 remains fatal and preserves the batch' ($run.ExitCode -ne 0 -and (Head $r) -eq $before -and -not (Staged $r) -and $run.Log -match 'COMMAND exit label=Frontend lint code=254' -and $run.Log -match 'intentional lint failure') "npm lint nonzero; no commit/staging; HEAD=$before" "exit=$($run.ExitCode); HEAD=$(Head $r); staged=$(Staged $r); log=$($run.Log)"

    # A file changed by a successful check invalidates the whole batch.
    $r=New-Repo 'concurrent-change'; New-Item -ItemType Directory (Join-Path $r.Dir 'backend')|Out-Null; Set-Content (Join-Path $r.Dir 'backend/source.py') 'before'; Set-Content (Join-Path $r.Dir 'check.ps1') "Set-Content -LiteralPath '$(Join-Path $r.Dir 'backend/source.py')' 'changed'; exit 0"; Complete $r; $before=Head $r; $run=Run-Monitor $r; $after=Head $r
    Check 'modification during checks aborts commit' ($run.ExitCode -ne 0 -and $after -eq $before -and $run.Log -match 'Working tree changed during checks') "nonzero; HEAD=$before unchanged" "exit=$($run.ExitCode); HEAD=$after; log=$($run.Log)"

    # STOP during a running child check must interrupt it and block commit/push.
    $r=New-Repo 'stop-during-check'; New-Item -ItemType Directory (Join-Path $r.Dir 'backend')|Out-Null; Set-Content (Join-Path $r.Dir 'backend/source.py') 'source'; Set-Content (Join-Path $r.Dir 'check.ps1') 'Start-Sleep -Seconds 20; exit 0'; Complete $r; $before=Head $r; $async=Run-Monitor $r -Async; Start-Sleep -Seconds 2; $duplicate=Run-Monitor $r; New-Item -ItemType File -Path (Join-Path $r.Dir '.auto-git/STOP') -Force|Out-Null; $async.Process.WaitForExit(); $async.Process.Refresh(); $stopLog=Get-Content (Join-Path $r.Dir '.auto-git/auto-git.log') -Raw; $after=Head $r
    Check 'single-instance lock rejects concurrent monitor and STOP prevents commit' ($duplicate.ExitCode -eq 0 -and $duplicate.Stdout -match 'already running' -and $async.Process.ExitCode -ne 0 -and $after -eq $before -and $stopLog -match 'interrupted') "duplicate exits safely; original interrupted; HEAD=$before" "duplicate=$($duplicate.Stdout); exit=$($async.Process.ExitCode); HEAD=$after; log=$stopLog"

    # Remote ahead and divergent histories are separate local bare-remote scenarios.
    foreach ($mode in @('ahead','diverged')) {
        $r=New-Repo ("remote-$mode"); Set-Content (Join-Path $r.Dir 'local.txt') 'local'; Complete $r
        $clone=Join-Path $TempRoot ("peer-$mode"); $null=& git clone --branch main $r.Bare $clone 2>$null
        $null=Test-Git $clone @('config','user.name','Integration Test'); $null=Test-Git $clone @('config','user.email','integration@example.invalid')
        if ($mode -eq 'diverged') { Set-Content (Join-Path $r.Dir 'local-commit.txt') 'local commit'; $null=Test-Git $r.Dir @('add','local-commit.txt'); $null=Test-Git $r.Dir @('commit','-m','local divergent change') }
        Set-Content (Join-Path $clone 'remote.txt') 'remote'; $null=Test-Git $clone @('add','remote.txt'); $null=Test-Git $clone @('commit','-m','remote advance'); $null=Test-Git $clone @('push','origin','main')
        $before=Head $r; $run=Run-Monitor $r; $after=Head $r
        Check "remote $mode history blocks push" ($run.ExitCode -ne 0 -and $after -eq $before) "nonzero; local HEAD=$before retained; remote unchanged by monitor" "exit=$($run.ExitCode); head=$after; log=$($run.Log); stderr=$($run.Stderr)"
    }

    if (-not $IsWindows) {
        $r=New-Repo 'transient-push'; $hookPath=Join-Path $r.Bare 'hooks/pre-receive'
        $hookBody="#!/bin/sh`ncount=`"`$GIT_DIR/pre-receive-count`"`nif [ ! -f `"`$count`" ]; then printf 1 > `"`$count`"; echo simulated temporary network-side rejection >&2; exit 1; fi`nexit 0`n"
        [IO.File]::WriteAllText($hookPath,$hookBody,[Text.UTF8Encoding]::new($false)); $null=& chmod +x $hookPath
        Set-Content (Join-Path $r.Dir 'retry.txt') 'retry safely'; Complete $r; $run=Run-Monitor $r -PushRetries 1 -RetryDelaySeconds 1; $remote=(& git "--git-dir=$($r.Bare)" rev-parse refs/heads/main 2>$null | Select-Object -Last 1)
        Check 'temporary push rejection is retried a bounded number of times' ($run.ExitCode -eq 0 -and $remote -eq (Head $r) -and $run.Log -match 'Push attempt 1 failed.*retrying') 'one safe retry then pushed; remote equals local HEAD' "exit=$($run.ExitCode); remote=$remote; log=$($run.Log)"
    } else { Write-Host 'SKIP transient receive-hook retry case on Windows (shell hook portability)' }

    # Continuous checkpointing starts from a clean baseline and groups only
    # later stable manual edits; repeated saves reset the quiet period.
    $r=New-Repo 'checkpoint-manual-edits'; Set-Content (Join-Path $r.Dir 'preexisting.txt') 'leave out'; $before=Head $r
    $monitor=Run-Monitor $r -Async -ContinuousCheckpoints -CheckpointQuietSeconds 2
    Start-Sleep -Milliseconds 500
    Set-Content (Join-Path $r.Dir 'alpha.txt') 'first save'
    $firstSeen=Wait-ForLog (Join-Path $r.Dir '.auto-git/auto-git.log') 'CHECKPOINT changed eligible paths=count=1'
    Start-Sleep -Milliseconds 500
    Set-Content (Join-Path $r.Dir 'alpha.txt') 'final saved content'; Set-Content (Join-Path $r.Dir 'beta.txt') 'second file'
    $groupSeen=Wait-ForLog (Join-Path $r.Dir '.auto-git/auto-git.log') 'CHECKPOINT changed eligible paths=count=2'
    Start-Sleep -Seconds 1
    $notTooEarly=(Head $r) -eq $before
    $publishedLog=Wait-ForLog (Join-Path $r.Dir '.auto-git/auto-git.log') 'CHECKPOINT push succeeded' 20; $published=$publishedLog -match 'CHECKPOINT push succeeded'; Stop-ContinuousMonitor $monitor
    $checkpointPaths=Test-Git $r.Dir @('diff-tree','--no-commit-id','--name-only','-r','HEAD'); $checkpointRemote=(& git "--git-dir=$($r.Bare)" rev-parse refs/heads/main 2>$null | Select-Object -Last 1)
    $preexistingStillDirty=(Test-Git $r.Dir @('status','--porcelain','--','preexisting.txt')).Count -eq 1
    Check 'continuous checkpoint groups stable manual edits, coalesces repeated saves, and excludes startup changes' ($published -and $notTooEarly -and $checkpointRemote -eq (Head $r) -and (Head $r) -ne $before -and @($checkpointPaths | Where-Object { $_ -in @('alpha.txt','beta.txt') }).Count -eq 2 -and $checkpointPaths.Count -eq 2 -and $preexistingStillDirty -and (Get-Content (Join-Path $r.Dir 'alpha.txt') -Raw) -match 'final saved content' -and $firstSeen -match 'count=1' -and $groupSeen -match 'count=2') 'one pushed checkpoint for alpha/beta after final save; startup-dirty file remains uncommitted' "published=$published; notTooEarly=$notTooEarly; commitPaths=$($checkpointPaths -join ','); remote=$checkpointRemote; preexistingStillDirty=$preexistingStillDirty; log=$(Get-Content (Join-Path $r.Dir '.auto-git/auto-git.log') -Raw)"

    # A clean tracked file modified after startup must enter the candidate set.
    $r=New-Repo 'checkpoint-tracked-after-start'; Set-Content (Join-Path $r.Dir 'tracked-after-start.txt') 'baseline'; $null=Test-Git $r.Dir @('add','tracked-after-start.txt'); $null=Test-Git $r.Dir @('commit','-m','track checkpoint fixture'); $null=Test-Git $r.Dir @('push','origin','main')
    $before=Head $r; $monitor=Run-Monitor $r -Async -ContinuousCheckpoints -CheckpointQuietSeconds 2
    Start-Sleep -Milliseconds 500; Set-Content (Join-Path $r.Dir 'tracked-after-start.txt') 'modified after monitor startup'
    $detected=Wait-ForLog (Join-Path $r.Dir '.auto-git/auto-git.log') 'CHECKPOINT changed eligible paths=.*tracked-after-start\.txt' 10
    $publishedLog=Wait-ForLog (Join-Path $r.Dir '.auto-git/auto-git.log') 'CHECKPOINT push succeeded' 20; $published=$publishedLog -match 'CHECKPOINT push succeeded'; Stop-ContinuousMonitor $monitor
    $trackedPaths=if ($published) { Test-Git $r.Dir @('diff-tree','--no-commit-id','--name-only','-r','HEAD') } else { @() }
    $trackedRemote=(& git "--git-dir=$($r.Bare)" rev-parse refs/heads/main 2>$null | Select-Object -Last 1)
    Check 'tracked file modified after monitor startup is detected and checkpointed' ($detected -match 'tracked-after-start\.txt' -and $published -and (Head $r) -ne $before -and $trackedRemote -eq (Head $r) -and $trackedPaths.Count -eq 1 -and $trackedPaths[0] -eq 'tracked-after-start.txt') 'new tracked-file change detected after startup and pushed as one path' "detected=$($detected -match 'tracked-after-start\.txt'); published=$published; committed=$($trackedPaths -join ','); remote=$trackedRemote; log=$(Get-Content (Join-Path $r.Dir '.auto-git/auto-git.log') -Raw)"

    # Exact reported timing: nine startup-dirty paths remain excluded while a
    # new docs file waits through the full 150-second checkpoint quiet period.
    $r=New-Repo 'checkpoint-exact-150-seconds'
    for ($i=1; $i -le 9; $i++) { Set-Content (Join-Path $r.Dir ('preexisting-{0:D2}.txt' -f $i)) "keep preexisting $i" }
    $before=Head $r; $monitor=Run-Monitor $r -Async -ContinuousCheckpoints -CheckpointQuietSeconds 150
    Start-Sleep -Milliseconds 500; $changedAt=Get-Date
    New-Item -ItemType Directory -Path (Join-Path $r.Dir 'docs') -Force|Out-Null
    Set-Content (Join-Path $r.Dir 'docs/autogit-checkpoint-test.md') 'new file after monitor startup'
    $detected=Wait-ForLog (Join-Path $r.Dir '.auto-git/auto-git.log') 'CHECKPOINT changed eligible paths=count=1 paths=\[docs/autogit-checkpoint-test\.md\]' 10
    $publishedLog=Wait-ForLog (Join-Path $r.Dir '.auto-git/auto-git.log') 'CHECKPOINT push succeeded' 190; $published=$publishedLog -match 'CHECKPOINT push succeeded'; $elapsed=((Get-Date)-$changedAt).TotalSeconds
    Stop-ContinuousMonitor $monitor
    $exactPaths=if ($published) { Test-Git $r.Dir @('diff-tree','--no-commit-id','--name-only','-r','HEAD') } else { @() }
    $preexistingRemaining=0; for ($i=1; $i -le 9; $i++) { $preexistingRemaining += (Test-Git $r.Dir @('status','--porcelain','--',('preexisting-{0:D2}.txt' -f $i))).Count }
    $exactRemote=(& git "--git-dir=$($r.Bare)" rev-parse refs/heads/main 2>$null | Select-Object -Last 1)
    Check 'new eligible docs file checkpoints after the full 150-second quiet period while nine startup paths stay excluded' ($detected -match 'docs/autogit-checkpoint-test\.md' -and $published -and $elapsed -ge 150 -and (Head $r) -ne $before -and $exactRemote -eq (Head $r) -and $exactPaths.Count -eq 1 -and $exactPaths[0] -eq 'docs/autogit-checkpoint-test.md' -and $preexistingRemaining -eq 9) 'exact new docs path pushed after >=150s; all nine startup-dirty files remain outside commit' "detected=$($detected -match 'docs/autogit-checkpoint-test.md'); published=$published; elapsed=$([Math]::Round($elapsed,1)); paths=$($exactPaths -join ','); preexistingRemaining=$preexistingRemaining; remote=$exactRemote"

    # A file changed during validation must not be committed or left staged.
    $r=New-Repo 'checkpoint-concurrent-change'; New-Item -ItemType Directory (Join-Path $r.Dir 'backend')|Out-Null; Set-Content (Join-Path $r.Dir 'check.ps1') 'Start-Sleep -Seconds 3; exit 0'; $before=Head $r
    $monitor=Run-Monitor $r -Async -ContinuousCheckpoints -CheckpointQuietSeconds 5
    Start-Sleep -Milliseconds 500; Set-Content (Join-Path $r.Dir 'backend/source.py') 'before check'
    $started=Wait-ForLog (Join-Path $r.Dir '.auto-git/auto-git.log') 'COMMAND start label=Backend tests' 15
    Set-Content (Join-Path $r.Dir 'backend/source.py') 'concurrent final content'
    $rejected=Wait-ForLog (Join-Path $r.Dir '.auto-git/auto-git.log') 'CHECKPOINT REJECTED: Working tree changed during checkpoint checks\.' 12
    Stop-ContinuousMonitor $monitor; $after=Head $r; $stagedAfter=Staged $r
    Check 'concurrent checkpoint edit aborts before staging and commit' ($started -match 'COMMAND start label=Backend tests' -and $rejected -match 'changed during checkpoint checks' -and $after -eq $before -and -not $stagedAfter) 'validation detects concurrent edit; HEAD/index unchanged' "headBefore=$before; headAfter=$after; staged=$stagedAfter; log=$(Get-Content (Join-Path $r.Dir '.auto-git/auto-git.log') -Raw)"

    # Codex edits are held while a response is active, then receive a fresh
    # checkpoint quiet period after Stop if no explicit handoff was queued.
    $r=New-Repo 'checkpoint-codex-handoff-required'; $before=Head $r
    $active=Invoke-StopHook $r '' 'UserPromptSubmit' 'checkpoint-incomplete-session'
    $monitor=Run-Monitor $r -Async -ContinuousCheckpoints -CheckpointQuietSeconds 1
    Start-Sleep -Milliseconds 500; Set-Content (Join-Path $r.Dir 'incomplete-codex.txt') 'unfinished Codex work'
    Start-Sleep -Seconds 2; $unchangedWhileActive=(Head $r) -eq $before
    $ended=Invoke-StopHook $r '' 'Stop' 'checkpoint-incomplete-session'
    $releasedLog=Wait-ForLog (Join-Path $r.Dir '.auto-git/auto-git.log') 'CHECKPOINT push succeeded' 15; $publishedAfterEnd=$releasedLog -match 'CHECKPOINT push succeeded'; Stop-ContinuousMonitor $monitor
    $codexCheckpointPaths=if ($publishedAfterEnd) { Test-Git $r.Dir @('diff-tree','--no-commit-id','--name-only','-r','HEAD') } else { @() }
    Check 'checkpoint defers Codex changes until Stop then starts a fresh quiet period' ($active.ExitCode -eq 0 -and $ended.ExitCode -eq 0 -and $unchangedWhileActive -and $publishedAfterEnd -and $codexCheckpointPaths.Count -eq 1 -and $codexCheckpointPaths[0] -eq 'incomplete-codex.txt') 'no commit while active; one checkpoint after turn guard release and quiet period' "active=$($active.Stdout); stop=$($ended.Stdout); unchangedWhileActive=$unchangedWhileActive; publishedAfterStop=$publishedAfterEnd; paths=$($codexCheckpointPaths -join ','); log=$(Get-Content (Join-Path $r.Dir '.auto-git/auto-git.log') -Raw)"

    # An explicit Codex handoff remains task-scoped while checkpoint mode runs.
    $r=New-Repo 'checkpoint-codex-explicit-handoff'; $before=Head $r
    $active=Invoke-StopHook $r '' 'UserPromptSubmit' 'checkpoint-completed-session'
    $monitor=Run-Monitor $r -Async -ContinuousCheckpoints -CheckpointQuietSeconds 1
    Start-Sleep -Milliseconds 500; Set-Content (Join-Path $r.Dir 'completed-task.txt') 'completed Codex task'; Set-Content (Join-Path $r.Dir 'unlisted.txt') 'leave unlisted'
    $hook=Invoke-StopHook $r "Finished and checked this task.`nAUTOGIT-COMMIT: BEGIN`ncompleted-task.txt`nAUTOGIT-COMMIT: END" 'Stop' 'checkpoint-completed-session'
    $hookLog=Wait-ForLog (Join-Path $r.Dir '.auto-git/auto-git.log') 'PUSH succeeded for' 20; $handedOff=$hookLog -match 'PUSH succeeded for'; Stop-ContinuousMonitor $monitor
    $explicitPaths=if ($handedOff) { Test-Git $r.Dir @('diff-tree','--no-commit-id','--name-only','-r','HEAD') } else { @() }
    Check 'Codex handoff keeps exact path scope when checkpoint mode is enabled' ($active.ExitCode -eq 0 -and $hook.ExitCode -eq 0 -and $handedOff -and (Head $r) -ne $before -and $explicitPaths.Count -eq 1 -and $explicitPaths[0] -eq 'completed-task.txt' -and (Test-Git $r.Dir @('status','--porcelain','--','unlisted.txt')).Count -eq 1) 'explicit task file committed; unlisted change remains untouched' "hook=$($hook.Stdout); handedOff=$handedOff; committed=$($explicitPaths -join ','); unlisted=$(Test-Git $r.Dir @('status','--porcelain','--','unlisted.txt') | ConvertTo-Json -Compress); log=$(Get-Content (Join-Path $r.Dir '.auto-git/auto-git.log') -Raw)"

    if (-not $IsWindows) {
        $r=New-Repo 'checkpoint-push-retry'; $hookPath=Join-Path $r.Bare 'hooks/pre-receive'
        $hookBody="#!/bin/sh`ncount=`"`$GIT_DIR/pre-receive-count`"`nif [ ! -f `"`$count`" ]; then printf 1 > `"`$count`"; echo simulated checkpoint push rejection >&2; exit 1; fi`nexit 0`n"
        [IO.File]::WriteAllText($hookPath,$hookBody,[Text.UTF8Encoding]::new($false)); $null=& chmod +x $hookPath
        $before=Head $r; $monitor=Run-Monitor $r -Async -ContinuousCheckpoints -CheckpointQuietSeconds 1 -PushRetries 1 -RetryDelaySeconds 1
        Start-Sleep -Milliseconds 500; Set-Content (Join-Path $r.Dir 'retry-checkpoint.txt') 'manual checkpoint'
        $checkpointLog=Wait-ForLog (Join-Path $r.Dir '.auto-git/auto-git.log') 'CHECKPOINT push succeeded' 20; $published=$checkpointLog -match 'CHECKPOINT push succeeded'; Stop-ContinuousMonitor $monitor
        $remote=(& git "--git-dir=$($r.Bare)" rev-parse refs/heads/main 2>$null | Select-Object -Last 1)
        Check 'continuous checkpoint push retries are bounded and publish the existing commit once' ($published -and $remote -eq (Head $r) -and (Head $r) -ne $before -and $checkpointLog -match 'Checkpoint push attempt 1 failed.*retrying' -and $checkpointLog -match 'CHECKPOINT push succeeded') 'one bounded retry then remote matches the single checkpoint commit' "published=$published; remote=$remote; head=$(Head $r); log=$checkpointLog"
    } else { Write-Host 'SKIP checkpoint receive-hook retry case on Windows (shell hook portability)' }
} catch {
    $script:failed++
    Write-Host "EXCEPTION: $($_.Exception.Message)`nSTACK:`n$($_.ScriptStackTrace)"
} finally {
    if ($failed -eq 0) { Remove-Item -LiteralPath $TempRoot -Recurse -Force -ErrorAction SilentlyContinue; Write-Host "Cleaned test temp root after success: $TempRoot" }
    else { Write-Host "Retained failure diagnostics and isolated repositories: $TempRoot" }
}
Write-Host "RESULT passed=$passed failed=$failed"
if ($failed) { exit 1 }
