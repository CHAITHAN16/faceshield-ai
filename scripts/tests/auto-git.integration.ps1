[CmdletBinding()]
param()
$ErrorActionPreference = 'Continue'
$ScriptUnderTest = (Resolve-Path (Join-Path $PSScriptRoot '../auto-git.ps1')).Path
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
    $null = & git -C $dir add -- scripts/auto-git.ps1
    $null = & git -C $dir commit -m 'monitor fixture' 2>$null
    $null = & git -C $dir push origin main 2>$null
    New-Item -ItemType Directory -Path (Join-Path $dir '.auto-git') -Force | Out-Null
    return @{ Dir=$dir; Bare=$bare }
}
function Run-Monitor($Repo, [switch]$DryRun, [switch]$Async, [switch]$UseNpm) {
    $config = Join-Path $TempRoot ('config-' + [guid]::NewGuid().ToString('N') + '.json')
    $lintCommand = if ($UseNpm) { @{ executable='npm'; arguments=@('run','lint') } } else { @{ executable=(Get-ProcessPath); arguments=@('-NoProfile','-File',(Join-Path $Repo.Dir 'check.ps1')) } }
    $buildCommand = if ($UseNpm) { @{ executable='npm'; arguments=@('run','build') } } else { @{ executable=(Get-ProcessPath); arguments=@('-NoProfile','-File',(Join-Path $Repo.Dir 'check.ps1')) } }
    $cfg = @{
        quietSeconds=0; pollSeconds=1; branch='main'; remote='origin'
        backendTest=@{ executable=(Get-ProcessPath); arguments=@('-NoProfile','-File',(Join-Path $Repo.Dir 'check.ps1')) }
        frontendLint=$lintCommand
        frontendBuild=$buildCommand
    } | ConvertTo-Json -Depth 6
    Set-Content -LiteralPath $config -Value $cfg -Encoding UTF8
    $stdout = Join-Path $TempRoot 'monitor.stdout.log'; $stderr = Join-Path $TempRoot 'monitor.stderr.log'
    $monitorArgs = @('-NoProfile','-File',(Join-Path $Repo.Dir 'scripts/auto-git.ps1'),'-Once','-QuietSeconds','0','-PollSeconds','1','-ConfigPath',$config)
    if ($DryRun) { $monitorArgs += '-DryRun' }
    $psi=[System.Diagnostics.ProcessStartInfo]::new(); $psi.FileName=(Get-ProcessPath); foreach($a in $monitorArgs){[void]$psi.ArgumentList.Add([string]$a)}; $psi.WorkingDirectory=$Repo.Dir; $psi.UseShellExecute=$false; $psi.CreateNoWindow=$true; $psi.RedirectStandardOutput=$true; $psi.RedirectStandardError=$true
    $proc=[System.Diagnostics.Process]::new(); $proc.StartInfo=$psi; $null=$proc.Start(); $outTask=$proc.StandardOutput.ReadToEndAsync(); $errTask=$proc.StandardError.ReadToEndAsync()
    if ($Async) { return [pscustomobject]@{ Process=$proc; StdoutPath=$stdout; StderrPath=$stderr; Repo=$Repo; OutTask=$outTask; ErrTask=$errTask } }
    $proc.WaitForExit(); $proc.Refresh(); $outText=$outTask.Result; $errText=$errTask.Result
    [IO.File]::WriteAllText($stdout,$outText); [IO.File]::WriteAllText($stderr,$errText)
    $monitorLog = Get-Content -LiteralPath (Join-Path $Repo.Dir '.auto-git/auto-git.log') -Raw -ErrorAction SilentlyContinue
    return [pscustomobject]@{ ExitCode=[int]$proc.ExitCode; Stdout=$outText; Stderr=$errText; Log=$monitorLog }
}
function Head($Repo) { return ((Test-Git $Repo.Dir @('rev-parse','HEAD')) -join '').Trim() }
function Staged($Repo) { return ((Test-Git $Repo.Dir @('diff','--cached','--name-only')) -join "`n") }
function Complete($Repo) {
    $records = ((& git -C $Repo.Dir status --porcelain=v1 -z --untracked-files=all) -join "`n").Split([char]0,[StringSplitOptions]::RemoveEmptyEntries)
    $paths = @($records | ForEach-Object { if ($_.Length -ge 4) { $_.Substring(3).Replace('\','/') } } | Where-Object { $_ })
    Set-Content -LiteralPath (Join-Path $Repo.Dir '.auto-git/TASK-PATHS') -Value $paths -Encoding UTF8
    Set-Content -LiteralPath (Join-Path $Repo.Dir '.auto-git/TASK-COMPLETE') 'TASK-COMPLETE test-nonce-12345678' -Encoding ASCII
}
function Check([string]$Name, [bool]$Condition, [string]$Expected, [string]$Actual) { Assert $Condition $Name $Expected $Actual }

try {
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
} catch {
    $script:failed++
    Write-Host "EXCEPTION: $($_.Exception.Message)`nSTACK:`n$($_.ScriptStackTrace)"
} finally {
    if ($failed -eq 0) { Remove-Item -LiteralPath $TempRoot -Recurse -Force -ErrorAction SilentlyContinue; Write-Host "Cleaned test temp root after success: $TempRoot" }
    else { Write-Host "Retained failure diagnostics and isolated repositories: $TempRoot" }
}
Write-Host "RESULT passed=$passed failed=$failed"
if ($failed) { exit 1 }
