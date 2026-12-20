[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

function Write-HookResult([hashtable]$Result) {
    [Console]::Out.WriteLine(($Result | ConvertTo-Json -Compress -Depth 4))
}

function Get-GitStatusRecords([string]$Root) {
    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = 'git'
    foreach ($arg in @('-C', $Root, 'status', '--porcelain=v1', '-z', '--untracked-files=all')) {
        [void]$psi.ArgumentList.Add($arg)
    }
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $proc = [System.Diagnostics.Process]::new()
    $proc.StartInfo = $psi
    [void]$proc.Start()
    $memory = [System.IO.MemoryStream]::new()
    $proc.StandardOutput.BaseStream.CopyTo($memory)
    $stderr = $proc.StandardError.ReadToEnd()
    $proc.WaitForExit()
    if ($proc.ExitCode -ne 0) { throw 'Unable to inspect Git working-tree status.' }
    $records = [System.Text.Encoding]::UTF8.GetString($memory.ToArray()).Split([char]0, [StringSplitOptions]::RemoveEmptyEntries)
    $paths = [System.Collections.Generic.List[string]]::new()
    for ($i = 0; $i -lt $records.Length; $i++) {
        $record = $records[$i]
        if ($record.Length -lt 4) { throw 'Could not parse a Git status record.' }
        $xy = $record.Substring(0, 2)
        $path = $record.Substring(3).Replace('\', '/')
        $paths.Add($path)
        if ($xy -match '[RC]' -and $i + 1 -lt $records.Length) { $i++ }
    }
    return $paths.ToArray()
}

function Write-AutoGitLog([string]$Root, [string]$Message) {
    $state = Join-Path $Root '.auto-git'
    New-Item -ItemType Directory -Path $state -Force | Out-Null
    Add-Content -LiteralPath (Join-Path $state 'auto-git.log') -Value ('{0} {1}' -f (Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK'), $Message)
}

try {
    $eventText = [Console]::In.ReadToEnd()
    $eventData = $eventText | ConvertFrom-Json
    $cwd = [string]$eventData.cwd
    if (-not $cwd) { Write-HookResult @{ continue = $true }; exit 0 }
    $git = Get-Command git -CommandType Application -ErrorAction Stop | Select-Object -First 1
    $rootOutput = & $git.Source -C $cwd rev-parse --show-toplevel 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $rootOutput) { Write-HookResult @{ continue = $true }; exit 0 }
    $root = [IO.Path]::GetFullPath([string]$rootOutput).TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)
    # This user-level hook may run in many repositories; only handle this project.
    if (-not (Test-Path -LiteralPath (Join-Path $root 'scripts/auto-git.ps1')) -or -not (Test-Path -LiteralPath (Join-Path $root 'scripts/auto-git-config.json'))) {
        Write-HookResult @{ continue = $true }; exit 0
    }
    $state = Join-Path $root '.auto-git'
    $activeDir = Join-Path $state 'active-sessions'
    $sessionId = [string]$eventData.session_id
    if ([string]::IsNullOrWhiteSpace($sessionId)) { Write-HookResult @{ continue = $true }; exit 0 }
    $sha = [Security.Cryptography.SHA256]::Create()
    $sessionHash = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($sessionId))).Replace('-', '').ToLowerInvariant()
    $sha.Dispose()
    $activeFile = Join-Path $activeDir ($sessionHash + '.active')

    if ([string]$eventData.hook_event_name -in @('SessionStart', 'UserPromptSubmit')) {
        New-Item -ItemType Directory -Path $activeDir -Force | Out-Null
        [IO.File]::WriteAllText($activeFile, (Get-Date -Format o), [Text.UTF8Encoding]::new($false))
        Write-HookResult @{ continue = $true }; exit 0
    }
    if ([string]$eventData.hook_event_name -eq 'SessionEnd') {
        Remove-Item -LiteralPath $activeFile -Force -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $state) { Write-AutoGitLog $root 'Codex session ended; active-session guard released.' }
        Write-HookResult @{ continue = $true }; exit 0
    }
    if ([string]$eventData.hook_event_name -ne 'Stop') { Write-HookResult @{ continue = $true }; exit 0 }

    $message = [string]$eventData.last_assistant_message
    $blocks = [regex]::Matches($message, '(?ms)^AUTOGIT-COMMIT: BEGIN\r?\n(?<paths>.*?)^AUTOGIT-COMMIT: END[ \t]*(?:\r?\n|$)')
    # Stop is the end of the current assistant turn. A later UserPromptSubmit
    # reacquires this session's guard before Codex starts another turn. Leaving
    # the marker here made an ordinary completed turn look active indefinitely
    # until the user closed the whole Codex session.
    if ($blocks.Count -eq 0) {
        Remove-Item -LiteralPath $activeFile -Force -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $state) { Write-AutoGitLog $root 'Codex turn stopped without an Auto Git handoff; active-session guard released until the next prompt.' }
        Write-HookResult @{ continue = $true }; exit 0
    }
    if ($blocks.Count -ne 1) { Write-HookResult @{ decision = 'block'; reason = 'Auto Git handoff must contain exactly one AUTOGIT-COMMIT file list. No files were queued.' }; exit 0 }

    $complete = Join-Path $state 'TASK-COMPLETE'
    $manifest = Join-Path $state 'TASK-PATHS'
    if (Test-Path -LiteralPath (Join-Path $state 'STOP')) { throw 'Auto Git STOP marker is present; no files were queued.' }
    if ((Test-Path -LiteralPath $complete) -or (Test-Path -LiteralPath $manifest)) { throw 'A pending Auto Git handoff already exists; refusing to replace it.' }

    $pathBlock = $blocks[0].Groups['paths'].Value.TrimEnd([char]13, [char]10)
    $paths = @($pathBlock -split "\r?\n")
    if (-not $paths.Count -or @($paths | Where-Object { [string]::IsNullOrWhiteSpace($_) }).Count) { throw 'Auto Git handoff file list is empty or contains a blank path.' }
    if (@($paths | Select-Object -Unique).Count -ne $paths.Count) { throw 'Auto Git handoff contains duplicate paths.' }
    foreach ($path in $paths) {
        if ($path -ne $path.Trim() -or $path.StartsWith('/') -or $path -match '(^|/)\.\.?(/|$)' -or $path.Contains([char]0)) {
            throw 'Auto Git handoff contains an invalid or non-repository path.'
        }
    }

    $staged = & $git.Source -C $root diff --cached --quiet 2>$null
    if ($LASTEXITCODE -eq 1) { throw 'Pre-existing staged changes found; no files were queued.' }
    if ($LASTEXITCODE -ne 0) { throw 'Unable to verify the Git index; no files were queued.' }

    $eligible = @(Get-GitStatusRecords $root | Where-Object {
        $_ -notmatch '^\.auto-git/' -and
        $_ -notmatch '(^|/)\.git/' -and
        $_ -notmatch '(^|/)node_modules/' -and
        $_ -notmatch '(^|/)\.next/' -and
        $_ -notmatch '(^|/)(\.venv|venv)/' -and
        $_ -notmatch '(^|/)(__pycache__|\.pytest_cache)/' -and
        $_ -notmatch '(^|/)(dist|build|out|coverage|\.turbo)/' -and
        $_ -notmatch '(^|/)models/'
    })
    foreach ($path in $paths) {
        if ($path -notin $eligible) { throw 'Auto Git handoff includes a path that is not an eligible working-tree change.' }
    }

    New-Item -ItemType Directory -Path $state -Force | Out-Null
    $nonce = [guid]::NewGuid().ToString('N')
    $manifestTemp = Join-Path $state ('TASK-PATHS.' + $nonce + '.tmp')
    $completeTemp = Join-Path $state ('TASK-COMPLETE.' + $nonce + '.tmp')
    [IO.File]::WriteAllText($manifestTemp, (($paths -join "`n") + "`n"), [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllText($completeTemp, "TASK-COMPLETE codex-$nonce`n", [Text.ASCIIEncoding]::new())
    [IO.File]::Move($manifestTemp, $manifest)
    try { [IO.File]::Move($completeTemp, $complete) }
    catch { Remove-Item -LiteralPath $manifest -Force -ErrorAction SilentlyContinue; throw }

    Remove-Item -LiteralPath $activeFile -Force -ErrorAction SilentlyContinue

    Write-AutoGitLog $root "Codex completion handoff queued paths=$($paths.Count)"
    Write-HookResult @{ continue = $true; systemMessage = 'Auto Git received the completed task file list. Validation and safe publishing will run asynchronously in the monitor.' }
    exit 0
} catch {
    if ($root) { Write-AutoGitLog $root "Codex completion handoff rejected: $($_.Exception.Message)" }
    Write-HookResult @{ decision = 'block'; reason = "Auto Git did not queue this task: $($_.Exception.Message) Correct the handoff or leave it unqueued." }
    exit 0
}
