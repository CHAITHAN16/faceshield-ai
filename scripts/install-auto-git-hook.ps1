[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$hookTemplate = Join-Path $PSScriptRoot 'auto-git-hooks.json'
if (-not (Test-Path -LiteralPath $hookTemplate -PathType Leaf)) { throw 'Auto Git hook template is missing.' }

$codexHome = [string]$env:CODEX_HOME
if ([string]::IsNullOrWhiteSpace($codexHome)) { $codexHome = Join-Path $HOME '.codex' }
New-Item -ItemType Directory -Path $codexHome -Force | Out-Null
$target = Join-Path $codexHome 'hooks.json'
$incoming = Get-Content -LiteralPath $hookTemplate -Raw | ConvertFrom-Json -AsHashtable
if (Test-Path -LiteralPath $target -PathType Leaf) {
    $document = Get-Content -LiteralPath $target -Raw | ConvertFrom-Json -AsHashtable
} else {
    $document = [ordered]@{ hooks = [ordered]@{} }
}
if (-not ($document -is [System.Collections.IDictionary])) { throw 'Existing Codex hooks.json root must be a JSON object.' }
if (-not $document.Contains('hooks') -or -not ($document['hooks'] -is [System.Collections.IDictionary])) {
    $document['hooks'] = [ordered]@{}
}
$hookMap = $document['hooks']
$hadExistingConfig = Test-Path -LiteralPath $target -PathType Leaf
$addedEvents = [System.Collections.Generic.List[string]]::new()
foreach ($eventName in $incoming['hooks'].Keys) {
    $groups = @()
    if ($hookMap.Contains($eventName)) { $groups = @($hookMap[$eventName]) }
    $found = $false
    foreach ($existingGroup in $groups) {
        foreach ($handler in @($existingGroup['hooks'])) {
            if ($handler['type'] -eq 'command' -and $handler['command'] -match 'auto-git-stop-hook\.ps1') { $found = $true }
        }
    }
    if (-not $found) {
        $groups += $incoming['hooks'][$eventName][0]
        $hookMap[$eventName] = $groups
        $addedEvents.Add([string]$eventName)
    }
}
$document['hooks'] = $hookMap
if (-not $addedEvents.Count) {
    Write-Host "Auto Git lifecycle hooks are already installed in $target"
    Write-Host 'Review and trust them in Codex with /hooks before relying on automatic task handoffs.'
    return
}

$temp = Join-Path $codexHome ('hooks.json.' + [guid]::NewGuid().ToString('N') + '.tmp')
$json = ConvertTo-Json -InputObject $document -Depth 100
[IO.File]::WriteAllText($temp, $json + "`n", [Text.UTF8Encoding]::new($false))
if ($hadExistingConfig) {
    $backup = Join-Path $codexHome ('hooks.json.backup.' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
    Copy-Item -LiteralPath $target -Destination $backup -ErrorAction Stop
}
try { [IO.File]::Move($temp, $target, $true) }
catch { Remove-Item -LiteralPath $temp -Force -ErrorAction SilentlyContinue; throw }

Write-Host "Auto Git lifecycle hooks installed or updated ($($addedEvents -join ', ')) in $target"
if ($hadExistingConfig) { Write-Host "Existing hook configuration was backed up to $backup" }
Write-Host 'Review and trust this hook in Codex with /hooks before relying on automatic task handoffs.'
