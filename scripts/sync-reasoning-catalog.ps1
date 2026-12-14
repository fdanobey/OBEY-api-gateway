<#
.SYNOPSIS
Synchronizes the reasoning-model catalog fixture from public model metadata.
.DESCRIPTION
Merges two public HTTPS sources into scripts/fixtures/reasoning/catalog.json:
- https://models.dev/api.json (per-provider models with reasoning metadata)
- https://openrouter.ai/api/v1/models (reasoning objects with supported_efforts)
Only models with decision-reasoning metadata are kept. models.dev wins on
accepted effort sets; OpenRouter wins on mandatory/default_effort. Output is
deterministic: identical input produces byte-identical models (generated_at is
the only varying field and is excluded from drift comparison).
Exit codes: 0 no drift (or validation OK); 1 drift (fixture rewritten unless
-DryRun); 2 upstream unavailable (no rewrite); 3 fixture/schema parse failure;
4 script error. -FromCache performs no network requests; -ValidateFixtures
validates the committed fixture offline.
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [string]$FromCache,
    [switch]$ValidateFixtures
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$RepoRoot = Split-Path $PSScriptRoot -Parent
$FixturePath = Join-Path $PSScriptRoot 'fixtures\reasoning\catalog.json'
$ModelsDevUrl = 'https://models.dev/api.json'
$OpenRouterUrl = 'https://openrouter.ai/api/v1/models'

$Families = @('anthropic_manual', 'anthropic_adaptive', 'openai_reasoning', 'deepseek', 'openrouter', 'gemini', 'xai', 'none')
$Shapes = @('thinking_budget', 'adaptive', 'reasoning_effort', 'reasoning_max_tokens', 'none')
$Efforts = @('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')
$EffortRank = @{ 'none' = 0; 'minimal' = 1; 'low' = 2; 'medium' = 3; 'high' = 4; 'xhigh' = 5; 'max' = 6 }

# Documented per-model override table, keyed by normalized match key.
# Pins rows the upstream merge cannot produce itself. The z-ai/glm-5.2 entry
# is the regression anchor for the reported GLM-5.2 failure class (effort
# silently dropped): accepted high/max/none with mandatory reasoning and
# default max, plus aliases mapping every other client effort onto that set.
# Applied after the models.dev/OpenRouter merge; accepted_efforts are
# rank-sorted exactly like generated rows so the pinned row stays consistent.
$ModelOverrides = @{
    'z-ai/glm-5.2' = @{
        accepted_efforts = @('high', 'max', 'none')
        mandatory        = $true
        default_effort   = 'max'
        effort_aliases   = [ordered]@{ low = 'high'; medium = 'high'; xhigh = 'max'; minimal = 'none' }
    }
}

function Write-Summary {
    param([System.Collections.Specialized.OrderedDictionary]$Summary)
    $Summary | ConvertTo-Json -Depth 6 -Compress
}

function Exit-With {
    param([int]$Code, [System.Collections.Specialized.OrderedDictionary]$Summary)
    Write-Summary $Summary
    exit $Code
}

function Get-HttpStatusCode {
    param([System.Management.Automation.ErrorRecord]$ErrorRecord)
    try { return [int]$ErrorRecord.Exception.Response.StatusCode } catch { return 0 }
}

function Get-UpstreamPayloads {
    if (-not [string]::IsNullOrWhiteSpace($FromCache)) {
        $modelsPath = Join-Path $FromCache 'models-dev.json'
        $openRouterPath = Join-Path $FromCache 'openrouter.json'
        if (-not (Test-Path -LiteralPath $modelsPath) -or -not (Test-Path -LiteralPath $openRouterPath)) {
            throw "CACHE_MISSING: $FromCache must contain models-dev.json and openrouter.json."
        }
        return [ordered]@{
            modelsDev = (Get-Content -LiteralPath $modelsPath -Raw | ConvertFrom-Json)
            openRouter = (Get-Content -LiteralPath $openRouterPath -Raw | ConvertFrom-Json)
        }
    }
    $payloads = [ordered]@{}
    try {
        $payloads['modelsDev'] = Invoke-RestMethod -Method Get -Uri $ModelsDevUrl -TimeoutSec 60
    } catch {
        $status = Get-HttpStatusCode $_
        throw "UPSTREAM:models.dev unavailable (HTTP $status): $($_.Exception.Message)"
    }
    try {
        $payloads['openRouter'] = Invoke-RestMethod -Method Get -Uri $OpenRouterUrl -TimeoutSec 60
    } catch {
        $status = Get-HttpStatusCode $_
        throw "UPSTREAM:openrouter unavailable (HTTP $status): $($_.Exception.Message)"
    }
    $payloads
}

function ConvertTo-NormalizedKey {
    param([string]$Id)
    $key = $Id.ToLowerInvariant()
    if ($key.StartsWith('openrouter/')) { $key = $key.Substring(11) }
    $previous = $null
    while ($previous -ne $key) {
        $previous = $key
        $key = $key -replace ':(thinking|free|extended)$', ''
        $key = $key -replace '-thinking$', ''
        $key = $key -replace ':[a-z0-9._-]+$', ''
    }
    $key
}

function Get-ClaudeFamily {
    param([string]$Key)
    $tokens = @([regex]::Split($Key, '[^a-z0-9]+') | Where-Object { $_ })
    $position = -1
    for ($i = 0; $i -lt $tokens.Count; $i++) { if ($tokens[$i] -eq 'claude') { $position = $i; break } }
    if ($position -lt 0) { return 'anthropic_manual' }
    $major = $null; $minor = $null; $inNumbers = $false
    for ($i = $position + 1; $i -lt $tokens.Count; $i++) {
        $number = 0
        if ([int]::TryParse($tokens[$i], [ref]$number)) {
            if (-not $inNumbers) { $inNumbers = $true; $major = $number }
            elseif ($null -eq $minor) { $minor = $number; break }
        } elseif ($inNumbers) { break }
    }
    if ($null -ne $major -and $major -ge 5) { return 'anthropic_adaptive' }
    if ($major -eq 4 -and $null -ne $minor -and $minor -ge 7) { return 'anthropic_adaptive' }
    'anthropic_manual'
}

function Get-FamilyAndShape {
    param([string]$Key, $ReasoningOptions)
    $effortValues = $null
    $hasToggle = $false
    $hasBudget = $false
    foreach ($option in @($ReasoningOptions)) {
        if ($null -eq $option) { continue }
        $type = [string]$option.type
        if ($type -eq 'effort') {
            if ($null -eq $effortValues) {
                $effortValues = @($option.values | ForEach-Object { ([string]$_).ToLowerInvariant() })
            }
        } elseif ($type -eq 'budget_tokens') { $hasBudget = $true }
        elseif ($type -eq 'toggle') { $hasToggle = $true }
    }
    $base = $Key
    $slash = $Key.IndexOf('/')
    if ($slash -ge 0) { $base = $Key.Substring($slash + 1) }
    if ($Key -match '(?i)claude') {
        $family = Get-ClaudeFamily $Key
        $shape = 'thinking_budget'
        if ($family -eq 'anthropic_adaptive') { $shape = 'adaptive' }
        return [ordered]@{ family = $family; shape = $shape; effortValues = $effortValues; hasToggle = $hasToggle; hasBudget = $hasBudget }
    }
    $family = 'none'
    $shape = 'none'
    if ($base -match '(?i)^(o1|o3|o4)(-|$)' -or $base -match '(?i)gpt-5') { $family = 'openai_reasoning'; $shape = 'reasoning_effort' }
    elseif ($Key -match '(?i)grok') { $family = 'xai'; $shape = 'reasoning_effort' }
    elseif ($Key -match '(?i)deepseek') { $family = 'deepseek'; $shape = 'none' }
    elseif ($Key -match '(?i)gemini') { $family = 'gemini'; $shape = 'none' }
    elseif ($Key -match '(?i)(^|/)(glm|z-ai|zai)') { $family = 'openai_reasoning'; $shape = 'reasoning_effort' }
    elseif ($Key -match '(?i)qwen3|qwen.*qwq|(^|/)qwq') { $family = 'openai_reasoning'; $shape = 'reasoning_effort' }
    elseif ($Key -match '(?i)kimi|moonshot|minimax|mistral|magistral' -and $null -ne $effortValues) { $family = 'openai_reasoning'; $shape = 'reasoning_effort' }
    elseif ($null -ne $effortValues) { $family = 'openai_reasoning'; $shape = 'reasoning_effort' }
    [ordered]@{ family = $family; shape = $shape; effortValues = $effortValues; hasToggle = $hasToggle; hasBudget = $hasBudget }
}

function ConvertTo-EffortList {
    param($Values)
    $seen = @{}
    $result = New-Object System.Collections.ArrayList
    foreach ($value in @($Values)) {
        foreach ($item in @($value)) {
            $effort = ([string]$item).ToLowerInvariant()
            if ($Efforts -contains $effort -and -not $seen.ContainsKey($effort)) { $seen[$effort] = $true; [void]$result.Add($effort) }
        }
    }
    , $result.ToArray()
}

function Sort-EffortList {
    param($Values)
    $flat = @($Values | ForEach-Object { $_ })
    , (@($flat) | Sort-Object { $EffortRank[[string]$_] })
}

function Apply-ModelOverride {
    param($Entry, $Override)
    if ($Override.Contains('accepted_efforts')) { $Entry.accepted_efforts = @(Sort-EffortList $Override.accepted_efforts | ForEach-Object { $_ }) }
    if ($Override.Contains('mandatory')) { $Entry.mandatory = ($Override.mandatory -eq $true) }
    if ($Override.Contains('default_effort')) { $Entry.default_effort = [string]$Override.default_effort }
    if ($Override.Contains('effort_aliases')) {
        $aliases = [ordered]@{}
        foreach ($name in $Override.effort_aliases.Keys) { $aliases[[string]$name] = [string]$Override.effort_aliases[$name] }
        $Entry.effort_aliases = $aliases
    }
    $Entry
}

function Get-ModelEntry {
    param([string]$Key, $DevModel, [string]$DevSourceId, $OrModel)
    $devOptions = $null
    if ($null -ne $DevModel) { $devOptions = $DevModel.reasoning_options }
    $classification = Get-FamilyAndShape $Key $devOptions
    $family = $classification.family
    $shape = $classification.shape
    $accepted = ConvertTo-EffortList $classification.effortValues
    $orReasoning = $null
    if ($null -ne $OrModel) { $orReasoning = $OrModel.reasoning }
    if ($accepted.Count -eq 0 -and $shape -eq 'reasoning_effort' -and $classification.hasToggle) {
        $accepted = @('low', 'high')
    }
    if ($accepted.Count -eq 0 -and $shape -eq 'thinking_budget' -and ($classification.hasBudget -or $classification.hasToggle)) {
        $accepted = @('minimal', 'low', 'medium', 'high', 'xhigh')
    }
    if ($accepted.Count -eq 0 -and $null -ne $orReasoning -and $orReasoning.supported_efforts) {
        $accepted = ConvertTo-EffortList $orReasoning.supported_efforts
    }
    if ($accepted.Count -eq 0) {
        switch ($shape) {
            'reasoning_effort' { $accepted = @('low', 'medium', 'high') }
            'thinking_budget' { $accepted = @('minimal', 'low', 'medium', 'high', 'xhigh') }
            'adaptive' { $accepted = @('low', 'medium', 'high', 'xhigh') }
            'none' { $accepted = @('low', 'medium', 'high') }
            default { $accepted = @() }
        }
    }
    $accepted = Sort-EffortList $accepted
    $mandatory = $false
    $defaultEffort = $null
    if ($null -ne $orReasoning) {
        $mandatory = ($orReasoning.mandatory -eq $true)
        if ($orReasoning.default_effort) { $defaultEffort = ([string]$orReasoning.default_effort).ToLowerInvariant() }
    }
    if ($null -eq $defaultEffort -or ($accepted.Count -gt 0 -and $accepted -notcontains $defaultEffort)) {
        $defaultEffort = ''
        $candidateList = @($accepted)
        if ($candidateList.Count -gt 0) { $defaultEffort = [string]$candidateList[$candidateList.Count - 1] }
    }
    $aliases = [ordered]@{}
    $sourceId = $DevSourceId
    if ([string]::IsNullOrWhiteSpace($sourceId) -and $null -ne $OrModel) { $sourceId = [string]$OrModel.id }
    [ordered]@{
        match = $Key
        family = $family
        shape = $shape
        mandatory = $mandatory
        default_effort = $defaultEffort
        accepted_efforts = $accepted
        effort_aliases = $aliases
        source_model_id = $sourceId
        retrieved_at = ''
    }
}

function Get-ReasoningEntriesFromModelsDev {
    param($Payload)
    $entries = @{}
    if ($null -eq $Payload) { return $entries }
    foreach ($providerProperty in $Payload.PSObject.Properties) {
        $models = $providerProperty.Value.models
        if ($null -eq $models) { continue }
        foreach ($modelProperty in $models.PSObject.Properties) {
            $model = $modelProperty.Value
            if ($null -eq $model) { continue }
            if ($model.reasoning -ne $true -and $null -eq $model.reasoning_options) { continue }
            $rawId = [string]$modelProperty.Name
            if ($model.PSObject.Properties['id'] -and $model.id) { $rawId = [string]$model.id }
            if ([string]::IsNullOrWhiteSpace($rawId)) { continue }
            $key = ConvertTo-NormalizedKey $rawId
            if ([string]::IsNullOrWhiteSpace($key)) { continue }
            if ($entries.ContainsKey($key)) { continue }
            $sourceId = $rawId
            if (-not $rawId.Contains('/')) { $sourceId = "$($providerProperty.Name)/$rawId" }
            $entries[$key] = [ordered]@{ model = $model; sourceId = $sourceId }
        }
    }
    $entries
}

function Get-ReasoningEntriesFromOpenRouter {
    param($Payload)
    $entries = @{}
    if ($null -eq $Payload -or $null -eq $Payload.data) { return $entries }
    foreach ($model in @($Payload.data)) {
        if ($null -eq $model.reasoning) { continue }
        if (-not $model.id) { continue }
        $key = ConvertTo-NormalizedKey ([string]$model.id)
        if ([string]::IsNullOrWhiteSpace($key)) { continue }
        if ($entries.ContainsKey($key)) { continue }
        $entries[$key] = $model
    }
    $entries
}

function Merge-Catalog {
    param([hashtable]$DevEntries, [hashtable]$OrEntries)
    $keySet = New-Object 'System.Collections.Generic.HashSet[string]'
    foreach ($key in $DevEntries.Keys) { [void]$keySet.Add($key) }
    foreach ($key in $OrEntries.Keys) { [void]$keySet.Add($key) }
    $sortedKeys = [string[]]@($keySet)
    [System.Array]::Sort($sortedKeys, [System.StringComparer]::Ordinal)
    $models = New-Object System.Collections.ArrayList
    $conflicts = 0
    foreach ($key in $sortedKeys) {
        $devModel = $null
        $devSourceId = ''
        if ($DevEntries.ContainsKey($key)) {
            $devModel = $DevEntries[$key].model
            $devSourceId = [string]$DevEntries[$key].sourceId
        }
        $orModel = $null
        if ($OrEntries.ContainsKey($key)) { $orModel = $OrEntries[$key] }
        $entry = Get-ModelEntry -Key $key -DevModel $devModel -DevSourceId $devSourceId -OrModel $orModel
        if ($ModelOverrides.ContainsKey($key)) { $entry = Apply-ModelOverride $entry $ModelOverrides[$key] }
        if ($entry.family -eq 'none') { continue }
        if ($entry.accepted_efforts.Count -eq 0) { continue }
        if ($null -ne $devModel -and $null -ne $orModel) { $conflicts++ }
        [void]$models.Add($entry)
    }
    [ordered]@{ models = $models.ToArray(); conflicts = $conflicts }
}

function Get-EntryField {
    param($Entry, [string]$Name)
    if ($Entry -is [System.Collections.IDictionary]) {
        if ($Entry.Contains($Name)) { return $Entry[$Name] }
        return $null
    }
    $property = $Entry.PSObject.Properties[$Name]
    if ($null -ne $property) { return $property.Value }
    return $null
}

function ConvertTo-ComparableEntry {
    param($Entry)
    $aliasesRaw = Get-EntryField $Entry 'effort_aliases'
    $aliases = [ordered]@{}
    if ($null -ne $aliasesRaw) {
        if ($aliasesRaw -is [System.Collections.IDictionary]) {
            foreach ($name in $aliasesRaw.Keys) { $aliases[[string]$name] = [string]$aliasesRaw[$name] }
        } else {
            foreach ($property in $aliasesRaw.PSObject.Properties) { $aliases[[string]$property.Name] = [string]$property.Value }
        }
    }
    $sourceId = Get-EntryField $Entry 'source_model_id'
    $retrievedAt = Get-EntryField $Entry 'retrieved_at'
    [ordered]@{
        match = [string](Get-EntryField $Entry 'match')
        family = [string](Get-EntryField $Entry 'family')
        shape = [string](Get-EntryField $Entry 'shape')
        mandatory = ((Get-EntryField $Entry 'mandatory') -eq $true)
        default_effort = [string](Get-EntryField $Entry 'default_effort')
        accepted_efforts = @(Get-EntryField $Entry 'accepted_efforts' | ForEach-Object { [string]$_ })
        effort_aliases = $aliases
        source_model_id = [string]$sourceId
        retrieved_at = [string]$retrievedAt
    }
}

function ConvertTo-JsonString {
    param($Value)
    $text = [string]$Value
    $escaped = $text.Replace('\', '\\').Replace('"', '\"').Replace("`b", '\b').Replace("`f", '\f').Replace("`n", '\n').Replace("`r", '\r').Replace("`t", '\t')
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('"')
    foreach ($ch in $escaped.ToCharArray()) {
        if ([int]$ch -lt 0x20) { [void]$sb.Append(('\u{0:x4}' -f [int]$ch)) }
        else { [void]$sb.Append($ch) }
    }
    [void]$sb.Append('"')
    $sb.ToString()
}

function ConvertTo-EntryJson {
    param($Entry)
    $efforts = (@($Entry.accepted_efforts) | ForEach-Object { ConvertTo-JsonString $_ }) -join ', '
    $aliases = ''
    if ($Entry.effort_aliases -is [System.Collections.IDictionary]) {
        if ($Entry.effort_aliases.Count -gt 0) {
            $pairs = @()
            foreach ($name in $Entry.effort_aliases.Keys) { $pairs += ((ConvertTo-JsonString $name) + ': ' + (ConvertTo-JsonString $Entry.effort_aliases[$name])) }
            $aliases = ($pairs -join ', ')
        }
    } elseif ($null -ne $Entry.effort_aliases) {
        $pairs = @()
        foreach ($property in $Entry.effort_aliases.PSObject.Properties) { $pairs += ((ConvertTo-JsonString $property.Name) + ': ' + (ConvertTo-JsonString $property.Value)) }
        $aliases = ($pairs -join ', ')
    }
    $aliasJson = '{' + $aliases + '}'
    $mandatory = 'false'
    if ($Entry.mandatory) { $mandatory = 'true' }
    '    {"match":' + (ConvertTo-JsonString $Entry.match) + ',"family":' + (ConvertTo-JsonString $Entry.family) + ',"shape":' + (ConvertTo-JsonString $Entry.shape) + ',"mandatory":' + $mandatory + ',"default_effort":' + (ConvertTo-JsonString $Entry.default_effort) + ',"accepted_efforts":[' + $efforts + '],"effort_aliases":' + $aliasJson + ',"source_model_id":' + (ConvertTo-JsonString $Entry.source_model_id) + ',"retrieved_at":' + (ConvertTo-JsonString $Entry.retrieved_at) + '}'
}

function ConvertTo-CatalogJson {
    param([object[]]$Models, [string]$GeneratedAt)
    $lines = New-Object System.Collections.ArrayList
    [void]$lines.Add('{')
    [void]$lines.Add('  "schema_version": 1,')
    [void]$lines.Add('  "generated_at": ' + (ConvertTo-JsonString $GeneratedAt) + ',')
    [void]$lines.Add('  "sources": ["models.dev", "openrouter"],')
    [void]$lines.Add('  "models": [')
    for ($i = 0; $i -lt $Models.Count; $i++) {
        $line = ConvertTo-EntryJson $Models[$i]
        if ($i -lt $Models.Count - 1) { $line += ',' }
        [void]$lines.Add($line)
    }
    [void]$lines.Add('  ]')
    [void]$lines.Add('}')
    , $lines.ToArray()
}

function Compare-ModelArrays {
    param([object[]]$Current, [object[]]$Proposed)
    $currentJson = @($Current | ForEach-Object { ConvertTo-EntryJson (ConvertTo-ComparableEntry $_) }) -join "`n"
    $proposedJson = @($Proposed | ForEach-Object { ConvertTo-EntryJson (ConvertTo-ComparableEntry $_) }) -join "`n"
    if ($currentJson -eq $proposedJson) { return $null }
    $currentByKey = @{}
    foreach ($entry in $Current) { $currentByKey[[string]$entry.match] = ConvertTo-ComparableEntry $entry }
    $proposedByKey = @{}
    foreach ($entry in $Proposed) { $proposedByKey[[string]$entry.match] = ConvertTo-ComparableEntry $entry }
    $added = 0; $updated = 0; $removed = 0
    foreach ($key in $proposedByKey.Keys) {
        if (-not $currentByKey.ContainsKey($key)) { $added++ }
        elseif ((ConvertTo-EntryJson $currentByKey[$key]) -ne (ConvertTo-EntryJson $proposedByKey[$key])) { $updated++ }
    }
    foreach ($key in $currentByKey.Keys) { if (-not $proposedByKey.ContainsKey($key)) { $removed++ } }
    [ordered]@{ added = $added; updated = $updated; removed = $removed }
}

function Test-FixtureSet {
    param([object[]]$Models)
    $errors = New-Object System.Collections.ArrayList
    $seen = @{}
    $previous = $null
    foreach ($entry in @($Models)) {
        $match = [string]$entry.match
        if ([string]::IsNullOrWhiteSpace($match)) { [void]$errors.Add('empty match key'); continue }
        if ($seen.ContainsKey($match)) { [void]$errors.Add("duplicate match key: $match") }
        $seen[$match] = $true
        if ($null -ne $previous -and [string]::CompareOrdinal($match, $previous) -lt 0) {
            [void]$errors.Add("models not sorted at: $match")
        }
        $previous = $match
        if ((ConvertTo-NormalizedKey $match) -ne $match) { [void]$errors.Add("match key not normalized: $match") }
        if ($Families -notcontains [string]$entry.family) { [void]$errors.Add("unknown family for ${match}: $($entry.family)") }
        if ($Shapes -notcontains [string]$entry.shape) { [void]$errors.Add("unknown shape for ${match}: $($entry.shape)") }
        $efforts = @(@($entry.accepted_efforts) | ForEach-Object { [string]$_ })
        if ($efforts.Count -eq 0) { [void]$errors.Add("empty accepted_efforts for $match") }
        foreach ($effort in $efforts) {
            if ($Efforts -notcontains $effort) { [void]$errors.Add("unknown effort for ${match}: $effort") }
        }
        $defaultEffort = [string]$entry.default_effort
        if ([string]::IsNullOrWhiteSpace($defaultEffort)) {
            [void]$errors.Add("missing default_effort for $match")
        } elseif ($efforts -notcontains $defaultEffort) {
            [void]$errors.Add("default_effort not in accepted_efforts for $match")
        }
        if ($null -ne $entry.effort_aliases) {
            $aliasProperties = $null
            if ($entry.effort_aliases -is [System.Collections.IDictionary]) {
                $aliasProperties = $entry.effort_aliases.GetEnumerator() | ForEach-Object { [pscustomobject]@{ Name = $_.Key; Value = $_.Value } }
            } else {
                $aliasProperties = @($entry.effort_aliases.PSObject.Properties)
            }
            foreach ($alias in @($aliasProperties)) {
                if ($efforts -notcontains [string]$alias.Value) { [void]$errors.Add("alias target not accepted for ${match}: $($alias.Value)") }
            }
        }
    }
    , $errors.ToArray()
}

try {
    if ($ValidateFixtures) {
        if (-not (Test-Path -LiteralPath $FixturePath)) {
            Exit-With 3 ([ordered]@{ status = 'invalid'; reason = "fixture missing: $FixturePath"; added = 0; updated = 0; removed = 0; conflicts = 0; total = 0 })
        }
        try {
            $fixture = Get-Content -LiteralPath $FixturePath -Raw | ConvertFrom-Json
        } catch {
            Exit-With 3 ([ordered]@{ status = 'invalid'; reason = "fixture parse failure: $($_.Exception.Message)"; added = 0; updated = 0; removed = 0; conflicts = 0; total = 0 })
        }
        if ([int]$fixture.schema_version -ne 1) {
            Exit-With 3 ([ordered]@{ status = 'invalid'; reason = "unsupported schema_version: $($fixture.schema_version)"; added = 0; updated = 0; removed = 0; conflicts = 0; total = 0 })
        }
        $fixtureModels = @($fixture.models)
        $errors = Test-FixtureSet $fixtureModels
        if ($errors.Count -gt 0) {
            Exit-With 3 ([ordered]@{ status = 'invalid'; reason = ($errors -join '; '); added = 0; updated = 0; removed = 0; conflicts = 0; total = $fixtureModels.Count })
        }
        Exit-With 0 ([ordered]@{ status = 'valid'; added = 0; updated = 0; removed = 0; conflicts = 0; total = $fixtureModels.Count })
    }

    $driftStatus = 'no_drift'
    $exitCode = 0
    $proposedModels = @()
    $conflicts = 0
    $currentModels = @()
    try {
        $payloads = Get-UpstreamPayloads
    } catch {
        $message = $_.Exception.Message
        if ($message -like 'UPSTREAM:*' -or $message -like 'CACHE_MISSING:*') {
            Exit-With 2 ([ordered]@{ status = 'upstream_unavailable'; reason = $message; added = 0; updated = 0; removed = 0; conflicts = 0; total = 0 })
        }
        throw
    }
    try {
        $devEntries = Get-ReasoningEntriesFromModelsDev $payloads['modelsDev']
        $orEntries = Get-ReasoningEntriesFromOpenRouter $payloads['openRouter']
        $merged = Merge-Catalog $devEntries $orEntries
        $proposedModels = $merged.models
        $conflicts = $merged.conflicts
        $retrievedAt = [datetime]::UtcNow.ToString('yyyy-MM-dd')
        foreach ($entry in $proposedModels) { $entry.retrieved_at = $retrievedAt }
    } catch {
        Exit-With 3 ([ordered]@{ status = 'error'; reason = "payload parse failure: $($_.Exception.Message)"; added = 0; updated = 0; removed = 0; conflicts = 0; total = 0 })
    }
    if (Test-Path -LiteralPath $FixturePath) {
        try {
            $current = Get-Content -LiteralPath $FixturePath -Raw | ConvertFrom-Json
            $currentModels = @($current.models)
        } catch {
            Exit-With 3 ([ordered]@{ status = 'error'; reason = "fixture parse failure: $($_.Exception.Message)"; added = 0; updated = 0; removed = 0; conflicts = 0; total = 0 })
        }
    }
    $diff = Compare-ModelArrays $currentModels $proposedModels
    $added = 0; $updated = 0; $removed = 0
    if ($null -ne $diff) {
        $added = $diff.added; $updated = $diff.updated; $removed = $diff.removed
    }
    if ($added + $updated + $removed -gt 0) {
        $driftStatus = 'drift'
        $exitCode = 1
    }
    if ($exitCode -eq 1 -and -not $DryRun) {
        $parent = Split-Path $FixturePath -Parent
        if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
        $generatedAt = [datetime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')
        $json = (ConvertTo-CatalogJson $proposedModels $generatedAt) -join "`n"
        [System.IO.File]::WriteAllText($FixturePath, $json + "`n", (New-Object System.Text.UTF8Encoding($false)))
    }
    Exit-With $exitCode ([ordered]@{ status = $driftStatus; added = $added; updated = $updated; removed = $removed; conflicts = $conflicts; total = $proposedModels.Count })
} catch {
    Exit-With 4 ([ordered]@{ status = 'error'; reason = $_.Exception.Message; added = 0; updated = 0; removed = 0; conflicts = 0; total = 0 })
}
