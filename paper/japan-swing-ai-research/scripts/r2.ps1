[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Save', 'Status', 'Pull')]
    [string]$Action,
    [string]$SettingsPath = (Join-Path $env:LOCALAPPDATA 'JapanSwingResearch\r2-connection.clixml'),
    [switch]$VerifyAll,
    [string]$PriorManifest,
    [string]$SelectedManifest
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
    throw 'This helper requires Windows DPAPI encryption.'
}

function Read-Setting([string]$Name, [string]$Prompt, [string]$Default = '') {
    $value = [Environment]::GetEnvironmentVariable($Name, 'Process')
    if ([string]::IsNullOrWhiteSpace($value)) {
        if ($Default) { $value = $Default } else { $value = Read-Host $Prompt }
    }
    if ([string]::IsNullOrWhiteSpace($value)) { throw "Missing setting: $Name" }
    return $value.Trim()
}

function Assert-Connection($Connection) {
    if ($Connection.Version -ne 1) { throw 'Unsupported saved settings version.' }
    if ([string]::IsNullOrWhiteSpace($Connection.Bucket)) { throw 'Bucket is missing.' }
    $endpoint = $null
    if (-not [Uri]::TryCreate($Connection.Endpoint, [UriKind]::Absolute, [ref]$endpoint)) {
        throw 'Invalid R2 S3 endpoint.'
    }
    if ($endpoint.Scheme -ne 'https' -or -not $endpoint.Host.EndsWith('.r2.cloudflarestorage.com') -or
        $endpoint.UserInfo -or $endpoint.Query -or $endpoint.Fragment -or $endpoint.AbsolutePath -ne '/' -or
        -not $endpoint.IsDefaultPort) { throw 'Use the HTTPS R2 S3 API endpoint, without a bucket path.' }
    if ([string]::IsNullOrWhiteSpace($Connection.Prefix)) { throw 'Prefix is missing.' }
    if ($Connection.Credential -isnot [System.Management.Automation.PSCredential] -or
        [string]::IsNullOrWhiteSpace($Connection.Credential.UserName) -or
        $Connection.Credential.Password.Length -eq 0) { throw 'Saved credentials are unavailable.' }
}

if ($Action -eq 'Save') {
    $bucket = Read-Setting 'SWING_S3_BUCKET' 'R2 bucket name'
    $endpoint = Read-Setting 'SWING_S3_ENDPOINT' 'R2 S3 API endpoint'
    $prefix = Read-Setting 'SWING_S3_PREFIX' 'R2 object prefix' 'japan-swing/v1'
    $access = [Environment]::GetEnvironmentVariable('AWS_ACCESS_KEY_ID', 'Process')
    if ([string]::IsNullOrWhiteSpace($access)) {
        $access = [System.Net.NetworkCredential]::new('', (Read-Host 'Access Key ID' -AsSecureString)).Password
    }
    $existingSecret = [Environment]::GetEnvironmentVariable('AWS_SECRET_ACCESS_KEY', 'Process')
    if ([string]::IsNullOrWhiteSpace($existingSecret)) {
        $secret = Read-Host 'Secret Access Key' -AsSecureString
    } else {
        $secret = ConvertTo-SecureString $existingSecret -AsPlainText -Force
    }
    $connection = [pscustomobject]@{
        Version = 1
        Bucket = $bucket
        Endpoint = $endpoint.TrimEnd('/')
        Prefix = $prefix.Trim('/')
        Credential = [System.Management.Automation.PSCredential]::new($access, $secret)
    }
    Assert-Connection $connection
    $fullPath = [IO.Path]::GetFullPath($SettingsPath)
    $directory = [IO.Path]::GetDirectoryName($fullPath)
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    $temporary = Join-Path $directory ('r2-' + [Guid]::NewGuid().ToString('N') + '.tmp')
    try {
        $connection | Export-Clixml -LiteralPath $temporary -Depth 5
        $roundtrip = Import-Clixml -LiteralPath $temporary
        Assert-Connection $roundtrip
        if ($roundtrip.Credential.GetNetworkCredential().Password -cne $connection.Credential.GetNetworkCredential().Password) {
            throw 'Encrypted credential verification failed.'
        }
        if (Test-Path -LiteralPath $fullPath) {
            [IO.File]::Replace($temporary, $fullPath, $null)
        } else {
            [IO.File]::Move($temporary, $fullPath)
        }
    } finally {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
        $existingSecret = $null
        $access = $null
    }
    Write-Output 'R2 settings saved. Secret key is encrypted for this Windows account on this PC.'
    Write-Output "Settings file: $fullPath"
    return
}

if (-not (Test-Path -LiteralPath $SettingsPath)) {
    throw 'No saved R2 settings. Run this script with -Action Save in your configured PowerShell first.'
}
$connection = Import-Clixml -LiteralPath $SettingsPath
Assert-Connection $connection
if ($Action -eq 'Status') {
    Write-Output 'R2 settings are saved and decryptable. No network request was made.'
    return
}

$project = Join-Path $env:USERPROFILE 'japan-swing-trading'
if (-not (Test-Path -LiteralPath (Join-Path $project 'pyproject.toml'))) { throw 'Trading project was not found.' }
$uvCommand = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if ($uvCommand) { $uvExecutable = $uvCommand.Source } else {
    $uvExecutable = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe'
}
if (-not (Test-Path -LiteralPath $uvExecutable)) { throw 'uv was not found.' }
$values = @{
    SWING_S3_BUCKET = $connection.Bucket
    SWING_S3_ENDPOINT = $connection.Endpoint
    SWING_S3_PREFIX = $connection.Prefix
    AWS_ACCESS_KEY_ID = $connection.Credential.UserName
    AWS_SECRET_ACCESS_KEY = $connection.Credential.GetNetworkCredential().Password
    AWS_DEFAULT_REGION = 'auto'
    AWS_SESSION_TOKEN = $null
    AWS_SECURITY_TOKEN = $null
    SWING_DATA_DIR = (Join-Path $project 'data')
}
$original = @{}
foreach ($name in $values.Keys) { $original[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
Push-Location -LiteralPath $project
try {
    foreach ($name in $values.Keys) { [Environment]::SetEnvironmentVariable($name, $values[$name], 'Process') }
    $helper = Join-Path $PSScriptRoot 'r2_cache.py'
    $pullArgs = @('run','python','-X','utf8','-B',$helper,'--archive',$values.SWING_DATA_DIR)
    if ($VerifyAll) { $pullArgs += '--verify' }
    if ($PriorManifest) { $pullArgs += @('--prior-manifest',$PriorManifest) }
    if ($SelectedManifest) { $pullArgs += @('--selected-manifest',$SelectedManifest) }
    & $uvExecutable @pullArgs
    if ($LASTEXITCODE -ne 0) { throw "R2 pull failed (exit $LASTEXITCODE)." }
} finally {
    foreach ($name in $original.Keys) { [Environment]::SetEnvironmentVariable($name, $original[$name], 'Process') }
    $values.Clear()
    $original.Clear()
    Pop-Location
}
