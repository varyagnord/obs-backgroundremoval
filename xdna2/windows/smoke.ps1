# SPDX-License-Identifier: GPL-3.0-or-later
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ObsRoot,
    [Parameter(Mandatory)][string]$Portrait,
    [Parameter(Mandatory)][string]$Corridor,
    [Parameter(Mandatory)][string]$Report
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$ObsRoot = (Resolve-Path -LiteralPath $ObsRoot).Path
$Portrait = (Resolve-Path -LiteralPath $Portrait).Path
$Corridor = (Resolve-Path -LiteralPath $Corridor).Path
$Report = (New-Item -ItemType Directory -Path $Report).FullName
$config = Join-Path $env:APPDATA 'obs-studio'
if (Test-Path -LiteralPath $config) { throw 'Run this test in a fresh Windows profile.' }
$null = New-Item -ItemType Directory -Path "$config/basic/profiles/PPMattingTest","$config/basic/scenes","$config/plugin_config/obs-websocket"
@'
[General]
FirstRun=true
ConfirmOnExit=false
[Basic]
Profile=PPMattingTest
ProfileDir=PPMattingTest
SceneCollection=PPMattingTest
SceneCollectionFile=PPMattingTest
'@ | Set-Content -LiteralPath "$config/user.ini" -Encoding ASCII
@'
[General]
Name=PPMattingTest
[Video]
BaseCX=960
BaseCY=540
OutputCX=960
OutputCY=540
FPSType=0
FPSCommon=30
[Output]
Mode=Simple
[SimpleOutput]
RecQuality=Small
RecFormat2=mkv
RecEncoder=x264
'@ | Set-Content -LiteralPath "$config/basic/profiles/PPMattingTest/basic.ini" -Encoding ASCII
'{"name":"PPMattingTest","current_scene":"Scene","current_program_scene":"Scene","scene_order":[{"name":"Scene"}],"sources":[{"name":"Scene","id":"scene","versioned_id":"scene","settings":{"items":[]}}],"groups":[]}' |
    Set-Content -LiteralPath "$config/basic/scenes/PPMattingTest.json" -Encoding ASCII
$password = [Guid]::NewGuid().ToString('N')
@{first_load=$false;server_enabled=$true;server_port=4455;alerts_enabled=$false;auth_required=$true;server_password=$password} |
    ConvertTo-Json -Compress | Set-Content -LiteralPath "$config/plugin_config/obs-websocket/config.json" -Encoding ASCII

function Hash64([string]$Value) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try { [Convert]::ToBase64String($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($Value))) }
    finally { $sha.Dispose() }
}
function Send-Json($Message) {
    $body = [Text.Encoding]::UTF8.GetBytes(($Message | ConvertTo-Json -Compress -Depth 12))
    $null = $socket.SendAsync([ArraySegment[byte]]::new($body), [Net.WebSockets.WebSocketMessageType]::Text,
        $true, $timeout.Token).GetAwaiter().GetResult()
}
function Receive-Json {
    $part = [byte[]]::new(65536)
    $stream = [IO.MemoryStream]::new()
    try {
        do {
            $read = $socket.ReceiveAsync([ArraySegment[byte]]::new($part), $timeout.Token).GetAwaiter().GetResult()
            if ($read.MessageType -eq [Net.WebSockets.WebSocketMessageType]::Close) { throw 'OBS closed WebSocket' }
            $stream.Write($part, 0, $read.Count)
        } until ($read.EndOfMessage)
        [Text.Encoding]::UTF8.GetString($stream.ToArray()) | ConvertFrom-Json
    } finally { $stream.Dispose() }
}
function Invoke-Obs([string]$Kind, [hashtable]$Data = @{}) {
    $id = [Guid]::NewGuid().ToString('N')
    Send-Json @{op=6;d=@{requestType=$Kind;requestId=$id;requestData=$Data}}
    $answer = Receive-Json
    if ($answer.op -ne 7 -or $answer.d.requestId -ne $id -or -not $answer.d.requestStatus.result) {
        throw "$Kind failed: $($answer | ConvertTo-Json -Depth 8 -Compress)"
    }
    if ($answer.d.PSObject.Properties['responseData']) { $answer.d.responseData }
}
function Read-Alpha([string]$Name, [string]$Label) {
    $reply = Invoke-Obs 'GetSourceScreenshot' @{sourceName=$Name;imageFormat='png';imageWidth=448;imageHeight=256}
    $file = Join-Path $Report "$Label.png"
    [IO.File]::WriteAllBytes($file, [Convert]::FromBase64String(($reply.imageData -split ',',2)[1]))
    $bitmap = [Drawing.Bitmap]::new($file)
    try {
        $alpha = [byte[]]::new(224*128)
        $transparent = $opaque = $partial = $index = 0
        for ($y=0; $y -lt 256; $y+=2) {
            for ($x=0; $x -lt 448; $x+=2) {
                $value = $bitmap.GetPixel($x,$y).A
                $alpha[$index++] = $value
                if ($value -eq 0) { $transparent++ }
                elseif ($value -eq 255) { $opaque++ }
                else { $partial++ }
            }
        }
        @{transparent=$transparent;opaque=$opaque;partial=$partial;alpha=$alpha}
    } finally { $bitmap.Dispose() }
}
function Add-Media([string]$Name, [string]$Path) {
    $null = Invoke-Obs 'CreateInput' @{
        sceneName='Scene';inputName=$Name;inputKind='ffmpeg_source';sceneItemEnabled=$true
        inputSettings=@{local_file=$Path;is_local_file=$true;looping=$true}
    }
    $null = Invoke-Obs 'CreateSourceFilter' @{
        sourceName=$Name;filterName='PP-MattingV2';filterKind='ppmatting_xdna_filter';filterSettings=@{}
    }
}

Add-Type -AssemblyName System.Drawing
$exe = Join-Path $ObsRoot 'bin/64bit/obs64.exe'
$process = Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe) -PassThru -ArgumentList @(
    '--multi','--profile','PPMattingTest','--collection','PPMattingTest','--disable-updater',
    '--disable-shutdown-check','--disable-missing-files-check','--unfiltered_log'
)
$socket = $log = $null
$timeout = [Threading.CancellationTokenSource]::new([TimeSpan]::FromMinutes(3))
try {
    for ($i=0; $i -lt 45; $i++) {
        $process.Refresh()
        if ($process.HasExited) { throw "OBS exited before startup: $($process.ExitCode)" }
        $log = Get-ChildItem "$config/logs/*.txt" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
        if ($log -and (Select-String -LiteralPath $log.FullName -Pattern 'Startup complete' -Quiet)) { break }
        Start-Sleep -Seconds 1
    }
    if (-not $log) { throw 'OBS did not create its log' }
    $socket = [Net.WebSockets.ClientWebSocket]::new()
    $socket.Options.Proxy = [Net.GlobalProxySelection]::GetEmptyWebProxy()
    $null = $socket.ConnectAsync([Uri]'ws://127.0.0.1:4455', $timeout.Token).GetAwaiter().GetResult()
    $hello = Receive-Json
    if ($hello.op -ne 0) { throw 'OBS WebSocket did not send Hello' }
    $secret = Hash64 ($password + $hello.d.authentication.salt)
    Send-Json @{op=1;d=@{rpcVersion=1;eventSubscriptions=0;authentication=(Hash64 ($secret + $hello.d.authentication.challenge))}}
    if ((Receive-Json).op -ne 2) { throw 'OBS WebSocket authentication failed' }
    $version = Invoke-Obs 'GetVersion'
    if ($version.obsVersion -ne '32.2.2') { throw "Unexpected OBS version $($version.obsVersion)" }

    Add-Media 'Portrait' $Portrait
    for ($i=0; $i -lt 60; $i++) {
        if (Select-String -LiteralPath $log.FullName -Pattern 'cpu frame 30 computed' -SimpleMatch -Quiet) { break }
        if ($i -eq 59) { throw 'The Windows filter did not compute 30 portrait frames' }
        Start-Sleep -Seconds 1
    }
    $samples = @()
    foreach ($index in 1..4) {
        $samples += Read-Alpha 'Portrait' "portrait-$index"
        Start-Sleep -Milliseconds 360
    }
    $motion = 0
    foreach ($sample in $samples[1..3]) {
        $changed = 0
        for ($i=0; $i -lt $sample.alpha.Length; $i++) {
            if ($sample.alpha[$i] -ne $samples[0].alpha[$i]) { $changed++ }
        }
        if ($changed -gt $motion) { $motion = $changed }
    }
    if ($motion -lt 50) { throw 'The portrait alpha mask did not follow motion' }
    foreach ($sample in $samples) {
        if (-not ($sample.transparent -and $sample.opaque -and $sample.partial)) { throw 'Portrait mask is incomplete' }
        $sample.Remove('alpha')
    }
    $null = Invoke-Obs 'RemoveInput' @{inputName='Portrait'}
    Add-Media 'Corridor' $Corridor
    Start-Sleep -Seconds 4
    $empty = Read-Alpha 'Corridor' 'corridor'
    $empty.Remove('alpha')
    if ($empty.transparent -lt 28000 -or $empty.opaque -gt 100) { throw 'Expected a mostly transparent empty corridor' }
    $null = Invoke-Obs 'RemoveInput' @{inputName='Corridor'}
    $null = $socket.CloseAsync([Net.WebSockets.WebSocketCloseStatus]::NormalClosure, 'Test finished',
        $timeout.Token).GetAwaiter().GetResult()
    $socket.Dispose()
    $socket = $null
    $null = $process.CloseMainWindow()
    if (-not $process.WaitForExit(20000)) { throw 'OBS did not exit after removing the filter' }
    if ($process.ExitCode -ne 0) { throw "OBS exit code $($process.ExitCode)" }
    @{
        obs=$version.obsVersion;graphics=(Select-String -Path $log.FullName -Pattern 'Loading up D3D11 on adapter' | Select-Object -Last 1).Line
        maximum_changed_alpha_samples=$motion;portrait=$samples;corridor=$empty;exit_code=$process.ExitCode
    } | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath "$Report/result.json" -Encoding UTF8
} finally {
    if ($socket) { $socket.Dispose() }
    $timeout.Dispose()
    if ($log) { Copy-Item -LiteralPath $log.FullName -Destination "$Report/obs.log" }
    $process.Refresh()
    if (-not $process.HasExited) {
        Stop-Process -InputObject $process
        $null = $process.WaitForExit(10000)
    }
}
