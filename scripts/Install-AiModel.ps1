[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$modelDir = Join-Path $PSScriptRoot "../data/models"
New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
function Install-Model([string]$Name, [string]$Url, [string]$Expected) {
    $model = Join-Path $modelDir $Name
    if (Test-Path -LiteralPath $model) {
        if ((Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash -eq $Expected) { return }
        throw "$Name has an unexpected checksum. Move it aside before reinstalling."
    }
    $pending = "$model.download"
    curl.exe -fLsS --retry 2 --max-time 900 $Url -o $pending
    if ($LASTEXITCODE -ne 0) { throw "$Name download failed." }
    if ((Get-FileHash -LiteralPath $pending -Algorithm SHA256).Hash -ne $Expected) {
        throw "$Name did not match the expected checksum."
    }
    Move-Item -LiteralPath $pending -Destination $model
}

Install-Model "metaproof-v3.onnx" "https://huggingface.co/1anc6/metaproof-detector/resolve/a37a3e7f3169089fa42ccb2d8a1a660b4cdceee6/detector.onnx" "B13ACB7ED5F7F4E64BC5BDA3A87DEF6BE5ED0672FA41BC71A52A4EA4A1E8309F"
Install-Model "gpttrace-vit.onnx" "https://huggingface.co/nakas/gpttrace-cf-vit-ft-v1/resolve/207a51024ecfba7c6c1e5839cb3fdf80dc4b8ac1/onnx/model_int8.onnx" "9EEAFB1E166965D02071F276EFFE2E054162908E9FF2896FD557A6768CA5E452"
