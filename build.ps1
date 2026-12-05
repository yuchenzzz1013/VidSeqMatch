<#
  VidSeqMatch 一键构建脚本
  ---------------------------------------------------
  与 FolderScout 采用相同的技术栈与构建方式:
    · UI 框架   PySide6 (Qt)
    · Python    由 uv 管理的 3.12.13
    · 打包      PyInstaller, 目录模式, 不启用 UPX

  依赖来源 (国内镜像):
    · PyPI   清华 TUNA
    · FFmpeg npmmirror 的 ffmpeg-static

  产物: dist\VidSeqMatch\VidSeqMatch.exe
        整个 dist\VidSeqMatch 目录即可分发

  用法:
    powershell -ExecutionPolicy Bypass -File build.ps1
    powershell -ExecutionPolicy Bypass -File build.ps1 -Recreate
#>
[CmdletBinding()]
param(
    [string]$PythonVersion = "3.12.13",
    [string]$IndexUrl = "https://pypi.tuna.tsinghua.edu.cn/simple",
    [switch]$Recreate,
    [switch]$NoFfmpeg
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Root = $PSScriptRoot
Set-Location $Root

function Step($m) { Write-Host "`n==> $m" -ForegroundColor Cyan }
function Ok($m)   { Write-Host "    $m" -ForegroundColor Green }

$BuildEnv = Join-Path $Root ".build-env"
$BaseDir  = Join-Path $Root ".build-env-base"
$BinDir   = Join-Path $Root "bin"
$env:UV_DEFAULT_INDEX = $IndexUrl
$env:UV_HTTP_TIMEOUT  = "180"

# ---------------------------------------------------------------- 1. 环境
Step "准备构建环境 (uv + Python $PythonVersion)"
if ($Recreate) {
    foreach ($d in @($BuildEnv, $BaseDir, (Join-Path $Root "build"), (Join-Path $Root "dist"))) {
        if (Test-Path $d) { Remove-Item -Recurse -Force $d }
    }
}
if (-not (Test-Path (Join-Path $BuildEnv "Scripts\python.exe"))) {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "未找到 uv。请先安装: https://docs.astral.sh/uv/  (或 pip install uv)"
    }
    $ErrorActionPreference = "Continue"
    uv python install $PythonVersion
    uv venv $BuildEnv --python $PythonVersion
    $ErrorActionPreference = "Stop"
}
$Py = Join-Path $BuildEnv "Scripts\python.exe"
Ok "构建环境: $BuildEnv"
& $Py -c "import sys; print('    Python', sys.version.split()[0], '| base', sys.base_prefix)"

# ---------------------------------------------------------------- 2. 依赖
Step "安装依赖 (镜像: $IndexUrl)"
$ErrorActionPreference = "Continue"
uv pip install --python $Py `
    "PySide6>=6.6" numpy Pillow opencv-python-headless ImageHash scipy PyWavelets pyinstaller
if ($LASTEXITCODE -ne 0) { $ErrorActionPreference = "Stop"; throw "依赖安装失败" }
$ErrorActionPreference = "Stop"
& $Py -c "import PySide6,numpy,PIL,cv2,imagehash,scipy,pywt,PyInstaller; print('    PySide6', PySide6.__version__, '| numpy', numpy.__version__, '| cv2', cv2.__version__)"

# ---------------------------------------------------------------- 3. FFmpeg
if (-not $NoFfmpeg) {
    Step "准备 FFmpeg (npmmirror / ffmpeg-static)"
    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
    $ff = Join-Path $BinDir "ffmpeg.exe"
    if (-not (Test-Path $ff)) {
        $base = "https://registry.npmmirror.com/-/binary/ffmpeg-static/b6.1.1/"
        foreach ($n in @("ffmpeg-win32-x64.gz", "ffprobe-win32-x64.gz", "win32-x64.LICENSE")) {
            Write-Host "    下载 $n"
            Invoke-WebRequest -Uri ($base + $n) -OutFile (Join-Path $BinDir $n) -UseBasicParsing
        }
        $ErrorActionPreference = "Continue"
        & $Py -c @"
import gzip, shutil
for src, dst in [('bin/ffmpeg-win32-x64.gz', 'bin/ffmpeg.exe'),
                 ('bin/ffprobe-win32-x64.gz', 'bin/ffprobe.exe')]:
    with gzip.open(src, 'rb') as f, open(dst, 'wb') as g:
        shutil.copyfileobj(f, g)
"@
        $ErrorActionPreference = "Stop"
        Copy-Item (Join-Path $BinDir "win32-x64.LICENSE") (Join-Path $BinDir "FFMPEG-LICENSE.txt") -Force
    }
    Ok ("FFmpeg: " + $ff)
} else {
    Write-Host "    (跳过 FFmpeg; 运行时将查找系统 PATH 中的 ffmpeg)" -ForegroundColor Yellow
}

# ---------------------------------------------------------------- 4. 打包
Step "PyInstaller 打包"
foreach ($d in @("build", "dist")) {
    if (Test-Path (Join-Path $Root $d)) { Remove-Item -Recurse -Force (Join-Path $Root $d) }
}
$ErrorActionPreference = "Continue"
& $Py -m PyInstaller --clean --noconfirm --log-level WARN (Join-Path $Root "VidSeqMatch.spec") *> (Join-Path $Root "build.log")
$code = $LASTEXITCODE
$ErrorActionPreference = "Stop"
if ($code -ne 0) {
    Get-Content (Join-Path $Root "build.log") -Tail 20 | ForEach-Object { Write-Host ("    " + $_) -ForegroundColor Red }
    throw "打包失败 (退出码 $code), 详见 build.log"
}

$exe = Join-Path $Root "dist\VidSeqMatch\VidSeqMatch.exe"
if (-not (Test-Path $exe)) { throw "未生成 $exe" }
Remove-Item (Join-Path $Root "build.log") -Force -ErrorAction SilentlyContinue

# ---------------------------------------------------------------- 5. 自检
Step "产物自检"
foreach ($f in @("VidSeqMatch.exe", "_internal\python312.dll", "_internal\PySide6\Qt6Widgets.dll")) {
    $p = Join-Path (Join-Path $Root "dist\VidSeqMatch") $f
    if (-not (Test-Path $p)) { throw "缺少关键文件: $f" }
    Ok "存在 $f"
}
$sizeMB = [math]::Round(((Get-ChildItem (Join-Path $Root "dist\VidSeqMatch") -Recurse -File |
    Measure-Object Length -Sum).Sum) / 1MB, 0)

Step "完成"
Write-Host "  产物: $exe" -ForegroundColor Green
Write-Host "  大小: $sizeMB MB"  -ForegroundColor Green
Write-Host "  分发: 把整个 dist\VidSeqMatch 目录拷走, 双击 VidSeqMatch.exe" -ForegroundColor Green
Write-Host "  用法详见 README.md" -ForegroundColor Green
