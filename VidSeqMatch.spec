# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置 —— 完全对标 FolderScout 的写法。

    dist/VidSeqMatch/VidSeqMatch.exe      双击打开图形界面 (PySide6/Qt)

关键做法 (与 FolderScout 一致):
    · 用 collect_all 收集 cv2 / imagehash 的依赖与动态库, 不手写 hiddenimports
    · 目录模式 (onefile), 不启用 UPX
    · 用 uv 管理的 Python 3.12.13 环境构建
"""

import os
from PyInstaller.utils.hooks import collect_all

cv_datas, cv_binaries, cv_hidden = collect_all('cv2')
ih_datas, ih_binaries, ih_hidden = collect_all('imagehash')
sc_datas, sc_binaries, sc_hidden = collect_all('scipy')
pw_datas, pw_binaries, pw_hidden = collect_all('pywt')

# OpenCV 用不到的示例/扩展可剔除, 减小体积
_CV_SKIP = ('cuda', 'aruco', 'barcode', 'ccm', 'gapi', 'java', 'js')
cv_datas = [d for d in cv_datas if not any(p in d[1].lower() for p in _CV_SKIP)]
cv_binaries = [b for b in cv_binaries if not any(p in b[1].lower() for p in _CV_SKIP)]

# FFmpeg (放在项目 bin/ 下)
binaries = cv_binaries + ih_binaries + sc_binaries + pw_binaries
_here = os.path.abspath(os.curdir)  # spec 与项目根目录一致
_bin = os.path.join(_here, 'bin')
for _n in ('ffmpeg.exe', 'ffprobe.exe', 'FFMPEG-LICENSE.txt'):
    _p = os.path.join(_bin, _n)
    if os.path.exists(_p):
        binaries.append((_p, '.'))

datas = cv_datas + ih_datas + sc_datas + pw_datas
# qt.conf 一起放进 _internal, 保证 Qt 找得到插件目录 (找不到 qwindows.dll 时
# GUI 会直接退出且没有任何提示, 用户看到的就是"双击没反应")。
# 注意: 必须写真实换行, 不能写 "\n" 两个字面字符, 否则 Qt 无法解析。
_qc = os.path.join(_here, 'qt.conf')
with open(_qc, 'w', encoding='utf-8', newline='\n') as _tmp:
    _tmp.write('[Paths]\nPlugins = PySide6/plugins\n')
datas.append((_qc, '.'))
hiddenimports = ['vseqmatch'] + cv_hidden + ih_hidden + sc_hidden + pw_hidden

a = Analysis(
    [os.path.join(_here, 'src', 'vseqmatch_app.py')],
    pathex=[os.path.join(_here, 'src')],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'tkinter', 'matplotlib', 'pandas',
        # PySide6 无关模块
        'PySide6.QtWebEngineCore', 'PySide6.QtWebEngineWidgets',
        'PySide6.QtWebEngineQuick', 'PySide6.QtWebChannel',
        'PySide6.QtQml', 'PySide6.QtQuick', 'PySide6.QtQuickWidgets',
        'PySide6.QtMultimedia', 'PySide6.QtMultimediaWidgets',
        'PySide6.QtPdf', 'PySide6.QtPdfWidgets', 'PySide6.QtSql',
        'PySide6.QtTest', 'PySide6.QtBluetooth', 'PySide6.QtDesigner',
        'PySide6.QtOpenGL', 'PySide6.QtOpenGLWidgets',
        'PySide6.QtNetwork', 'PySide6.QtSvg', 'PySide6.Qt3DCore',
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='VidSeqMatch',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name='VidSeqMatch',
)
