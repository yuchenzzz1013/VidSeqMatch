"""PyInstaller 打包入口: 图形界面程序 (PySide6/Qt)。

启动过程的每一步都写入日志文件, 便于在无控制台环境下定位问题。
日志位置: %TEMP%\\VidSeqMatch\\startup.log
"""

import os
import sys
import time
import traceback

_LOG_DIR = os.path.join(os.environ.get("TEMP") or os.path.expanduser("~"),
                        "VidSeqMatch")
_LOG = os.path.join(_LOG_DIR, "startup.log")


def _logline(msg: str) -> None:
    """写启动日志; 任何失败都不能影响主流程。"""
    try:
        os.makedirs(_LOG_DIR, exist_ok=True)
        with open(_LOG, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    except Exception:
        pass


def _fatal(msg: str) -> None:
    _logline("FATAL: " + msg.replace("\n", "\n    "))
    # 尝试 Qt 消息框
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication(sys.argv)
        QMessageBox.critical(None, "VidSeqMatch 启动失败",
                             msg + f"\n\n日志: {_LOG}")
        return
    except Exception as e:  # noqa: BLE001
        _logline(f"  (Qt 消息框失败: {e})")
    # 退回 Win32 消息框
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(
            None, msg + f"\n\n日志: {_LOG}", "VidSeqMatch 启动失败", 0x10)
    except Exception:
        pass


def _setup_qt_paths() -> None:
    """打包后让 Qt 正确找到插件与 DLL。

    PyInstaller 把 PySide6 放在 _internal\\PySide6 下, 但 Qt 默认会去
    <exe目录>\\platforms 找插件, 找不到 qwindows.dll 就会直接退出且不报错
    (表现为"双击没反应")。这里在启动前显式设置:
      · QT_PLUGIN_PATH  -> _internal\\PySide6\\plugins
      · 同时在 exe 目录写 qt.conf
    """
    if not getattr(sys, "frozen", False):
        return
    base = getattr(sys, "_MEIPASS", None) or os.path.dirname(sys.executable)
    cands = [os.path.join(base, "PySide6", "plugins"), os.path.join(base, "plugins")]
    for c in cands:
        if os.path.isdir(c):
            os.environ.setdefault("QT_PLUGIN_PATH", c)
            _logline(f"QT_PLUGIN_PATH = {c}")
            plat = os.path.join(c, "platforms")
            _logline(f"  platforms 插件: {os.listdir(plat) if os.path.isdir(plat) else '缺失'}")
            break
    else:
        _logline("!! 未找到 Qt 插件目录")
    # 写 qt.conf 到 exe 同目录
    try:
        exe_dir = os.path.dirname(sys.executable)
        conf = os.path.join(exe_dir, "qt.conf")
        if not os.path.exists(conf):
            with open(conf, "w", encoding="utf-8") as f:
                f.write("[Paths]\nPlugins = _internal/PySide6/plugins\n")
            _logline(f"已生成 {conf}")
    except Exception as e:  # noqa: BLE001
        _logline(f"写 qt.conf 失败: {e}")


def main() -> int:
    _logline("=" * 60)
    _logline(f"启动 · python {sys.version.split()[0]}")
    _logline(f"  executable = {sys.executable}")
    _logline(f"  frozen     = {getattr(sys, 'frozen', False)}")
    _logline(f"  _MEIPASS   = {getattr(sys, '_MEIPASS', None)}")
    _logline(f"  cwd        = {os.getcwd()}")

    _setup_qt_paths()

    try:
        import PySide6

        _logline(f"  PySide6    = {PySide6.__version__}")
    except Exception as e:  # noqa: BLE001
        _fatal("无法导入 PySide6:\n\n" + traceback.format_exc())
        return 1

    try:
        from PySide6.QtWidgets import QApplication  # noqa: F401

        _logline("  QtWidgets 导入成功")
    except Exception:  # noqa: BLE001
        _fatal("无法导入 QtWidgets:\n\n" + traceback.format_exc())
        return 1

    try:
        from vseqmatch.gui_qt import run

        _logline("gui_qt 导入成功")
    except Exception:  # noqa: BLE001
        _fatal("无法加载图形界面模块:\n\n" + traceback.format_exc())
        return 1

    try:
        _logline("进入事件循环…")
        rc = run()
        _logline(f"事件循环结束 rc={rc}")
        return rc
    except Exception:  # noqa: BLE001
        _fatal("程序运行出错:\n\n" + traceback.format_exc())
        return 1


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        _fatal("顶层异常:\n\n" + traceback.format_exc())
        sys.exit(1)
