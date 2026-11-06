"""Monitor discovery and window placement for the two-screen mode (stdlib + cv2 only).

Windows only (ctypes, user32). On other platforms list_monitors() returns a single fake monitor.
"""
import sys


def _set_dpi_aware():
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def list_monitors(dpi_aware: bool = False) -> list[dict]:
    """Monitors as dicts(x, y, w, h, primary), primary first.

    dpi_aware=True makes the whole process DPI-aware (SetProcessDpiAwareness). That is process-wide and
    effectively irreversible, and changes OpenCV window sizes / coordinates on scaled displays, so it is
    opt-in. Without it, on a scaled display the coordinates are in virtual (scaled) pixels, which stays
    consistent with cv2.moveWindow. If you want it, call before creating any window.
    """
    if sys.platform != "win32":
        return [dict(x=0, y=0, w=1920, h=1080, primary=True)]
    import ctypes
    from ctypes import wintypes
    if dpi_aware:
        _set_dpi_aware()

    class MONITORINFO(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                    ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]

    out = []
    user32 = ctypes.windll.user32
    proc_t = ctypes.WINFUNCTYPE(ctypes.c_int, wintypes.HMONITOR, wintypes.HDC,
                                ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)

    def cb(hmon, hdc, rect, data):
        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(MONITORINFO)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            r = mi.rcMonitor
            out.append(dict(x=r.left, y=r.top, w=r.right - r.left, h=r.bottom - r.top,
                            primary=bool(mi.dwFlags & 1)))
        return 1

    try:
        user32.EnumDisplayMonitors.argtypes = [wintypes.HDC, ctypes.c_void_p, proc_t, wintypes.LPARAM]
        user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MONITORINFO)]
        user32.EnumDisplayMonitors(None, None, proc_t(cb), 0)
    except Exception:
        return []
    out.sort(key=lambda m: not m["primary"])  # stable: primary first
    return out


def pick_guesser_monitor(monitors, index=None):
    """Explicit index if valid, else the first non-primary monitor, else None (single monitor)."""
    if index is not None:
        return monitors[index] if 0 <= index < len(monitors) else None
    for m in monitors:
        if not m.get("primary"):
            return m
    return None


def place_window(name: str, monitor: dict, fullscreen: bool = True):
    """Move an existing OpenCV window onto `monitor`, optionally fullscreen there.

    The window must already exist (cv2.namedWindow / imshow first). It is moved before going
    fullscreen so the fullscreen window lands on that monitor.
    """
    import cv2
    cv2.moveWindow(name, int(monitor["x"]) + 50, int(monitor["y"]) + 50)
    if fullscreen:
        cv2.waitKey(1)  # let the window manager apply the move
        cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
