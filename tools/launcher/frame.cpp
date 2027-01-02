// Let Windows move, resize, snap and maximize the client-drawn window.
#include "desktop.hpp"
#include <dwmapi.h>
#include <windowsx.h>

namespace frame {
namespace {
// One physical pixel, independent of the larger DPI-scaled resize targets.
constexpr int Stroke = 1;
COLORREF outline;
struct Edge { std::wstring_view name; int hit; };
constexpr Edge edges[] = {
    {L"n", HTTOP}, {L"ne", HTTOPRIGHT}, {L"e", HTRIGHT}, {L"se", HTBOTTOMRIGHT},
    {L"s", HTBOTTOM}, {L"sw", HTBOTTOMLEFT}, {L"w", HTLEFT}, {L"nw", HTTOPLEFT},
};
}

void appearance(HWND window, bool dark, bool minimal) {
    outline = minimal ? (dark ? RGB(85,85,85) : RGB(186,186,186))
                      : (dark ? RGB(78,91,128) : RGB(161,177,216));
    BOOL enabled = dark;
    DwmSetWindowAttribute(window, DWMWA_USE_IMMERSIVE_DARK_MODE, &enabled, sizeof(enabled));
    InvalidateRect(window, nullptr, FALSE);
}

void shadow(HWND window, bool force) {
    // Extend only the edge so DWM can compose a shadow outside the HWND.
    // Never renegotiate the frame for every pixel of an interactive resize.
    static int previous = -1;
    if (IsIconic(window) && !force) return;
    const int inset = IsZoomed(window) ? 0 : Stroke;
    if (!force && previous == inset) return;
    previous = inset;
    const MARGINS margins{inset, inset, inset, inset};
    DwmExtendFrameIntoClientArea(window, &margins);
}

void init(HWND window, bool dark, bool minimal) {
    // The client draws the same outline on Windows 10 and 11. Suppress
    // the additional system accent line without restoring a caption bar.
    COLORREF border = DWMWA_COLOR_NONE;
    auto corner = DWMWCP_DONOTROUND;
    DwmSetWindowAttribute(window, DWMWA_BORDER_COLOR, &border, sizeof(border));
    DwmSetWindowAttribute(window, DWMWA_WINDOW_CORNER_PREFERENCE, &corner, sizeof(corner));
    appearance(window, dark, minimal);
    shadow(window, true);
    SetWindowPos(window, nullptr, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER |
                 SWP_NOACTIVATE | SWP_FRAMECHANGED);
}

RECT content(HWND window) {
    RECT area;
    GetClientRect(window, &area);
    if (!IsZoomed(window)) InflateRect(&area, -Stroke, -Stroke);
    return area;
}

void paint(HWND window, HDC dc) {
    if (IsZoomed(window) || IsIconic(window)) return;
    RECT area;
    GetClientRect(window, &area);
    auto old = SetDCBrushColor(dc, outline);
    FrameRect(dc, &area, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
    SetDCBrushColor(dc, old);
}

void client(HWND window, RECT& rect) {
    // Maximized WS_THICKFRAME windows can extend past the work area. Keep
    // the invisible resize margin outside our controls, including at high DPI.
    if (!IsZoomed(window)) return;
    MONITORINFO screen{sizeof(screen)};
    RECT visible;
    if (GetMonitorInfoW(MonitorFromRect(&rect, MONITOR_DEFAULTTONEAREST), &screen) &&
        IntersectRect(&visible, &rect, &screen.rcWork)) rect = visible;
}

void bounds(HWND window, MINMAXINFO& limits, bool compact) {
    MONITORINFO screen{sizeof(screen)};
    if (GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST), &screen)) {
        auto work = screen.rcWork;
        limits.ptMaxPosition = {work.left - screen.rcMonitor.left, work.top - screen.rcMonitor.top};
        limits.ptMaxSize = {work.right - work.left, work.bottom - work.top};
    }
    limits.ptMinTrackSize = {scale(window, compact ? 560 : 640), scale(window, compact ? 350 : 440)};
}

LRESULT hit(HWND window, LPARAM point, bool draggable) {
    POINT pt{GET_X_LPARAM(point), GET_Y_LPARAM(point)};
    ScreenToClient(window, &pt);
    RECT rect;
    GetClientRect(window, &rect);
    if (!IsZoomed(window)) {
        // Never steal a click from the WebView caption buttons. The narrow
        // outline outside the WebView remains a native resize target.
        if (!draggable && pt.x < rect.right - Stroke && pt.y >= Stroke &&
            pt.x >= rect.right - Stroke - scale(window, 3 * 46) && pt.y < Stroke + scale(window, 56))
            return HTCLIENT;
        const int border = scale(window, 5);
        bool left = pt.x < border, right = pt.x >= rect.right - border;
        if (pt.y < border) return left ? HTTOPLEFT : right ? HTTOPRIGHT : HTTOP;
        if (pt.y >= rect.bottom - border) return left ? HTBOTTOMLEFT : right ? HTBOTTOMRIGHT : HTBOTTOM;
        if (left) return HTLEFT;
        if (right) return HTRIGHT;
    }
    return draggable && pt.y < scale(window, 58) ? HTCAPTION : HTCLIENT;
}

void notifySize(HWND window, bool force) {
    static bool lastMaximized = false;
    const bool maximized = IsZoomed(window) != FALSE;
    if (force || maximized != lastMaximized)
        editor::post(maximized ? L"maximized" : L"restored");
    lastMaximized = maximized;
}

void handleInput(HWND window, std::wstring_view value) {
    if (value == L"minimize") PostMessageW(window, WM_SYSCOMMAND, SC_MINIMIZE, 0);
    else if (value == L"maximize")
        PostMessageW(window, WM_SYSCOMMAND, IsZoomed(window) ? SC_RESTORE : SC_MAXIMIZE, 0);
    else if (value == L"window-close") PostMessageW(window, WM_CLOSE, 0, 0);
    else if (value.starts_with(L"resize-")) {
        for (auto edge : edges)
            if (value.substr(7) == edge.name) PostMessageW(window, FrameCommand, edge.hit, 0);
    } else if (value == L"drag-window") PostMessageW(window, FrameCommand, HTCAPTION, 0);
}

void command(HWND window, WPARAM action) {
    if (!(GetAsyncKeyState(VK_LBUTTON) & 0x8000) || IsIconic(window)) return;
    if (action != HTCAPTION && (action < HTLEFT || action > HTBOTTOMRIGHT || IsZoomed(window))) return;
    POINT pt;
    GetCursorPos(&pt);
    ReleaseCapture();
    SendMessageW(window, WM_NCLBUTTONDOWN, action, MAKELPARAM(pt.x, pt.y));
}
}
