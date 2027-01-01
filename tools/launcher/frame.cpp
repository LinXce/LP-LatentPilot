// Let Windows move, resize, snap and maximize the client-drawn window.
#include "desktop.hpp"
#include <dwmapi.h>
#include <windowsx.h>

namespace frame {
namespace {
struct Edge { std::wstring_view name; int hit; };
constexpr Edge edges[] = {
    {L"n", HTTOP}, {L"ne", HTTOPRIGHT}, {L"e", HTRIGHT}, {L"se", HTBOTTOMRIGHT},
    {L"s", HTBOTTOM}, {L"sw", HTBOTTOMLEFT}, {L"w", HTLEFT}, {L"nw", HTTOPLEFT},
};
}

void init(HWND window) {
    COLORREF border = DWMWA_COLOR_NONE;
    auto corner = DWMWCP_DONOTROUND;
    DwmSetWindowAttribute(window, DWMWA_BORDER_COLOR, &border, sizeof(border));
    DwmSetWindowAttribute(window, DWMWA_WINDOW_CORNER_PREFERENCE, &corner, sizeof(corner));
    SetWindowPos(window, nullptr, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER |
                 SWP_NOACTIVATE | SWP_FRAMECHANGED);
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
        // The ready canvas draws its own caption buttons right up to the
        // client edges. Let the WebView hit-test that area (including its
        // own resize strips). A non-client hit here would swallow the click.
        if (!draggable && PtInRect(&rect, pt) &&
            pt.x >= rect.right - scale(window, 3 * 46) && pt.y < scale(window, 56))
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
