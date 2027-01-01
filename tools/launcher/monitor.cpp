// All-native, read-only training monitor. No retained image surfaces or animation loop.
#include "desktop.hpp"
#include <algorithm>
#include <dwmapi.h>
#include <utility>

namespace monitor {
namespace {
using std::wstring;
HWND back = nullptr, refresh = nullptr, minimize = nullptr, maximize = nullptr, exitButton = nullptr;
Sample last;
bool offline, replaced, minimal;
wstring reason;
struct Palette {
    COLORREF background, surface, text, muted, accent, rule, warning;
} colors;
// Native equivalents of LP-Canvas/src/styles/theme.css. No CSS or WebView is loaded here.
constexpr Palette classicLight = {RGB(255,255,255), RGB(255,255,255), RGB(16,18,33), RGB(81,91,117),
                                  RGB(0,47,167), RGB(210,220,245), RGB(167,54,22)};
constexpr Palette classicNight = {RGB(16,17,22), RGB(16,17,22), RGB(242,244,255), RGB(162,172,197),
                                  RGB(147,172,255), RGB(48,57,84), RGB(255,202,120)};
constexpr Palette light = {RGB(245,245,245), RGB(255,255,255), RGB(32,32,32), RGB(86,86,86),
                           RGB(0,47,167), RGB(228,228,228), RGB(133,75,12)};
constexpr Palette night = {RGB(21,21,21), RGB(34,34,34), RGB(243,243,243), RGB(195,195,195),
                           RGB(147,172,255), RGB(60,60,60), RGB(240,192,130)};

void fill(HDC dc, RECT rect, COLORREF color) {
    SetDCBrushColor(dc, color);
    FillRect(dc, &rect, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
}

// Use stock objects so a repaint needs neither a new brush nor a backing bitmap.
void rounded(HDC dc, RECT rect, int radius, COLORREF color) {
    if (IsRectEmpty(&rect)) return;
    const int diameter = std::min<int>({2 * radius, rect.right - rect.left, rect.bottom - rect.top});
    if (!minimal || diameter <= 2) {
        fill(dc, rect, color);
        return;
    }
    auto brush = SelectObject(dc, GetStockObject(DC_BRUSH));
    auto pen = SelectObject(dc, GetStockObject(NULL_PEN));
    SetDCBrushColor(dc, color);
    RoundRect(dc, rect.left, rect.top, rect.right, rect.bottom, diameter, diameter);
    SelectObject(dc, pen);
    SelectObject(dc, brush);
}

void text(HWND window, HDC dc, const wstring& value, RECT rect, int size, bool bold,
          COLORREF color, UINT align = DT_LEFT) {
    auto font = CreateFontW(-scale(window, size), 0, 0, 0, bold ? FW_BOLD : FW_NORMAL,
        FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Microsoft YaHei UI");
    auto old = SelectObject(dc, font);
    SetTextColor(dc, color);
    SetBkMode(dc, TRANSPARENT);
    DrawTextW(dc, value.c_str(), -1, &rect, DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | DT_END_ELLIPSIS | align);
    SelectObject(dc, old);
    DeleteObject(font);
}

struct Frame {
    int left, top, width, right;
    explicit Frame(HWND window) {
        RECT area;
        GetClientRect(window, &area);
        width = std::min<int>(area.right - scale(window, minimal ? 96 : 48), scale(window, minimal ? 736 : 780));
        left = (area.right - width) / 2;
        right = left + width;
        top = std::max(0, (static_cast<int>(area.bottom) - scale(window, 350)) / 2);
    }
};

HWND command(HWND window, int id, const wchar_t* label) {
    return CreateWindowExW(0, L"BUTTON", label, WS_CHILD | WS_TABSTOP | WS_VISIBLE | BS_OWNERDRAW,
        0, 0, 0, 0, window, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), GetModuleHandleW(nullptr), nullptr);
}
}

void open(HWND window, bool dark, bool useMinimal, const wchar_t* problem) {
    minimal = useMinimal;
    colors = minimal ? (dark ? night : light) : (dark ? classicNight : classicLight);
    reason = problem;
    offline = replaced = false;
    last = {};
    last.stage = uiText(L"正在连接", L"Connecting");
    last.name = uiText(L"正在读取任务", L"Loading jobs");
    BOOL enabled = dark;
    DwmSetWindowAttribute(window, DWMWA_USE_IMMERSIVE_DARK_MODE, &enabled, sizeof(enabled));
    SetWindowTextW(window, uiText(L"轻量监视 · LP-LatentPilot", L"Compact monitor · LP-LatentPilot"));
    back = command(window, ReturnButton, uiText(L"返回画布", L"Back to canvas"));
    refresh = command(window, RefreshButton, uiText(L"刷新", L"Refresh"));
    minimize = command(window, MinButton, uiText(L"最小化到任务栏", L"Minimize to taskbar"));
    maximize = command(window, MaxButton, uiText(L"最大化", L"Maximize"));
    exitButton = command(window, CloseButton, uiText(L"关闭窗口", L"Close window"));
    layout(window);
}

void layout(HWND window) {
    if (!back || IsIconic(window)) return;
    Frame f(window);
    const auto p = [window](int n) { return scale(window, n); };
    RECT area;
    GetClientRect(window, &area);
    int right = area.right - p(5);
    MoveWindow(exitButton, right - p(42), p(5), p(42), p(38), TRUE);
    MoveWindow(maximize, right - p(84), p(5), p(42), p(38), TRUE);
    MoveWindow(minimize, right - p(126), p(5), p(42), p(38), TRUE);
    SetWindowTextW(maximize, IsZoomed(window) ? uiText(L"还原窗口", L"Restore") : uiText(L"最大化", L"Maximize"));
    MoveWindow(back, std::min(f.right - p(minimal ? 80 : 104), right - p(248)), f.top + p(12), p(104), p(32), TRUE);
    MoveWindow(refresh, f.right - p(72), f.top + p(300), p(72), p(32), TRUE);
}

bool button(const DRAWITEMSTRUCT& item) {
    if (item.CtlID >= MinButton && item.CtlID <= CloseButton) {
        bool pressed = (item.itemState & ODS_SELECTED) != 0;
        bool over = (item.itemState & ODS_HOTLIGHT) != 0;
        const bool close = item.CtlID == CloseButton && (pressed || over);
        auto color = close ? RGB(255,255,255) : colors.text;
        fill(item.hDC, item.rcItem, close ? RGB(196,43,54) : pressed || over ? colors.rule : colors.background);
        const wchar_t* glyph = item.CtlID == MinButton ? L"\xE921" : item.CtlID == CloseButton ? L"\xE8BB" :
                               IsZoomed(GetParent(item.hwndItem)) ? L"\xE923" : L"\xE922";
        auto font = CreateFontW(-scale(item.hwndItem, 12), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe MDL2 Assets");
        auto old = SelectObject(item.hDC, font);
        SetTextColor(item.hDC, color);
        SetBkMode(item.hDC, TRANSPARENT);
        RECT box = item.rcItem;
        DrawTextW(item.hDC, glyph, 1, &box, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        SelectObject(item.hDC, old);
        DeleteObject(font);
        if ((item.itemState & ODS_FOCUS) && !(item.itemState & ODS_NOFOCUSRECT)) DrawFocusRect(item.hDC, &box);
        return true;
    }
    if (item.hwndItem != refresh && item.hwndItem != back) return false;
    const bool primary = item.hwndItem == back, down = (item.itemState & ODS_SELECTED) != 0;
    const bool disabled = (item.itemState & ODS_DISABLED) != 0;
    RECT r = item.rcItem;
    const int radius = scale(item.hwndItem, 8);
    fill(item.hDC, r, primary ? colors.background : colors.surface);
    rounded(item.hDC, r, radius, primary ? colors.accent : colors.rule);
    InflateRect(&r, -1, -1);
    if (!primary || down) rounded(item.hDC, r, radius - 1, down ? colors.rule : colors.surface);
    const COLORREF color = disabled ? colors.muted : (primary && !down ? colors.surface : colors.accent);
    text(item.hwndItem, item.hDC, primary ? uiText(L"返回画布", L"Back to canvas") : uiText(L"刷新", L"Refresh"), r, 14, true, color, DT_CENTER);
    if ((item.itemState & ODS_FOCUS) && !(item.itemState & ODS_NOFOCUSRECT)) {
        InflateRect(&r, -3, -3);
        DrawFocusRect(item.hDC, &r);
    }
    return true;
}

void paint(HWND window, HDC dc) {
    Frame f(window);
    const auto p = [window](int n) { return scale(window, n); };
    const int l = f.left, r = f.right, t = f.top;
    const auto& c = colors;
    RECT area;
    GetClientRect(window, &area);
    fill(dc, area, c.background);
    if (minimal) rounded(dc, {l - p(24), t + p(56), r + p(24), t + p(344)}, p(16), c.surface);
    else fill(dc, {l, t + p(56), r, t + p(58)}, c.accent);
    auto line = [&](const wstring& label, int x, int end, int y, int height, int size, bool bold,
                    COLORREF color, UINT align = DT_LEFT) {
        text(window, dc, label, {x, t + p(y), end, t + p(y + height)}, size, bold, color, align);
    };
    const int icon = minimal ? l - p(24) : l;
    DrawIconEx(dc, icon, t + p(12), LoadIconW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(1)),
               p(32), p(32), 0, nullptr, DI_NORMAL);
    line(uiText(L"轻量监视", L"Compact monitor"), icon + p(44), r - p(140), 12, 32, 17, true, c.text);
    const auto stage = offline || last.failed ? c.warning :
                       last.idle ? c.muted : c.accent;
    if (minimal) rounded(dc, {l, t + p(80), l + p(8), t + p(88)}, p(4), stage);
    line(offline ? uiText(L"连接中断", L"Disconnected") : last.stage, minimal ? l + p(16) : l, r - p(180), 72, 24, 13, true, stage);
    if (!offline) line(last.queue, r - p(180), r, 72, 24, 13, false, c.muted, DT_RIGHT);
    const int y = last.step.empty() ? 142 : 99;
    line(last.name, l, r, y, 37, 23, true, c.text);
    line(last.model, l, r, y + 38, 24, 14, false, c.muted);
    if (!last.step.empty()) {
        line(last.percentText, l, l + p(140), 164, 40, 28, true, c.accent);
        line(last.step, l + p(146), r, 172, 32, 15, true, c.text, DT_RIGHT);
        const int bottom = t + p(minimal ? 216 : 220);
        rounded(dc, {l, t + p(210), r, bottom}, p(3), c.rule);
        const int done = static_cast<int>(f.width * last.percent / 100);
        rounded(dc, {l, t + p(210), l + done, bottom}, p(3), c.accent);
        const wchar_t* names[] = { uiText(L"训练轮次", L"Epoch"), uiText(L"训练速度", L"Speed"), uiText(L"损失值", L"Loss"), uiText(L"预计剩余", L"Time left") };
        const wstring* metrics[] = { &last.epoch, &last.speed, &last.loss, &last.eta };
        for (int i = 0; i < 4; ++i) {
            const int x = l + f.width * i / 4, end = l + f.width * (i+1) / 4 - (i == 3 ? 0 : p(6));
            line(names[i], x, end, 232, 21, 13, false, c.muted);
            line(*metrics[i], x, end, 253, 28, 16, true, c.text);
        }
    }
    fill(dc, {l, t + p(288), r, t + p(288) + 1}, c.rule);
    wstring status = last.busy ? uiText(L"每 5 秒刷新", L"Refreshes every 5s") : uiText(L"每 15 秒刷新", L"Refreshes every 15s");
    if (!last.received) status = uiText(L"正在读取本机训练进度", L"Reading local training progress");
    if (last.received) status += L"  ·  " + last.time;
    if (last.showTrainingHint) status += uiText(L"  ·  最小化可继续训练", L"  ·  Training continues when minimized");
    if (!reason.empty()) status = reason;
    if (offline) status = last.received ? uiText(L"自动重连中  ·  上次读取 ", L"Reconnecting  ·  Last update ") + last.time : uiText(L"未连接到原服务，正在重试", L"Service unavailable. Retrying…");
    if (windowClose::stopping() || (last.closing && !offline)) status = uiText(L"正在等待本机服务安全退出…", L"Waiting for the local service to shut down safely…");
    if (replaced) status = uiText(L"服务已更换，请关闭此窗口并重新双击启动器。", L"Service changed. Close this window and reopen the launcher.");
    line(status, l, r - p(80), 300, 32, 12, false, (offline || !reason.empty()) ? c.warning : c.muted);
}

void waiting(HWND, bool reading) {
    if (refresh) EnableWindow(refresh, !reading);
}

void update(HWND window, Sample sample) {
    offline = !sample.received;
    replaced = sample.replaced;
    if (!offline) last = std::move(sample);
    else if (!last.received) last.name = uiText(L"等待本机服务", L"Waiting for the local service");
    wstring title = uiText(L"轻量监视 · LP-LatentPilot", L"Compact monitor · LP-LatentPilot");
    if (offline) title = uiText(L"连接中断 · ", L"Disconnected · ") + title;
    else if (!last.step.empty()) title = last.percentText + L" · " + last.name + L" · " + title;
    // Do not publish a newer progress title while the old sample is still painted.
    if (!IsIconic(window)) RedrawWindow(window, nullptr, nullptr, RDW_INVALIDATE | RDW_UPDATENOW);
    SetWindowTextW(window, title.c_str());
}

void close() {
    if (refresh) DestroyWindow(refresh);
    if (back) DestroyWindow(back);
    if (minimize) DestroyWindow(minimize);
    if (maximize) DestroyWindow(maximize);
    if (exitButton) DestroyWindow(exitButton);
    minimize = maximize = exitButton = refresh = back = nullptr;
    last = {};
}
}
