// One shell icon per verified service window. Keep a taskbar fallback if
// Explorer is absent, restarts or refuses to register the icon.
#include "desktop.hpp"
#include <shellapi.h>

namespace tray {
namespace {
constexpr UINT Icon = 1;
bool attached = false;
std::wstring hint;
NOTIFYICONDATAW info(HWND window) {
    NOTIFYICONDATAW data{sizeof(data)};
    data.hWnd = window;
    data.uID = Icon;
    data.uFlags = NIF_TIP | NIF_SHOWTIP;
    const auto* tip = hint.empty() ? uiText(L"LP-LatentPilot · 双击返回画布", L"LP-LatentPilot · Double-click to return to the canvas") : hint.c_str();
    wcsncpy_s(data.szTip, tip, _TRUNCATE);
    return data;
}

void menu(HWND window) {
    HMENU popup = CreatePopupMenu();
    if (!popup) return;
    AppendMenuW(popup, MF_STRING, 1, uiText(L"返回画布", L"Back to canvas"));
    AppendMenuW(popup, MF_STRING, 2, uiText(L"显示轻量监视", L"Show compact monitor"));
    AppendMenuW(popup, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(popup, MF_STRING, 3, uiText(L"退出 LP-LatentPilot", L"Exit LP-LatentPilot"));
    SetMenuDefaultItem(popup, 1, FALSE);
    POINT pt;
    GetCursorPos(&pt);
    SetForegroundWindow(window);
    int choice = TrackPopupMenu(popup, TPM_RETURNCMD | TPM_RIGHTBUTTON | TPM_NONOTIFY,
                                pt.x, pt.y, 0, window, nullptr);
    DestroyMenu(popup);
    PostMessageW(window, WM_NULL, 0, 0);
    if (choice == 1 || choice == 2) PostMessageW(window, Wake, choice == 2, 0);
    if (choice == 3) PostMessageW(window, WM_CLOSE, 0, 0);
}
}

bool attach(HWND window) {
    if (attached) return true;
    auto data = info(window);
    data.uFlags |= NIF_MESSAGE | NIF_ICON;
    data.uCallbackMessage = TrayEvent;
    data.hIcon = LoadIconW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(1));
    if (!Shell_NotifyIconW(NIM_ADD, &data)) return false;
    data.uVersion = NOTIFYICON_VERSION_4;
    Shell_NotifyIconW(NIM_SETVERSION, &data);
    attached = true;
    return true;
}

void remove(HWND window) {
    if (!attached) return;
    auto data = info(window);
    Shell_NotifyIconW(NIM_DELETE, &data);
    attached = false;
    hint.clear();
}

bool taskbarRestarted(UINT message) {
    static const UINT taskbar = RegisterWindowMessageW(L"TaskbarCreated");
    if (!taskbar || message != taskbar) return false;
    attached = false;
    return true;
}

void update(HWND window, const Sample& sample) {
    if (!attached) return;
    std::wstring next = L"LP-LatentPilot";
    if (sample.replaced) next += uiText(L" · 服务已更换，请重新启动", L" · Service changed. Restart the app.");
    else if (!sample.received) next += uiText(L" · 连接中断", L" · Disconnected");
    else {
        next += L" · " + sample.stage;
        if (!sample.percentText.empty()) next += L" " + sample.percentText;
        if (!sample.step.empty()) next += L"\n" + sample.step + L" · " + sample.speed;
        next += L"\n" + sample.name.substr(0, 48);
    }
    if (next == hint) return;
    hint = std::move(next);
    auto data = info(window);
    if (!Shell_NotifyIconW(NIM_MODIFY, &data)) {
        attached = false;
        if (!attach(window)) ShowWindow(window, SW_SHOWMINNOACTIVE);
    }
}

void event(HWND window, LPARAM detail) {
    if (!attached) return;
    switch (LOWORD(detail)) {
    case WM_LBUTTONDBLCLK:
    case NIN_KEYSELECT:
        PostMessageW(window, Wake, FALSE, 0);
        break;
    case WM_CONTEXTMENU:
    case WM_RBUTTONUP:
        menu(window);
        break;
    }
}
}
