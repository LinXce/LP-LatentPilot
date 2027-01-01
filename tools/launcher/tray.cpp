// One shell icon per verified service window. Keep a taskbar fallback if
// Explorer is absent, restarts or refuses to register the icon.
#include "desktop.hpp"
#include <shellapi.h>

namespace tray {
namespace {
constexpr UINT Icon = 1;
bool attached = false;
std::wstring hint = L"LP Training Suite · 双击返回画布";
NOTIFYICONDATAW info(HWND window) {
    NOTIFYICONDATAW data{sizeof(data)};
    data.hWnd = window;
    data.uID = Icon;
    data.uFlags = NIF_TIP | NIF_SHOWTIP;
    wcsncpy_s(data.szTip, hint.c_str(), _TRUNCATE);
    return data;
}

void menu(HWND window) {
    HMENU popup = CreatePopupMenu();
    if (!popup) return;
    AppendMenuW(popup, MF_STRING, 1, L"返回画布");
    AppendMenuW(popup, MF_STRING, 2, L"显示轻量监视");
    AppendMenuW(popup, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(popup, MF_STRING, 3, L"退出 LP Training Suite");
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
    hint = L"LP Training Suite · 双击返回画布";
}

bool taskbarRestarted(UINT message) {
    static const UINT taskbar = RegisterWindowMessageW(L"TaskbarCreated");
    if (!taskbar || message != taskbar) return false;
    attached = false;
    return true;
}

void update(HWND window, const Sample& sample) {
    if (!attached) return;
    std::wstring next = L"LP Training Suite";
    if (sample.replaced) next += L" · 服务已更换，请重新启动";
    else if (!sample.received) next += L" · 连接中断";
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
