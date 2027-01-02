#include "desktop.hpp"
#include <algorithm>
#include <ole2.h>
#include <roapi.h>

namespace {
constexpr wchar_t Title[] = L"LP-LatentPilot";
Launch launch;
bool monitoring = false, ready = false, wantMonitor = false, wantEditor = false;
bool minimized = false, dark = false, minimal = false;
bool restoreDraft = false, forceMonitor = false, triedPark = false;
unsigned minimizeId = 0;
WINDOWPLACEMENT placement{sizeof(WINDOWPLACEMENT)};

// A direct --monitor launch must not start a WebView just to read localStorage.
// Cache the resolved palette and UI language in the existing editor profile, on changes.
std::wstring paletteFile() {
    return launch.profile + L"\\lp-monitor.ini";
}
void loadPreferences() {
    englishUI = GetPrivateProfileIntW(L"monitor", L"english", launch.initialEnglish ? 1 : 0,
                                      paletteFile().c_str()) == 1;
    UINT palette = GetPrivateProfileIntW(L"monitor", L"palette", 0, paletteFile().c_str());
    if (palette > 3) return;
    minimal = (palette & 2) != 0;
    dark = (palette & 1) != 0;
}
void cachePalette(HWND window, bool useMinimal, bool useDark) {
    if (minimal == useMinimal && dark == useDark) return;
    minimal = useMinimal;
    dark = useDark;
    frame::appearance(window, dark, minimal);
    auto value = std::to_wstring((minimal ? 2 : 0) + (dark ? 1 : 0));
    WritePrivateProfileStringW(L"monitor", L"palette", value.c_str(), paletteFile().c_str());
}

void position(HWND window) {
    MONITORINFO display{sizeof(MONITORINFO)};
    GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST), &display);
    RECT work = display.rcWork;
    RECT rect{0, 0, scale(window, monitoring ? 650 : 1376), scale(window, monitoring ? 350 : 844)};
    int width = std::min(rect.right - rect.left, work.right - work.left);
    int height = std::min(rect.bottom - rect.top, work.bottom - work.top);
    SetWindowPos(window, nullptr, (work.left + work.right - width) / 2, (work.top + work.bottom - height) / 2,
                 width, height, SWP_NOZORDER | SWP_NOACTIVATE);
}

void refresh(HWND window) {
    KillTimer(window, Refresh);
    if ((monitoring || minimized) && summary::request(window, launch))
        monitor::waiting(window, true);
}

void startMonitor(HWND window, const wchar_t* problem = L"") {
    if (monitoring && GetDlgItem(window, ReturnButton)) return;
    KillTimer(window, Suspend);
    KillTimer(window, Startup);
    if (!monitoring) {
        GetWindowPlacement(window, &placement);
        if (minimized) placement.showCmd = (placement.flags & WPF_RESTORETOMAXIMIZED) ? SW_SHOWMAXIMIZED : SW_SHOWNORMAL;
        monitoring = true;
        editor::release();
        if (!minimized) {
            if (IsZoomed(window)) ShowWindow(window, SW_RESTORE);
            position(window);
        }
    }
    ready = wantMonitor = wantEditor = false;
    frame::appearance(window, dark, minimal);
    monitor::open(window, dark, minimal, problem);
    InvalidateRect(window, nullptr, FALSE);
    refresh(window);
}

void startEditor(HWND window) {
    const bool returning = monitoring;
    if (returning) {
        KillTimer(window, Refresh);
        summary::discard();
        monitor::close();
        monitoring = false;
        if (!IsRectEmpty(&placement.rcNormalPosition)) SetWindowPlacement(window, &placement);
        else if (!IsZoomed(window)) position(window);
    }
    ready = wantEditor = false;
    SetWindowTextW(window, uiText(L"正在打开画布 · LP-LatentPilot", L"Opening canvas · LP-LatentPilot"));
    InvalidateRect(window, nullptr, FALSE);
    SetTimer(window, Startup, 25000, nullptr);
    editor::open(window, launch, returning, restoreDraft);
    restoreDraft = false;
}

void activate(HWND window, bool requestMonitor) {
    forceMonitor = requestMonitor;
    if (IsIconic(window) || !IsWindowVisible(window)) ShowWindow(window, SW_RESTORE);
    forceMonitor = false;
    SetForegroundWindow(window);
    if (windowClose::pending()) return;
    if (monitoring) {
        // Check the original server again before creating a new WebView.
        wantEditor = !requestMonitor;
        refresh(window);
    } else if (requestMonitor) {
        if (ready) editor::post(L"monitor");
        else wantMonitor = true;
    } else {
        wantMonitor = false;
        editor::focus();
    }
}

void resized(HWND window, bool hiding) {
    const bool restored = minimized && !hiding;
    if (hiding && !minimized) {
        windowClose::cancelPrompt(window);
        ++minimizeId;
        triedPark = false;
    }
    minimized = hiding;
    if (!hiding) frame::shadow(window);
    // A normal Windows minimize leaves the window on the taskbar. Training
    // can still park the WebView independently of how the window was hidden.
    if (hiding) refresh(window);
    if (restored) {
        tray::remove(window);
        KillTimer(window, Refresh);
        if (!monitoring) summary::discard();
    }
    if (monitoring) {
        if (!hiding) {
            monitor::layout(window);
            InvalidateRect(window, nullptr, FALSE);
            if (restored) {
                wantEditor = restoreDraft && !forceMonitor;
                if (restoreDraft && forceMonitor && !IsZoomed(window)) position(window);
                refresh(window);
            }
        }
    } else {
        editor::resize(window);
        if (!hiding && ready) frame::notifySize(window, restored);
    }
}

void received(HWND window) {
    Sample sample;
    if (!summary::take(sample) || (!monitoring && !minimized)) return;
    if (minimized) {
        tray::update(window, sample);
        // Only an actual worker should release the graph. A paused, queued task
        // is not training. Saving and releasing require an ack for this minimize.
        if (sample.running && ready && !windowClose::pending() && !monitoring && !triedPark) {
            triedPark = true;
            editor::preparePark();
            editor::post((L"park:" + std::to_wstring(minimizeId)).c_str());
            SetTimer(window, Suspend, 1800, nullptr);
        }
    }
    if (!windowClose::pending() && wantEditor && sample.received && !sample.closing && !minimized && monitoring) {
        startEditor(window);
        return;
    }
    wantEditor = false;
    if (!sample.replaced)
        SetTimer(window, Refresh, sample.busy || !sample.received ? 5000 : 15000, nullptr);
    if (monitoring) {
        monitor::waiting(window, false);
        monitor::update(window, std::move(sample));
    }
}

void paint(HWND window, HDC dc) {
    if (monitoring) {
        monitor::paint(window, dc);
    } else {
        RECT area;
        GetClientRect(window, &area);
        SetDCBrushColor(dc, dark ? RGB(16,17,22) : RGB(255,255,255));
        FillRect(dc, &area, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, dark ? RGB(147,172,255) : RGB(0,47,167));
        DrawTextW(dc, uiText(L"LP-LatentPilot  ·  正在打开画布", L"LP-LatentPilot  ·  Opening canvas"), -1, &area, DT_SINGLELINE | DT_CENTER | DT_VCENTER);
    }
    frame::paint(window, dc);
}

LRESULT CALLBACK handle(HWND window, UINT message, WPARAM w, LPARAM l) {
    if (tray::taskbarRestarted(message)) {
        if (minimized && !IsWindowVisible(window) && !tray::attach(window))
            ShowWindow(window, SW_SHOWMINNOACTIVE);
        return 0;
    }
    switch (message) {
    case WM_NCCALCSIZE:
        frame::client(window, w ? reinterpret_cast<NCCALCSIZE_PARAMS*>(l)->rgrc[0]
                                : *reinterpret_cast<RECT*>(l));
        return 0;
    case WM_NCHITTEST: return frame::hit(window, l, monitoring || !ready);
    case WM_NCACTIVATE: return DefWindowProcW(window, message, w, -1);
    case WM_DWMCOMPOSITIONCHANGED: frame::init(window, dark, minimal); return 0;
    case WM_GETMINMAXINFO:
        frame::bounds(window, *reinterpret_cast<MINMAXINFO*>(l), monitoring);
        return 0;
    case WM_DPICHANGED: {
        RECT rect = *reinterpret_cast<RECT*>(l);
        SetWindowPos(window, nullptr, rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top,
                     SWP_NOZORDER | SWP_NOACTIVATE);
        return 0;
    }
    case WM_MOVE: editor::move(); return 0;
    case WM_SETFOCUS: if (!monitoring) editor::focus(); return 0;
    case WM_SIZE: resized(window, w == SIZE_MINIMIZED); return 0;
    case FrameCommand: frame::command(window, w); return 0;
    case TrayEvent: tray::event(window, l); return 0;
    case MinimizeToTray:
        // Only the explicit tray action in the exit prompt reaches here.
        if (!IsIconic(window)) ShowWindow(window, SW_MINIMIZE);
        if (minimized && tray::attach(window)) ShowWindow(window, SW_HIDE);
        return 0;
    case Parked:
        if (w == minimizeId && triedPark && minimized && ready && !monitoring && !windowClose::pending()) {
            dark = l != 0;
            restoreDraft = true;
            startMonitor(window);
        }
        return 0;
    case WM_ERASEBKGND: return TRUE;
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(window, &ps);
        paint(window, dc);
        EndPaint(window, &ps);
        return 0;
    }
    case WM_PRINTCLIENT:
        if (monitoring || !ready) paint(window, reinterpret_cast<HDC>(w));
        else frame::paint(window, reinterpret_cast<HDC>(w));
        return 0;
    case WM_DRAWITEM:
        if (monitoring && l && monitor::button(*reinterpret_cast<DRAWITEMSTRUCT*>(l))) return TRUE;
        break;
    case WM_COMMAND:
        if (monitoring && HIWORD(w) == BN_CLICKED && LOWORD(w) >= MinButton && LOWORD(w) <= CloseButton) {
            const UINT command = LOWORD(w) == CloseButton ? SC_CLOSE : LOWORD(w) == MinButton ? SC_MINIMIZE :
                                 IsZoomed(window) ? SC_RESTORE : SC_MAXIMIZE;
            PostMessageW(window, WM_SYSCOMMAND, command, 0);
            return 0;
        }
        if (monitoring && HIWORD(w) == BN_CLICKED && (LOWORD(w) == ReturnButton || LOWORD(w) == RefreshButton)) {
            wantEditor = LOWORD(w) == ReturnButton;
            refresh(window);
            return 0;
        }
        break;
    case Wake: activate(window, w != 0); return 0;
    case EditorReady:
        if (monitoring || ready) return 0;
        KillTimer(window, Startup);
        ready = true;
        frame::notifySize(window, true);
        if (!w) editor::post(L"manual-drag");
        SetWindowTextW(window, L"LP-LatentPilot · LP Canvas");
        if (wantMonitor) editor::post(L"monitor");
        wantMonitor = false;
        if (minimized) {
            SetTimer(window, Suspend, 650, nullptr);
            refresh(window);
        }
        return 0;
    case EditorFailed:
        if (!monitoring) {
            // A failed renderer cannot acknowledge or dismiss its close dialog.
            // Release that request and keep the native monitor usable.
            windowClose::cancelPrompt(window);
            startMonitor(window, w ? uiText(L"画布无法使用。请检查前端构建和服务，点击返回画布重试。", L"Canvas unavailable. Check the build and service, then click Back to canvas.")
                                   : uiText(L"请安装或修复 Microsoft Edge WebView2 运行时，再返回画布。", L"Install or repair Microsoft Edge WebView2 Runtime, then return to the canvas."));
        }
        return 0;
    case LanguageChanged:
        if (!monitoring) {
            const bool changed = englishUI.exchange(w != 0) != (w != 0);
            if (changed && !l)
                WritePrivateProfileStringW(L"monitor", L"english", w ? L"1" : L"0", paletteFile().c_str());
        }
        return 0;
    case AppearanceChanged:
        if (!monitoring) cachePalette(window, w != 0, l != 0);
        return 0;
    case OpenMonitor:
        if (!monitoring && !windowClose::pending() && ready) {
            dark = w != 0;
            startMonitor(window);
        }
        return 0;
    case SampleReady: received(window); return 0;
    case WM_TIMER:
        if (w != Refresh && w != Suspend && w != CloseTimeout && w != Startup) break;
        KillTimer(window, w);
        if (w == Refresh && (monitoring || minimized)) refresh(window);
        if (w == Suspend && ready && minimized && !windowClose::pending()) editor::suspend();
        if (w == CloseTimeout) windowClose::timeout(window, ready && !monitoring);
        if (w == Startup && !ready && !monitoring) PostMessageW(window, EditorFailed, 1, 0);
        return 0;
    case WM_CLOSE:
        windowClose::begin(window, launch, false, ready && !monitoring && !minimized && IsWindowVisible(window));
        return 0;
    case UpdateResult: updates::deliver(window, launch, ready && !monitoring); return 0;
    case CloseCounts: windowClose::checked(window, ready && !monitoring); return 0;
    case CloseChoice: windowClose::answer(window, w, l, ready && !monitoring); return 0;
    case WM_DESTROY:
        tray::remove(window);
        summary::discard(true);
        summary::discard();
        editor::release();
        monitor::close();
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(window, message, w, l);
}

int showWindow(const std::wstring& name, int show) {
    WNDCLASSEXW wc{sizeof(wc)};
    wc.style = CS_DBLCLKS;
    wc.lpfnWndProc = handle;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hIcon = LoadIconW(wc.hInstance, MAKEINTRESOURCEW(1));
    wc.lpszClassName = name.c_str();
    if (!RegisterClassExW(&wc)) return 1;
    loadPreferences();
    monitoring = launch.monitor;
    HWND window = CreateWindowExW(0, name.c_str(), Title, WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
        CW_USEDEFAULT, CW_USEDEFAULT, CW_USEDEFAULT, CW_USEDEFAULT, nullptr, nullptr, wc.hInstance, nullptr);
    if (!window) return 1;
    frame::init(window, dark, minimal);
    position(window);
    if (monitoring) startMonitor(window);
    else startEditor(window);
    ShowWindow(window, show);
    UpdateWindow(window);
    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        if (monitoring && IsDialogMessageW(window, &msg)) continue;
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return 0;
}

int run(int show) {
    const auto name = L"LPLatentPilot." + launch.instance;
    const auto mutex = L"Local\\" + name;
    HANDLE gate = CreateMutexW(nullptr, FALSE, mutex.c_str());
    if (!gate) return 1;
    int result = 1;
    for (int i = 0; i < 60; ++i) {
        DWORD acquired = WaitForSingleObject(gate, 50);
        if (acquired == WAIT_OBJECT_0 || acquired == WAIT_ABANDONED) {
            result = showWindow(name, show);
            ReleaseMutex(gate);
            break;
        }
        if (acquired != WAIT_TIMEOUT) break;
        if (HWND existing = FindWindowW(name.c_str(), nullptr)) {
            DWORD process = 0;
            GetWindowThreadProcessId(existing, &process);
            AllowSetForegroundWindow(process);
            if (PostMessageW(existing, Wake, launch.monitor, 0)) {
                result = 0;
                break;
            }
        }
    }
    CloseHandle(gate);
    return result;
}
}

extern "C" int run_desktop(const wchar_t* description, int show) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    int result = 1;
    if (SUCCEEDED(RoInitialize(RO_INIT_SINGLETHREADED))) {
        if (SUCCEEDED(OleInitialize(nullptr))) {
            try {
                launch = decode(description);
                result = run(show);
            } catch (...) {}
            OleUninitialize();
        }
        RoUninitialize();
    }
    if (result) MessageBoxW(nullptr, uiText(L"无法打开独立窗口，请检查本机服务与启动器版本。\n现有训练任务不受影响。", L"Cannot open the desktop window. Check the local service and launcher version.\nExisting training jobs are unaffected."), Title, MB_OK | MB_ICONERROR);
    return result;
}
