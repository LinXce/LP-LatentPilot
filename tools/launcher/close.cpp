// Close the UI only. This path has no control, queue-update or service-exit request.
#include "desktop.hpp"
#include <commctrl.h>
#include <cwchar>
#pragma comment(linker, "/manifestdependency:\"type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")

namespace windowClose {
namespace {
enum class Phase { Idle, Reading, Sent, Visible, Native, Saving, Unsaved };
enum Action { Shown = 1, Cancel, Hide, Accept };
constexpr int HideButton = 1401, AcceptButton = 1402;
Phase phase = Phase::Idle;
unsigned serial = 0;
Sample queue;

void reset(HWND window) {
    KillTimer(window, CloseTimeout);
    summary::discard(true);
    phase = Phase::Idle;
    if (IsIconic(window)) SetTimer(window, Suspend, 650, nullptr);
}

void finish(HWND window, bool editorReady) {
    KillTimer(window, CloseTimeout);
    if (!editorReady) {
        DestroyWindow(window);
        return;
    }
    phase = Phase::Saving;
    KillTimer(window, Suspend);
    editor::preparePark();
    if (editor::post(L"close")) SetTimer(window, CloseTimeout, 3500, nullptr);
    else PostMessageW(window, Unsaved, 0, 0);
}

void act(HWND window, LPARAM choice, bool editorReady) {
    if (choice == Accept) {
        finish(window, editorReady);
        return;
    }
    reset(window);
    if (choice == Hide && !IsIconic(window)) PostMessageW(window, WM_SYSCOMMAND, SC_MINIMIZE, 0);
}

// Native monitor, hidden tray and a WebView which has not acknowledged the
// prompt all use the same accessible Windows dialog without loading a renderer.
void nativePrompt(HWND window, bool editorReady) {
    phase = Phase::Native;
    KillTimer(window, CloseTimeout);
    bool hidden = IsIconic(window) || !IsWindowVisible(window);
    std::wstring title, body;
    if (!queue.received) {
        title = queue.replaced ? L"原来的服务已更换" : L"暂时无法确认任务状态";
        body = L"仅关闭窗口不会向服务发送停止请求。请确认是否需要保留此窗口。";
    } else {
        title = L"还有 " + std::to_wstring(queue.active) + L" 个未完成的任务";
        body = L"执行中 " + std::to_wstring(queue.active - queue.queued) + L" 个    ·    排队 " +
               std::to_wstring(queue.queued) + L" 个";
        if (queue.paused) body += L"    ·    队列已暂停";
        if (queue.closing) body += L"\n服务正在退出，关窗不会改变退出进度。";
        else body += L"\n关窗后训练和队列由本机服务继续管理。";
    }
    TASKDIALOG_BUTTON buttons[] = {
        {HideButton, L"最小化到托盘\n保留进度监视，双击托盘图标返回画布。"},
        {AcceptButton, L"仅关闭窗口\n关闭此界面，可稍后重新打开启动器。"},
    };
    TASKDIALOGCONFIG config{sizeof(config)};
    config.hwndParent = hidden ? nullptr : window;
    config.dwFlags = TDF_ALLOW_DIALOG_CANCELLATION | TDF_USE_COMMAND_LINKS | TDF_USE_HICON_MAIN;
    if (!hidden) config.dwFlags |= TDF_POSITION_RELATIVE_TO_WINDOW;
    config.hMainIcon = LoadIconW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(1));
    config.dwCommonButtons = TDCBF_CANCEL_BUTTON;
    config.pszWindowTitle = L"关闭窗口 · LP Training Suite";
    config.pszMainInstruction = title.c_str();
    config.pszContent = body.c_str();
    config.cButtons = hidden ? 1 : 2;
    config.pButtons = buttons + (hidden ? 1 : 0);
    config.nDefaultButton = IDCANCEL;
    int choice = IDCANCEL;
    if (FAILED(TaskDialogIndirect(&config, &choice, nullptr, nullptr))) {
        auto question = title + L"\n\n" + body + L"\n\n确认仅关闭窗口吗？";
        choice = MessageBoxW(config.hwndParent, question.c_str(), config.pszWindowTitle,
            MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) == IDYES ? AcceptButton : IDCANCEL;
    }
    if (phase == Phase::Native && IsWindow(window))
        act(window, choice == AcceptButton ? Accept : choice == HideButton ? Hide : Cancel, editorReady);
}

void prompt(HWND window, bool editorReady) {
    KillTimer(window, CloseTimeout);
    if (queue.received && !queue.active) {
        finish(window, editorReady);
        return;
    }
    if (editorReady && IsWindowVisible(window) && !IsIconic(window)) {
        std::wstring status = !queue.received ? (queue.replaced ? L"changed" : L"unknown") :
            queue.closing ? L"stopping" : queue.paused ? L"paused" : L"active";
        auto message = L"confirm-close:" + std::to_wstring(serial) + L":" +
            std::to_wstring(queue.active) + L":" + std::to_wstring(queue.queued) + L":" + status;
        if (editor::post(message.c_str())) {
            phase = Phase::Sent;
            SetTimer(window, CloseTimeout, 1800, nullptr);
            return;
        }
    }
    nativePrompt(window, editorReady);
}

void dismiss(HWND window) {
    KillTimer(window, CloseTimeout);
    editor::post((L"dismiss-close:" + std::to_wstring(serial)).c_str());
}
}

bool pending() { return phase != Phase::Idle; }

void begin(HWND window, const Launch& launch) {
    if (pending()) return;
    ++serial;
    queue = {};
    phase = Phase::Reading;
    SetTimer(window, CloseTimeout, 3500, nullptr);
    summary::request(window, launch, true);
}

void checked(HWND window, bool editorReady) {
    if (phase != Phase::Reading || !summary::take(queue, true)) return;
    prompt(window, editorReady);
}

void handleReply(HWND window, std::wstring_view message) {
    auto cut = message.find(L':');
    if (cut == message.npos) return;
    auto key = message.substr(cut + 1), verb = message.substr(0, cut);
    if (key.empty() || key.size() > 10 || key.find_first_not_of(L"0123456789") != key.npos) return;
    auto choice = verb == L"close-shown" ? Shown : verb == L"close-cancel" ? Cancel :
                  verb == L"close-tray" ? Hide : verb == L"close-accept" ? Accept : 0;
    if (choice) PostMessageW(window, CloseChoice, wcstoul(key.data(), nullptr, 10), choice);
}

void answer(HWND window, WPARAM id, LPARAM choice, bool editorReady) {
    if (id != serial) return;
    if (choice == Shown && phase == Phase::Sent) {
        phase = Phase::Visible;
        KillTimer(window, CloseTimeout);
    } else if (phase == Phase::Visible && (choice == Cancel || choice == Hide || choice == Accept)) {
        act(window, choice, editorReady);
    }
}

void cancelPrompt(HWND window) {
    if (phase == Phase::Reading) reset(window);
    else if (phase == Phase::Sent || phase == Phase::Visible) {
        dismiss(window);
        reset(window);
    }
}

void saved(HWND window, bool success) {
    if (phase != Phase::Saving) return;
    KillTimer(window, CloseTimeout);
    if (success) {
        DestroyWindow(window);
        return;
    }
    phase = Phase::Unsaved;
    if (IsIconic(window)) ShowWindow(window, SW_RESTORE);
    if (MessageBoxW(window, L"尚未确认草稿已保存。仍要关闭窗口吗？\n\n"
                    L"未保存的编辑可能丢失，关窗不会停止后台任务。", L"LP Training Suite",
                    MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) == IDYES) {
        DestroyWindow(window);
    } else reset(window);
}

void blocked(HWND window) {
    if (phase != Phase::Saving) return;
    reset(window);
    if (IsIconic(window)) ShowWindow(window, SW_RESTORE);
}

void timeout(HWND window, bool editorReady) {
    if (phase == Phase::Reading) {
        summary::discard(true);
        prompt(window, editorReady);
    } else if (phase == Phase::Sent) {
        dismiss(window);
        nativePrompt(window, editorReady);
    } else if (phase == Phase::Saving) saved(window, false);
}
}
