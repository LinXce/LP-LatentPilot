// Every desktop exit (frame, Alt+F4, monitor and tray) follows the same path.
// No stop is requested before user consent and draft persistence.
#include "desktop.hpp"
#include <commctrl.h>
#include <cwchar>
#pragma comment(linker, "/manifestdependency:\"type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")

namespace windowClose {
namespace {
enum class Phase { Idle, Checking, Waiting, Reading, Sent, Visible, Native, Saving, Unsaved, Stopping, Warning };
enum Action { Shown = 1, Cancel, Hide, Shutdown, Detach, Saved, Unsaved, Blocked, Check, WaitForEditor };
constexpr int HideButton = 1401, AcceptButton = 1402;
Phase phase = Phase::Idle;
unsigned serial = 0;
Sample queue;
Launch target;
bool updating = false;

void reset(HWND window) {
    editor::post((L"dismiss-close:" + std::to_wstring(serial)).c_str());
    if (updating) updates::cancel();
    updating = false;
    KillTimer(window, CloseTimeout);
    summary::discard(true);
    phase = Phase::Idle;
    if (IsIconic(window)) SetTimer(window, Suspend, 650, nullptr);
}

void warn(HWND window, const wchar_t* message) {
    KillTimer(window, CloseTimeout);
    phase = Phase::Warning;
    editor::post(L"service-close-failed");
    if (IsIconic(window) || !IsWindowVisible(window)) ShowWindow(window, SW_RESTORE);
    InvalidateRect(window, nullptr, FALSE);
    MessageBoxW(window, message, uiText(L"尚未退出 · LP-LatentPilot", L"App still open · LP-LatentPilot"), MB_OK | MB_ICONWARNING);
    reset(window);
}

void stop(HWND window) {
    if (queue.replaced || queue.stopped) {
        // User explicitly acknowledged that the old window has no live target.
        DestroyWindow(window);
        return;
    }
    if (!queue.received) {
        warn(window, uiText(L"无法确认原服务的状态。请检查连接后重试。", L"Cannot verify the original service. Check your connection and try again."));
        return;
    }
    phase = Phase::Stopping;
    editor::post(queue.running ? L"service-closing:busy" : L"service-closing:idle");
    InvalidateRect(window, nullptr, FALSE);
    if (!summary::request(window, target, true, &queue))
        warn(window, uiText(L"暂时无法请求退出，请稍后重试。", L"Cannot request shutdown right now. Try again shortly."));
}

void finish(HWND window, bool editorReady) {
    KillTimer(window, CloseTimeout);
    if (!editorReady) {
        stop(window);
        return;
    }
    phase = Phase::Saving;
    KillTimer(window, Suspend);
    editor::preparePark();
    // Late replies to a timed-out save cannot approve a subsequent attempt.
    if (editor::post((L"save-exit:" + std::to_wstring(serial)).c_str()))
        SetTimer(window, CloseTimeout, 3500, nullptr);
    else PostMessageW(window, CloseChoice, serial, Unsaved);
}

void act(HWND window, LPARAM choice, bool editorReady) {
    if ((choice == Shutdown && queue.received) || (choice == Detach && (queue.stopped || queue.replaced))) {
        finish(window, editorReady);
        return;
    }
    reset(window);
    if (choice == Hide) PostMessageW(window, MinimizeToTray, 0, 0);
}

// Native monitor, hidden tray and a WebView which has not acknowledged the
// prompt all use the same accessible Windows dialog without loading a renderer.
void nativePrompt(HWND window, bool editorReady) {
    phase = Phase::Native;
    KillTimer(window, CloseTimeout);
    bool hidden = IsIconic(window) || !IsWindowVisible(window);
    std::wstring title, body;
    const bool detached = queue.replaced || queue.stopped;
    const wchar_t* action = detached ? uiText(L"关闭失效窗口", L"Close disconnected window") : uiText(L"停止并退出", L"Stop and quit");
    if (detached) {
        title = queue.replaced ? uiText(L"原来的服务已更换", L"The original service has been replaced") : uiText(L"原来的服务已停止", L"The original service has stopped");
        body = uiText(L"此窗口已失去连接。关闭它不会停止其他服务。", L"This window has disconnected. Closing it leaves other services running.");
    } else if (!queue.operationId.empty()) {
        title = uiText(L"正在", L"In progress · ") + queue.operationName;
        body = uiText(L"退出会停止当前操作，未完成的进度可能丢失。所有连接本机服务的窗口都会断开。", L"Exiting stops the current operation. You may lose unsaved progress. All windows using the local service will disconnect.");
    } else {
        const auto count = std::to_wstring(queue.active);
        title = englishUI.load() ? L"Unfinished jobs · " + count : L"还有 " + count + L" 个未完成的任务";
        body = uiText(L"执行中 ", L"Running ") + std::to_wstring(queue.active - queue.queued) + uiText(L" 个    ·    排队 ", L"    ·    Queued ") +
               std::to_wstring(queue.queued) + uiText(L" 个", L"");
        if (queue.paused) body += uiText(L"    ·    队列已暂停", L"    ·    Queue paused");
        if (!queue.names.empty()) body += L"\n" + queue.names;
        if (queue.running) body += uiText(L"\n退出会请求正常停止训练，尽量保存检查点。", L"\nExiting asks the trainer to stop safely and save a checkpoint if possible.");
        if (queue.queued) body += uiText(L"\n排队任务会保留，下次启动后需手动恢复队列。", L"\nQueued jobs will be kept. Resume the queue manually when you reopen the app.");
        body += uiText(L"\n所有连接本机服务的窗口都会断开。", L"\nAll windows using the local service will disconnect.");
    }
    TASKDIALOG_BUTTON buttons[] = {
        {HideButton, uiText(L"最小化到托盘\n保留服务，双击托盘图标返回画布。", L"Minimize to tray\nKeep the service running. Double-click the tray icon to return to the canvas.")},
        {AcceptButton, action},
    };
    TASKDIALOGCONFIG config{sizeof(config)};
    config.hwndParent = hidden ? nullptr : window;
    config.dwFlags = TDF_ALLOW_DIALOG_CANCELLATION | TDF_USE_COMMAND_LINKS | TDF_USE_HICON_MAIN;
    if (!hidden) config.dwFlags |= TDF_POSITION_RELATIVE_TO_WINDOW;
    config.hMainIcon = LoadIconW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(1));
    config.dwCommonButtons = TDCBF_CANCEL_BUTTON;
    config.pszWindowTitle = detached ? uiText(L"关闭失效窗口 · LP-LatentPilot", L"Close disconnected window · LP-LatentPilot") : uiText(L"退出应用和服务 · LP-LatentPilot", L"Quit app and service · LP-LatentPilot");
    config.pszMainInstruction = title.c_str();
    config.pszContent = body.c_str();
    config.cButtons = hidden || detached ? 1 : 2;
    config.pButtons = buttons + (hidden || detached ? 1 : 0);
    config.nDefaultButton = IDCANCEL;
    int choice = IDCANCEL;
    if (FAILED(TaskDialogIndirect(&config, &choice, nullptr, nullptr))) {
        auto question = title + L"\n\n" + body + uiText(L"\n\n确认", L"\n\n") + action + uiText(L"吗？", L"?");
        choice = MessageBoxW(config.hwndParent, question.c_str(), config.pszWindowTitle,
            MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) == IDYES ? AcceptButton : IDCANCEL;
    }
    if (phase == Phase::Native && IsWindow(window))
        act(window, choice == AcceptButton ? (detached ? Detach : Shutdown) : choice == HideButton ? Hide : Cancel, editorReady);
}

void prompt(HWND window, bool editorReady) {
    KillTimer(window, CloseTimeout);
    if (updating && (!editorReady || !queue.received || queue.active || !queue.operationId.empty() || queue.closing ||
                     queue.replaced || queue.stopped || !queue.problem.empty())) {
        reset(window);
        return;
    }
    if (!queue.problem.empty()) {
        warn(window, queue.problem.c_str());
        return;
    }
    if (!queue.received && !queue.replaced && !queue.stopped) {
        warn(window, uiText(L"暂时无法核对训练任务，窗口已保留。请检查本机服务后再试，或最小化到任务栏。", L"Could not verify training jobs. This window will stay open. Check the service and try again, or minimize to the taskbar."));
        return;
    }
    if (queue.received && ((!queue.active && queue.operationId.empty()) || queue.closing)) {
        finish(window, editorReady);
        return;
    }
    if (editorReady && IsWindowVisible(window) && !IsIconic(window)) {
        std::wstring status = queue.replaced ? L"changed" : queue.stopped ? L"offline" :
            !queue.operationId.empty() ? L"operation" :
            queue.paused ? L"paused" : L"active";
        const auto& detail = queue.operationId.empty() ? queue.names : queue.operationName;
        auto message = L"confirm-exit:" + std::to_wstring(serial) + L":" +
            std::to_wstring(queue.active) + L":" + std::to_wstring(queue.queued) + L":" + status + L":" + detail;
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

void readQueue(HWND window) {
    // Re-read after every deferred edit. An in-flight submission may have
    // admitted a new job. Never carry consent over to a different queue.
    queue = {};
    phase = Phase::Reading;
    SetTimer(window, CloseTimeout, 6500, nullptr);
    if (!summary::request(window, target, true))
        warn(window, uiText(L"暂时无法核对任务，请稍后再试。", L"Cannot check the job list right now. Try again shortly."));
}
}

bool pending() { return phase != Phase::Idle; }
bool stopping() { return phase == Phase::Stopping; }

void begin(HWND window, const Launch& launch, bool forUpdate, bool askEditor) {
    if (pending()) return;
    updating = forUpdate;
    if (++serial == 0) ++serial;
    target = launch;
    if (askEditor && !updating && editor::post((L"check-exit:" + std::to_wstring(serial)).c_str())) {
        phase = Phase::Checking;
        // Older canvases do not understand this early handshake. They
        // still receive the normal save-exit request before shutdown.
        SetTimer(window, CloseTimeout, 900, nullptr);
        return;
    }
    readQueue(window);
}

void checked(HWND window, bool editorReady) {
    if (stopping()) {
        Sample result;
        if (!summary::take(result, true)) return;
        if (result.stopped) {
            if (updating && !updates::restart(target)) {
                warn(window, uiText(L"无法启动更新程序。请重新打开 LP-LatentPilot 后重试。", L"Could not start the updater. Reopen LP-LatentPilot and try again."));
                return;
            }
            DestroyWindow(window);
        }
        else if (result.replaced) warn(window, uiText(L"原服务已更换。当前窗口已保留，新的服务不受影响。", L"The original service has changed. This window will stay open. The new service is unaffected."));
        else if (!result.problem.empty()) warn(window, result.problem.c_str());
        else warn(window, uiText(L"未能确认本机服务已退出。窗口已保留，请查看任务状态后再试。", L"Could not confirm shutdown. This window will stay open. Check the job status and try again."));
        return;
    }
    if (phase != Phase::Reading || !summary::take(queue, true)) return;
    prompt(window, editorReady);
}

void handleReply(HWND window, std::wstring_view message) {
    auto cut = message.find(L':');
    if (cut == message.npos) return;
    auto key = message.substr(cut + 1), verb = message.substr(0, cut);
    if (key.empty() || key.size() > 10 || key.find_first_not_of(L"0123456789") != key.npos) return;
    auto choice = verb == L"close-shown" ? Shown : verb == L"close-cancel" ? Cancel :
                  verb == L"close-tray" ? Hide : verb == L"close-shutdown" ? Shutdown :
                  verb == L"close-detach" ? Detach : verb == L"close-ready" ? Saved :
                  verb == L"close-unsaved" ? Unsaved : verb == L"close-blocked" ? Blocked :
                  verb == L"close-check" ? Check : verb == L"close-wait" ? WaitForEditor : 0;
    const auto id = _wcstoui64(key.data(), nullptr, 10);
    if (choice && id && id <= UINT_MAX && key.front() != L'0')
        PostMessageW(window, CloseChoice, static_cast<WPARAM>(id), choice);
}

void cancelPrompt(HWND window) {
    if (phase == Phase::Checking || phase == Phase::Waiting || phase == Phase::Reading ||
        phase == Phase::Sent || phase == Phase::Visible) {
        reset(window);
    }
}

namespace {
void saved(HWND window, bool success) {
    if (phase != Phase::Saving) return;
    KillTimer(window, CloseTimeout);
    if (success) {
        stop(window);
        return;
    }
    if (updating) {
        reset(window);
        return;
    }
    phase = Phase::Unsaved;
    if (IsIconic(window)) ShowWindow(window, SW_RESTORE);
    const wchar_t* question = queue.received ?
        uiText(L"尚未确认草稿已保存。仍要丢弃未保存的编辑、停止本机服务并退出吗？", L"Your draft may be unsaved. Discard unsaved edits, stop the local service and exit?") :
        uiText(L"尚未确认草稿已保存。仍要丢弃未保存的编辑并关闭失效窗口吗？", L"Your draft may be unsaved. Discard unsaved edits and close the disconnected window?");
    if (MessageBoxW(window, question, L"LP-LatentPilot",
                    MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) == IDYES) {
        stop(window);
    } else reset(window);
}
}

void answer(HWND window, WPARAM id, LPARAM choice, bool editorReady) {
    if (id != serial) return;
    if (choice == WaitForEditor && !updating &&
        (phase == Phase::Checking || phase == Phase::Reading || phase == Phase::Saving)) {
        summary::discard(true);
        phase = Phase::Waiting;
        SetTimer(window, CloseTimeout, 90000, nullptr);
    } else if (choice == Check && (phase == Phase::Checking || phase == Phase::Waiting)) {
        readQueue(window);
    } else if (choice == Cancel && (phase == Phase::Waiting || phase == Phase::Checking)) {
        reset(window);
    } else if (phase == Phase::Saving) {
        if (choice == Blocked) {
            reset(window);
            if (IsIconic(window)) ShowWindow(window, SW_RESTORE);
        } else if (choice == Saved || choice == Unsaved) {
            saved(window, choice == Saved);
        }
    } else if (choice == Shown && phase == Phase::Sent) {
        phase = Phase::Visible;
        KillTimer(window, CloseTimeout);
    } else if (phase == Phase::Visible &&
               (choice == Cancel || choice == Hide || choice == Shutdown || choice == Detach)) {
        act(window, choice, editorReady);
    }
}

void timeout(HWND window, bool editorReady) {
    if (phase == Phase::Checking) {
        readQueue(window);
    } else if (phase == Phase::Waiting) {
        warn(window, uiText(L"当前操作未能及时完成，已取消退出。请核对保存或提交结果。", L"The operation timed out. Exit canceled. Check whether the save or submission succeeded."));
    } else if (phase == Phase::Reading) {
        summary::discard(true);
        prompt(window, editorReady);
    } else if (phase == Phase::Sent) {
        dismiss(window);
        nativePrompt(window, editorReady);
    } else if (phase == Phase::Saving) saved(window, false);
}
}
