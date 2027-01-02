// Only the local WebView can request these fixed actions. The file dialog belongs
// to the native window; no executable path, URL or shell text comes from the page.
#include "desktop.hpp"
#include <commdlg.h>
#include <deque>
#include <mutex>
#include <thread>

namespace updates {
using std::wstring;
using std::wstring_view;
namespace {
struct Event { wstring json; bool final, verified; };
struct Channel { std::mutex lock; std::deque<Event> events; };
// A status/download worker may finish while Windows is tearing down the UI.
Channel& channel() {
    static Channel* queue = new Channel;
    return *queue;
}
bool active = false;
wstring token;
constexpr wchar_t Failed[] = LR"({"state":"error","message":"无法运行更新检查，请确认安装组件完整。"})";

void post(wstring_view json) {
    editor::post((L"update-reply:" + wstring(json)).c_str());
}

void enqueue(HWND window, Event event) {
    auto& queue = channel();
    std::lock_guard guard(queue.lock);
    queue.events.push_back(std::move(event));
    PostMessageW(window, UpdateResult, 0, 0);
}

struct Handle {
    HANDLE value = nullptr;
    ~Handle() { if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value); }
    void close() { if (value) CloseHandle(value); value = nullptr; }
};

bool launchWorker(const wstring& args, HANDLE output, Handle& child) {
    wstring root(32768, L'\0');
    const auto length = GetModuleFileNameW(nullptr, root.data(), static_cast<DWORD>(root.size()));
    if (!length || length == root.size()) return false;
    root.resize(length);
    root.resize(root.find_last_of(L'\\'));
    auto python = root + L"\\local\\installer\\python\\python.exe";
    if (GetFileAttributesW(python.c_str()) == INVALID_FILE_ATTRIBUTES)
        python = root + L"\\LP-Trainer\\.venv\\Scripts\\python.exe";
    auto cmd = L"\"" + python + L"\" -I -B -X utf8 \"" + root + L"\\tools\\app_update.py\" " + args;
    STARTUPINFOW si{sizeof(si)};
    PROCESS_INFORMATION proc{};
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    Handle input{CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             &sa, OPEN_EXISTING, 0, nullptr)};
    if (input.value == INVALID_HANDLE_VALUE) return false;
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdInput = input.value;
    si.hStdError = input.value;
    si.hStdOutput = output ? output : input.value;
    if (!CreateProcessW(python.c_str(), cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                        nullptr, root.c_str(), &si, &proc)) return false;
    CloseHandle(proc.hThread);
    child.value = proc.hProcess;
    return true;
}

void worker(HWND window, wstring args, bool verify) {
    try {
        SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
        Handle reader, writer, process;
        if (!CreatePipe(&reader.value, &writer.value, &sa, 0)
            || !SetHandleInformation(reader.value, HANDLE_FLAG_INHERIT, 0)
            || !launchWorker(args, writer.value, process)) {
            enqueue(window, {Failed, true, false});
            return;
        }
        writer.close();
        std::string bytes;
        char piece[4096];
        DWORD count = 0;
        wstring result;
        while (ReadFile(reader.value, piece, sizeof(piece), &count, nullptr) && count) {
            bytes.append(piece, count);
            if (bytes.size() > 65536) break;
            for (;;) {
                auto end = bytes.find('\n');
                if (end == std::string::npos) break;
                wstring line(end + 1, L'\0');
                int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, bytes.data(), static_cast<int>(end),
                                            line.data(), static_cast<int>(line.size()));
                bytes.erase(0, end + 1);
                if (n <= 0) continue;
                line.resize(static_cast<size_t>(n));
                if (line.starts_with(L"{\"state\":\"progress\"")) enqueue(window, {std::move(line), false, false});
                else result = std::move(line);
            }
        }
        reader.close();
        DWORD exit = 1;
        WaitForSingleObject(process.value, 5000);
        GetExitCodeProcess(process.value, &exit);
        bool verified = verify && exit == 0 && result.starts_with(L"{\"state\":\"verified\"");
        if (result.empty() || (exit != 0 && !result.starts_with(L"{\"state\":\"error\""))) result = Failed;
        enqueue(window, {std::move(result), true, verified});
    } catch (...) { enqueue(window, {Failed, true, false}); }
}
}

void request(HWND window, wstring_view message) {
    if (active || windowClose::pending()) return;
    wstring args;
    token.clear();
    if (message == L"update-status") args = L"status";
    else if (message == L"update-github") args = L"github";
    else if (message == L"update-local") {
        wstring file(32768, L'\0');
        OPENFILENAMEW dialog{sizeof(dialog)};
        dialog.hwndOwner = window;
        dialog.lpstrTitle = uiText(L"选择可信的 LP-LatentPilot 程序更新包", L"Select a trusted LP-LatentPilot update");
        dialog.lpstrFilter = uiText(L"LP-LatentPilot 程序更新包\0*.zip\0\0", L"LP-LatentPilot update\0*.zip\0\0");
        dialog.lpstrFile = file.data();
        dialog.nMaxFile = static_cast<DWORD>(file.size());
        dialog.Flags = OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_HIDEREADONLY;
        active = true;
        BOOL picked = GetOpenFileNameW(&dialog);
        active = false;
        if (!picked) { post(LR"({"state":"cancelled"})"); return; }
        file.resize(wcslen(file.c_str()));
        if (file.find(L'"') != wstring::npos || file.starts_with(L"\\\\")) { post(Failed); return; }
        args = L"local --file \"" + file + L"\"";
    } else {
        const auto colon = message.find(L':');
        if (colon == message.npos) return;
        const auto action = message.substr(0, colon), hash = message.substr(colon + 1);
        if ((action != L"update-stage" && action != L"update-restart" && action != L"update-download") || hash.size() != 64
            || hash.find_first_not_of(L"0123456789abcdef") != hash.npos) return;
        const bool verify = action == L"update-restart";
        if (verify) token = hash;
        args = wstring(verify ? L"verify --token " : action == L"update-download"
                       ? L"download --token " : L"stage --token ") + wstring(hash);
    }
    active = true;
    try { std::thread(worker, window, args, !token.empty()).detach(); }
    catch (...) { active = false; post(Failed); }
}

void deliver(HWND window, const Launch& launch, bool ready) {
    auto& queue = channel();
    Event event;
    {
        std::lock_guard guard(queue.lock);
        if (queue.events.empty()) return;
        event = std::move(queue.events.front());
        queue.events.pop_front();
    }
    if (event.final) active = false;
    if (event.verified) {
        if (!ready || windowClose::pending() || IsIconic(window)) { cancel(); return; }
        windowClose::begin(window, launch, true);
    } else post(event.json);
}

void cancel() {
    token.clear();
    post(LR"({"state":"error","message":"更新已暂停。请确认队列已清空、草稿已保存，再重试。"})");
}

bool restart(const Launch& launch) {
    if (token.empty()) return false;
    Handle child;
    auto args = L"apply --token " + token + L" --parent " + std::to_wstring(GetCurrentProcessId())
        + L" --profile \"" + launch.profile + L"\" --port " + std::to_wstring(launch.port);
    args += uiText(L" --lang zh-CN", L" --lang en");
    if (launch.gpuUI) args += L" --gpu-ui";
    if (launch.noPicker) args += L" --no-picker";
    return launchWorker(args, nullptr, child);
}
}
