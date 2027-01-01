// The short-lived Python bootstrap hands the UI a validated local endpoint.
// The service and its workers always outlive the UI independently.
#define UNICODE
#define _UNICODE
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>
#include <stdio.h>

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))
static wchar_t root[32768], python[32768], command[32768];
static char output[16384];
static wchar_t message[16384];

// No verified profile is available before the bootstrap succeeds.
static int report(const wchar_t *text, int code, BOOL help) {
    HANDLE target = GetStdHandle(code ? STD_ERROR_HANDLE : STD_OUTPUT_HANDLE);
    DWORD type = GetFileType(target);
    // A caller capturing output also receives failures without a blocking dialog.
    if (type == FILE_TYPE_PIPE || type == FILE_TYPE_DISK) {
        char buf[32768];
        int size = WideCharToMultiByte(CP_UTF8, 0, text, -1, buf, sizeof(buf), NULL, NULL);
        DWORD sent;
        if (size > 1) WriteFile(target, buf, (DWORD)size - 1, &sent, NULL);
    } else if (code || help) {
        MessageBoxW(NULL, text, L"LP-LatentPilot", MB_OK | (code ? MB_ICONERROR : MB_ICONINFORMATION));
    }
    return code;
}

extern int run_desktop(const wchar_t *description, int show);

// Resolve every entry point relative to this executable. No PATH fallback.
static BOOL present(const wchar_t *relative) {
    if (_snwprintf_s(command, COUNT(command), _TRUNCATE, L"%ls\\%ls", root, relative) < 0) return FALSE;
    DWORD attrs = GetFileAttributesW(command);
    return attrs != INVALID_FILE_ATTRIBUTES && !(attrs & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT));
}

static int start(const wchar_t *args, int show) {
    DWORD length = GetModuleFileNameW(NULL, root, COUNT(root));
    if (!length || length >= COUNT(root)) return report(L"无法定位启动器目录。\n"
                      L"Cannot locate the launcher directory.", 1, FALSE);
    wchar_t *slash = wcsrchr(root, L'\\');
    if (!slash) return report(L"无法定位启动器目录。\n"
                      L"Cannot locate the launcher directory.", 1, FALSE);
    *slash = 0;
    const wchar_t *dev = L"LP-Trainer\\.venv\\Scripts\\python.exe";
    const wchar_t *boot = L"local\\installer\\python\\python.exe";
    if (present(L"local\\update-pending.json")) {
        if (!present(boot) || !present(L"tools\\app_update.py"))
            return report(L"上次更新被中断。请使用轻量安装器选择原目录并恢复。\n"
                      L"The last update was interrupted. Open the installer and select the original directory to restore it.", 1, FALSE);
        if (_snwprintf_s(python, COUNT(python), _TRUNCATE, L"%ls\\%ls", root, boot) < 0 ||
            _snwprintf_s(command, COUNT(command), _TRUNCATE,
                L"\"%ls\" -I -B -X utf8 \"%ls\\tools\\app_update.py\" recover --parent %lu",
                python, root, GetCurrentProcessId()) < 0)
            return report(L"启动路径过长。\n"
                      L"The startup path is too long.", 1, FALSE);
        STARTUPINFOW info = {sizeof(info)};
        PROCESS_INFORMATION child = {0};
        if (!CreateProcessW(python, command, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, root, &info, &child))
            return report(L"请使用轻量安装器选择原目录并恢复。\n"
                      L"Open the installer and select the original directory to restore it.", 1, FALSE);
        CloseHandle(child.hProcess);
        CloseHandle(child.hThread);
        return 0;
    }
    const wchar_t *interpreter = present(L"local\\runtime\\lp-runtime.json")
        ? L"local\\runtime\\python.exe" : dev;
    BOOL ready = present(interpreter);
    BOOL check = wcscmp(args, L"--diagnose") == 0;
    BOOL wizard = wcscmp(args, L"--setup") == 0 ||
        (!*args && (!ready || present(L"local\\setup-pending") || (GetAsyncKeyState(VK_SHIFT) & 0x8000)));
    if (wizard || check) {
        if (present(boot)) interpreter = boot;
        else if (present(dev)) interpreter = dev;
        if (!present(L"tools\\setup.py") || !present(interpreter)) {
            return report(L"找不到项目安装组件或 python.exe。请完整解压 LP-LatentPilot，"
                          L"源码环境请使用 Python 3.12 运行 tools\\setup.py。\n"
                      L"Setup components or python.exe are missing. Extract the full suite. For a source checkout, run tools\\setup.py with Python 3.12.", 1, FALSE);
        }
    } else if (!ready) {
        return report(L"未找到 LP-Trainer 的 python.exe。请双击完整套件的启动器进行安装，"
                      L"或按住 Shift 双击打开修复向导。\n"
                      L"LP-Trainer Python is missing. Launch the full suite to install it, or hold Shift and double-click the launcher to repair it.", 1, FALSE);
    }
    if (_snwprintf_s(python, COUNT(python), _TRUNCATE, L"%ls\\%ls", root, interpreter) < 0)
        return report(L"启动目录过长。\n"
                      L"The startup directory path is too long.", 1, FALSE);
    int lengthCmd = (wizard || check)
        ? _snwprintf_s(command, COUNT(command), _TRUNCATE,
            L"\"%ls\" -I -B -X utf8 \"%ls\\tools\\setup.py\" %ls", python, root, check ? L"--check" : L"")
        : _snwprintf_s(command, COUNT(command), _TRUNCATE,
            L"\"%ls\" -I -B -X utf8 -m lp_service.launcher \"%ls\\LP-Canvas\\dist\" --desktop %ls", python, root, args);
    if (lengthCmd < 0)
        return report(L"启动路径或参数过长。\n"
                      L"The startup path or command line is too long.", 1, FALSE);

    SECURITY_ATTRIBUTES inherit = {sizeof(inherit), NULL, TRUE};
    HANDLE readEnd = NULL, writeEnd = NULL;
    if (!CreatePipe(&readEnd, &writeEnd, &inherit, 0) ||
        !SetHandleInformation(readEnd, HANDLE_FLAG_INHERIT, 0))
        return report(L"无法建立启动通信管道。\n"
                      L"Cannot open the startup communication pipe.", 1, FALSE);
    HANDLE input = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &inherit, OPEN_EXISTING, 0, NULL);
    STARTUPINFOW si = {sizeof(si)};
    PROCESS_INFORMATION pi = {0};
    si.dwFlags = STARTF_USESTDHANDLES | (wizard ? 0 : STARTF_USESHOWWINDOW);
    si.wShowWindow = SW_HIDE;
    si.hStdInput = input;
    si.hStdOutput = si.hStdError = writeEnd;
    BOOL created = input != INVALID_HANDLE_VALUE &&
        CreateProcessW(python, command, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, root, &si, &pi);
    if (input != INVALID_HANDLE_VALUE) CloseHandle(input);
    CloseHandle(writeEnd);
    if (!created) {
        CloseHandle(readEnd);
        return report(L"无法启动本机 Python，请检查 LP-Trainer 环境。\n"
                      L"Cannot start Python. Check the LP-Trainer environment.", 1, FALSE);
    }
    CloseHandle(pi.hThread);
    DWORD used = 0, received = 0;
    char block[1024];
    while (ReadFile(readEnd, block, sizeof(block), &received, NULL) && received) {
        DWORD available = (DWORD)sizeof(output) - used - 1;
        DWORD take = received < available ? received : available;
        memcpy(output + used, block, take);
        used += take;
    }
    CloseHandle(readEnd);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    MultiByteToWideChar(CP_UTF8, 0, output, -1, message, COUNT(message));
    if (wizard || check) return report(message, (int)code, check);
    if (code && (!message[0] || wcsstr(message, L"No module named lp_service") ||
                 wcsstr(message, L"No module named 'lp_service")))
        return report(L"LP-Trainer 未安装或依赖异常，请按住 Shift 双击启动器检查和修复环境。\n"
                      L"LP-Trainer or a dependency is missing. Hold Shift and double-click the launcher to check and repair it.", 1, FALSE);
    if (!code && message[0] == L'{') return run_desktop(message, show);
    return report(message, (int)code, wcsstr(args, L"--help") != NULL || wcscmp(args, L"-h") == 0);
}

int WINAPI wWinMain(HINSTANCE app, HINSTANCE previous, PWSTR args, int show) {
    (void)app;
    (void)previous;
    return start(args, show);
}
