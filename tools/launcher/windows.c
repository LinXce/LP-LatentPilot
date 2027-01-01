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
        MessageBoxW(NULL, text, L"LP Training Suite", MB_OK | (code ? MB_ICONERROR : MB_ICONINFORMATION));
    }
    return code;
}

extern int run_desktop(const wchar_t *description, int show);

static int start(const wchar_t *args, int show) {
    DWORD length = GetModuleFileNameW(NULL, root, COUNT(root));
    if (!length || length >= COUNT(root)) return report(L"无法定位启动器目录。", 1, FALSE);
    wchar_t *slash = wcsrchr(root, L'\\');
    if (!slash) return report(L"无法定位启动器目录。", 1, FALSE);
    *slash = 0;
    if (_snwprintf_s(python, COUNT(python), _TRUNCATE,
            L"%ls\\LP-Trainer\\.venv\\Scripts\\python.exe", root) < 0 ||
        GetFileAttributesW(python) == INVALID_FILE_ATTRIBUTES) {
        return report(L"找不到 LP-Trainer\\.venv\\Scripts\\python.exe。\n"
                      L"请将启动器放在 LP-Canvas 和 LP-Trainer 的上一级，并按 README.md 安装引擎环境。", 1, FALSE);
    }
    if (_snwprintf_s(command, COUNT(command), _TRUNCATE,
            L"\"%ls\" -I -B -X utf8 -m lp_service.launcher \"%ls\\LP-Canvas\\dist\" --desktop %ls", python, root, args) < 0)
        return report(L"启动路径或参数过长。", 1, FALSE);

    SECURITY_ATTRIBUTES inherit = {sizeof(inherit), NULL, TRUE};
    HANDLE readEnd = NULL, writeEnd = NULL;
    if (!CreatePipe(&readEnd, &writeEnd, &inherit, 0) ||
        !SetHandleInformation(readEnd, HANDLE_FLAG_INHERIT, 0))
        return report(L"无法建立启动通信管道。", 1, FALSE);
    HANDLE input = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &inherit, OPEN_EXISTING, 0, NULL);
    STARTUPINFOW si = {sizeof(si)};
    PROCESS_INFORMATION pi = {0};
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdInput = input;
    si.hStdOutput = si.hStdError = writeEnd;
    BOOL created = input != INVALID_HANDLE_VALUE &&
        CreateProcessW(python, command, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, root, &si, &pi);
    if (input != INVALID_HANDLE_VALUE) CloseHandle(input);
    CloseHandle(writeEnd);
    if (!created) {
        CloseHandle(readEnd);
        return report(L"无法启动本机 Python，请检查 LP-Trainer 环境。", 1, FALSE);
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
    if (code && (!message[0] || wcsstr(message, L"No module named lp_service") ||
                 wcsstr(message, L"No module named 'lp_service")))
        return report(L"引擎未安装或版本不匹配，请按 README.md 检查 LP-Trainer 和本地服务依赖。", 1, FALSE);
    if (!code && message[0] == L'{') return run_desktop(message, show);
    return report(message, (int)code, wcsstr(args, L"--help") != NULL || wcscmp(args, L"-h") == 0);
}

int WINAPI wWinMain(HINSTANCE app, HINSTANCE previous, PWSTR args, int show) {
    (void)app;
    (void)previous;
    return start(args, show);
}
