// The desktop owns the decision to exit. The service owns job admission,
// checkpointing and the final atomic comparison against the confirmed IDs.
#include "localApi.hpp"
#include <winrt/Windows.Foundation.Collections.h>
#include <set>
#include <stdexcept>

namespace localApi {
using std::wstring;
namespace {
constexpr wchar_t Counts[] = L"/api/v1/monitor?counts=true";
constexpr wchar_t Session[] = L"/api/v1/session";
constexpr wchar_t Canvas[] = L"X-LP-Canvas: 1";

wstring shortName(wstring name) {
    for (auto& c : name)
        if (c < 32 || c == 0x2028 || c == 0x2029) c = L' ';
    if (name.size() > 42) {
        name.resize(42);
        if (IS_HIGH_SURROGATE(name.back())) name.pop_back();
        name += L"…";
    }
    return name;
}

std::string requestBody(const Sample& confirmed) {
    if (!confirmed.received || confirmed.ids.size() != confirmed.active) throw Conflict{};
    std::string body = R"({"confirm":true,"ids":[)";
    for (const auto& id : confirmed.ids) {
        if (id.size() != 32 || id.find_first_not_of(L"0123456789abcdef") != wstring::npos)
            throw Conflict{};
        if (body.back() != '[') body += ',';
        body += '"' + winrt::to_string(id) + '"';
    }
    body += "],\"queued\":" + std::to_string(confirmed.queued);
    if (!confirmed.operationId.empty()) {
        const auto& key = confirmed.operationId;
        if (confirmed.active || key.size() != 32 || key.find_first_not_of(L"0123456789abcdef") != wstring::npos)
            throw Conflict{};
        body += ",\"operation_id\":\"" + winrt::to_string(key) + "\"";
    }
    return body + "}";
}
}

// Only load the names and identities when a user actually requests an exit.
// A changed page must never silently extend what the user is approving.
void loadTasks(HINTERNET host, const wstring& headers, Sample& sample) {
    std::set<wstring> unique;
    unsigned queued = 0;
    wstring executing, waiting;
    while (sample.ids.size() < sample.active) {
        auto path = L"/api/v1/runs?active=true&limit=100&offset=" + std::to_wstring(sample.ids.size());
        auto page = exchangeJson(host, path.c_str(), headers.c_str(), {}, 2 * 1024 * 1024);
        auto rows = page.GetNamedArray(L"runs");
        if (page.GetNamedNumber(L"active") != sample.active || page.GetNamedNumber(L"total") != sample.active ||
            page.GetNamedBoolean(L"paused") != sample.paused || !rows.Size()) throw Conflict{};
        for (const auto& value : rows) {
            auto job = value.GetObject();
            wstring id(job.GetNamedString(L"id"));
            if (!unique.insert(id).second || sample.ids.size() >= sample.active) throw Conflict{};
            sample.ids.push_back(id);
            if (job.GetNamedString(L"status") == L"queued") {
                if (++queued <= 2) {
                    if (!waiting.empty()) waiting += L"、";
                    waiting += shortName(wstring(job.GetNamedString(L"name")));
                }
            } else if (executing.empty()) {
                executing = shortName(wstring(job.GetNamedString(L"name")));
            }
        }
    }
    if (queued != sample.queued) throw Conflict{};
    if (!executing.empty()) sample.names = uiText(L"执行中  ", L"Running  ·  ") + executing;
    if (!waiting.empty()) {
        if (!sample.names.empty()) sample.names += L"  ·  ";
        sample.names += uiText(L"排队  ", L"Queued  ·  ") + waiting;
        if (queued > 2) sample.names += uiText(L" 等 ", L"  ·  Total ") + std::to_wstring(queued) + uiText(L" 项", L"");
    }
}

// lp_service holds byte 0 of service.lock exclusively for the whole lifetime
// of the local server. A 202, an HTTP timeout or a stale descriptor alone is
// insufficient. Probe the existing byte range without writing the file.
bool released(const Launch& launch) {
    auto folder = launch.profile.substr(0, launch.profile.find_last_of(L"\\/"));
    auto path = folder + L"\\service.lock";
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return GetLastError() == ERROR_FILE_NOT_FOUND;
    OVERLAPPED offset{};
    bool free = LockFileEx(file, LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &offset) != FALSE;
    if (free) UnlockFileEx(file, 0, 1, 0, &offset);
    CloseHandle(file);
    return free;
}

Sample shutdown(HINTERNET host, const Launch& launch, const wstring& headers,
                const Sample& confirmed, bool closing) {
    if (!closing) {
        // Catch a queued job starting during the dialog, even if IDs are unchanged.
        auto current = exchangeJson(host, Counts, headers.c_str());
        if (current.HasKey(L"operation") &&
            wstring(current.GetNamedObject(L"operation").GetNamedString(L"id")) != confirmed.operationId)
            throw Conflict{};
        if (confirmed.closing || current.GetNamedNumber(L"active") != confirmed.active ||
            current.GetNamedNumber(L"queued") != confirmed.queued ||
            (confirmed.active && current.GetNamedBoolean(L"paused") != confirmed.paused)) throw Conflict{};
        auto json = headers + L"\r\nContent-Type: application/json";
        auto accepted = exchangeJson(host, L"/api/v1/service/shutdown", json.c_str(), requestBody(confirmed));
        if (accepted.GetNamedString(L"status") != L"closing") throw std::runtime_error("Shutdown not accepted");
    }
    Sample result;
    auto deadline = GetTickCount64() + 300000;
    unsigned attempt = 0;
    do {
        if (released(launch)) {
            result.stopped = true;
            return result;
        }
        if (++attempt % 10 == 0) {
            // A new server may already hold the lock. Never send it a write.
            try {
                auto session = exchangeJson(host, Session, Canvas);
                if (session.GetNamedString(L"instance") != launch.instance) {
                    result.replaced = true;
                    return result;
                }
            } catch (...) {}
        }
        Sleep(attempt < 10 ? 100 : 500);
    } while (GetTickCount64() < deadline);
    result.problem = uiText(L"服务仍在收尾，可能正在保存训练进度。没有强制结束进程，请稍后重试。", L"The service may still be saving your progress. It is still running. Try again shortly.");
    return result;
}
}
