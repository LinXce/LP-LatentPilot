#pragma once
#include "desktop.hpp"
#include <winhttp.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Data.Json.h>

namespace localApi {
    struct Conflict {};
    winrt::Windows::Data::Json::JsonObject exchangeJson(HINTERNET host, const wchar_t* path,
        const wchar_t* headers, std::string body = {}, size_t maxBytes = 65536);
    void loadTasks(HINTERNET host, const std::wstring& headers, Sample& sample);
    bool released(const Launch& launch);
    Sample shutdown(HINTERNET host, const Launch& launch, const std::wstring& headers,
                    const Sample& confirmed, bool closing);
}
