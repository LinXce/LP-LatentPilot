// Tray refreshes read only the small monitor projection. Explicit desktop close
// requests use a separate worker and a verified, task-bound shutdown request.
#include "localApi.hpp"
#include <roapi.h>
#include <shlwapi.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <stdexcept>

using namespace winrt::Windows::Data::Json;
using std::wstring;

Launch decode(const wchar_t* description) {
    auto data = JsonObject::Parse(description);
    double port = data.GetNamedNumber(L"port");
    wstring id(data.GetNamedString(L"instance")), profile(data.GetNamedString(L"profile"));
    if (data.GetNamedNumber(L"desktop") != 1 || port < 1 || port > 65535 || trunc(port) != port ||
        id.size() != 48 || id.find_first_not_of(L"0123456789abcdef") != wstring::npos ||
        profile.empty() || PathIsRelativeW(profile.c_str()))
        throw std::invalid_argument("Invalid desktop handoff");
    auto number = static_cast<unsigned short>(port);
    return {number, L"http://127.0.0.1:" + std::to_wstring(number) + L"/", id, profile,
            data.GetNamedBoolean(L"monitor"), data.GetNamedBoolean(L"gpu_ui"), data.GetNamedBoolean(L"no_picker", false),
            data.GetNamedBoolean(L"english", false)};
}

namespace {
using Http = std::unique_ptr<void, decltype(&WinHttpCloseHandle)>;
void require(bool ok) {
    if (!ok) throw std::runtime_error("Local service unavailable");
}

}

JsonObject localApi::exchangeJson(HINTERNET host, const wchar_t* path, const wchar_t* headers,
                                  std::string body, size_t maxBytes) {
    const bool post = !body.empty();
    require(body.size() <= 2 * 1024 * 1024);
    const auto length = static_cast<DWORD>(body.size());
    Http request(WinHttpOpenRequest(host, post ? L"POST" : L"GET", path, nullptr, nullptr, nullptr,
                                    WINHTTP_FLAG_REFRESH), WinHttpCloseHandle);
    DWORD block = WINHTTP_DISABLE_REDIRECTS | WINHTTP_DISABLE_COOKIES | WINHTTP_DISABLE_AUTHENTICATION;
    require(request && WinHttpSetOption(request.get(), WINHTTP_OPTION_DISABLE_FEATURE, &block, sizeof(block)) &&
        WinHttpSendRequest(request.get(), headers, static_cast<DWORD>(-1), post ? body.data() : nullptr, length, length, 0) &&
        WinHttpReceiveResponse(request.get(), nullptr));
    DWORD status = 0, size = sizeof(status);
    require(WinHttpQueryHeaders(request.get(), WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                nullptr, &status, &size, nullptr) != FALSE);
    if (post && status == 409) throw Conflict{};
    require(status == (post ? 202u : 200u));
    std::string bytes;
    DWORD count;
    char blockData[4096];
    do {
        require(WinHttpReadData(request.get(), blockData, sizeof(blockData), &count) != FALSE);
        require(bytes.size() + count <= maxBytes);
        bytes.append(blockData, count);
    } while (count);
    return JsonObject::Parse(winrt::to_hstring(bytes));
}

namespace {
using localApi::exchangeJson;
JsonObject child(const JsonObject& data, const wchar_t* key) {
    auto value = data.GetNamedValue(key, nullptr);
    if (!value || value.ValueType() != JsonValueType::Object) return nullptr;
    return value.GetObject();
}

wstring integer(double number) {
    return std::to_wstring(static_cast<long long>(std::clamp(number, 0., 9e15)));
}

wstring amount(const JsonObject& data, const wchar_t* key) {
    double number = data ? data.GetNamedNumber(key, -1) : -1;
    return number < 0 ? L"—" : integer(number);
}

wstring format(double n, const wchar_t* pattern) {
    wchar_t buffer[80] = {};
    _snwprintf_s(buffer, _TRUNCATE, pattern, n);
    return buffer;
}

wstring duration(double seconds) {
    if (seconds < 0) return L"—";
    long long total = static_cast<long long>(std::min(9e15, round(seconds)));
    auto hours = total / 3600, minutes = (total / 60) % 60;
    return (hours ? std::to_wstring(hours) + uiText(L"时 ", L"h ") : L"") +
           (hours || minutes ? std::to_wstring(minutes) + uiText(L"分 ", L"m ") : L"") +
           std::to_wstring(total % 60) + uiText(L"秒", L"s");
}

wstring stageName(const JsonObject& run, const wstring& status) {
    const auto stage = run.GetNamedString(L"stage", L"");
    if (status == L"queued") return uiText(L"排队中", L"Queued");
    if (status == L"starting") return uiText(L"启动中", L"Starting");
    if (status == L"stopping") return uiText(L"正在停止", L"Stopping");
    if (status == L"verifying") return uiText(L"核验产物", L"Verifying outputs");
    if (status == L"succeeded") return uiText(L"已完成", L"Completed");
    if (status == L"failed") return uiText(L"运行失败", L"Failed");
    if (status == L"canceled") return uiText(L"已取消", L"Canceled");
    if (status == L"stopped") return uiText(L"已停止", L"Stopped");
    if (status == L"interrupted") return uiText(L"已中断", L"Interrupted");
    auto a = child(run, L"activity");
    wstring cache;
    if (stage == L"cache-latents") cache = uiText(L"图像缓存", L"Caching images");
    if (stage == L"cache-text") cache = uiText(L"文本缓存", L"Caching text");
    if (a) {
        auto event = a.GetNamedString(L"event", L"");
        if (event == L"training_paused") return uiText(L"训练已暂停", L"Training paused");
        auto fraction = amount(a, L"completed") + L" / " + amount(a, L"total");
        if (event == L"calibrating") return uiText(L"通道校准 ", L"Calibrating channels ") + fraction;
        if (event == L"initializing") return uiText(L"SVD 初始化 ", L"Initializing SVD ") + fraction;
        if (event == L"validating") return uiText(L"第 ", L"Step ") + amount(a, L"step") + uiText(L" 步验证 ", L" · Validating ") + fraction;
        if (event == L"saving") return uiText(L"正在保存第 ", L"Saving step ") + amount(a, L"step") + uiText(L" 步", L"");
        if (event == L"sample_progress")
            return uiText(L"采样 ", L"Sampling ") + amount(a, L"iteration") + L" / " + amount(a, L"iterations");
        if (event == L"download") return uiText(L"补齐模型", L"Downloading missing model files");
        if (!cache.empty() && event == L"cache")
            return cache + L" " + amount(a, L"items") + L" / " + amount(a, L"total");
    }
    if (!cache.empty()) return cache;
    if (stage == L"prepare") return uiText(L"准备模型与数据", L"Preparing model and data");
    if (stage == L"verify") return uiText(L"核验产物", L"Verifying outputs");
    return stage == L"train" ? uiText(L"训练中", L"Training") : uiText(L"运行中", L"Running");
}

wstring label(const winrt::hstring& key) {
    if (key == L"moss_image_base") return L"MOSS-Image Base";
    if (key == L"moss_image_sft") return L"MOSS-Image SFT";
    if (key == L"anima") return L"Anima Base";
    if (key == L"krea2") return L"Krea 2";
    if (key == L"lora") return L"LoRA";
    if (key == L"lokr") return L"LoKr";
    return wstring(key);
}

Sample decodeSample(const JsonObject& body) {
    Sample sample;
    const bool paused = body.GetNamedBoolean(L"paused");
    const double queued = body.GetNamedNumber(L"queued");
    const double active = body.GetNamedNumber(L"active");
    require(queued >= 0 && queued <= active && active <= INT_MAX && trunc(queued) == queued && trunc(active) == active);
    sample.received = true;
    sample.active = static_cast<unsigned>(active);
    sample.queued = static_cast<unsigned>(queued);
    sample.paused = paused;
    sample.running = active > queued;
    sample.busy = sample.running || (queued > 0 && !paused);
    sample.closing = body.GetNamedBoolean(L"closing");
    if (auto operation = child(body, L"operation")) {
        sample.operationId = operation.GetNamedString(L"id");
        sample.operationName = operation.GetNamedString(L"name");
        require(!active && sample.operationId.size() == 32 &&
                sample.operationId.find_first_not_of(L"0123456789abcdef") == wstring::npos &&
                !sample.operationName.empty() && sample.operationName.size() <= 64);
    }
    if (englishUI.load()) {
        // Operation names are fixed service labels. Keep user job names verbatim.
        auto& name = sample.operationName;
        if (name == L"本机测速") name = L"Benchmark";
        else if (name == L"生图采样") name = L"Sampling";
        else if (name == L"创建量化副本") name = L"Model quantization";
        else if (name == L"清理编码缓存") name = L"Cache cleanup";
        else if (name == L"修复模型路径") name = L"Repair model paths";
        sample.queue = (paused ? L"Paused  ·  Queued " : L"Queued ") + integer(queued);
    } else {
        sample.queue = (paused ? L"队列已暂停  ·  排队 " : L"排队 ") + integer(queued) + L" 项";
    }
    SYSTEMTIME now;
    GetLocalTime(&now);
    wchar_t time[16] = {};
    swprintf_s(time, L"%02u:%02u:%02u", now.wHour, now.wMinute, now.wSecond);
    sample.time = time;
    auto run = child(body, L"run");
    if (!run) {
        if (!sample.operationId.empty()) {
            sample.stage = uiText(L"执行中", L"Running");
            sample.name = sample.operationName;
            sample.model = uiText(L"返回画布查看详情。", L"Return to the canvas for details.");
            return sample;
        }
        sample.idle = true;
        sample.stage = uiText(L"空闲", L"Idle");
        sample.name = uiText(L"暂无训练任务", L"No training jobs");
        sample.model = uiText(L"返回画布提交任务后，这里会自动显示进度。", L"Start a job on the canvas to see its progress here.");
        return sample;
    }
    auto plan = run.GetNamedObject(L"plan"), progress = child(run, L"progress");
    wstring status(run.GetNamedString(L"status"));
    sample.name = run.GetNamedString(L"name");
    sample.failed = status == L"failed";
    sample.stage = stageName(run, status);
    sample.showTrainingHint = sample.running && !sample.closing &&
        (status == L"running" || status == L"starting" || status == L"verifying");
    sample.model = label(run.GetNamedString(L"base_model")) + L"  /  " + label(run.GetNamedString(L"adapter"));
    double step = progress ? progress.GetNamedNumber(L"step") : run.GetNamedNumber(L"start_step", 0);
    double total = plan.GetNamedNumber(L"total_steps");
    sample.percent = total > 0 ? std::clamp(100 * step / total, 0., 100.) : 0;
    sample.percentText = format(floor(sample.percent * 10) / 10, L"%.4g%%");
    sample.step = uiText(L"", L"Step ") + integer(step) + L" / " +
                  (total > 0 ? integer(total) : L"—") + uiText(L" 步", L"");
    sample.epoch = amount(progress, L"epoch") + L" / " +
        (plan.GetNamedNumber(L"total_epochs", 0) > 0 ? amount(plan, L"total_epochs") : L"—");
    double rate = progress ? progress.GetNamedNumber(L"it_per_sec", 0) : 0;
    sample.speed = rate <= 0 ? L"—" : rate < 0.01 ? L"<0.01 it/s" : format(rate, L"%.2f it/s");
    double loss = progress ? progress.GetNamedNumber(L"loss", NAN) : NAN;
    sample.loss = std::isfinite(loss) ? format(loss, L"%.5g") : L"—";
    sample.eta = progress && (status == L"running" || status == L"verifying" || status == L"starting")
        ? duration(progress.GetNamedNumber(L"eta_seconds", -1)) : L"—";
    return sample;
}

Sample fetch(const Launch& launch, bool countsOnly, const Sample* confirmed) {
    Http client(WinHttpOpen(L"LP-LatentPilot", WINHTTP_ACCESS_TYPE_NO_PROXY, nullptr, nullptr, 0),
                WinHttpCloseHandle);
    require(client && WinHttpSetTimeouts(client.get(), 1200, 1200, 2000, 2500));
    Http host(WinHttpConnect(client.get(), L"127.0.0.1", launch.port, 0), WinHttpCloseHandle);
    require(host != nullptr);
    // A different process can take the same port. Check identity before every read.
    auto session = exchangeJson(host.get(), L"/api/v1/session", L"X-LP-Canvas: 1");
    require(session.GetNamedNumber(L"api") == 1);
    if (session.GetNamedString(L"instance") != launch.instance) {
        Sample changed;
        changed.replaced = true;
        return changed;
    }
    wstring key(session.GetNamedString(L"token"));
    require(!key.empty() && key.find_first_not_of(
        L"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_") == wstring::npos);
    auto headers = L"X-LP-Session: " + key;
    if (confirmed)
        return localApi::shutdown(host.get(), launch, headers, *confirmed, session.GetNamedBoolean(L"closing"));
    const auto path = countsOnly ? L"/api/v1/monitor?counts=true" : L"/api/v1/monitor";
    auto result = decodeSample(exchangeJson(host.get(), path, headers.c_str()));
    if (countsOnly && result.active && !result.closing)
        localApi::loadTasks(host.get(), headers, result);
    return result;
}

// Never block the window thread, even if the server is busy with a large model.
// Only the UI accesses 'pending'. A late result cannot update a newer view.
struct Pending {
    HWND window;
    Launch launch;
    bool countsOnly = false;
    std::atomic_bool done = false;
    Sample sample;
    std::unique_ptr<Sample> confirmed;
};
// A request to close always gets its own fresh read, even while a tray
// refresh is in progress. Neither channel can consume the other's result.
std::shared_ptr<Pending> refresh, counts;
DWORD WINAPI worker(void* context) {
    std::unique_ptr<std::shared_ptr<Pending>> owned(static_cast<std::shared_ptr<Pending>*>(context));
    auto& task = **owned;
    HRESULT hr = RoInitialize(RO_INIT_MULTITHREADED);
    if (SUCCEEDED(hr)) {
        try {
            task.sample = fetch(task.launch, task.countsOnly, task.confirmed.get());
        } catch (const localApi::Conflict&) {
            task.sample.problem = uiText(L"任务清单或服务状态已变化。请查看最新任务，再重新确认退出。", L"The queue or service has changed. Review the current jobs and confirm again.");
        } catch (...) {
            // A failed HTTP connection alone is not evidence of a stopped service.
            if (task.countsOnly) task.sample.stopped = localApi::released(task.launch);
        }
        RoUninitialize();
    }
    task.done.store(true);
    PostMessageW(task.window, task.countsOnly ? CloseCounts : SampleReady, 0, 0);
    return 0;
}
}

namespace summary {
bool request(HWND window, const Launch& launch, bool countsOnly, const Sample* confirmed) {
    auto& pending = countsOnly ? counts : refresh;
    if (pending) return false;
    pending = std::make_shared<Pending>();
    pending->window = window;
    pending->launch = launch;
    pending->countsOnly = countsOnly;
    if (confirmed) pending->confirmed = std::make_unique<Sample>(*confirmed);
    auto holder = new std::shared_ptr<Pending>(pending);
    if (QueueUserWorkItem(worker, holder, WT_EXECUTEDEFAULT)) return true;
    delete holder;
    pending->done.store(true);
    PostMessageW(window, countsOnly ? CloseCounts : SampleReady, 0, 0);
    return true;
}

bool take(Sample& sample, bool countsOnly) {
    auto& pending = countsOnly ? counts : refresh;
    if (!pending || !pending->done.load()) return false;
    sample = std::move(pending->sample);
    pending.reset();
    return true;
}

void discard(bool countsOnly) { (countsOnly ? counts : refresh).reset(); }
}
