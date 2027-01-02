// An editor view lives only while the user needs the graph. All COM calls stay
// on the window's STA. A new generation invalidates every outstanding callback.
#include "desktop.hpp"
#include <wrl.h>
#include <WebView2.h>
#include <WebView2EnvironmentOptions.h>

using Microsoft::WRL::ComPtr;
using Microsoft::WRL::Callback;
using std::wstring;

namespace editor {
namespace {
ComPtr<ICoreWebView2Controller> controller;
ComPtr<ICoreWebView2> view;
unsigned generation = 0;
bool hidden = false, nativeDrag = false;

bool local(const wstring& origin, const wchar_t* source) {
    if (!source) return false;
    std::wstring_view url(source);
    url = url.substr(0, url.find(L'#'));
    return url == origin || url == origin + L"index.html";
}

void settings() {
    ComPtr<ICoreWebView2Settings> options;
    if (FAILED(view->get_Settings(&options))) return;
    options->put_IsStatusBarEnabled(FALSE);
    options->put_AreDevToolsEnabled(FALSE);
    options->put_AreDefaultContextMenusEnabled(FALSE);
    options->put_AreHostObjectsAllowed(FALSE);
    options->put_IsWebMessageEnabled(TRUE);
    ComPtr<ICoreWebView2Settings3> keys;
    if (SUCCEEDED(options.As(&keys))) keys->put_AreBrowserAcceleratorKeysEnabled(FALSE);
    ComPtr<ICoreWebView2Settings4> inputs;
    if (SUCCEEDED(options.As(&inputs))) {
        inputs->put_IsPasswordAutosaveEnabled(FALSE);
        inputs->put_IsGeneralAutofillEnabled(FALSE);
    }
    ComPtr<ICoreWebView2Settings6> gestures;
    if (SUCCEEDED(options.As(&gestures))) gestures->put_IsSwipeNavigationEnabled(FALSE);
    ComPtr<ICoreWebView2Settings9> regions;
    nativeDrag = SUCCEEDED(options.As(&regions)) && SUCCEEDED(regions->put_IsNonClientRegionSupportEnabled(TRUE));
}

bool events(HWND window, const wstring& origin, unsigned current) {
    EventRegistrationToken token{};
    // Explorer may already be open behind the editor. Give the shell permission
    // to activate its own window before the background service handles the POST.
    // The renderer never supplies a PID, window handle or filesystem path.
    const auto folderFilter = origin + L"api/v1/*/open-folder";
    if (SUCCEEDED(view->AddWebResourceRequestedFilter(folderFilter.c_str(), COREWEBVIEW2_WEB_RESOURCE_CONTEXT_ALL))) {
        view->add_WebResourceRequested(Callback<ICoreWebView2WebResourceRequestedEventHandler>(
            [window, current](ICoreWebView2*, ICoreWebView2WebResourceRequestedEventArgs* args) -> HRESULT {
                if (generation != current || GetForegroundWindow() != window || IsIconic(window)) return S_OK;
                ComPtr<ICoreWebView2WebResourceRequest> request;
                LPWSTR method = nullptr;
                if (SUCCEEDED(args->get_Request(&request)) && SUCCEEDED(request->get_Method(&method)) &&
                    method && std::wstring_view(method) == L"POST") {
                    DWORD pid = 0;
                    if (HWND shell = GetShellWindow(); shell && GetWindowThreadProcessId(shell, &pid) && pid)
                        AllowSetForegroundWindow(pid);
                }
                CoTaskMemFree(method);
                return S_OK;
            }).Get(), &token);
    }
    if (FAILED(view->add_NavigationStarting(Callback<ICoreWebView2NavigationStartingEventHandler>(
        [origin](ICoreWebView2*, ICoreWebView2NavigationStartingEventArgs* args) -> HRESULT {
            LPWSTR url = nullptr;
            args->get_Uri(&url);
            if (!local(origin, url)) args->put_Cancel(TRUE);
            CoTaskMemFree(url);
            return S_OK;
        }).Get(), &token))) return false;
    if (FAILED(view->add_NewWindowRequested(Callback<ICoreWebView2NewWindowRequestedEventHandler>(
        [](ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs* args) -> HRESULT {
            return args->put_Handled(TRUE);
        }).Get(), &token))) return false;
    ComPtr<ICoreWebView2_18> external;
    if (SUCCEEDED(view.As(&external))) {
        if (FAILED(external->add_LaunchingExternalUriScheme(
            Callback<ICoreWebView2LaunchingExternalUriSchemeEventHandler>(
            [](ICoreWebView2*, ICoreWebView2LaunchingExternalUriSchemeEventArgs* args) -> HRESULT {
                return args->put_Cancel(TRUE);
            }).Get(), &token))) return false;
    }
    if (FAILED(view->add_WebMessageReceived(Callback<ICoreWebView2WebMessageReceivedEventHandler>(
        [window, origin, current](ICoreWebView2*, ICoreWebView2WebMessageReceivedEventArgs* args) -> HRESULT {
            if (generation != current) return S_OK;
            LPWSTR source = nullptr, value = nullptr;
            args->get_Source(&source);
            if (local(origin, source) && SUCCEEDED(args->TryGetWebMessageAsString(&value)) && value) {
                std::wstring_view message(value);
                if (message == L"ready") PostMessageW(window, EditorReady, nativeDrag, 0);
                else if (message == L"language-en" || message == L"language-zh-CN" ||
                         message == L"language-preview-en" || message == L"language-preview-zh-CN")
                    PostMessageW(window, LanguageChanged, message.ends_with(L"-en"),
                                 message.starts_with(L"language-preview-"));
                else if (message.starts_with(L"update-")) updates::request(window, message);
                else if (message.starts_with(L"close-")) windowClose::handleReply(window, message);
                else if (message == L"appearance-classic-light" || message == L"appearance-classic-dark" ||
                         message == L"appearance-minimal-light" || message == L"appearance-minimal-dark")
                    PostMessageW(window, AppearanceChanged, message.starts_with(L"appearance-minimal-"),
                                 message.ends_with(L"-dark"));
                else if (message == L"monitor-dark" || message == L"monitor-light")
                    PostMessageW(window, OpenMonitor, message == L"monitor-dark", 0);
                else if (message.starts_with(L"park-dark:") || message.starts_with(L"park-light:")) {
                    auto key = message.substr(message.find(L':') + 1);
                    if (!key.empty() && key.size() <= 10 && key.find_first_not_of(L"0123456789") == key.npos)
                        PostMessageW(window, Parked, wcstoul(key.data(), nullptr, 10), message.starts_with(L"park-dark:"));
                } else frame::handleInput(window, message);
            }
            CoTaskMemFree(source);
            CoTaskMemFree(value);
            return S_OK;
        }).Get(), &token))) return false;
    view->add_ProcessFailed(Callback<ICoreWebView2ProcessFailedEventHandler>(
        [window, current](ICoreWebView2*, ICoreWebView2ProcessFailedEventArgs* args) -> HRESULT {
            COREWEBVIEW2_PROCESS_FAILED_KIND kind;
            if (current == generation && SUCCEEDED(args->get_ProcessFailedKind(&kind)) &&
                (kind == COREWEBVIEW2_PROCESS_FAILED_KIND_BROWSER_PROCESS_EXITED ||
                 kind == COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED))
                PostMessageW(window, EditorFailed, 1, 0);
            return S_OK;
        }).Get(), &token);
    return true;
}

void memory(COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL target) {
    ComPtr<ICoreWebView2_19> level;
    if (view && SUCCEEDED(view.As(&level))) level->put_MemoryUsageTargetLevel(target);
}
}

void open(HWND window, const Launch& launch, bool returnToQueue, bool restoreDraft) {
    const unsigned current = ++generation;
    const auto& origin = launch.origin;
    hidden = false;
    auto created = Callback<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler>(
        [window, current, origin, returnToQueue, restoreDraft](HRESULT hr, ICoreWebView2Controller* createdView) -> HRESULT {
            if (generation != current) {
                if (createdView) createdView->Close();
                return S_OK;
            }
            if (FAILED(hr) || !createdView || FAILED(createdView->get_CoreWebView2(&view))) {
                PostMessageW(window, EditorFailed, 0, 0);
                return S_OK;
            }
            controller = createdView;
            settings();
            resize(window);
            if (!events(window, origin, current) ||
                FAILED(view->Navigate((origin + (restoreDraft ? L"#tray" : returnToQueue ? L"#runs" : L"")).c_str()))) {
                PostMessageW(window, EditorFailed, 1, 0);
                return S_OK;
            }
            if (GetForegroundWindow() == window && !IsIconic(window)) focus();
            return S_OK;
        });
    auto environment = Callback<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler>(
        [window, current, created](HRESULT hr, ICoreWebView2Environment* env) -> HRESULT {
            if (generation == current && (FAILED(hr) || !env ||
                FAILED(env->CreateCoreWebView2Controller(window, created.Get()))))
                PostMessageW(window, EditorFailed, 0, 0);
            return S_OK;
        });
    // Best effort for VRAM-limited training machines. Do not mutate the user's
    // browser or the environment inherited by the service and training workers.
    auto options = Microsoft::WRL::Make<CoreWebView2EnvironmentOptions>();
    if (options && !launch.gpuUI) options->put_AdditionalBrowserArguments(L"--disable-gpu");
    if (FAILED(CreateCoreWebView2EnvironmentWithOptions(nullptr, launch.profile.c_str(), options.Get(), environment.Get())))
        PostMessageW(window, EditorFailed, 0, 0);
}

void move() {
    if (controller) controller->NotifyParentWindowPositionChanged();
}

void focus() {
    if (controller && !hidden) controller->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
}

void preparePark() {
    // Briefly wake a hidden renderer so it can persist the current draft.
    ComPtr<ICoreWebView2_3> power;
    if (view && hidden && SUCCEEDED(view.As(&power))) power->Resume();
}

void resume() {
    if (!controller || !hidden) return;
    hidden = false;
    ComPtr<ICoreWebView2_3> power;
    if (SUCCEEDED(view.As(&power))) power->Resume();
    memory(COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_NORMAL);
    controller->put_IsVisible(TRUE);
}

void resize(HWND window) {
    if (!controller) return;
    if (IsIconic(window)) {
        if (hidden) return;
        hidden = true;
        controller->put_IsVisible(FALSE);
        memory(COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_LOW);
        SetTimer(window, Suspend, 650, nullptr);
    } else {
        KillTimer(window, Suspend);
        controller->put_Bounds(frame::content(window));
        resume();
    }
}

void suspend() {
    ComPtr<ICoreWebView2_3> power;
    if (!hidden || !view || FAILED(view.As(&power))) return;
    power->TrySuspend(Callback<ICoreWebView2TrySuspendCompletedHandler>(
        [current = generation](HRESULT, BOOL asleep) -> HRESULT {
            if (current == generation && asleep && !hidden) {
                ComPtr<ICoreWebView2_3> awake;
                if (view && SUCCEEDED(view.As(&awake))) awake->Resume();
            }
            return S_OK;
        }).Get());
}

bool post(const wchar_t* message) {
    return view && SUCCEEDED(view->PostWebMessageAsString(message));
}

void release() {
    ++generation;
    hidden = false;
    if (controller) controller->Close();
    view.Reset();
    controller.Reset();
}
}
