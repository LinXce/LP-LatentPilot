#pragma once

#define WIN32_LEAN_AND_MEAN
#define UNICODE
#define _UNICODE
#include <windows.h>
#include <string>
#include <vector>

struct Launch {
    unsigned short port;
    std::wstring origin, instance, profile;
    bool monitor, gpuUI, noPicker;
};

// Only fixed messages cross the window boundary. No pointers, filenames or commands.
enum : UINT {
    Wake = WM_APP + 1, EditorReady, EditorFailed, OpenMonitor, SampleReady = WM_APP + 7,
    TrayEvent, MinimizeToTray, Parked, FrameCommand, CloseCounts, CloseChoice, AppearanceChanged,
    UpdateResult
};
enum : UINT_PTR { Refresh = 1, Suspend, CloseTimeout, Startup };
enum : int { ReturnButton = 100, RefreshButton, MinButton, MaxButton, CloseButton };

inline int scale(HWND window, int n) {
    return MulDiv(n, static_cast<int>(GetDpiForWindow(window)), 96);
}

Launch decode(const wchar_t* description);

struct Sample {
    bool received = false, busy = false, running = false, closing = false, replaced = false;
    unsigned active = 0, queued = 0;
    std::wstring operationId, operationName;
    bool paused = false;
    // Populated only by the dedicated close worker, never by tray polling.
    bool stopped = false;
    std::vector<std::wstring> ids;
    std::wstring names, problem;
    bool showTrainingHint = false;
    double percent = 0;
    std::wstring name, model, stage, queue, step, epoch, speed, loss, eta, percentText, time;
};

namespace tray {
    bool attach(HWND window);
    void remove(HWND window);
    void update(HWND window, const Sample& sample);
    bool taskbarRestarted(UINT message);
    void event(HWND window, LPARAM detail);
}

namespace frame {
    void init(HWND window);
    void client(HWND window, RECT& rect);
    void bounds(HWND window, MINMAXINFO& limits, bool compact);
    LRESULT hit(HWND window, LPARAM point, bool draggable);
    void command(HWND window, WPARAM action);
    void notifySize(HWND window, bool force = false);
    void handleInput(HWND window, std::wstring_view value);
}

namespace summary {
    bool request(HWND window, const Launch& launch, bool countsOnly = false, const Sample* confirmed = nullptr);
    bool take(Sample& sample, bool countsOnly = false);
    void discard(bool countsOnly = false);
}

namespace windowClose {
    bool pending();
    bool stopping();
    void begin(HWND window, const Launch& launch, bool updating = false, bool askEditor = false);
    void checked(HWND window, bool editorReady);
    void timeout(HWND window, bool editorReady);
    void handleReply(HWND window, std::wstring_view message);
    void answer(HWND window, WPARAM id, LPARAM choice, bool editorReady);
    void cancelPrompt(HWND window);
}

namespace updates {
    void request(HWND window, std::wstring_view message);
    void deliver(HWND window, const Launch& launch, bool ready);
    bool restart(const Launch& launch);
    void cancel();
}

namespace editor {
    void open(HWND window, const Launch& launch, bool returnToQueue, bool restoreDraft);
    void resize(HWND window);
    void move();
    void focus();
    void suspend();
    void preparePark();
    void resume();
    bool post(const wchar_t* message);
    void release();
}

namespace monitor {
    void open(HWND window, bool dark, bool minimal, const wchar_t* reason);
    void layout(HWND window);
    void paint(HWND window, HDC dc);
    bool button(const DRAWITEMSTRUCT& item);
    void waiting(HWND window, bool reading);
    void update(HWND window, Sample sample);
    void close();
}
