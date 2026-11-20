// Intercept DRAMsim3's fatal exits without touching its sources.
//
// See dramsim_guard.hpp for the rationale.  The wrapped symbols are
// resolved by the linker because CMake passes -Wl,--wrap=exit etc.

#include "dramsim_guard.hpp"

#include <csetjmp>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace pydramsim3 {
namespace {

// One guard per thread: a SimEngine call never spans threads.
thread_local jmp_buf* g_jump = nullptr;
thread_local std::string g_reason;

}  // namespace

extern "C" {
void __real_exit(int code) __attribute__((noreturn));
void __real__exit(int code) __attribute__((noreturn));
void __real_abort(void) __attribute__((noreturn));

void __wrap_exit(int code) {
    if (g_jump != nullptr) {
        g_reason = "DRAMsim3 called exit(" + std::to_string(code) + ")";
        std::longjmp(*g_jump, 1);
    }
    __real_exit(code);
}

void __wrap__exit(int code) {
    if (g_jump != nullptr) {
        g_reason = "DRAMsim3 called _exit(" + std::to_string(code) + ")";
        std::longjmp(*g_jump, 1);
    }
    __real__exit(code);
}

void __wrap_abort(void) {
    if (g_jump != nullptr) {
        g_reason = "DRAMsim3 called abort()";
        std::longjmp(*g_jump, 1);
    }
    __real_abort();
}
}

bool RunGuarded(const std::function<void()>& body, std::string* reason) {
    // A nested guard must not clobber the outer jump target.
    if (g_jump != nullptr) {
        body();
        return true;
    }
    jmp_buf buf;
    if (setjmp(buf) == 0) {
        g_jump = &buf;
        body();
        g_jump = nullptr;
        return true;
    }
    g_jump = nullptr;
    if (reason != nullptr) {
        *reason = g_reason;
    }
    return false;
}

void GuardedCall(const char* what, const std::function<void()>& body) {
    std::string reason;
    if (!RunGuarded(body, &reason)) {
        throw std::runtime_error(std::string(what) + ": " + reason);
    }
}

}  // namespace pydramsim3
