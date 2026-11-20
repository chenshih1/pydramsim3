// Guarded entry points into DRAMsim3.
//
// Upstream calls std::exit() (via AbruptExit and a few bare exit(1)s) on bad
// configs and internal invariant violations.  In a Python extension that
// terminates the host interpreter, so a caller who typos an .ini loses the
// whole process.
//
// The vendored sources are never modified: CMake links this extension with
//     -Wl,--wrap=exit -Wl,--wrap=_exit -Wl,--wrap=abort
// so those calls divert here, longjmp back to the enclosing guard, and are
// rethrown as std::runtime_error (a Python RuntimeError via pybind11).
//
// setjmp/longjmp is the only reliable escape: exit() is declared
// noreturn/noexcept, so throwing from the wrapper hits std::terminate at the
// call site (verified experimentally).
//
// longjmp skips C++ destructors, so treat a caught fatal exit as a broken
// engine: the SimEngine is marked unusable and Python sees an exception.
// That is strictly better than losing the host process.

#ifndef PYDRAMSIM3_DRAMSIM_GUARD_HPP
#define PYDRAMSIM3_DRAMSIM_GUARD_HPP

#include <functional>
#include <string>

namespace pydramsim3 {

// Runs *body*.  Returns false and fills *reason when DRAMsim3 tried to
// exit()/abort().  Re-entrant: a nested call just runs the body.
bool RunGuarded(const std::function<void()>& body, std::string* reason);

// Same, but throws std::runtime_error on a fatal exit.
void GuardedCall(const char* what, const std::function<void()>& body);

}  // namespace pydramsim3

#endif  // PYDRAMSIM3_DRAMSIM_GUARD_HPP
