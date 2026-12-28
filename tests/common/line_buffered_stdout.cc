// Every test binary's stdout is line-buffered. A pipe or a file would make it
// fully buffered, and a test that dies (a DEVICE_LOST abort, a signal) would take its last phase lines with it.
// tests/CMakeLists.txt adds this file to every
// executable it declares, so no test's main has to remember, and every launcher
// (ctest, the test harness, a hand run under tee) gets the lines as they are printed.
// stderr is unbuffered already.
#include <cstdio>

namespace {
struct LineBufferedStdout {
  LineBufferedStdout() { std::setvbuf(stdout, nullptr, _IOLBF, 0); }
};
const LineBufferedStdout line_buffered_stdout;   // before main, before any output
}  // namespace
