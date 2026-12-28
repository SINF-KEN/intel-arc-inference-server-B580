// A crossing of a two-card prompt pass that never arrives, for the tests of how it ends (include it in the test's one
// source file): the definition below stands before the loader's in the program and hands the engine a word write
// (l0::SyncEventPool::arrive) that leaves out the lost_word-th one from now on, once. The list that waits for that word
// never goes on by itself.
#pragma once
#include <dlfcn.h>
#include <level_zero/ze_api.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <string>

inline std::atomic<int> lost_word{0};
inline ze_result_t (*real_word)(ze_command_list_handle_t, void*, void*, uint64_t) = nullptr;   // null: the driver has none
inline ze_result_t word_or_not(ze_command_list_handle_t list, void* desc, void* at, uint64_t value) {
  if (lost_word > 0 && --lost_word == 0) return ZE_RESULT_SUCCESS;
  return real_word(list, desc, at, value);
}

extern "C" ze_result_t zeDriverGetExtensionFunctionAddress(ze_driver_handle_t driver, const char* name, void** fn) {
  static const auto real = reinterpret_cast<decltype(&zeDriverGetExtensionFunctionAddress)>(
      dlsym(RTLD_NEXT, "zeDriverGetExtensionFunctionAddress"));
  const ze_result_t r = real(driver, name, fn);
  if (r == ZE_RESULT_SUCCESS && std::string(name) == "zexCommandListAppendWriteToMemory") {
    real_word = reinterpret_cast<decltype(real_word)>(*fn);
    *fn = reinterpret_cast<void*>(&word_or_not);
  }
  return r;
}

// `pass` with its n-th word left out: true when it threw the bound's error within 10 s. True without a run where the
// driver has no word writes (the crossings go by events there).
inline bool word_lost(int n, const std::function<void()>& pass) {
  if (!real_word) return true;
  lost_word = n;
  const auto t0 = std::chrono::steady_clock::now();
  std::string err;
  try {
    pass();
  } catch (const std::exception& x) {
    err = x.what();
  }
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const bool ok = lost_word == 0 && err.find("did not finish") != std::string::npos && s < 10.0;
  lost_word = 0;
  std::printf("word %d of a prompt pass lost: %s after %.2f s%s\n", n, err.empty() ? "NO ERROR" : err.c_str(), s,
              ok ? "" : " WRONG");
  std::fflush(stdout);   // a failed CHECK aborts
  return ok;
}
