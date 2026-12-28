// The l0::Context of a test whose engines are mocks: no driver is started and no card is opened (include it in the test's
// one source file). The adapters under test take pinned host memory of the engine's context; the two definitions below
// stand before the loader's in the program and give plain memory. Anything else asked of this context has no driver behind
// it and fails.
#pragma once
#include <level_zero/ze_api.h>

#include <cstddef>
#include <cstdlib>
#include <new>

#include "l0/context.h"

extern "C" ze_result_t zeMemAllocHost(ze_context_handle_t, const ze_host_mem_alloc_desc_t*, size_t bytes, size_t align,
                                      void** out) {
  *out = std::aligned_alloc(align, (bytes + align - 1) / align * align);
  return *out ? ZE_RESULT_SUCCESS : ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
}
extern "C" ze_result_t zeMemFree(ze_context_handle_t, void* p) {
  std::free(p);
  return ZE_RESULT_SUCCESS;
}

inline l0::Context& no_card() {
  alignas(l0::Context) static std::byte bytes[sizeof(l0::Context)]{};   // null handles; its constructor opens a card
  return *std::launder(reinterpret_cast<l0::Context*>(bytes));
}
