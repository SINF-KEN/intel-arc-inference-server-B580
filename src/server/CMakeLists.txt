add_library(b70_server STATIC
  # HTTP protocols, chat formats and tools
  server.cc api_key.cc anthropic.cc openai.cc images.cc
  chat_format.cc chat_muse.cc toolcall_muse.cc chat_qwen4.cc reasoning_memory.cc thinking_sign.cc
  toolcall.cc toolcall_inkling2.cc toolcall_kolibri.cc
  # Scheduling, sampling and speculative decoding
  scheduler.cc round_planner.cc round_ways.cc adaptive_k.cc step_k.cc spec_accept.cc
  grammar.cc structured_output.cc loop_guard.cc
  # Prefix reuse, lookup and session persistence
  prefix_cache.cc prefix_disk.cc lookup_in_dflash.cc prompt_lookup.cc
  session_lookup.cc session_record.cc session_store.cc session_store_build.cc
  # Diagnostics and version reporting
  metrics.cc trace.cc update_check.cc)
target_include_directories(b70_server PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_server PUBLIC b70_third_party_json b70_third_party_httplib)
# GET /version answers the project's version (the top CMakeLists.txt's project(VERSION)), and the new-version
# check (update_check.cc) compares it with the latest release.
target_compile_definitions(b70_server PRIVATE B70_VERSION="${PROJECT_VERSION}")
