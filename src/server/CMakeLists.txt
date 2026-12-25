add_library(b70_server STATIC adaptive_k.cc api_key.cc step_k.cc chat_format.cc anthropic.cc chat_qwen4.cc images.cc openai.cc lookup_in_dflash.cc metrics.cc prefix_cache.cc prefix_disk.cc prompt_lookup.cc reasoning_memory.cc scheduler.cc server.cc session_lookup.cc session_record.cc session_store.cc session_store_build.cc spec_accept.cc structured_output.cc grammar.cc loop_guard.cc thinking_sign.cc trace.cc toolcall.cc toolcall_inkling2.cc toolcall_kolibri.cc update_check.cc)
target_include_directories(b70_server PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_server PUBLIC b70_third_party_json b70_third_party_httplib)
# GET /version answers the project's version (the top CMakeLists.txt's project(VERSION)), and the new-version
# check (update_check.cc) compares it with the latest release.
target_compile_definitions(b70_server PRIVATE B70_VERSION="${PROJECT_VERSION}")

# Static reflection (P2996 + P3394 annotations, server/json_struct.h): the OpenAI request, response and stream chunks,
# and the chat formats' chat_template_kwargs, as structs.
target_compile_options(b70_server PRIVATE -freflection)
