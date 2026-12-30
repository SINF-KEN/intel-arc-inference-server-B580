# The chats' store and the check of drafted ids against the sampler and a constrained answer's grammar.
add_library(b70_sessions STATIC ${CMAKE_SOURCE_DIR}/src/mqb/speculation/sessions/session_store.cc ${CMAKE_SOURCE_DIR}/src/mqb/speculation/sessions/session_store_build.cc ${CMAKE_SOURCE_DIR}/src/mqb/speculation/spec_accept.cc)
target_include_directories(b70_sessions PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_sessions PUBLIC b70_mqb_chat b70_mqb_mnemosyne b70_mqb_berghain b70_third_party_json)
add_library(b70_server STATIC api_key.cc anthropic.cc openai.cc metrics.cc reasoning_memory.cc server.cc ${CMAKE_SOURCE_DIR}/src/mqb/speculation/sessions/session_lookup.cc ${CMAKE_SOURCE_DIR}/src/mqb/speculation/sessions/session_record.cc thinking_sign.cc trace.cc update_check.cc)
target_include_directories(b70_server PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_server PUBLIC b70_mqb_chat b70_mqb_scheduler b70_mqb_media_tower b70_mqb_mnemosyne b70_mqb_berghain b70_third_party_json b70_third_party_httplib
                      PRIVATE b70_mqb_media_image)
# GET /version answers the project's version (the top CMakeLists.txt's project(VERSION)), and the new-version
# check (update_check.cc) compares it with the latest release.
target_compile_definitions(b70_server PRIVATE B70_VERSION="${PROJECT_VERSION}")

# Static reflection (P2996 + P3394 annotations, server/json_struct.h): the OpenAI request, response and stream chunks as
# structs.
target_compile_options(b70_server PRIVATE -freflection)
