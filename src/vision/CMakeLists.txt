# Host-side image decoding and preprocessing for the vision tower: no device code.
add_library(b70_vision STATIC image.cc inkling_image.cc muse_image.cc)
target_include_directories(b70_vision PUBLIC ${CMAKE_SOURCE_DIR}/src)
# libwebp decodes WebP input (PIL decodes it with the same library, so the pixels are the ones load_image gets). It is
# opened at run time (libwebp.so.7, dlopen): the build needs neither its headers nor the library, and a server without
# it refuses WebP images alone.
target_link_libraries(b70_vision PRIVATE b70_third_party_stb ${CMAKE_DL_LIBS})

# The vision sidecar's shared parts (docs/20-vision-sidecar.md): the framing both ends speak, the
# daemon body b70-visiond runs, the client the text process holds with the spawn rules around the
# daemon, and the encoder interface with its deterministic stand-in. No kernels: nothing here touches
# the card but the handshake line.
add_library(b70_sidecar STATIC protocol.cc encoder.cc daemon.cc client.cc sidecar.cc)
target_include_directories(b70_sidecar PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_sidecar PUBLIC b70_l0 b70_third_party_json)

# The daemon's real encoder: the tower and the preprocess, in b70-visiond's own link. Apart from
# b70_sidecar so the protocol's tests and b70-serve's client never pull the device code in.
add_library(b70_sidecar_tower STATIC tower_encoder.cc)
target_include_directories(b70_sidecar_tower PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_sidecar_tower PUBLIC b70_sidecar b70_vision b70_vision_tower)
