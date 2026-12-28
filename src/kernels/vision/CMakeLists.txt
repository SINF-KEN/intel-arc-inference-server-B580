# The vision towers' kernels (docs/12-kernels.md, "Vision tower kernels" and "Inkling's vision tower"): one binary each,
# the GEMM epilogue in six forms of one source (the sixth, bias then SiLU, is d1-Omni-2B's audio downsampler's). The
# Qwen tower's are built for its fixed shapes (1152 wide, 16 heads of 72), so no shape is in their names; Inkling's
# (1024 wide, 16 heads of 64) are the same sources with defines and carry the width or the head size.
# tools/probe/vision_pocl.py and tools/probe/inkling_vision_pocl.py read the DEFINES of these lines to build each source
# on the CPU the way the card's binary is built: keep one add_ocloc_kernel to a line.
set(VIS_CL ${CMAKE_CURRENT_SOURCE_DIR})
add_ocloc_kernel(vis_ln SOURCE ${VIS_CL}/vis_ln.cl)
add_ocloc_kernel(vis_embed_pos SOURCE ${VIS_CL}/vis_embed.cl)
add_ocloc_kernel(vis_qkv SOURCE ${VIS_CL}/vis_qkv.cl)
add_ocloc_kernel(vis_attn SOURCE ${VIS_CL}/vis_attn.cl OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(vis_flash_attn SOURCE ${VIS_CL}/vis_flash_attn.cl OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(vis_epi_bias SOURCE ${VIS_CL}/vis_epi.cl DEFINES EPI=0)
add_ocloc_kernel(vis_epi_resid SOURCE ${VIS_CL}/vis_epi.cl DEFINES EPI=1)
add_ocloc_kernel(vis_epi_gelu_tanh SOURCE ${VIS_CL}/vis_epi.cl DEFINES EPI=2)
add_ocloc_kernel(vis_epi_gelu_erf SOURCE ${VIS_CL}/vis_epi.cl DEFINES EPI=3)
add_ocloc_kernel(vis_ln_1024 SOURCE ${VIS_CL}/vis_ln.cl DEFINES HIDDEN=1024 EPS=1e-5f)
add_ocloc_kernel(vis_embed_pos_halfpix SOURCE ${VIS_CL}/vis_embed.cl DEFINES HIDDEN=1024 SIDE=32 HALF_PIXEL=1 CLS=1)
add_ocloc_kernel(vis_qkv_pairs SOURCE ${VIS_CL}/vis_qkv.cl DEFINES HIDDEN=1024 HD=64 PAIRWISE=1 CLS=1)
add_ocloc_kernel(vis_attn_hd64 SOURCE ${VIS_CL}/vis_attn_hd.cl DEFINES HD=64 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(vis_flash_attn_hd64 SOURCE ${VIS_CL}/vis_flash_attn.cl DEFINES HD=64 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(vis_epi_resid_scaled SOURCE ${VIS_CL}/vis_epi.cl DEFINES EPI=4)
add_ocloc_kernel(vis_epi_bias_silu SOURCE ${VIS_CL}/vis_epi.cl DEFINES EPI=5)
add_ocloc_kernel(vis_ln_1536 SOURCE ${VIS_CL}/vis_ln.cl DEFINES HIDDEN=1536 EPS=1e-5f)
add_ocloc_kernel(vis_flash_attn_hd96 SOURCE ${VIS_CL}/vis_flash_attn.cl DEFINES HD=96 RB=1 KT=64 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(vis_muse SOURCE ${VIS_CL}/vis_muse.cl)
set(B70_VISION_KERNELS kernel_vis_ln kernel_vis_embed_pos kernel_vis_qkv kernel_vis_attn kernel_vis_flash_attn
    kernel_vis_epi_bias kernel_vis_epi_resid kernel_vis_epi_gelu_tanh kernel_vis_epi_gelu_erf kernel_vis_ln_1024
    kernel_vis_embed_pos_halfpix kernel_vis_qkv_pairs kernel_vis_attn_hd64 kernel_vis_flash_attn_hd64
    kernel_vis_epi_resid_scaled kernel_vis_epi_bias_silu kernel_vis_ln_1536 kernel_vis_flash_attn_hd96 kernel_vis_muse
    CACHE INTERNAL
    "the vision towers' device binaries")
