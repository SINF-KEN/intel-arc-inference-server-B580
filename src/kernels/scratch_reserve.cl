// scratch_reserve: a kernel whose only job is its per-thread scratch size. The driver keeps one
// scratch buffer per compute engine, sized for the largest per-thread scratch of any kernel run so
// far, and replaces it when a kernel with a larger one first runs - while command lists that already
// ran a spilling kernel still address the old buffer. Launched once at load, before anything else,
// this kernel brings the buffer to the largest size a session can need, so it never moves again.
//
// The scratch is private memory: SCRATCH_RESERVE_BYTES a work-item, and a hardware thread runs the
// 16 work-items of one sub-group, so the thread's scratch is 16 x 1,024 = 16,384 bytes. The array is
// volatile and its index comes from memory, so every store and load below really goes through it
// and the compiler can neither drop the array nor keep it in registers.
//
// out is 16 uints, zeroed by the host. Work-item i reads v = out[i] (0), stores v + i + 1 at word
// (v + 17 i) & 255 of its array (words 0, 17, ... 255) and writes that word back: out[i] == i + 1.
#define SCRATCH_RESERVE_BYTES 1024u
#define SCRATCH_RESERVE_WORDS (SCRATCH_RESERVE_BYTES / 4u)

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void scratch_reserve(__global uint* out) {
  volatile uint scratch[SCRATCH_RESERVE_WORDS];
  const uint i = get_local_id(0);
  const uint v = out[i];
  const uint at = (v + i * 17u) & (SCRATCH_RESERVE_WORDS - 1u);
  scratch[at] = v + i + 1u;
  out[i] = scratch[at];
}
