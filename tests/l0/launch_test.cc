// Loads noop.bin, records one launch in a regular list, executes it twice
// (replay), and checks the write happened. This is the smallest replay.
// Then the grouped list (l0::CmdList::regular_grouped, no in-order flag): a fill, a launch over the filled word and a
// copy back run in that order (the barriers it puts between them), and a group's two launches both write.
// Then l0::Context::module: two holders of a binary share one module, their kernels write where each was told.
#include <cstdint>
#include <memory>
#include <string>
#include "check.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"

int main() {
  l0::Context ctx(0);
  l0::Queue q(ctx);
  l0::Fence fence(q);
  l0::Module mod(ctx, kernels::path("noop"));
  l0::Kernel k = mod.kernel("noop");

  l0::Mem out(ctx, l0::MemKind::Shared, 64);
  out.as<uint32_t>()[0] = 0;
  k.arg_ptr(0, out.ptr());
  k.group_size(16);

  l0::CmdList list = l0::CmdList::regular(ctx);
  list.launch(k, 1);
  list.close();

  for (int replay = 0; replay < 2; ++replay) {
    out.as<uint32_t>()[0] = 0;
    q.execute(list, &fence);
    fence.wait();
    CHECK_EQ(out.as<uint32_t>()[0], 42u);
  }
  {
    l0::Mem a(ctx, l0::MemKind::Device, 64), b(ctx, l0::MemKind::Device, 64), back(ctx, l0::MemKind::Shared, 128);
    l0::Kernel ka = mod.kernel("noop"), kb = mod.kernel("noop");
    ka.arg_ptr(0, a.ptr());
    kb.arg_ptr(0, b.ptr());
    ka.group_size(16);
    kb.group_size(16);
    l0::CmdList g = l0::CmdList::regular_grouped(ctx);
    g.fill(a.ptr(), 7u, 64);
    g.fill(b.ptr(), 7u, 64);
    g.group([&] {
      g.launch(ka, 1);
      g.launch(kb, 1);
    });
    g.copy(back.ptr(), a.ptr(), 64);
    g.copy(static_cast<uint8_t*>(back.ptr()) + 64, b.ptr(), 64);
    g.close();
    for (int replay = 0; replay < 2; ++replay) {
      back.as<uint32_t>()[0] = back.as<uint32_t>()[16] = 0;
      q.execute(g, &fence);
      fence.wait();
      CHECK_EQ(back.as<uint32_t>()[0], 42u);
      CHECK_EQ(back.as<uint32_t>()[16], 42u);
      CHECK_EQ(back.as<uint32_t>()[1], 7u);   // the fill before the launch, which writes word 0 only
    }
  }
  {   // one binary, two holders: one module, each kernel its own arguments; freed with the last holder
    const std::string path = kernels::path("noop");
    std::shared_ptr<l0::Module> first = ctx.module(path), second = ctx.module(path);
    CHECK(first == second);
    l0::Mem a(ctx, l0::MemKind::Shared, 64), b(ctx, l0::MemKind::Shared, 64);
    a.as<uint32_t>()[0] = b.as<uint32_t>()[0] = 0;
    l0::Kernel ka = first->kernel("noop"), kb = second->kernel("noop");
    ka.arg_ptr(0, a.ptr());
    kb.arg_ptr(0, b.ptr());
    ka.group_size(16);
    kb.group_size(16);
    first.reset();
    l0::CmdList two = l0::CmdList::regular(ctx);
    two.launch(ka, 1);
    two.launch(kb, 1);
    two.close();
    q.execute(two, &fence);
    fence.wait();
    CHECK_EQ(a.as<uint32_t>()[0], 42u);
    CHECK_EQ(b.as<uint32_t>()[0], 42u);
    CHECK_EQ(second.use_count(), 1L);
  }
  std::puts("launch_test OK");
  return 0;
}
