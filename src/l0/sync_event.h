#pragma once
#include <cstdint>
#include <memory>
#include <vector>
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"

namespace l0 {
// pipeline parallel, the hand-off: one event that a list on one
// device signals and a list on another device waits on. Its own pool of one slot, created
// for every device in `devices` (all views of one context - l0::Context's view
// constructor), HOST_VISIBLE so the host can reset it before a step, query it, and signal
// it to release a waiting list after a timeout. Signal and wait scopes are HOST: the event
// crosses devices, so its signal must be visible beyond the signalling device. The pool is
// also flagged IPC, only to keep the driver from turning the event counter-based (the .cc).
//
// Unlike l0::Event (a kernel-timestamp observer nothing waits on), this event IS waited
// on: it orders device 1's list after device 0's hand-off. The host resets it before each
// step; nothing on either list resets it, so a replayed pair of lists needs no device-side
// reset and no counter.
class SyncEvent {
 public:
  SyncEvent(Context& ctx, const std::vector<const Context*>& devices);
  ~SyncEvent();
  SyncEvent(const SyncEvent&) = delete("owns a Level Zero handle it destroys; pass it by reference");
  SyncEvent& operator=(const SyncEvent&) = delete("owns a Level Zero handle it destroys; pass it by reference");

  void host_reset();         // zeEventHostReset
  void host_signal();        // zeEventHostSignal: releases a list waiting on it
  // zeEventHostSynchronize with a bound - true once signalled, false when
  // `timeout_ns` passed first (the event is left as it is). The prefill pipeline's host
  // waits on a device's per-chunk done event this way, never without a bound.
  bool host_wait(uint64_t timeout_ns) const;
  ze_event_handle_t handle() const { return e_; }

 private:
  ze_event_pool_handle_t pool_ = nullptr;
  ze_event_handle_t e_ = nullptr;
};

// A submission held on its cards until the host lets it start: one event the host signals, and a card's closed list that
// only waits for it, put ahead of the lists it holds in their submission. The host submits them while the cards still run
// the work before them, writes what those lists copy in from host memory, and opens the gate. A closed gate that a card
// has reached stops every other list of that card's compute engine too: whoever shuts it opens it, whatever happens in
// between, and asks nothing of the card before but read(): a copy of card memory on the copy engine, which it does not
// stop.
class Gate {
 public:
  explicit Gate(const std::vector<Context*>& cards);
  void shut() { e_.host_reset(); }   // before the lists are submitted; no submitted list waits on it any more
  void open() { e_.host_signal(); }
  ze_command_list_handle_t list(uint32_t card) const { return lists_.at(card).handle(); }
  void read(uint32_t card, void* host, const void* device, size_t bytes);

 private:
  SyncEvent e_;
  std::vector<CmdList> lists_, copies_;
};

// tensor parallel prefill: `count` events of SyncEvent's kind in ONE pool - a chunk pair's crossings need
// ~1000 (each unit's ready and sent, per card and chunk), too many for a pool each. The same flags (host-visible,
// IPC so the driver keeps them plain events), the same scopes; created for every device in `devices`.
//
// arrivals(): each event also gets a word in every card's own memory, for the lists that wait for rows. An event lies in
// host memory, and a card reads it late while rows cross: its reads queue behind the copy's writes on the link, 14 us a
// wait for rows that are there already against 0.7 us for a word in the card's memory (tools/probe/probe_hand_off.cc).
// A list writes the round's number behind its work into the word of the card that waits (arrive), that card's list goes
// on once its word holds it (await); next_round() stands for a reset. The events stay for the host and the copy lists.
// Only compute lists may await: a list that waits blocks its engine for every other list, at any priority, and the host
// reaches the words by the copy engine alone (release_arrivals).
class SyncEventPool {
 public:
  SyncEventPool(Context& ctx, const std::vector<const Context*>& devices, uint32_t count);
  void arrivals(const std::vector<Context*>& cards);   // nothing where the driver has no such wait: has_arrivals() false
  bool has_arrivals() const { return !words_.empty(); }
  void next_round() { ++round_; }
  // appended to any card's list: word i of card `at`, once the list's earlier commands ended
  void arrive(ze_command_list_handle_t list, uint32_t at, uint32_t i) const;
  void await(ze_command_list_handle_t list, uint32_t card, uint32_t i) const;   // appended: card's list waits for its word i
  // the host writes this round's number into every word, for lists whose rows will not come, after it has signalled every
  // event a copy list waits on; bounded, false: not done
  bool release_arrivals(uint64_t timeout_ns);
  ~SyncEventPool();
  SyncEventPool(const SyncEventPool&) = delete("owns a Level Zero handle it destroys; pass it by reference");
  SyncEventPool& operator=(const SyncEventPool&) = delete("owns a Level Zero handle it destroys; pass it by reference");

  uint32_t size() const { return uint32_t(e_.size()); }
  ze_event_handle_t handle(uint32_t i) const { return e_.at(i); }
  void host_reset(uint32_t i);
  void host_signal(uint32_t i);
  bool signalled(uint32_t i) const;
  bool host_wait(uint32_t i, uint64_t timeout_ns) const;   // SyncEvent::host_wait's, for event i

 private:
  ze_event_pool_handle_t pool_ = nullptr;
  std::vector<ze_event_handle_t> e_;
  std::vector<Mem> words_;        // a card: u64 [count] of its memory, the low half read
  std::unique_ptr<Mem> round_words_;   // host memory, what release_arrivals copies into them
  std::vector<CmdList> release_;  // a card's own list for release_arrivals
  uint32_t round_ = 1;
};
// The rows of a crossing between two cards on immediate lists: `card`'s copy list signals event i and writes both cards'
// words; `card`'s compute list waits for its word i, or for the event where the pool has no words.
void rows_left(CmdList& copy, const SyncEventPool& pool, uint32_t card, uint32_t i);
void wait_rows(CmdList& list, const SyncEventPool& pool, uint32_t card, uint32_t i);
}  // namespace l0
