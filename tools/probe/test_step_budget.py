import argparse
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step_budget  # noqa: E402
from step_budget import draft, draft_bytes, launch_bytes, prompt_work, use_model  # noqa: E402

RING_KV = 2048 * 2 * 128 * 2 * 2   # one request's ring at 2 kv heads: K and V, bf16
PART = "df_attn_M32_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS8"
REDUCE = "df_attn_M32_Q16KV2_D128_R2048_W2048_P64_H1_B4_C_SEQS"
PARTIALS = 16 * (2048 // 64) * 32 * (128 + 2) * 4   # q heads x ring blocks x rows x {m, l, acc}, fp32


class Int3ExpertBytesTest(unittest.TestCase):
    def test_an_x3_layer_reads_int3_routed_experts_and_an_int4_shared_one(self):
        use_model("flash-next")
        h, i = 2560, 640
        rows = 8 * h * 2 + 8 * 11 * i * 2   # x in, the SwiGLU rows of ten routed experts and the shared one out
        g, b4 = launch_bytes("q4_moe_gate_up", "q4_moe_gate_up_M8", 8, True, 41)
        _, b3 = launch_bytes("q4_moe_gate_up", "q4_moe_gate_up_M8_X3", 8, True, 41)
        self.assertEqual(g, "MoE (routed + shared)")
        int4 = h * 2 * i / 2 + h / 128 * 2 * i * 2
        self.assertEqual(b4, 42 * int4 + rows)
        self.assertEqual(b3, 41 * (h * 2 * i * 3 / 8 + h / 64 * 2 * i * 2) + int4 + rows + 8 * h * 2)   # x rotated too
        self.assertEqual(launch_bytes("q4_rot_x", "q4_rot_x_H2560", 8, True, 41)[0], "MoE (routed + shared)")

    def test_the_prompt_pass_reads_int3_experts_at_their_bytes(self):
        e4 = prompt_work("flash-next", 4096, 1024, True, False)["experts"]
        e3 = prompt_work("flash-next", 4096, 1024, True, False, routed_bits=3)["experts"]
        self.assertEqual(sum(e3.flops().values()), sum(e4.flops().values()))
        gate_up = lambda w: w.kinds[0][1]["bytes"]   # int3: the routed weights, and x's rows gathered a routed expert
        self.assertEqual(gate_up(e4) - gate_up(e3), 4 * 48 * 512 * 0.125 * 2 * 2560 * 320 - 4096 * 48 * 10 * 2560 * 2)


class PromptBytesTest(unittest.TestCase):
    ARGS = argparse.Namespace(gbs=600.0, link_gbs=9.6, host_gbs=12.0, cache_gbs=3000.0)
    PEAK = {"bf16": 183.5e12, "int8": 367e12}

    def test_one_card_s_fold_reads_every_expert_row_of_a_token(self):
        h, hc = 2048, 4 * 2048 * 2   # a bf16 row, the four streams'
        mixer, moe = 3 * hc + h * 2, 3 * hc + 9 * h * 2   # H in and out, the normed row, the block's rows
        act = 2 * 40 * 256 * 5
        w = prompt_work("qwen4-35b-a3b", 4096, 4096, False, True)["HC combine + norm"]
        self.assertEqual(w.bytes(), 4096 * (42 * mixer + 38 * moe + act))
        # two cards: half of the rows each, the experts' sum as the cards' two halves
        w = prompt_work("qwen4-35b-a3b", 4096, 4096, True, True)["HC combine + norm"]
        self.assertEqual(w.bytes(), 2048 * (42 * mixer + 38 * (mixer + h * 2) + act) + 2048 * 40 * h * 2)

    def test_an_expert_down_writes_a_row_for_each_of_a_token_s_top_k(self):
        w = prompt_work("qwen4-35b-a3b", 4096, 4096, False, True)["experts"]
        rows = 4096 * 40 * 8 * (512 * 17 / 16 + 2048 * 2)   # the SwiGLU rows int8 with their scales, y bf16
        self.assertEqual(w.kinds[1][1]["bytes"], 40 * 256 * 0.53125 * 2048 * 512 + rows)

    def test_the_embedding_and_the_n_gram_rows_come_over_the_host_link(self):
        fl, _, card = prompt_work("qwen4-35b-a3b", 4096, 4096, False, False)["host tables (embed, n-gram)"].floor(
            self.ARGS, self.PEAK)
        self.assertAlmostEqual(fl.ms(), 4096 * (2048 * 2 + 2048 + 32) / 12e6)
        self.assertEqual(fl.bound(), "host")
        self.assertLess(card, fl.ms())

    def test_a_group_s_floor_adds_its_launches_bounds(self):
        w = step_budget.Work()
        w.kinds = [({"bf16": 183.5e9}, dict(bytes=0.0)), ({}, dict(bytes=6e8))]   # 1 ms of compute, then 1 ms of bytes
        fl, compute, card = w.floor(self.ARGS, self.PEAK)
        self.assertAlmostEqual(fl.ms(), 2.0)
        self.assertEqual((round(compute, 6), round(card, 6)), (1.0, 1.0))


class SeveralRequestsBytesTest(unittest.TestCase):
    def tearDown(self):
        step_budget.REQUESTS = 0

    def test_each_request_reads_its_own_kv_and_state(self):
        use_model("qwen3.8-27b")
        attn = ("attn_verify_dpas", "attn_verify_dpas_M8_T8_Q12KV2_ROWS_PG2048", 16, True, 0)
        gdn = ("gdn_step", "gdn_step_rows_defer_M8_W32_GK8V24", 16, True, 0)
        kv, state = 2048 * 2 * 256 * 2 * 2, 24 * 128 * 128 * 4 * 2
        for call, one in ((attn, kv), (gdn, state)):
            step_budget.REQUESTS = 2
            two = launch_bytes(*call)[1]
            step_budget.REQUESTS = 4
            self.assertEqual(launch_bytes(*call)[1] - two, 2 * one)


class ExchangeFloorTest(unittest.TestCase):
    def table(self, send):
        prof = (f"launch 8-row    15.000 us  d0 L0 tp_send {send}\n"
                "launch 8-row    20.000 us  d0 L0 gemm_sm gemm_sm_M8_K5120_N8704\n")
        with tempfile.NamedTemporaryFile("w", suffix=".out", delete=False) as f:
            f.write(prof)
        out = io.StringIO()
        try:
            with mock.patch.object(sys, "argv", ["step_budget.py", f.name, "--model", "qwen3.8-27b", "--rows", "8",
                                                 "--experts", "0", "--link-gbs", "8", "--cross-us", "5"]), \
                    contextlib.redirect_stdout(out):
                step_budget.main()
        finally:
            os.unlink(f.name)
        return next(l for l in out.getvalue().splitlines() if l.startswith("| tp exchange"))

    def test_a_send_crosses_its_rows_at_the_wire_s_width(self):
        # 8 rows of 5120 columns: 81,920 B as bf16, 163,840 B as fp32, at 8 GB/s, plus the crossing's 5 us
        self.assertIn("| 0.015 |", self.table("tp_cross_M8_K5120_G20_S4_F_BF16"))
        self.assertIn("| 0.025 |", self.table("tp_cross_M8_K5120_G20_S4_F"))


    def test_a_launch_smaller_than_an_empty_one_is_bound_by_launches(self):
        use_model("qwen3.8-27b")
        fl = step_budget.Floor()
        fl.add(launches=0.00045, bytes=launch_bytes("prep_norm_finish", "prep_norm_finish_M1_K5120", 1, False, 0)[1] / 6e8)
        self.assertEqual(fl.bound(), "launches")


class DraftAttnBytesTest(unittest.TestCase):
    def test_part_reads_a_ring_a_request_and_writes_the_partials(self):
        g, b = draft_bytes("df_attn_part", PART, 8)
        self.assertEqual(g, "attention + reduce")
        self.assertEqual(b, 8 * RING_KV + 32 * (16 + 2 * 2) * 128 * 4 + PARTIALS)
        # three requests in the same list read three rings
        self.assertEqual(draft_bytes("df_attn_part", PART, 3)[1] - draft_bytes("df_attn_part", PART, 8)[1],
                         -5 * RING_KV)

    def test_rings_without_a_request_count(self):
        seqs4 = "df_attn_M16_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS"
        m64 = "df_attn_M64_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS"   # SEQS 8 behind a _SEQS name
        ring = "df_attn_M8_Q16KV2_D128_R2048_W2048_P64_dpas_k2_g256_blk"
        rest = lambda m: m * 20 * 128 * 4 + 16 * 32 * m * 130 * 4
        self.assertEqual(draft_bytes("df_attn_part", seqs4)[1], 4 * RING_KV + rest(16))
        self.assertEqual(draft_bytes("df_attn_part", m64)[1], 8 * RING_KV + rest(64))
        seqs16 = "df_attn_M64_Q16KV2_D128_R2048_W2048_P64_dpas_SEQS16"
        self.assertEqual(draft_bytes("df_attn_part", seqs16)[1], 16 * RING_KV + rest(64))
        self.assertEqual(draft_bytes("df_attn_part", ring)[1], RING_KV + rest(8))

    def test_reduce_reads_the_partials(self):
        self.assertEqual(draft_bytes("df_attn_reduce", REDUCE, 8)[1], 32 * 16 * 128 * 4 * 2 + PARTIALS)

    def test_list_name_gives_the_requests(self):
        prof = (f"launch draft 8 requests at K 3 (32-row list)    50.000 us  L0 df_attn_part {PART}\n"
                f"launch draft 8 requests at K 3 (32-row list)    10.000 us  L0 df_attn_reduce {REDUCE}\n"
                "draft 8 requests at K 3 (32-row list): 0.100 ms wall, 0.060 ms of 2 launches (profiled, 8 replays)\n")
        with tempfile.NamedTemporaryFile("w", suffix=".out", delete=False) as f:
            f.write(prof)
        try:
            a = argparse.Namespace(profile=f.name, gbs=600.0, cross_us=0.0, link_gbs=1.0, launch_us=1.0)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                draft(a)
        finally:
            os.unlink(f.name)
        mb = (draft_bytes("df_attn_part", PART, 8)[1] + draft_bytes("df_attn_reduce", REDUCE, 8)[1]) / 1e6
        self.assertIn(f"| attention + reduce | 2 | {mb:.1f} |", out.getvalue())


if __name__ == "__main__":
    unittest.main()
