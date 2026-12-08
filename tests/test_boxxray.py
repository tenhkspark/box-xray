#!/usr/bin/env python3
"""boxxray の芯（純関数）のテスト。ネットワークに出ない。"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import boxxray as bx  # noqa: E402


def st(act_gb=3.0, all_gb=60.0, kv_tok=10_000, mla=False, kv_const=0):
    return dict(w=int(act_gb * 1e9), w_all=int(all_gb * 1e9), kv_tok=kv_tok,
                kv_const=kv_const, mla=mla)


class TestCeiling(unittest.TestCase):
    def test_basic(self):
        # 1トークンで読む 3GB。273GB/s × 85% ÷ 3GB = 77.35 tok/s
        c = bx.ceiling_tok_s(st(), 0, 273, 0.85)
        self.assertAlmostEqual(c, 273 * 0.85 / 3.0, places=3)

    def test_kv_included(self):
        c0 = bx.ceiling_tok_s(st(), 0, 273, 0.85)
        c1 = bx.ceiling_tok_s(st(), 32768, 273, 0.85)
        self.assertLess(c1, c0)          # 文脈が伸びるほど遅くなる
        self.assertAlmostEqual(c1, 273 * 0.85 / (3.0 + 0.32768), places=3)

    def test_mla_is_unknown(self):
        self.assertIsNone(bx.ceiling_tok_s(st(mla=True), 32768, 273, 0.85))
        self.assertIsNone(bx.kv_at(st(mla=True), 32768))

    def test_no_weights(self):
        s = st(); s["w"] = 0
        self.assertIsNone(bx.ceiling_tok_s(s, 0, 273, 0.85))


class TestFit(unittest.TestCase):
    def test_resident_includes_headroom(self):
        s = st(all_gb=60.0)
        self.assertAlmostEqual(bx.need_bytes(s, 0) / 1e9, 61.2, places=2)   # 1.02（端数）

    def test_128gb_box(self):
        # 常駐120GBは載らず、60GBは載る
        self.assertFalse(bx.fits(st(all_gb=120.0), 0, 128.0, 8.0))
        self.assertTrue(bx.fits(st(all_gb=60.0), 32768, 128.0, 8.0))

    def test_kv_can_decide(self):
        s = st(all_gb=100.0, kv_tok=1_000_000)   # 1MB/token
        self.assertTrue(bx.fits(s, 0, 128.0, 8.0))
        self.assertFalse(bx.fits(s, 32768, 128.0, 8.0))


class TestPickPrecision(unittest.TestCase):
    def test_prefers_highest(self):
        sts = {"bf16": st(all_gb=60.0), "fp8": st(all_gb=30.0), "nvfp4": st(all_gb=15.0)}
        self.assertEqual(bx.pick_precision(sts, 0, 128.0, 8.0), "bf16")

    def test_falls_back(self):
        sts = {"bf16": st(all_gb=200.0), "fp8": st(all_gb=60.0), "nvfp4": st(all_gb=15.0)}
        self.assertEqual(bx.pick_precision(sts, 0, 128.0, 8.0), "fp8")

    def test_none_fit(self):
        sts = {"bf16": st(all_gb=500.0), "fp8": st(all_gb=300.0), "nvfp4": st(all_gb=200.0)}
        self.assertIsNone(bx.pick_precision(sts, 0, 128.0, 8.0))

    def test_missing_bits_skipped(self):
        sts = {"fp8": st(all_gb=60.0)}
        self.assertEqual(bx.pick_precision(sts, 0, 128.0, 8.0), "fp8")


class TestActiveParams(unittest.TestCase):
    """Engram（ハッシュ表）は記憶に載るが、毎トークン読む量ではない。"""

    CFG = dict(n_routed_experts=384, num_experts_per_tok=6, moe_intermediate_size=2304,
               hidden_size=5120, num_hidden_layers=40)
    META = dict(safetensors=dict(total=763_205_315_794))

    def test_engram_is_excluded(self):
        import model_xray as mx
        cfg = dict(self.CFG, engram_num_embeddings=[384_006_168, 384_016_682], engram_head_dim=256)
        a, note = mx.active_params("x/y", cfg, self.META)
        self.assertAlmostEqual(a / 1e9, 31.5, delta=0.7)     # 実測の逆算（15〜31B）と同帯
        self.assertIn("Engram", note)

    def test_without_engram_keeps_old_math(self):
        import model_xray as mx
        a, note = mx.active_params("x/y", dict(self.CFG), self.META)
        self.assertAlmostEqual(a / 1e9, 228.1, delta=1.0)    # 従来の式（Engram表が無いconfig）
        self.assertNotIn("Engram", note)

    def test_never_negative(self):
        import model_xray as mx
        cfg = dict(self.CFG, engram_num_embeddings=[10**12], engram_head_dim=256)
        a, _ = mx.active_params("x/y", cfg, self.META)
        self.assertGreater(a, 0)


class TestClaimDelegation(unittest.TestCase):
    """boxxray claim は spot_check に委譲する（--lang も引き継ぐ）。"""

    def test_delegates_in_english(self):
        import subprocess, sys as _sys
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        r = subprocess.run([_sys.executable, os.path.join(here, "boxxray.py"), "--lang", "en",
                            "claim", "--text", "8.3x faster at 32k context"],
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-300:])
        self.assertNotRegex(r.stdout, r"[ぁ-ん]")


class TestAdoptCard(unittest.TestCase):
    """採用判断カードの芯（静的抽出と仮判定）。ネットワークに出ない。"""

    SAMPLE = ("You need three DGX Sparks or four cabled as a ring on DGX OS. "
              "Each node needs about 480 GiB of free disk. 64 KiB kernel and memory saver. "
              "dual ConnectX-7 200 GbE RoCE paths. docs/setup.md explains how to undo it.")

    def test_blockers(self):
        import adopt
        b = adopt.blockers(self.SAMPLE)
        self.assertIn("kernel", b)
        self.assertIn("net", b)
        self.assertIn("disk", b)

    def test_verdict_when_contradicted(self):
        import adopt
        self.assertIn("注意", adopt.verdict_line(1, 0, 0, {}))     # 1件は注意（条件を確認）
        self.assertIn("非推奨", adopt.verdict_line(3, 0, 0, {}))   # 3件以上で非推奨

    def test_verdict_when_blockers(self):
        import adopt
        v = adopt.verdict_line(0, 4, 73, {"kernel": "x"})
        self.assertIn("前提", v)

    def test_verdict_clean(self):
        import adopt
        v = adopt.verdict_line(0, 4, 73, {})
        self.assertIn("試す価値", v)

    def test_rollback_with_undo(self):
        import adopt
        self.assertIn("中", adopt.rollback(self.SAMPLE))


class TestWeightsProvenance(unittest.TestCase):
    """公式そのまま / 再量子化 / 改変 / 不明 の判定。"""

    def test_native(self):
        import adopt
        v, ev = adopt.weights_provenance("Native weights. Nothing is re-quantized; loaded directly.", "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        self.assertIn("公式そのまま", v)

    def test_requant_by_name(self):
        import adopt
        v, _ = adopt.weights_provenance("some text", "MiaAI-Lab/Qwen3.8-27B-DFlash2-EXL3-5.0bpw")
        self.assertIn("再量子化", v)

    def test_modified(self):
        import adopt
        v, _ = adopt.weights_provenance("Official weights plus runtime refusal-direction projection (abliterated).", "x/y")
        self.assertIn("改変", v)

    def test_unknown(self):
        import adopt
        v, _ = adopt.weights_provenance("A recipe with no statement about weights.", "MiaAI-Lab/foo")
        self.assertIn("不明", v)

    def test_kernel_quant_is_not_weights(self):
        import adopt
        v, _ = adopt.weights_provenance("Pre-quantized W8A8 prompt GEMMs and kernel-level quantization.", "MiaAI-Lab/foo")
        self.assertIn("不明", v)


class TestTrickyAggregates(unittest.TestCase):
    """合計・投機・改変重みを、そのまま速度として読ませる投稿の型を弾く。"""

    ST = dict(act=35e9, w=70e9, kv_tok=1e6, kv_const=0.0, max_pos=None, mla=False)

    def _claim(self, text, quote, value, ctx):
        off = text.find(quote)
        return dict(kind="toks", quote=quote, value=value, unit="tok/s", offset=off, context=ctx)

    def test_aggregate_is_not_single_stream(self):
        import spot_check as sc
        text = "DGX Spark: 1,653 tok/s across 126 streams, 17.7/u."
        c = self._claim(text, "1,653 tok/s", 1653, "1,653 tok/s across 126 streams")
        v, why = sc.judge(c, text, self.ST)
        self.assertEqual(v, "判定不能")
        self.assertIn("合計", why)

    def test_speculation_without_breakdown(self):
        import spot_check as sc
        text = "DGX Spark, 198.5 tok/s with the DSpark drafter."
        c = self._claim(text, "198.5 tok/s", 198.5, "198.5 tok/s with the DSpark drafter")
        v, why = sc.judge(c, text, self.ST)
        self.assertEqual(v, "判定不能")
        self.assertIn("投機", why)

    def test_speculation_elsewhere_in_text(self):
        import spot_check as sc
        text = ("DGX Spark, 120 tok/s. " + "x " * 200 + "The recipe uses a DSpark drafter for speed.")
        c = self._claim(text, "120 tok/s", 120, "120 tok/s")
        v, why = sc.judge(c, text, self.ST)
        self.assertEqual(v, "判定不能")
        self.assertIn("投機", why)

    def test_modified_weights_elsewhere(self):
        import spot_check as sc
        text = ("Model & Weight Quant: Keys abliterated wo_b L10-35. " + "x " * 120 +
                " DGX Spark: 100 tok/s decode.")
        c = self._claim(text, "100 tok/s", 100, "100 tok/s decode")
        v, why = sc.judge(c, text, self.ST)
        self.assertEqual(v, "判定不能")
        self.assertIn("重み", why)

    def test_disclosed_quant_is_not_flagged(self):
        import spot_check as sc
        text = "On a DGX Spark, the EXL3 3.5bpw build does 12 tok/s."
        c = self._claim(text, "12 tok/s", 12, "the EXL3 3.5bpw build does 12 tok/s")
        v, why = sc.judge(c, text, self.ST)
        self.assertNotIn("既定構成の数字として使えない", why or "")


class TestTableCells(unittest.TestCase):
    """表のセル内の単流値（例: `198.5` / `170.4`）を拾い、行ラベルを文脈にする。"""

    def test_table_cell_is_extracted(self):
        import spot_check as sc
        text = ("| Mode | tok/s (low) | TTFT |\n|---|---|---|\n"
                "| 1-User `c=1` (Agentic) | `198.5` / `170.4` | 269 ms |\n"
                "| 96 users | `1,521.7` | 1.30 s |\n")
        vals = {c["value"]: c for c in sc.extract(text) if c["kind"] == "toks"}
        self.assertIn(198.5, vals)
        self.assertIn("c=1", vals[198.5]["context"])

    def test_nodes_scale_the_ceiling(self):
        import spot_check as sc
        st = dict(act=35e9, w=70e9, kv_tok=1e6, kv_const=0.0, max_pos=None, mla=False)
        one = "On one DGX Spark it does 30 tok/s."
        four = "On four DGX Sparks it does 30 tok/s."
        c1 = dict(kind="toks", quote="30 tok/s", value=30, unit="tok/s",
                  offset=one.find("30 tok/s"), context="it does 30 tok/s")
        c4 = dict(kind="toks", quote="30 tok/s", value=30, unit="tok/s",
                  offset=four.find("30 tok/s"), context="it does 30 tok/s")
        v1, _ = sc.judge(c1, one, st)
        v4, _ = sc.judge(c4, four, st)
        self.assertEqual(v1, "不成立")            # 1台の上限（int4でも15.6）を超える
        self.assertNotEqual(v4, "不成立")          # 4台なら上限が4倍になり、否定できない


class TestRatioGuards(unittest.TestCase):
    """『4x』の取り違え（ハード間比・bf16x のような形式名）を弾く。"""

    def test_bf16x_is_not_a_ratio(self):
        import spot_check as sc
        text = "The 12-bit bf16x target head saved 0.39 GiB."
        kinds = [(c["kind"], c["quote"]) for c in sc.extract(text)]
        self.assertFalse(any(k == "ratio" for k, _ in kinds), kinds)

    def test_hardware_ratio_is_not_a_kv_ratio(self):
        import spot_check as sc
        text = "RTX PRO 6000: discrete GDDR7 (~1.8 TB/s) gives roughly 4x the GB10 decode rate."
        q = "4x"
        c = dict(kind="ratio", quote=q, value=4.0, unit="x",
                 offset=text.find(q), context="roughly 4x the GB10 decode rate")
        st = dict(act=30e9, w=60e9, kv_tok=1e6, kv_const=0.0, max_pos=None, mla=False)
        v, why = sc.judge(c, text, st)
        self.assertEqual(v, "判定不能")
        self.assertIn("ハード間", why)


class TestOffload(unittest.TestCase):
    """重みをGPUの外へ逃がす記述を読み、載らない判定にしない。"""

    def test_unified_memory_saver_is_unknown_kind(self):
        import adopt
        kind, ev = adopt.detect_offload("signed memory-saver DKMS with UVM leaf-table packing enabled")
        self.assertEqual(kind, "unknown")     # 圧縮か退避かは本文から決められない
        self.assertTrue(ev)

    def test_cpu_offload(self):
        import adopt
        self.assertEqual(adopt.detect_offload("vLLM --cpu-offload-gb 40 for the experts")[0], "host")

    def test_nvme_spill(self):
        import adopt
        self.assertEqual(adopt.detect_offload("a 32 GiB spill reserve of expert weights on NVMe")[0], "evict")

    def test_zram_is_compression(self):
        import adopt
        self.assertEqual(adopt.detect_offload("weights are kept in zram to fit the model")[0], "compress")

    def test_no_offload_is_not_offload(self):
        import adopt
        self.assertEqual(adopt.detect_offload("no offload; everything stays in VRAM")[0], None)


class TestMeasuredLedger(unittest.TestCase):
    """台帳（measured.py）: 追加・参照・構成不一致の除外。"""

    def setUp(self):
        import tempfile, os
        self.dir = tempfile.mkdtemp()
        os.environ["BOXXRAY_MEASURED"] = os.path.join(self.dir, "m.json")

    def tearDown(self):
        import os
        os.environ.pop("BOXXRAY_MEASURED", None)

    def test_roundtrip_and_lookup(self):
        import measured
        measured.add("org/m", 42.0, hw="gb10", nodes=4, ctx=1048576, bits="fp8", source="t")
        r = measured.lookup("org/m", "gb10", 4)
        self.assertIsNotNone(r)
        self.assertEqual((r or {}).get("tok_s"), 42.0)

    def test_other_node_count_is_not_used(self):
        import measured
        measured.add("org/m", 42.0, hw="gb10", nodes=4)
        self.assertIsNone(measured.lookup("org/m", "gb10", 2))


class TestExplainGap(unittest.TestCase):
    """実測が上限を上回る時の中身: 何がその差を出しうるか、本文に明記があるか。"""

    def test_speculation_documented(self):
        import adopt
        mechs = [m for m in adopt.explain_gap("DSpark speculative decoding; acceptance 2.4 tokens", 1.5) if m["fits"]]
        self.assertEqual(mechs[0]["key"], "spec")
        self.assertTrue(mechs[0]["detail"])      # 受理率の内訳も本文にある

    def test_acceptance_missing(self):
        import adopt
        mechs = [m for m in adopt.explain_gap("we use DSpark speculative decoding", 1.5) if m["fits"]]
        self.assertFalse(mechs[0]["detail"])

    def test_no_mechanism(self):
        import adopt
        mechs = [m for m in adopt.explain_gap("plain vLLM, no tricks", 1.5) if m["fits"]]
        self.assertEqual(mechs, [])

    def test_batch_only_for_big_gaps(self):
        import adopt
        mechs = [m for m in adopt.explain_gap("256 concurrent streams", 1.4) if m["fits"]]
        self.assertEqual(mechs, [])


class TestNodesTable(unittest.TestCase):
    """比較表で 1× と 2× が並ぶ時は推奨（大きい方）を採る。"""

    def test_pick_larger_from_table(self):
        import adopt
        txt = "| GPU nodes | 1 × DGX Spark (GB10) | 2 × DGX Spark (GB10) |"
        self.assertEqual(adopt.nodes_from_name("Inkling-Small-NVFP4-Dual-DGX-Sparks", txt), 2)


class TestPaperMode(unittest.TestCase):
    """論文の扱い: 制御文字を落とす・年号や裸の倍数を主張にしない・モデル不明なら論文モードと言う。"""

    def test_sanitize_control_chars(self):
        import spot_check as sc
        self.assertEqual(sc.sanitize("0\x0b\ts 9,s"), "0  s 9,s")

    def test_noise_values(self):
        import spot_check as sc
        self.assertTrue(sc.is_noise_claim({"value": "9,s", "quote": "9,s"}))
        self.assertTrue(sc.is_noise_claim({"value": "2026", "quote": "2026"}))
        self.assertFalse(sc.is_noise_claim({"value": "5x", "quote": "5x faster", "context": ""}))

    def test_paper_url(self):
        import spot_check as sc
        self.assertTrue(sc.is_paper("arxiv.org/pdf/2512.20687"))
        self.assertFalse(sc.is_paper("https://github.com/x/y"))

    def test_headline_paper_mode(self):
        import spot_check as sc
        rows = [({"value": "103×", "kind": "ratio", "quote": "103×", "offset": 0}, "判定不能", "モデルが特定できない")]
        msg = sc.headline(rows, model_known=False, paper=True)
        self.assertIn("論文モード", msg)


class TestNeonReviewFixes(unittest.TestCase):
    """Neon の指摘への回帰: 桁区切り・年号・toy同義語・論文モードの矛盾・終端マーカー。"""

    def test_thousands_separator_is_kept(self):
        import spot_check as sc
        self.assertFalse(sc.is_noise_claim({"value": "1,856×", "quote": "up to 1,856×", "context": ""}))

    def test_year_with_unit_is_kept(self):
        import spot_check as sc
        self.assertFalse(sc.is_noise_claim({"value": "2048", "quote": "2048 tok/s decode", "context": ""}))
        self.assertTrue(sc.is_noise_claim({"value": "2026", "quote": "2026", "context": ""}))

    def test_kv_reduction_multiplier_is_kept(self):
        import spot_check as sc
        self.assertFalse(sc.is_noise_claim({"value": "10.0x", "quote": "reduces KV memory by 10.0x", "context": ""}))

    def test_toy_synonyms(self):
        import spot_check as sc
        self.assertTrue(sc.toy_evidence("a synthetic model trained on random data"))
        self.assertTrue(sc.toy_evidence("microbenchmark numbers"))

    def test_paper_mode_keeps_contradictions(self):
        import spot_check as sc
        rows = [({"value": "2×", "kind": "ratio", "quote": "2×", "offset": 0}, "不成立", "x"),
                ({"value": "3×", "kind": "ratio", "quote": "3×", "offset": 1}, "判定不能", "y")]
        msg = sc.headline(rows, model_known=False, paper=True)
        self.assertIn("矛盾", msg)
        self.assertIn("1", msg)


class TestPdfPick(unittest.TestCase):
    """PDF抽出の選択: 数値が欠けない候補を優先し、字数が多い方を採る。崩れは警告。"""

    def test_prefers_more_content_with_same_numbers(self):
        import spot_check as sc
        a = "x" * 100 + " 42 tok/s"
        b = "x" * 40 + " 42 tok/s"
        tool, txt, warn = sc.pick_pdf_text([(a, "pdftotext -layout", sc.pdf_quality(a)),
                                            (b, "pdftotext", sc.pdf_quality(b))])
        self.assertEqual(txt, a)

    def test_warns_when_numbers_drop(self):
        import spot_check as sc
        good = "42 tok/s 43 tok/s 44 tok/s" + " y" * 200
        bad = "42 tok/s"
        tool, txt, warn = sc.pick_pdf_text([(good, "pdftotext -layout", sc.pdf_quality(good)),
                                            (bad, "pdftotext", sc.pdf_quality(bad))])
        self.assertTrue(warn)


class TestFlattenedPowers(unittest.TestCase):
    """PDFで 10^3 が 103 に落ちた時の扱い（注記・自動判定しない）。"""

    def test_display_note_with_space(self):
        import spot_check as sc
        q = sc.display_quote({"quote": "103 ×"})
        self.assertIn("10の累乗", q)

    def test_not_judged_even_with_model(self):
        import spot_check as sc
        c = {"kind": "ratio", "value": "103 ×", "quote": "103 ×", "offset": 0}
        v, why = sc.judge(c, "103 × higher throughput", None)
        self.assertEqual(v, "判定不能")


class TestThroughExtract(unittest.TestCase):
    """extract() が入れる value（float）と quote（文字列）の取り違えを防ぐ。"""

    def test_flattened_power_reaches_judge(self):
        import spot_check as sc
        claims = [c for c in sc.extract("we see up to 103 × higher throughput per unit memory") if c["kind"] == "ratio"]
        self.assertTrue(claims)
        v, why = sc.judge(claims[0], "we see up to 103 × higher throughput per unit memory", None)
        self.assertEqual(v, "判定不能")

    def test_multiplier_with_context_is_kept(self):
        import spot_check as sc
        claims = sc.extract("it is 5x faster on this box")
        self.assertFalse(any(sc.is_noise_claim(c) for c in claims))

    def test_bare_multiplier_is_noise(self):
        import spot_check as sc
        claims = [c for c in sc.extract("row 7x 3x 9x") if c["kind"] == "ratio"]
        self.assertTrue(all(sc.is_noise_claim(c) for c in claims))


class TestPdfPipeline(unittest.TestCase):
    """実際のPDFから本文を取り出す経路（pdftotext。無ければ pypdf）。CI の pdf ジョブが見る。"""

    def test_pdf_to_text_reads_a_real_pdf(self):
        import importlib.util
        import os
        import shutil
        import spot_check as sc
        if not shutil.which("pdftotext") and importlib.util.find_spec("pypdf") is None:
            self.skipTest("no PDF extractor on this runner")

        p = os.path.join(os.path.dirname(__file__), "fixtures", "tiny-photon.pdf")
        data = open(p, "rb").read()
        txt = sc.pdf_to_text(data)
        self.assertIn("103", txt)
        self.assertIn("throughput", txt)
        self.assertTrue(txt.strip())


class TestOmission(unittest.TestCase):
    """宣伝の一行と正直な記載が同じ基準で扱われるか（大きさより開示）。"""

    ST = {"w": 3.0e9, "act": 3.0e9, "repo": "Qwen/Qwen4-35B-A3B", "kv_tok": 0, "kv_const": 0}

    def test_spec_name_without_numbers_is_not_usable(self):
        import spot_check as sc
        text = "RTX 5070Ti, qwen4 で500tok/s！（DFLASH, 1k token, code, Q4_XS)"
        toks = [c for c in sc.extract(text) if c["kind"] == "toks"]
        self.assertTrue(toks)
        v, why = sc.judge(toks[0], text, self.ST)
        self.assertEqual(v, "判定不能")
        self.assertIn("投機", why)

    def test_honest_engine_comparison_is_not_usable_either(self):
        import spot_check as sc
        text = "decode throughput on one H100 (fp8, batch 1, 4k context): 1.05x vLLM 0.6.0 under identical settings"
        toks = [c for c in sc.extract(text) if c["kind"] == "ratio"]
        self.assertTrue(toks)
        v, why = sc.judge(toks[0], text, self.ST)
        self.assertEqual(v, "判定不能")
        self.assertIn("エンジン", why)

    def test_disclosure_counts(self):
        import spot_check as sc
        hype = "RTX 5070Ti, qwen4 で500tok/s！（DFLASH, 1k token, code, Q4_XS)"
        honest = "H100 fp8 batch 1 4k context: 1.05x vLLM 0.6.0 under identical settings; acceptance 2.1 tokens"
        n_hype = sum(1 for _, ok in sc.disclosure(hype) if ok)
        n_honest = sum(1 for _, ok in sc.disclosure(honest) if ok)
        self.assertGreater(n_honest, n_hype)


class TestReaderAgent(unittest.TestCase):
    """補助エージェントは「読むだけ」。逐語で裏の取れない項目は捨てる。"""

    def _llm(self, payload):
        return lambda _p: payload

    def test_grounded_card_is_used(self):
        import json as _j
        import reader_agent as ra
        text = "RTX 5070Ti, qwen4 で500tok/s (DFLASH, 1k token, Q4_XS)"
        payload = _j.dumps({"hardware": "RTX 5070Ti", "model": "qwen4", "precision": "Q4_XS",
                            "context_tokens": 1000, "batch": None, "baseline": None,
                            "single_stream": None,
                            "quotes": {"hardware": "RTX 5070Ti", "model": "qwen4", "precision": "Q4_XS",
                                        "context_tokens": "1k token"},
                            "speculation": {"named": True, "acceptance_rate": None, "draft_len": None,
                                            "quote": "DFLASH"},
                            "claims": [{"kind": "toks", "value": 500, "unit": "tok/s", "quote": "500tok/s"}]})
        card, issues, used = ra.read(text, llm=self._llm(payload))
        self.assertTrue(used)
        self.assertEqual(sum(1 for x in ra.opened(card) if x), 4)
        self.assertEqual(len(card["claims"]), 1)

    def test_fabricated_quote_is_dropped(self):
        import json as _j
        import reader_agent as ra
        text = "qwen4 で500tok/s"
        payload = _j.dumps({"hardware": "H100", "quotes": {"hardware": "H100"},
                            "claims": [{"kind": "toks", "value": 900, "unit": "tok/s",
                                        "quote": "900tok/s on H100"}]})
        card, issues, used = ra.read(text, llm=self._llm(payload))
        self.assertTrue(used)
        self.assertIsNone(card.get("hardware"))
        self.assertEqual(card["claims"], [])
        self.assertTrue(any("not found" in i or "quote" in i for i in issues))

    def test_unit_must_sit_next_to_value(self):
        import json as _j
        import reader_agent as ra
        text = "we saw 500 tokens and a 7x speedup"
        payload = _j.dumps({"claims": [{"kind": "toks", "value": 7, "unit": "tok/s", "quote": "500 tokens and a 7x speedup"}]})
        card, issues, used = ra.read(text, llm=self._llm(payload))
        self.assertEqual(card["claims"], [])

    def test_history_note_needs_enough_posts(self):
        import json as _j
        import os
        import tempfile
        import spot_check as sc
        rows = [{"text": "500tok/s!"}, {"text": "2x faster"}]
        p = os.path.join(tempfile.mkdtemp(), "posts.jsonl")
        with open(p, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(_j.dumps(r) + "\n")
        self.assertIsNone(sc.history_note(p, opened_now=2))
        rows = [{"text": f"{400+i}tok/s!"} for i in range(6)]
        with open(p, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(_j.dumps(r) + "\n")
        self.assertIsNotNone(sc.history_note(p, opened_now=2))
        self.assertIsNone(sc.history_note(p, opened_now=5))


class TestReaderQuotes(unittest.TestCase):
    """全フィールドに逐語quoteを要求（quoteが無い/本文に無い/値がquoteの外 → 捨てる）。"""

    def test_field_without_quote_is_dropped(self):
        import json as _j
        import reader_agent as ra
        text = "RTX 5070Ti qwen4 500tok/s"
        payload = _j.dumps({"hardware": "RTX 5070Ti", "model": "qwen4",
                            "claims": [{"kind": "toks", "value": 500, "unit": "tok/s", "quote": "500tok/s"}]})
        card, issues, used = ra.read(text, llm=lambda _p: payload)
        self.assertIsNone(card.get("hardware"))
        self.assertIsNone(card.get("model"))
        self.assertTrue(any("no quote" in i for i in issues))

    def test_value_outside_its_quote_is_dropped(self):
        import json as _j
        import reader_agent as ra
        text = "an H100 run, and a 5070 Ti run"
        payload = _j.dumps({"hardware": "H100", "quotes": {"hardware": "5070 Ti run"}})
        card, issues, used = ra.read(text, llm=lambda _p: payload)
        self.assertIsNone(card.get("hardware"))


class TestAgentCache(unittest.TestCase):
    """同じ本文・同じモデル・同じプロンプト版なら、2回目はローカル板を呼ばない。"""

    def test_second_read_hits_cache(self):
        import json as _j
        import os
        import tempfile
        import reader_agent as ra
        old = ra.CACHE_PATH
        ra.CACHE_PATH = os.path.join(tempfile.mkdtemp(), "cache.json")
        try:
            text = "qwen4 500tok/s on RTX 5070 Ti, Q4_XS, 4k"
            payload = _j.dumps({"hardware": "RTX 5070 Ti", "model": "qwen4", "precision": "Q4_XS",
                                "quotes": {"hardware": "RTX 5070 Ti", "model": "qwen4",
                                           "precision": "Q4_XS", "context_tokens": "4k"},
                                "context_tokens": 4000,
                                "claims": [{"kind": "toks", "value": 500, "unit": "tok/s", "quote": "500tok/s"}]})
            calls = {"n": 0}

            def llm(_p):
                calls["n"] += 1
                return payload

            c1, i1, u1 = ra.read(text, llm=llm)
            c2, i2, u2 = ra.read(text, llm=llm)
            self.assertEqual(calls["n"], 1)
            self.assertTrue(u1 and u2)
            self.assertEqual(len(c1["claims"]), len(c2["claims"]))
        finally:
            ra.CACHE_PATH = old


class TestBenchHybrid(unittest.TestCase):
    """bench_ledger: エージェントは条件を読むだけ。--agent を受け、条件行を出す。"""

    def test_help_has_agent_and_conditions_line(self):
        import subprocess
        tool = os.path.join(os.path.dirname(__file__), "..", "bench_ledger.py")
        env = dict(os.environ, CLAIM_XRAY_LANG="ja")
        h = subprocess.run(["python3", tool, "--help"], capture_output=True, text=True, timeout=60, env=env)
        self.assertIn("--agent", h.stdout)
        r = subprocess.run(["python3", tool, "--card", "google/gemma-4-26B-A4B-it",
                            "--digest", "--offline", "--agent", "off"],
                           capture_output=True, text=True, timeout=120, env=env)
        self.assertEqual(r.returncode, 0)
        self.assertIn("条件", r.stdout)


class TestAggregateWindow(unittest.TestCase):
    """合計語は「その主張の近く」だけ見る。単流の数値を合計と誤認しない。"""

    ST = dict(act=35e9, w=70e9, kv_tok=1e6, kv_const=0.0, max_pos=None, mla=False)

    def _claim(self, text, quote, value):
        off = text.find(quote)
        return dict(kind="toks", quote=quote, value=value, unit="tok/s", offset=off,
                    context=text[max(0, off - 60):off + 60])

    def test_single_user_is_not_aggregate(self):
        import spot_check as sc
        text = ("Here's my 4x DGX Spark Recipe: * Single user: 257 tok/s median code (282 tok/s peak) "
                "* 2,015 tok/s total aggregate across 126 concurrent users")
        v, _ = sc.judge(self._claim(text, "257 tok/s", 257), text, self.ST)
        self.assertNotIn("合計", str(_))
        self.assertNotEqual(v, "判定不能")

    def test_total_still_aggregate(self):
        import spot_check as sc
        text = ("Here's my 4x DGX Spark Recipe: * Single user: 257 tok/s median code (282 tok/s peak) "
                "* 2,015 tok/s total aggregate across 126 concurrent users")
        v, why = sc.judge(self._claim(text, "2,015 tok/s", 2015), text, self.ST)
        self.assertEqual(v, "判定不能")
        self.assertTrue("合計" in why or "合算" in why, why)


class TestNoiseFloor(unittest.TestCase):
    """除外ノイズの件数は負にならない（エージェントが主張を足しても）。"""

    def test_noise_count_never_negative(self):
        import subprocess
        tool = os.path.join(os.path.dirname(__file__), "..", "spot_check.py")
        env = dict(os.environ, CLAIM_XRAY_LANG="ja")
        r = subprocess.run(["python3", tool, "--text", "1,856x faster. See 2026 roadmap.", "--agent", "off"],
                           capture_output=True, text=True, timeout=120, env=env)
        self.assertEqual(r.returncode, 0)
        self.assertNotIn("除外ノイズ: -", r.stdout)


class TestHypeForms(unittest.TestCase):
    """宣伝の言い回し（Tokens per Second / 途中で切れた投稿）。"""

    def test_tokens_per_second_and_no_duplicate(self):
        import spot_check as sc
        t = "Qwen3.8-27B at an Incredible 845 Tokens per Second"
        c = sc.dedupe_overlapping(sc.drop_bare_token_ctx(sc.extract(t), t))
        kinds = [x["kind"] for x in c]
        self.assertEqual(kinds.count("toks"), 1, c)
        self.assertNotIn("ctx", kinds, c)

    def test_bare_tokens_is_not_ctx(self):
        import spot_check as sc
        c = sc.extract("845 Tokens per Second")
        self.assertEqual([x for x in sc.drop_bare_token_ctx(c, "845 Tokens per Second") if x["kind"] == "ctx"], [])

    def test_output_tokens_are_not_context(self):
        import spot_check as sc
        t = "128k context, output 512 tokens, 5 tok/s"
        c = sc.drop_bare_token_ctx(sc.extract(t), t)
        self.assertEqual([x["value"] for x in c if x["kind"] == "ctx"], [128.0], c)

    def test_pricing_tokens_are_not_context(self):
        import spot_check as sc
        t = "1M tokens for $0.50"
        c = sc.drop_bare_token_ctx(sc.extract(t), t)
        self.assertEqual([x for x in c if x["kind"] == "ctx"], [])

    def test_aggregate_vs_single_in_one_bullet(self):
        import spot_check as sc
        st = dict(act=35e9, w=70e9, kv_tok=1e6, kv_const=0.0, max_pos=None, mla=False)
        t = "2,015 tok/s aggregate across 126 users vs 257 tok/s single user"
        c1 = dict(kind="toks", quote="2,015 tok/s", value=2015, unit="tok/s", offset=0, context=t)
        c2 = dict(kind="toks", quote="257 tok/s", value=257, unit="tok/s", offset=t.find("257 tok/s"), context=t)
        v1, w1 = sc.judge(c1, t, st)
        self.assertEqual(v1, "判定不能")
        self.assertTrue("合計" in str(w1) or "合算" in str(w1), w1)
        v2, w2 = sc.judge(c2, t, st)
        self.assertNotIn("合算", str(w2))
        self.assertNotIn("合計", str(w2))

    def test_truncated_post_is_flagged(self):
        import subprocess
        tool = os.path.join(os.path.dirname(__file__), "..", "spot_check.py")
        env = dict(os.environ, CLAIM_XRAY_LANG="ja")
        r = subprocess.run(["python3", tool, "--text", "New engine is here … pic.twitter", "--agent", "off"],
                           capture_output=True, text=True, timeout=120, env=env)
        self.assertIn("途中で切れて", r.stdout)


class TestPercentClaims(unittest.TestCase):
    """「+40% boost」「10X faster」「4% faster」を倍率として拾う。"""

    def test_percent_boost_is_ratio(self):
        import spot_check as sc
        c = sc.extract("Multi-GPU (+40%) boost")
        r = [x for x in c if x["kind"] == "ratio"]
        self.assertEqual(len(r), 1, c)
        self.assertAlmostEqual(r[0]["value"], 1.4, places=3)

    def test_capital_x_is_ratio(self):
        import spot_check as sc
        c = sc.extract("DGX Spark 10X faster")
        r = [x for x in c if x["kind"] == "ratio"]
        self.assertEqual([round(x["value"]) for x in r], [10], c)

    def test_percent_multiples_do_not_duplicate(self):
        import spot_check as sc
        t = "Outputs 4% faster"
        c = sc.dedupe_overlapping(sc.extract(t))
        self.assertEqual([x["kind"] for x in c], ["ratio"], c)


class TestTableColumnsAndQuant(unittest.TestCase):
    """表の列（Prompt/Decode）と、量子化ラベルをモデルと呼ばないこと。"""

    def test_table_prompt_column_is_prefill(self):
        import spot_check as sc
        t = ("Card | Model | Prompt (4K tokens) | Decode (story / code)\n"
             "Arc A750 8 GB | IQ3_XXS | about 58 tok/s | about 16 tok/s")
        st = dict(act=35e9, w=70e9, kv_tok=1e6, kv_const=0.0, max_pos=None, mla=False)
        off = t.find("58 tok/s")
        c = dict(kind="toks", quote="58 tok/s", value=58, unit="tok/s", offset=off,
                 context=sc.sentence_at(t, off), table=True)
        v, why = sc.judge(c, t, st)
        self.assertIn("prefill", str(why))
        off2 = t.find("16 tok/s")
        c2 = dict(kind="toks", quote="16 tok/s", value=16, unit="tok/s", offset=off2,
                  context=sc.sentence_at(t, off2), table=True)
        v2, why2 = sc.judge(c2, t, st)
        self.assertNotIn("prefill", str(why2))

    def test_quant_label_is_not_a_model(self):
        import reader_agent as ra
        text = "measured on IQ3_XXS at 4K context"
        card = {"hardware": None, "model": "IQ3_XXS", "precision": None, "batch": None,
                "baseline": None, "context_tokens": None, "single_stream": None,
                "speculation": {}, "claims": [],
                "quotes": {"model": "IQ3_XXS", "precision": None, "hardware": None,
                           "batch": None, "baseline": None, "context_tokens": None}}
        out, issues = ra.ground(card, text)
        self.assertIsNone(out.get("model"), issues)
        self.assertEqual(out.get("precision"), "IQ3_XXS")

    def test_device_count_is_not_a_ratio(self):
        import spot_check as sc
        c = [x for x in sc.extract("On 4x Radeon AI PRO R9700 a 32K prompt reads at 2,797 tok/s") if x["kind"] == "ratio"]
        self.assertEqual(c, [])


class TestMetaAndOcr(unittest.TestCase):
    """サイズ/メモリは判定対象外として別行。OCR不能は例外を出さない。"""

    def test_meta_line(self):
        import subprocess
        tool = os.path.join(os.path.dirname(__file__), "..", "spot_check.py")
        env = dict(os.environ, CLAIM_XRAY_LANG="ja")
        r = subprocess.run(["python3", tool, "--text", "Qwen3 0.6B on a 32GB card at 10 tok/s", "--agent", "off"],
                           capture_output=True, text=True, timeout=120, env=env)
        self.assertIn("メタ情報", r.stdout)
        self.assertIn("サイズ 1件", r.stdout)

    def test_ocr_missing_is_clean(self):
        import subprocess
        tool = os.path.join(os.path.dirname(__file__), "..", "spot_check.py")
        env = dict(os.environ, CLAIM_XRAY_LANG="ja")
        r = subprocess.run(["python3", tool, "--image", "/nope/x.png"], capture_output=True, text=True, timeout=120, env=env)
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Traceback", r.stdout + r.stderr)


class TestNoClaimFooter(unittest.TestCase):
    """判定できる主張が0件でも、自動出力の末尾マーカーを出す。"""

    def test_footer_without_claims(self):
        import subprocess
        tool = os.path.join(os.path.dirname(__file__), "..", "spot_check.py")
        env = dict(os.environ, CLAIM_XRAY_LANG="ja")
        r = subprocess.run(["python3", tool, "--text", "Template with 42 items and no speed figures.", "--agent", "off"],
                           capture_output=True, text=True, timeout=120, env=env)
        self.assertIn("ここまで自動出力", r.stdout)


class TestFalseContradictions(unittest.TestCase):
    """表の隣接セルや訓練スループットを「不成立」にしない（最も危険な誤り）。"""

    def test_pipe_table_is_not_a_pair(self):
        import spot_check as sc
        rows = sc.consistency_checks("64 | 60.9 (+7.4%)")
        self.assertEqual(rows, [])
        rows = sc.consistency_checks("0.0039 | 0.0111 | 97.1% | 2.9378 (+0.25%)")
        self.assertEqual(rows, [])

    def test_training_throughput_not_contradicted(self):
        import spot_check as sc
        t = ("| Model | System | GPUs | Precision | Sequence length | Tokens/s/GPU |\n"
             "| DeepSeek-V3 | DGX-GB300 | 256 | MXFP8 | 4,096 | 6,288 |")
        off = t.find("6,288")
        c = dict(kind="toks", quote="6,288", value=6288, unit="tok/s", offset=off,
                 context=sc.sentence_at(t, off), table=True)
        st = dict(act=37e9, w=74e9, kv_tok=1e6, kv_const=0.0, max_pos=None, mla=False)
        v, why = sc.judge(c, t, st)
        self.assertEqual(v, "判定不能")
        self.assertIn("訓練", why)


class TestNameSuffixes(unittest.TestCase):
    """モデル名の接尾辞（-2GB, E2B）をメモリ・サイズの主張と取り違えない。"""

    def test_repo_name_suffix_is_not_a_memory_claim(self):
        import spot_check as sc
        c = sc.extract("For the Q4_K_M version, see NVIDIA-Nemotron-3.5-Bolt-E2B-2GB.")
        self.assertEqual([x for x in c if x["kind"] in ("mem", "size")], [])

    def test_real_memory_is_still_a_claim(self):
        import spot_check as sc
        c = sc.extract("runs on a 32GB card")
        self.assertEqual([x["kind"] for x in c if x["kind"] == "mem"], ["mem"])


class TestBitsFromName(unittest.TestCase):
    """量子化は名前の接尾辞を優先（Int4 リポジトリを int8 と呼ばない）。"""

    def test_suffixes(self):
        import spot_check as sc
        self.assertEqual(sc.bits_from_name("Qwen/Qwen-72B-Chat-Int4"), "int4")
        self.assertEqual(sc.bits_from_name("Qwen/Qwen2-VL-2B-Instruct-GPTQ-Int4"), "int4")
        self.assertEqual(sc.bits_from_name("Qwen/Qwen-72B-Chat-Int8"), "int8")
        self.assertEqual(sc.bits_from_name("Qwen/Qwen4-35B-A3B-FP8"), "fp8")
        self.assertEqual(sc.bits_from_name("nvidia/Foo-NVFP4"), "nvfp4")
        self.assertIsNone(sc.bits_from_name("Qwen/Qwen4-35B-A3B"))


class TestBatchCue(unittest.TestCase):
    """「batch 1」は単流。batchの語があるだけで合算扱いにしない。"""

    def test_batch_one_is_single_stream(self):
        import spot_check as sc
        self.assertFalse(sc.is_batched("decode, batch 1"))
        self.assertFalse(sc.is_batched("b=1"))

    def test_batch_many_is_aggregate(self):
        import spot_check as sc
        self.assertTrue(sc.is_batched("batch 8"))
        self.assertTrue(sc.is_batched("b=8"))
        self.assertTrue(sc.is_batched("18 concurrent sessions"))

    def test_absurd_single_stream_still_contradicted(self):
        import spot_check as sc
        t = "On one DGX Spark, Qwen4 35B-A3B does 300 tok/s decode at 4k context, nvfp4, batch 1."
        c = [x for x in sc.extract(t) if x["kind"] == "toks"][0]
        st = sc.mx.model_stats("Qwen/Qwen4-35B-A3B", "nvfp4")
        v, why = sc.judge(c, t, st)
        self.assertEqual(v, "不成立", why)


class TestTrainingRatio(unittest.TestCase):
    """「学習速度3倍」を推論速度の比として判定しない（近接語だけで切り分ける）。"""

    def test_training_speed_ratio(self):
        import spot_check as sc
        t = "推論速度は約8倍。学習速度も3倍以上に向上。"
        c = [x for x in sc.extract(t) if x["kind"] == "ratio" and abs(x["value"] - 3) < 1e-6][0]
        v, why = sc.judge(c, t, None)
        self.assertEqual(v, "判定不能")
        self.assertIn("訓練", why)

    def test_inference_speed_is_not_training(self):
        import spot_check as sc
        t = "推論速度は約8倍。学習速度も3倍以上に向上。"
        c = [x for x in sc.extract(t) if x["kind"] == "ratio" and abs(x["value"] - 8) < 1e-6][0]
        _, why = sc.judge(c, t, None)
        self.assertNotIn("訓練", why)


if __name__ == "__main__":
    unittest.main(verbosity=2)