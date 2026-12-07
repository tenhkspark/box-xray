#!/usr/bin/env python3
"""6つの拒否テスト。機械が「正しく拒否する」ことだけを見る。"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import bench_ledger as bl  # noqa: E402

PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name} {detail}")


def rec(quote, value=82.4, unit="%", model="ModelA", bench="mmlu"):
    return dict(model=model, bench_raw="MMLU", bench=bench, value=value, unit=unit,
                direction="higher", shots="5-shot", tool="no", thinking="off", subset="不明",
                source=dict(table=0, row=0, col=1), quotes=dict(bench="MMLU", value=quote, cond=""),
                verdict="可", reason="")


print("[1] 引用がセル外 → 棄却")
ok, why = bl.verify(rec("79.1"), "82.4")
check("別的セルの引用を棄却", (not ok) and why == "棄却:引用がセル外", why)

print("[2] 部分一致 → 棄却（82 は 82.4 の部分列だが数値が違う）")
ok, why = bl.verify(rec("82"), "82.4")
check("部分一致を棄却", (not ok) and why == "棄却:数値不一致", why)

print("[3] 範囲外 → 棄却")
v, u, _ = bl.parse_value("182.4%")
ok, why = bl.verify(rec("182.4%", value=v, unit=u), "182.4%")
check("範囲外を棄却", (not ok) and why == "棄却:範囲外", why)

print("[4] 同じモデル・同じベンチで値が違う → 重複として棄却")
a = rec("82.4", value=82.4)
b = rec("79.1", value=79.1, model="ModelA")
rs = bl.mark_duplicates([a, b])
check("重複を棄却", all(r["verdict"] == "不可" and r["reason"] == "棄却:重複" for r in rs),
      [(r["verdict"], r["reason"]) for r in rs])

print("[5] 結合セル（空セル） → 要確認:表構造")
tab = dict(idx=0, header=["Benchmark", "ModelA", "ModelB"], rows=[["MMLU", "", "82.4%"]],
           line_start=0, line_end=3,
           raw=["| Benchmark | ModelA | ModelB |", "|---|---|---|", "| MMLU | | 82.4% |"])
recs, issues = bl.build_records(tab, "")
check("表構造を要確認に落とす", (len(recs) == 0) and any("空セル" in i for i in issues), issues)

print("[6] 条件が読めない → 不明:条件")
tab2 = dict(idx=0, header=["Benchmark", "ModelA"], rows=[["MMLU", "82.4%"]],
            line_start=0, line_end=3, raw=["| Benchmark | ModelA |", "|---|---|", "| MMLU | 82.4% |"])
recs2, issues2 = bl.build_records(tab2, "")
check("条件不明は参考に落とす（同一表内だけ比較可）",
      len(recs2) == 1 and recs2[0]["verdict"] == "参考" and recs2[0]["reason"] == "不明:条件",
      [(r["verdict"], r["reason"]) for r in recs2])

print("[8] セルに数値が2つ（区間・n） → 要確認:複数数値")
v, u2, raw2 = bl.parse_value("82.4 ± 1.2")
tab3 = dict(idx=0, header=["Benchmark", "ModelA"], rows=[["MMLU", "82.4 ± 1.2"]],
            line_start=0, line_end=3, raw=["| Benchmark | ModelA |", "|---|---|", "| MMLU | 82.4 ± 1.2 |"])
recs3, _ = bl.build_records(tab3, "")
check("複数数値を要確認に落とす",
      u2 == "ambiguous" and any(r["reason"] == "要確認:複数数値" for r in recs3), (u2, recs3))

print("[9] 別名の誤正規化（MMLU と MMLU-Pro は別物）")
check("MMLU と MMLU-Pro を区別",
      bl.normalize_bench("MMLU") == "mmlu" and bl.normalize_bench("MMLU-Pro") == "mmlu_pro",
      (bl.normalize_bench("MMLU"), bl.normalize_bench("MMLU-Pro")))

print("[7] 陽性: 条件が既知で一致 → 比較可")
a = rec("82.4", value=82.4, model="ModelA")
b = rec("79.1", value=79.1, model="ModelB")
for r in (a, b):
    r["repo"] = "x"
pairs = bl.compare_records([a, b])
check("条件既知なら比較可", len(pairs) == 1 and pairs[0][2] in ("同一表", "条件一致"), pairs)

print("[10] 文脈長をパラメータ数と誤認しない # fix:PSEUDO-M")
import spot_check as sc
check("1M tokens はパラメータ数にしない", sc.pseudo_model("1M tokens context") is None)
check("paper600m は規模として読む", (sc.pseudo_model("paper600m benchmark") or {}).get("act") == 600e6)

print("[11] データセンターGPUの帯域が引ける # fix:HW-KEY")
import model_xray as mx2
check("H200 の帯域がある", mx2.HW.get("h200", {}).get("bw") == 4800)
check("H100/A100/B200 もある", all(k in mx2.HW for k in ("h100", "a100", "b200")))

print("[12] 誤検出の型 # fix:RATIO-PPL # fix:TPM-UNIT # fix:KV-UNKNOWN")
import spot_check as sc2
ptext = "the paper's PPL gap (22.38 -> 29.91, 1.34x) is larger here"
rec = dict(kind="ratio", value=1.34, unit=None, quote="1.34x", offset=ptext.index("1.34x"))
v, why = sc2.judge(rec, ptext, None)
check("PPLの比を速度として判定しない", v == "判定不能" and "品質" in why, (v, why))
rec2 = dict(kind="toks", value=5140.0, unit=None, quote="5,140 tok/s", offset=0,
            context="TPM(state) tok/s/GiB | 5,140 tok/s")
v2, why2 = sc2.judge(rec2, "x " * 20, None)
check("tok/s/GiB を速度として判定しない", v2 == "判定不能" and "メモリ効率" in why2, (v2, why2))
rec3 = dict(kind="ratio", value=8.0, unit=None, quote="8x", offset=0, context="speed 8x faster")
st0 = dict(act=6e8, w=1.2e9, kv_tok=0.0, kv_const=0.0, max_pos=None)
v3, why3 = sc2.judge(rec3, "ctx 32k tokens " + "x" * 40, st0)
check("KV不明ならKV由来の上限を出さない", v3 == "判定不能" and "KV" in why3, (v3, why3))

print("[13] 精度が書かれていない時の越境 # fix:PRECISION")
st_p = dict(act=6e8, w=1.2e9, kv_tok=0.0, kv_const=0.0, max_pos=None)
rec4 = dict(kind="toks", value=5140.0, unit=None, quote="5,140 tok/s", offset=0, context="NVIDIA H200 measured 5,140 tok/s")
v4, why4 = sc2.judge(rec4, "NVIDIA H200 measured 5,140 tok/s", st_p)
check("bf16上限超えでもfp8内なら判定不能", v4 == "判定不能" and "fp8" in why4, (v4, why4))

print("[14] モデル名の結び付けと結論の出し分け # fix:BIND # fix:HEADLINE")
sp_b = sc2.bind_model("DeepSeek V4.1 Flash on four DGX Sparks, 1M context")
check("本文からモデルを結ぶ", (sp_b or {}).get("name") == "DeepSeek V4.1 Flash" and sp_b["kv_tok"] == 1024)
rows_u = [("x", "判定不能", "モデルが特定できない（倍率の分母が決まらない）")] * 4
h = sc2.headline(rows_u, model_known=False)
check("未同定は相手のせいにしない", "モデルを特定できていません" in h and "条件が書かれていません" not in h, h)
rows_s = [("x", "判定不能", "TTFT/prefillの倍率で、帯域モデル（decode前提）の適用外")] * 4
h2 = sc2.headline(rows_s, model_known=True)
check("守備範囲外は再現未実施と書く", "再現しないと決められない" in h2, h2)

print("[15] 容量の算術（何本の文脈が載るか） # fix:CAP")
st_c = dict(kv_tok=1024, kv_const=0.0, act=3e9, w=3e9, max_pos=1048576)
ok_txt = "KV pool 10.5 GiB holds 11 full 1M contexts"
rows_c = sc2.capacity_checks(ok_txt, st_c)
check("KVプールと本数の算術が合う", any(v == "成立" for _, v, _ in rows_c), rows_c)
bad_txt = "KV pool 10.5 GiB holds 100 full 1M contexts"
rows_b = sc2.capacity_checks(bad_txt, st_c)
check("合わない本数は不可能", any(v == "不成立" for _, v, _ in rows_b), rows_b)

print("[16] 重みが不明でも落ちない # fix:W-NONE")
st_w = dict(kv_tok=1024, kv_const=0.0, act=3e9, w=None, max_pos=1048576)
rec_w = dict(kind="ratio", value=4.0, unit=None, quote="4x", offset=0, context="4x faster at 32k tokens")
v_w, why_w = sc2.judge(rec_w, "4x faster at 32k tokens " + "x" * 30, st_w)
check("重み不明なら判定不能で止まる", v_w == "判定不能" and "重みが不明" in why_w, (v_w, why_w))

print("[17] KVプールの総トークンを文脈長と誤認しない # fix:POOL-CTX")
txt_p = "KV pool, startup line 4,765,898 tokens (holds 5 at once)"
rec_p = dict(kind="ctx", value=4765898, unit=None, quote="4,765,898 tokens",
             offset=txt_p.index("4,765,898"), context=txt_p)
v_p, why_p = sc2.judge(rec_p, txt_p, st_c)
check("プール総量は文脈長として判定しない", v_p is None, (v_p, why_p))

print("[18] 計測値の文書を「意味がない」と言わない # fix:MEASURE")
rows_m = [({"kind": "toks"}, "判定不能", "重みが不明（実測のKVしか無い）ので、帯域の上限が出せない")] * 5
hm = sc2.headline(rows_m, model_known=True)
check("計測値の列挙として言い分ける", "再現しないと決められない" in hm, hm)

print("[19] 判定を3つの使い方に分ける # fix:USAGE")
check("検証通過は単体で信頼", sc2.usage({}, "成立", "") == "単体:信頼")
check("計測値は再現未実施", sc2.usage({"kind": "toks"}, "判定不能", "重みが不明（実測のKVしか無い）ので、帯域の上限が出せない") == "再現:未実施")
check("条件不足は比較不可", sc2.usage({"kind": "pct"}, "判定不能", "ベンチ（MMLU）だが、条件（shot/tool/thinking）が書かれていない") == "比較:不可")

print("[20] 合算の文脈長と、表の行番号 # fix:CTX-AGG # fix:INDEX-PAIR")
txt_a = "The boot log reported room for ~16M tokens (~26.7 GB per rank)"
rec_a = dict(kind="ctx", value=16.0, unit="M", quote="16M tokens", offset=txt_a.index("16M tokens"), context=txt_a)
v_a, _ = sc2.judge(rec_a, txt_a, st_c)
check("KV容量の合算を文脈長にしない", v_a is None, v_a)
rows_i = sc2.consistency_checks("| 1 | 46.3 | 52.1 (+13%) |")
check("表の行番号を数値の組にしない", len(rows_i) == 0, rows_i)

print("[21] 並列・prefill・掛け算の取りこぼし # fix:BATCH-WORD # fix:PREFILL # fix:MULT")
check("concurrent を並列と読む", sc2.is_batched("At 18 concurrent sessions, ~282 tok/s") is True)
check("×8 を並列と読む", sc2.is_batched("| ×8 | 231.4 tok/s") is True)
check("×1 は単流", sc2.is_batched("| ×1 | 93 tok/s") is False)
txt_pf = "### Prefill Throughput\n\n| Context | ... |\n| 256K | 262,195 | 4,526.9 tok/s |"
rec_pf = dict(kind="toks", value=4526.9, unit=None, quote="4,526.9 tok/s",
              offset=txt_pf.index("4,526.9 tok/s"), context="| 256K | 262,195 | 4,526.9 tok/s |")
v_pf, why_pf = sc2.judge(rec_pf, txt_pf, None)
check("prefillの表は帯域で判定しない", v_pf == "判定不能" and "prefill" in why_pf, (v_pf, why_pf))

print("[22] JSONのKV内訳の算術 # fix:KVCALC")
txt_kv = '{"prefill_ms":1.42,"decode_ms":3.18,"tokens_per_sec":10062.89,"global_kv_bytes":4096,"local_kv_bytes":6144,"vanilla_equivalent_kv_bytes":131072,"kv_reduction_ratio":12.8}'
rows_kv = sc2.kv_unit_checks(txt_kv)
check("KV削減比の算術が合う", len(rows_kv) == 1 and rows_kv[0][1] == "成立", rows_kv)

print("[23] トイモデルの数字を性能として扱わない # fix:TOY")
txt_toy = "Generate a runnable toy PHOTON model. tokens_per_sec: 10062.89"
check("toy を検出", sc2.toy_evidence(txt_toy) is not None)
check("実モデルの文書は toy でない", sc2.toy_evidence("Gemma 4 26B on DGX Spark: 62.9 tok/s") is None)

print("[24] 配布物の記載 # fix:DIST")
check("repo_from_text がHFのURLを拾う", sc2.repo_from_text("https://huggingface.co/a/b", None) == "a/b")
check("base_model を拾う", sc2.repo_from_text("base_model: isichan-ai/Inkling-2-Mini-Unlock-GGUF", None) == "isichan-ai/Inkling-2-Mini-Unlock-GGUF")

print("[25] configの上限を絶対の上限としない # fix:CTX-EXT")
st_e = dict(kv_tok=1024, kv_const=0.0, act=3e9, w=3e9, max_pos=262144)
txt_e = "This model supports 1M context via YaRN rope scaling."
rec_e = dict(kind="ctx", value=1000000.0, unit=None, quote="1M context",
             offset=txt_e.index("1M context"), context=txt_e)
v_e, why_e = sc2.judge(rec_e, txt_e, st_e)
check("rope拡張なら不可能にしない", v_e == "判定不能" and ("拡張" in why_e or "成立" in why_e), (v_e, why_e))


# --- 常駐重みと読む量の分離（MoEで「載るか」を誤らない） ---
import model_xray as mx  # noqa: E402

st_fit = dict(w=3.0e9, w_all=5.68e10, kv_tok=10240, kv_const=0, max_pos=None)
cap = mx.hw_capacity(st_fit, "gb10", 1)
check("VRAM判定は常駐重みで行う（読む量ではない）", 3e6 < cap["ctx"] < 6e6, str(cap["ctx"]))
st_old = dict(w=3.0e9, kv_tok=10240, kv_const=0, max_pos=None)
cap_old = mx.hw_capacity(st_old, "gb10", 1)
check("w_all が無い旧dictでも落ちない", cap_old["ctx"] > cap["ctx"], str((cap_old["ctx"], cap["ctx"])))



# --- 判定不能の理由分類（なぜ決められないかを出す） ---
check("prefill は守備範囲外に分類", sc2.reason_class("prefillの処理速度で、decodeの帯域上限とは別物").startswith("守備範囲外"))
check("英語の理由も分類できる", sc2.reason_class("The model cannot be identified") == "モデルが特定できない")
check("未知の理由はその他", sc2.reason_class("something else entirely") == "その他")

print(f"\n{PASS}/{PASS + FAIL}")
sys.exit(0 if FAIL == 0 else 1)