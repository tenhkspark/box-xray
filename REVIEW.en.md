# Pre-release review

Two external models reviewed the pre-release tree. Findings and dispositions are below.
Internal paths, project names and endpoint addresses are redacted (`<...>`).

[日本語](REVIEW.md) | [中文](REVIEW.zh.md) | [한국어](REVIEW.ko.md)

> At review time the project was called claim-xray and the suite was 40/40. It is now box-xray with
> 113/113. Quotes are kept as written then.

## Seat 1: Grok 4.7 (xAI)

> ① `analyze.py` still has a dead `if False` branch and a `--llm` flag that cannot be turned off
> (`store_true` with `default=True`, and the entry point always passes it). `--help` carries a
> project-specific example, the image path depends on an internal script, and MIT is claimed.
> ② The README's statements ("fetches only huggingface.co / github.com", "cache under
> `~/.cache/claim-xray/`", "`--llm` is optional") do not match the implementation: it fetches
> arbitrary URLs and `publish.twitter.com`, caches to two other locations, and the entry point
> always enables the LLM.
> ③ There is no host pinning and no redirect refusal, and the text it fetches (including pasted PRs
> and unpublished notes) is always sent to `<local LLM endpoint>`.
>
> Verdict: do not publish yet.

## Seat 2: Gemini Neon (Gemini web UI)

> ① The four verdicts (single-value reliable / not comparable / not reproduced / contradicted) mix
> three different axes into one list, and the boundary between "not comparable" and "contradicted"
> looks ambiguous.
> ② "Network access is only huggingface.co and github.com" conflicts with the optional LLM request
> and with fetching articles and images; it invites the reader to believe nothing leaves the host.
> ③ Redirects could reach hosts outside the allow-list (SSRF), and enabling the optional LLM sends
> unpublished PRs and images to that endpoint.
>
> Verdict: publishable after fixing the network statement and adding a privacy note.

## Dispositions

| # | Finding | Disposition |
|---|---|---|
| 1 | `--llm` on by default; entry point always sends text to the local endpoint | **Adopted.** `--llm` defaults to off; the entry point only passes it when asked |
| 2 | README network/cache statements wrong | **Adopted.** Rewritten as "Network and privacy": fetches only the URL you pass (http(s)), lists the hosts, the two cache locations, and that `--llm` is local-only and off by default |
| 3 | Dead `if False` branch | **Adopted.** Removed |
| 4 | Project-specific text in `--help` | **Adopted.** Generalized |
| 5 | Image path depends on an internal script | **Adopted.** Looks for a sibling script or `CLAIM_XRAY_OCR`, else tells the user to use `--text` |
| 6 | SSRF via redirects | **Partly adopted.** Scheme restricted to http(s); host pinning rejected because model cards legitimately redirect to a CDN. Documented "pass only URLs you trust" |
| 7 | LICENSE missing | **Rejected (factually wrong).** `LICENSE` (MIT) is present and committed |
| 8 | The four verdicts mix axes | **Rejected for release purposes.** They answer different questions (can I use this value / can I compare it / was it reproduced / does arithmetic forbid it); the README explains each |

After adopting the fixes, the full check suite was re-run three times: tests 40/40, fresh-clone run
passes, leak scan 0, determinism hash identical.


## 2026-12-08: pre-release review (Gemini Neon, three rounds)

Before publishing, Neon was asked three times. Round 1 (before the fixes) found six issues; round 2 said
do not ship; round 3 said ship. Every finding was checked against the actual files.

- **Round 1**: PDF bytes read as text (control characters, bare multipliers, years taken as claims) → adopted
  (real PDF extraction, sanitising, noise rules). Paper mode hid arithmetic contradictions → adopted (a
  contradiction count gets its own conclusion). Missing toy synonyms → adopted. Narrow quality window → partially
  adopted (sentence scope; column layout stays a documented limit). No column-break detection → adopted
  (compare both pdftotext modes by content and warn). No boundary between the tool and hand calculations →
  adopted (an end-of-automatic-output marker).
- **Round 2 (do not ship)**: the layout score structurally preferred plain text, so the breakage warning never
  fired → adopted. Replaced with non-space characters, numeric tokens, short-line and merged-column ratios;
  a candidate losing 2% or more of its numeric tokens is not chosen.
- **Round 3 (ship)**: tie-breaking, local table breakage and the `103 ×` annotation → adopted or documented.
  Added an absolute floor for token gaps, a warning when `-layout` merges columns, and no automatic judgement
  of flattened powers of ten.
- **Separate pre-publication review**: value/quote mixups, offload counted twice, a fixed `/tmp` path, stale
  test counts, `measured --lang` missing, fixture licences → all adopted; regression tests now go through `extract()`.

Not adopted: dropping `103 ×` as noise. It is the paper's own claim (10^3×); it stays, annotated, and is never judged.

## 2026-12-08: Translation review (Gemini Neon)

Neon (`gemini-4-neon-medium`) reviewed the en/zh/ko README/AGENTS and 110 CLI strings; every suggestion was applied only after a verbatim match was confirmed by machine.

- Docs: 40 items, all applied (2 reworded by us: "本地服务", "扫描").
- CLI: 30 of 40 applied plus 3 hand fixes. **Rejected**: "投機→투기" (collides with financial speculation; keep `추측(디코딩)`), "いちばん開いている→差距最大" (meaning reversed), "条件が揃っている→일치" (source means satisfied), individual "【】→[]" (converted all English strings at once for consistency).
- Cleanup: en `【】`→`[]` (7 strings), zh `算数`→`算术` / `台帐`→`台账`, ko `수계산`→`직접 검산`, `추측 내역`→`추측 디코딩 내역`, and removal of leftover Japanese labels (`比較:不可` etc.).
- Verification: tests 124/124, acceptance PASS (12 sources × 48 claims × 4 languages), `check-hybrid.sh` green.
