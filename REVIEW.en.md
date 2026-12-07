# Pre-release review

Two external models reviewed the pre-release tree. Findings and dispositions are below.
Internal paths, project names and endpoint addresses are redacted (`<...>`).

[日本語](REVIEW.md) | [中文](REVIEW.zh.md) | [한국어](REVIEW.ko.md)

> At review time the project was called claim-xray and the suite was 40/40. It is now box-xray with
> 64/64. Quotes are kept as written then.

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
