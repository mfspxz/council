# COUNCIL — LLM council pattern for high-stakes judgments

**Source:** Karpathy ("I kind of refer to all these models as my LLM council" —
ask all of them the same question, compare) via karp-analysis lensA #7 /
lensB steal #1. Work order WO-COUNCIL.

## When to use

High-stakes judgments where a single model's answer is not enough:

- **Adversarial verdicts** — accept/reject a wave, release gate, red-team claim
- **Pricing** — rate cards, quotes, what to charge
- **Outreach copy** — cold emails, proposals, public-facing text
- Any decision where the cost of being wrong exceeds the cost of 2-3 extra calls

Do NOT use for observations (the shell can prove those — burn nothing),
codegen (DeepSeek leaks CoT; use the factory's proven path), or trivia.

## The pattern

1. **One prompt, N providers.** Same prompt byte-for-byte to 2-3 providers
   (default: `groq` + `deepseek` + `ai-router` — fast/free, paid-prose,
   free-critique lanes).
2. **Force a verdict line.** End the prompt with:
   `End your response with exactly one line: VERDICT: <verdict in ≤20 words>`
   Verdict splits are first-class findings; prose agreement without verdict
   agreement is suspect.
3. **Diff, don't average.** The runner computes pairwise Jaccard agreement
   over normalized token sets. Pairs below `--threshold` (default 0.35) are
   `divergence` findings. Verdict mismatches are `verdict-split` findings.
   Provider failures are `provider-error` findings — never silently dropped.
4. **Disagreement is the product.** A unanimous council taught you nothing a
   single model couldn't. Read the findings, not the consensus.
5. **Adjudicate.** When ground truth arrives, run
   `council adjudicate --run <dir> --truth "..."` — this feeds the
   council-vs-single accuracy ledger in `~/workspace/model-behavior/LEDGER.md`
   and `accuracy.json`. The council earns its keep by measured accuracy,
   not by feeling rigorous.

## Runner

`~/workspace/council/` — Rust, std-only, zero dependencies.

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release --offline   # once

./target/release/council run --prompt prompt.txt \
  --providers groq,deepseek,ai-router \
  --max-tokens 512 --temperature 0.2

./target/release/council adjudicate --run runs/<ts> --truth "raise to $40/hr"
```

Receipts land in `runs/<utc-ts>/`: `prompt.txt`, `answers/<provider>.txt`,
`council.json` (sha256'd). Every run appends to the model-behavior ledger.

## Credentials

Surrogates only, via the authd unix socket (same protocol as the workspace
`dynamic_credentials.py`). ai-router additionally honors
`~/workspace/keys/ROUTER_KEY` first, per its skill's sanctioned lookup
order. No raw keys in code, args, logs, or receipts. Ever.

## Provider notes (measured, 2026-10-10/11)

- **groq** (`qwen/qwen3.8-27b`): fast (~1-3s), clean instruction-following.
  Requires browser-like User-Agent (Cloudflare 1010 otherwise).
- **deepseek** (`deepseek-flash`): paid — prose only, ≤6 RPM per process,
  hard stop on 429/402, no retries. Known to return reasoning-only empties;
  the runner treats empty content as fail-closed error.
- **ai-router** (`openrouter/free`): free failover router, ~9s typical.
  The critique lane.
