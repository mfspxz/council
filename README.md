# council

Karpathy's "LLM council" as a lane tool: same prompt to 2-3 providers,
deterministic disagreement analysis, findings as receipts, council-vs-single
accuracy tracked in the model-behavior ledger.

Rust, std-only, zero dependencies. See [COUNCIL-PATTERN.md](COUNCIL-PATTERN.md)
for the lane pattern (when to convene a council, how to read findings).

## Build

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --offline            # dev
cargo build --release --offline  # lane use
cargo test --offline             # 29 tests
```

## Use

```sh
./target/release/council run --prompt prompt.txt [--system sys.txt] \
  [--providers groq,deepseek,ai-router] [--max-tokens 512] \
  [--temperature 0.2] [--threshold 0.35] [--timeout 120] \
  [--out runs/manual-1] [--model-deepseek deepseek-v4-pro]

./target/release/council adjudicate --run runs/<ts> \
  --truth "raise to $40/hr" [--rationale "..."]
```

Prompts that want verdict comparison must ask for the verdict line:

```
End your response with exactly one line:
VERDICT: <your verdict in ≤20 words>
```

## Layout

- `src/main.rs` — CLI, fan-out, receipts, ledger + accuracy writes
- `src/council.rs` — deterministic agreement/disagreement analysis
- `src/providers.rs` — provider specs, OpenAI-compatible bodies, curl calls
- `src/authd.rs` — credential surrogate fetch (hsurr:* only, never raw keys)
- `src/json.rs` — minimal std-only JSON parser/writer
- `runs/` — receipts (`council.json`, `prompt.txt`, `answers/`)
- `accuracy.json` — council-vs-single record (truth filled by `adjudicate`)

## Acceptance (2026-10-11)

Ran end-to-end on a real judgment prompt (Squarespace tutoring pricing,
$30/hr — the open Kathleen Collins thread) across groq + deepseek-flash +
ai-router. Disagreements recorded as findings with receipts; model-behavior
ledger entry appended. See `runs/` and LEDGER.md.
