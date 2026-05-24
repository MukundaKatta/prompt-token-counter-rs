# prompt-token-counter

[![Crates.io](https://img.shields.io/crates/v/prompt-token-counter.svg)](https://crates.io/crates/prompt-token-counter)
[![Documentation](https://docs.rs/prompt-token-counter/badge.svg)](https://docs.rs/prompt-token-counter)
[![License](https://img.shields.io/crates/l/prompt-token-counter.svg)](https://crates.io/crates/prompt-token-counter)

**Approximate token counts for LLM messages, system prompts, and tools.** One dep (`serde_json`), BYO tokenizer.

```rust
use prompt_token_counter::{TokenCounter, FitsRequest, SystemSpec};
use serde_json::json;

// chars/4 heuristic, ~15% accurate for English prose
let counter = TokenCounter::new();

counter.count("Hello world");
counter.count_messages(&[
    json!({"role": "system", "content": "..."}),
    json!({"role": "user", "content": [{"type": "text", "text": "..."}]}),
]);
counter.count_tools(&[json!({
    "name": "search",
    "description": "search the web",
    "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
})]);

let result = counter.fits(FitsRequest {
    context_window: 200_000,
    system: Some(SystemSpec::Text("you are helpful".into())),
    messages: &[json!({"role": "user", "content": "..."})],
    tools: &[],
    reserved_output: 4096,
});
// BudgetResult { fits, used, remaining, context_window, reserved_output }
```

**Need exact counts?** Pass a tokenizer closure.

```rust
use prompt_token_counter::TokenCounter;

// Hook up tiktoken / Anthropic count-tokens / sentencepiece behind one closure.
let counter = TokenCounter::new()
    .with_tokenizer(|s: &str| my_tokenizer::count(s));
```

The closure receives a `&str` and returns `usize`. Wrap whatever counts tokens for your model.

## Why

Three quarters of agent code lives downstream of one question: "Will this fit?" The honest answers are vendor-specific. The cheap answer (`chars/4`) is within ~15% for English prose and good enough for budget gates that fail open at 10–20% headroom.

`prompt-token-counter` handles the bookkeeping — sums system + messages + tools, accounts for content blocks (text, image, tool_use, tool_result, document), subtracts reserved output — behind one API that swaps cheap-vs-exact via a closure.

## Install

```toml
[dependencies]
prompt-token-counter = "0.1"
```

## API

```rust
use prompt_token_counter::{
    TokenCounter, FitsRequest, SystemSpec, BudgetResult, chars_per_4_estimate,
};

// builder
TokenCounter::new()
    .with_tokenizer(|s: &str| /* usize */ 0)
    .with_per_message_overhead(4)
    .with_per_tool_overhead(8);

// atoms
counter.count(text);
counter.count_messages(&messages);  // &[serde_json::Value]
counter.count_tools(&tools);        // &[serde_json::Value]

// all-in-one
counter.fits(FitsRequest {
    context_window: usize,
    system: Option<SystemSpec>,      // Text(String) | Blocks(Vec<Value>)
    messages: &[Value],
    tools: &[Value],
    reserved_output: usize,
}) -> BudgetResult;
```

`BudgetResult { fits, used, remaining, context_window, reserved_output }`. `remaining` is `i64` so callers can see how far over they are.

## Content-block accounting

| Block type     | Counted as                                  |
| -------------- | ------------------------------------------- |
| `text`         | `count(block.text)`                         |
| `image`        | flat 256 tokens                             |
| `tool_use`     | `count(name) + count(json(input)) + 8`      |
| `tool_result`  | inner content + 4                           |
| `document`     | flat 1024 tokens                            |

These are placeholders that track the Python sibling — replace with exact counts via `with_tokenizer` when it matters.

## Companion crates

- [`prompt-cache-warmer-rs`](https://github.com/MukundaKatta/prompt-cache-warmer-rs) — warm system prompts whose token cost you just measured.
- [`agentfit-rs`](https://github.com/MukundaKatta/agentfit-rs) — once you know you don't fit, truncate to fit.
- [`claude-cost`](https://github.com/MukundaKatta/claude-cost) — turn the token counts the API actually returned into dollars.

## License

MIT OR Apache-2.0
