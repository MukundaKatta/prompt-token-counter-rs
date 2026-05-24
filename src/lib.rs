//! # prompt-token-counter
//!
//! Approximate token counts for LLM messages, system prompts, and tools.
//!
//! Most agent code needs to answer: "Will this request fit in the model's
//! context window?" The honest answers are vendor-specific (tiktoken for
//! OpenAI, Anthropic's counts API for Claude, sentencepiece for Llama).
//! The cheap-and-acceptable answer is `chars/4`, which is within ~15% for
//! English prose.
//!
//! [`TokenCounter`] wraps either approach behind one API.
//!
//! ## Quick example
//!
//! ```
//! use prompt_token_counter::TokenCounter;
//! use serde_json::json;
//!
//! let counter = TokenCounter::new();
//! assert_eq!(counter.count("Hello world"), 3); // 11/4 ceil
//!
//! let messages = vec![
//!     json!({"role": "system", "content": "You are helpful."}),
//!     json!({"role": "user", "content": [{"type": "text", "text": "hi"}]}),
//! ];
//! let _ = counter.count_messages(&messages);
//! ```
//!
//! ## BYO tokenizer
//!
//! ```
//! use prompt_token_counter::TokenCounter;
//! // Pretend tokenizer: one token per char.
//! let counter = TokenCounter::new().with_tokenizer(|s: &str| s.chars().count());
//! assert_eq!(counter.count("hello"), 5);
//! ```
//!
//! ## Budget check
//!
//! ```
//! use prompt_token_counter::{TokenCounter, FitsRequest, SystemSpec};
//! use serde_json::json;
//!
//! let counter = TokenCounter::new();
//! let result = counter.fits(FitsRequest {
//!     context_window: 200_000,
//!     system: Some(SystemSpec::Text("...".into())),
//!     messages: &[json!({"role": "user", "content": "..."})],
//!     tools: &[],
//!     reserved_output: 4096,
//! });
//! assert!(result.fits);
//! ```

#![deny(missing_docs)]

use serde_json::Value;

/// Default token estimate: `ceil(len / 4)`. Within ~15% for English prose.
pub fn chars_per_4_estimate(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let n = text.len();
    (n + 3) / 4
}

/// Outcome of [`TokenCounter::fits`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetResult {
    /// Whether `used <= context_window - reserved_output`.
    pub fits: bool,
    /// Total tokens summed across system + messages + tools.
    pub used: usize,
    /// `effective_budget - used`. Signed so callers can see how far over they are.
    pub remaining: i64,
    /// Echo of the input.
    pub context_window: usize,
    /// Echo of the input.
    pub reserved_output: usize,
}

/// System-prompt shape passed to [`TokenCounter::fits`].
///
/// Anthropic accepts both a flat string and an array of content blocks;
/// this enum mirrors that.
pub enum SystemSpec {
    /// Plain string system prompt.
    Text(String),
    /// Anthropic-shape content blocks.
    Blocks(Vec<Value>),
}

/// Named-args bundle for [`TokenCounter::fits`].
///
/// All fields are inputs. `messages` and `tools` accept borrowed slices so the
/// caller can keep ownership of large vectors.
pub struct FitsRequest<'a> {
    /// Model context window in tokens.
    pub context_window: usize,
    /// Optional system prompt (text or content-block list).
    pub system: Option<SystemSpec>,
    /// Conversation messages. Pass `&[]` if none.
    pub messages: &'a [Value],
    /// Tool definitions. Pass `&[]` if none.
    pub tools: &'a [Value],
    /// Tokens to subtract from `context_window` before checking fit.
    pub reserved_output: usize,
}

type TokenizeFn = Box<dyn Fn(&str) -> usize + Send + Sync>;

/// Approximate token counts for LLM messages, system prompts, and tools.
///
/// Construct with [`TokenCounter::new`], then chain builder methods.
pub struct TokenCounter {
    tokenizer: Option<TokenizeFn>,
    per_message_overhead: u32,
    per_tool_overhead: u32,
}

impl Default for TokenCounter {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for TokenCounter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenCounter")
            .field("tokenizer", &self.tokenizer.as_ref().map(|_| "<fn>"))
            .field("per_message_overhead", &self.per_message_overhead)
            .field("per_tool_overhead", &self.per_tool_overhead)
            .finish()
    }
}

impl TokenCounter {
    /// New counter with `chars/4` heuristic, 4 tokens per message, 8 per tool.
    pub fn new() -> Self {
        Self {
            tokenizer: None,
            per_message_overhead: 4,
            per_tool_overhead: 8,
        }
    }

    /// Install a BYO tokenizer. The closure receives a string slice and must
    /// return the token count. Wrap tiktoken, Anthropic's count-tokens
    /// endpoint, sentencepiece, etc.
    pub fn with_tokenizer<F>(mut self, f: F) -> Self
    where
        F: Fn(&str) -> usize + Send + Sync + 'static,
    {
        self.tokenizer = Some(Box::new(f));
        self
    }

    /// Override the per-message overhead (default 4).
    pub fn with_per_message_overhead(mut self, n: u32) -> Self {
        self.per_message_overhead = n;
        self
    }

    /// Override the per-tool overhead (default 8).
    pub fn with_per_tool_overhead(mut self, n: u32) -> Self {
        self.per_tool_overhead = n;
        self
    }

    /// Tokens in a single string. Routes through the installed tokenizer if
    /// any, otherwise falls back to [`chars_per_4_estimate`].
    pub fn count(&self, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        match &self.tokenizer {
            Some(f) => f(text),
            None => chars_per_4_estimate(text),
        }
    }

    /// Tokens in a list of role+content messages.
    ///
    /// Handles plain string `content` and Anthropic-shape arrays of content
    /// blocks (text, image, tool_use, tool_result, document). Each message
    /// adds `per_message_overhead` tokens of framing.
    pub fn count_messages(&self, messages: &[Value]) -> usize {
        let mut total: usize = 0;
        for msg in messages {
            total += self.per_message_overhead as usize;
            let content = msg.get("content");
            match content {
                Some(Value::String(s)) => total += self.count(s),
                Some(Value::Array(blocks)) => {
                    for block in blocks {
                        total += self.count_block(block);
                    }
                }
                Some(Value::Null) | None => {}
                Some(other) => total += self.count(&value_repr(other)),
            }
        }
        total
    }

    /// Tokens in a list of tool definitions.
    ///
    /// Walks `name`, `description`, and the JSON-serialized schema. Accepts
    /// both Anthropic-shape `input_schema` and OpenAI-shape `parameters`.
    /// Each tool adds `per_tool_overhead` tokens.
    pub fn count_tools(&self, tools: &[Value]) -> usize {
        let mut total: usize = 0;
        for tool in tools {
            total += self.per_tool_overhead as usize;
            let name = tool
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("");
            let desc = tool
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
            // Anthropic uses `input_schema`; OpenAI uses `parameters`.
            // Prefer input_schema; fall back to parameters; fall back to {}.
            let schema_owner = tool
                .get("input_schema")
                .or_else(|| tool.get("parameters"))
                .cloned()
                .unwrap_or(Value::Object(Default::default()));
            total += self.count(name);
            total += self.count(desc);
            let schema_str = serde_json::to_string(&schema_owner)
                .unwrap_or_else(|_| value_repr(&schema_owner));
            total += self.count(&schema_str);
        }
        total
    }

    /// Tally system + messages + tools and check against the budget.
    ///
    /// `reserved_output` is subtracted from `context_window` before the
    /// check. `remaining` is `i64` so the caller can see how far over the
    /// budget the request is when it doesn't fit.
    pub fn fits(&self, req: FitsRequest<'_>) -> BudgetResult {
        let FitsRequest {
            context_window,
            system,
            messages,
            tools,
            reserved_output,
        } = req;

        let mut used: usize = 0;
        match system {
            Some(SystemSpec::Text(s)) => used += self.count(&s),
            Some(SystemSpec::Blocks(blocks)) => {
                for block in &blocks {
                    used += self.count_block(block);
                }
            }
            None => {}
        }
        used += self.count_messages(messages);
        used += self.count_tools(tools);

        let effective_budget = context_window.saturating_sub(reserved_output);
        let remaining = effective_budget as i64 - used as i64;
        BudgetResult {
            fits: used <= effective_budget,
            used,
            remaining,
            context_window,
            reserved_output,
        }
    }

    /// Count a single content block. Public for callers building custom
    /// block streams; mirrors the dispatch used in `count_messages`.
    fn count_block(&self, block: &Value) -> usize {
        if let Value::String(s) = block {
            return self.count(s);
        }
        let obj = match block.as_object() {
            Some(o) => o,
            None => return self.count(&value_repr(block)),
        };
        let btype = obj.get("type").and_then(Value::as_str);
        match btype {
            Some("text") => {
                let t = obj.get("text").and_then(Value::as_str).unwrap_or("");
                self.count(t)
            }
            // Flat overhead — real vendor cost is image-size-specific.
            Some("image") => 256,
            Some("tool_use") => {
                let name = obj.get("name").and_then(Value::as_str).unwrap_or("");
                let input = obj.get("input").cloned().unwrap_or(Value::Null);
                let input_str = serde_json::to_string(&input)
                    .unwrap_or_else(|_| value_repr(&input));
                self.count(name) + self.count(&input_str) + 8
            }
            Some("tool_result") => {
                let content = obj.get("content");
                let inner = match content {
                    Some(Value::String(s)) => self.count(s),
                    Some(Value::Array(blocks)) => {
                        blocks.iter().map(|b| self.count_block(b)).sum()
                    }
                    Some(Value::Null) | None => 0,
                    Some(other) => self.count(&value_repr(other)),
                };
                inner + 4
            }
            // Placeholder flat overhead, like the Python lib.
            Some("document") => 1024,
            _ => self.count(&value_repr(block)),
        }
    }
}

/// Minimal repr for unknown JSON shapes. Mirrors Python's `repr(dict)`
/// closely enough that `chars/4` lands in the same ballpark.
fn value_repr(v: &Value) -> String {
    v.to_string()
}
