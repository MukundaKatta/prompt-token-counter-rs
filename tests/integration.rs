//! End-to-end behavior checks mirroring the Python test suite, plus a few
//! Rust-only edge cases (negative remaining, builder defaults).

use prompt_token_counter::{
    chars_per_4_estimate, BudgetResult, FitsRequest, SystemSpec, TokenCounter,
};
use serde_json::{json, Value};

// ---- chars_per_4_estimate -----------------------------------------------

#[test]
fn chars_per_4_empty_is_zero() {
    assert_eq!(chars_per_4_estimate(""), 0);
}

#[test]
fn chars_per_4_boundaries() {
    // 4 ASCII chars = 1 token; 5 chars = 2 (ceil); 100 chars = 25.
    assert_eq!(chars_per_4_estimate("abcd"), 1);
    assert_eq!(chars_per_4_estimate("abcde"), 2);
    assert_eq!(chars_per_4_estimate(&"a".repeat(100)), 25);
}

#[test]
fn chars_per_4_three_chars_rounds_up_to_one() {
    assert_eq!(chars_per_4_estimate("abc"), 1);
}

// ---- count single string -----------------------------------------------

#[test]
fn count_empty_string_is_zero() {
    let c = TokenCounter::new();
    assert_eq!(c.count(""), 0);
}

#[test]
fn count_uses_chars_per_4_by_default() {
    let c = TokenCounter::new();
    assert_eq!(c.count(&"a".repeat(100)), 25);
}

#[test]
fn count_uses_byo_tokenizer() {
    // 1 token per char.
    let c = TokenCounter::new().with_tokenizer(|s: &str| s.chars().count());
    assert_eq!(c.count("hello"), 5);
}

#[test]
fn count_tokenizer_can_return_constant() {
    let c = TokenCounter::new().with_tokenizer(|_s: &str| 42usize);
    assert_eq!(c.count("anything"), 42);
}

// ---- count_messages ----------------------------------------------------

#[test]
fn count_messages_plain_text_no_overhead() {
    let c = TokenCounter::new().with_per_message_overhead(0);
    let out = c.count_messages(&[json!({"role": "user", "content": "a".repeat(100)})]);
    assert_eq!(out, 25);
}

#[test]
fn count_messages_includes_per_message_overhead() {
    let c = TokenCounter::new().with_per_message_overhead(10);
    let out = c.count_messages(&[
        json!({"role": "user", "content": ""}),
        json!({"role": "assistant", "content": ""}),
    ]);
    assert_eq!(out, 20);
}

#[test]
fn count_messages_default_overhead_is_four_per_msg() {
    let c = TokenCounter::new();
    let out = c.count_messages(&[
        json!({"role": "user", "content": ""}),
        json!({"role": "assistant", "content": ""}),
    ]);
    assert_eq!(out, 8);
}

#[test]
fn count_messages_text_block_content() {
    let c = TokenCounter::new().with_per_message_overhead(0);
    let out = c.count_messages(&[json!({
        "role": "user",
        "content": [{"type": "text", "text": "a".repeat(40)}],
    })]);
    assert_eq!(out, 10);
}

#[test]
fn count_messages_image_block_flat_256() {
    let c = TokenCounter::new().with_per_message_overhead(0);
    let out = c.count_messages(&[json!({
        "role": "user",
        "content": [{"type": "image", "source": {}}],
    })]);
    assert_eq!(out, 256);
}

#[test]
fn count_messages_tool_use_block() {
    let c = TokenCounter::new().with_per_message_overhead(0);
    let out = c.count_messages(&[json!({
        "role": "assistant",
        "content": [{
            "type": "tool_use",
            "id": "u",
            "name": "search",
            "input": {"q": "x"},
        }],
    })]);
    // name "search" = 6 chars => 2; input '{"q":"x"}' = 9 chars => 3; +8 overhead = 13.
    assert_eq!(out, 13);
}

#[test]
fn count_messages_tool_result_block_string_content() {
    let c = TokenCounter::new().with_per_message_overhead(0);
    let out = c.count_messages(&[json!({
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "u", "content": "a".repeat(40)}],
    })]);
    assert_eq!(out, 14); // 10 + 4 overhead
}

#[test]
fn count_messages_tool_result_block_nested_blocks() {
    let c = TokenCounter::new().with_per_message_overhead(0);
    let out = c.count_messages(&[json!({
        "role": "user",
        "content": [{
            "type": "tool_result",
            "tool_use_id": "u",
            "content": [
                {"type": "text", "text": "a".repeat(40)},
                {"type": "image"},
            ],
        }],
    })]);
    // inner = 10 (text) + 256 (image); +4 overhead = 270.
    assert_eq!(out, 270);
}

#[test]
fn count_messages_document_block_flat_1024() {
    let c = TokenCounter::new().with_per_message_overhead(0);
    let out = c.count_messages(&[json!({
        "role": "user",
        "content": [{"type": "document", "source": {}}],
    })]);
    assert_eq!(out, 1024);
}

#[test]
fn count_messages_skips_null_content() {
    let c = TokenCounter::new().with_per_message_overhead(0);
    let out = c.count_messages(&[json!({"role": "assistant", "content": Value::Null})]);
    assert_eq!(out, 0);
}

#[test]
fn count_messages_unknown_block_type_falls_through() {
    let c = TokenCounter::new().with_per_message_overhead(0);
    let out = c.count_messages(&[json!({
        "role": "user",
        "content": [{"type": "totally_made_up", "x": 1}],
    })]);
    // Repr-based fallback should produce a nonzero count.
    assert!(out > 0);
}

#[test]
fn count_messages_unknown_content_uses_repr() {
    let c = TokenCounter::new().with_per_message_overhead(0);
    let out = c.count_messages(&[json!({"role": "user", "content": 42})]);
    assert!(out > 0);
}

// ---- count_tools -------------------------------------------------------

#[test]
fn count_tools_basic_anthropic_shape() {
    let c = TokenCounter::new().with_per_tool_overhead(0);
    let out = c.count_tools(&[json!({
        "name": "search",
        "description": "search the web",
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
    })]);
    assert!(out > 0);
}

#[test]
fn count_tools_per_tool_overhead_applied() {
    let c = TokenCounter::new().with_per_tool_overhead(100);
    let out = c.count_tools(&[json!({"name": "", "description": "", "input_schema": {}})]);
    assert!(out >= 100);
}

#[test]
fn count_tools_handles_openai_parameters_key() {
    let c = TokenCounter::new().with_per_tool_overhead(0);
    let out = c
        .count_tools(&[json!({"name": "f", "description": "d", "parameters": {"type": "object"}})]);
    assert!(out > 0);
}

#[test]
fn count_tools_input_schema_wins_over_parameters() {
    // Anthropic shape preferred; bigger schema => bigger count.
    let c = TokenCounter::new().with_per_tool_overhead(0);
    let big_input = c.count_tools(&[json!({
        "name": "",
        "description": "",
        "input_schema": {"type": "object", "properties": {"abcdefghij": {"type": "string"}}},
        "parameters": {},
    })]);
    let big_params = c.count_tools(&[json!({
        "name": "",
        "description": "",
        "parameters": {"type": "object", "properties": {"abcdefghij": {"type": "string"}}},
    })]);
    assert_eq!(big_input, big_params);
}

// ---- fits --------------------------------------------------------------

#[test]
fn fits_returns_budget_result_with_text_system() {
    let c = TokenCounter::new().with_per_message_overhead(0);
    let out = c.fits(FitsRequest {
        context_window: 1000,
        system: Some(SystemSpec::Text("a".repeat(40))), // 10 tokens
        messages: &[json!({"role": "user", "content": "b".repeat(40)})], // 10 tokens
        tools: &[],
        reserved_output: 0,
    });
    let want = BudgetResult {
        fits: true,
        used: 20,
        remaining: 980,
        context_window: 1000,
        reserved_output: 0,
    };
    assert_eq!(out, want);
}

#[test]
fn fits_handles_system_as_block_list() {
    let c = TokenCounter::new().with_per_message_overhead(0);
    let out = c.fits(FitsRequest {
        context_window: 1000,
        system: Some(SystemSpec::Blocks(vec![
            json!({"type": "text", "text": "a".repeat(40)}),
        ])),
        messages: &[],
        tools: &[],
        reserved_output: 0,
    });
    assert_eq!(out.used, 10);
}

#[test]
fn fits_subtracts_reserved_output_and_can_go_negative() {
    let c = TokenCounter::new().with_per_message_overhead(0);
    let out = c.fits(FitsRequest {
        context_window: 100,
        system: Some(SystemSpec::Text("a".repeat(400))), // 100 tokens
        messages: &[],
        tools: &[],
        reserved_output: 50,
    });
    assert!(!out.fits);
    assert!(out.remaining < 0);
}

#[test]
fn fits_clamps_effective_budget_when_reserved_too_big() {
    let c = TokenCounter::new();
    let out = c.fits(FitsRequest {
        context_window: 100,
        system: None,
        messages: &[],
        tools: &[],
        reserved_output: 200,
    });
    assert_eq!(out.context_window, 100);
    assert_eq!(out.reserved_output, 200);
    // Saturating sub keeps effective_budget at 0, used is 0 => remaining 0, fits true.
    assert!(out.fits);
    assert_eq!(out.remaining, 0);
}

#[test]
fn fits_all_optional_args_none() {
    let c = TokenCounter::new();
    let out = c.fits(FitsRequest {
        context_window: 1000,
        system: None,
        messages: &[],
        tools: &[],
        reserved_output: 0,
    });
    assert_eq!(out.used, 0);
    assert_eq!(out.remaining, 1000);
    assert!(out.fits);
}

#[test]
fn fits_includes_tool_tokens() {
    let c = TokenCounter::new().with_per_tool_overhead(10);
    let out = c.fits(FitsRequest {
        context_window: 1000,
        system: None,
        messages: &[],
        tools: &[json!({"name": "f", "description": "", "input_schema": {}})],
        reserved_output: 0,
    });
    assert!(out.used >= 10);
}

// ---- BYO tokenizer end-to-end -----------------------------------------

#[test]
fn byo_tokenizer_used_for_messages() {
    let c = TokenCounter::new()
        .with_tokenizer(|s: &str| s.chars().count())
        .with_per_message_overhead(0)
        .with_per_tool_overhead(0);
    let out = c.count_messages(&[json!({"role": "user", "content": "hello"})]);
    assert_eq!(out, 5);
}

#[test]
fn byo_tokenizer_used_for_tools_too() {
    let c = TokenCounter::new()
        .with_tokenizer(|_s: &str| 1usize) // every nonempty string = 1
        .with_per_tool_overhead(0);
    // name + desc + schema => 3 nonempty strings => 3.
    let out = c.count_tools(&[json!({
        "name": "f",
        "description": "d",
        "input_schema": {"x": 1},
    })]);
    assert_eq!(out, 3);
}

#[test]
fn default_overheads_are_4_and_8() {
    let c = TokenCounter::new();
    // One empty-content message => only per-message overhead.
    let msgs = c.count_messages(&[json!({"role": "u", "content": ""})]);
    assert_eq!(msgs, 4);
    // One blank tool => only per-tool overhead.
    let tools = c.count_tools(&[json!({"name": "", "description": "", "input_schema": {}})]);
    // overhead 8 + schema "{}"/4 ceil = 8 + 1 = 9
    assert_eq!(tools, 9);
}

// ---- misc public surface ------------------------------------------------

#[test]
fn default_impl_matches_new() {
    // Default builds the same defaults as new(): blank message/tool tallies match.
    let from_default = TokenCounter::default();
    let from_new = TokenCounter::new();
    let msg = json!({"role": "u", "content": ""});
    assert_eq!(
        from_default.count_messages(std::slice::from_ref(&msg)),
        from_new.count_messages(std::slice::from_ref(&msg)),
    );
}

#[test]
fn debug_impl_redacts_tokenizer() {
    let plain = TokenCounter::new();
    assert!(format!("{plain:?}").contains("tokenizer: None"));
    let with_fn = TokenCounter::new().with_tokenizer(|s: &str| s.len());
    let dbg = format!("{with_fn:?}");
    // The closure is shown as an opaque marker, not its address/body.
    assert!(dbg.contains("<fn>"));
}

#[test]
fn count_messages_empty_slice_is_zero() {
    let c = TokenCounter::new();
    assert_eq!(c.count_messages(&[]), 0);
}

#[test]
fn count_tools_empty_slice_is_zero() {
    let c = TokenCounter::new();
    assert_eq!(c.count_tools(&[]), 0);
}
