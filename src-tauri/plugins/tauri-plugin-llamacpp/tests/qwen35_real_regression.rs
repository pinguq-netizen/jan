//! Real-model regression; absence of a fixture is a failure, not a skip.
#![cfg(feature = "engine")]

use tauri_plugin_llamacpp::engine::{Engine, Route};

#[test]
fn qwen35_generates_correct_nonempty_answers_with_thinking_off() {
    let model = std::env::var("JAN_TEST_QWEN35_GGUF")
        .expect("JAN_TEST_QWEN35_GGUF must point to the verified 4B fixture");
    assert!(std::path::Path::new(&model).is_file());
    tauri_plugin_llamacpp::engine::load_backend_modules();
    let args: Vec<String> = [
        "llama-server", "-m", &model, "-c", "2048", "-ngl", "0",
        "--no-warmup", "-t", "4", "-fit", "off", "-np", "1", "--jinja",
    ].iter().map(|s| s.to_string()).collect();
    let engine = Engine::start(&args, None).expect("Qwen3.5-4B must load");
    for (prompt, expected) in [
        ("Reply with exactly: OK", "OK"),
        ("What is 2 + 3? Reply with only the number.", "5"),
    ] {
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 32, "temperature": 0, "stream": false,
            "chat_template_kwargs": {"enable_thinking": false}
        }).to_string();
        let response = engine.request(Route::ChatCompletions.as_shim_name(), &body);
        let raw = response.body();
        println!("real Qwen3.5 response: {raw}");
        assert_eq!(response.status(), 200, "{raw}");
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let content = v.pointer("/choices/0/message/content")
            .and_then(|v| v.as_str()).expect("missing assistant content");
        assert_eq!(content.trim().trim_end_matches('.'), expected, "{raw}");
        assert!(v.pointer("/usage/completion_tokens")
            .and_then(|v| v.as_u64()).unwrap_or(0) > 0, "{raw}");
    }
}
