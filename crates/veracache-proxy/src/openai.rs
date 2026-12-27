//! Reads OpenAI-style requests and responses: what may be cached, and how a
//! response moves between its JSON and streamed forms.
//!
//! Anything not understood is refused, so it is never cached in the wrong form.

use std::collections::HashSet;
use std::fmt;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value, json};
use veracache::{ChatMessage, ResponseMeta, chat_messages};

use crate::Policy;

/// Request fields that never change what the model says. Every other field,
/// known or not, isolates the entry, so two requests share one only if they
/// agree on it.
const NEUTRAL_FIELDS: [&str; 11] = [
    "metadata",
    "model",
    "n",
    "prompt_cache_key",
    "prompt_cache_retention",
    "safety_identifier",
    "service_tier",
    "store",
    "stream",
    "stream_options",
    "user",
];

/// A cached endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endpoint {
    /// `/v1/chat/completions`.
    Chat,
    /// `/v1/completions`.
    Completions,
}

impl Endpoint {
    /// Short name, used in logs and to keep the two endpoints' entries apart.
    pub fn name(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Completions => "completions",
        }
    }
}

/// A request that may be answered from the cache.
#[derive(Debug, Clone, PartialEq)]
pub struct Parsed {
    pub endpoint: Endpoint,
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub tools: Value,
    /// The response format and every other field that must match.
    pub isolation: Value,
    pub stream: bool,
    /// Whether the caller expects token usage in the response.
    pub needs_usage: bool,
}

/// Parses a request body. `Err` says why it must not be cached.
pub fn parse(endpoint: Endpoint, body: &[u8], policy: &Policy) -> Result<Parsed, &'static str> {
    // Parsers disagree on which duplicate wins. If upstream reads one and we
    // key on the other, the response is stored under the wrong prompt.
    serde_json::from_slice::<UniqueKeys>(body).map_err(|_| "not JSON, or has duplicate keys")?;
    let Ok(Value::Object(mut fields)) = serde_json::from_slice(body) else {
        return Err("not a JSON object");
    };

    let model = match fields.get("model") {
        Some(Value::String(model)) => model.clone(),
        _ => return Err("no model"),
    };
    match set(&fields, "temperature") {
        None => {}
        Some(value) if value.as_f64().is_some_and(|t| t <= policy.max_temperature) => {}
        Some(_) => return Err("temperature too high"),
    }
    if set(&fields, "n").is_some_and(|n| n.as_u64() != Some(1)) {
        return Err("n is not 1");
    }
    for field in ["tool_choice", "function_call"] {
        let free = |value: &Value| matches!(value.as_str(), Some("auto" | "none"));
        if set(&fields, field).is_some_and(|value| !free(value)) {
            return Err("forced tool choice");
        }
    }
    if set(&fields, "logprobs").is_some_and(|value| *value != Value::Bool(false)) {
        return Err("logprobs requested");
    }
    if set(&fields, "store").is_some_and(|value| *value != Value::Bool(false)) {
        return Err("asks upstream to store the response");
    }
    let stream = match set(&fields, "stream") {
        None => false,
        Some(Value::Bool(stream)) => *stream,
        Some(_) => return Err("stream is not a boolean"),
    };
    let include_usage = fields
        .get("stream_options")
        .is_some_and(|options| options["include_usage"] == Value::Bool(true));

    let (messages, prompt_extras) = match endpoint {
        Endpoint::Chat => match fields.remove("messages") {
            Some(Value::Array(messages)) => chat_messages(messages)?,
            _ => return Err("no messages"),
        },
        Endpoint::Completions => match fields.remove("prompt") {
            Some(Value::String(content)) => {
                let role = "user".to_owned();
                (vec![ChatMessage { role, content }], Map::new())
            }
            _ => return Err("prompt is not one string"),
        },
    };
    let tools = fields.remove("tools").unwrap_or(Value::Null);
    fields.retain(|key, value| !NEUTRAL_FIELDS.contains(&key.as_str()) && !value.is_null());

    Ok(Parsed {
        endpoint,
        model,
        messages,
        tools,
        isolation: json!({
            "endpoint": endpoint.name(),
            "params": fields,
            "prompt_extras": prompt_extras,
        }),
        stream,
        needs_usage: !stream || include_usage,
    })
}

fn set<'a>(fields: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    fields.get(name).filter(|value| !value.is_null())
}

/// Metadata for a response that may be stored, or `None` if it must not be.
pub fn storable(endpoint: Endpoint, response: &Value, policy: &Policy) -> Option<ResponseMeta> {
    if !response["error"].is_null() {
        return None;
    }
    let [choice] = response["choices"].as_array()?.as_slice() else {
        return None;
    };
    let finish_reason = choice["finish_reason"].as_str()?;
    let message = &choice["message"];
    let calls_tools = matches!(finish_reason, "tool_calls" | "function_call")
        || !is_empty(&message["tool_calls"])
        || !is_empty(&message["function_call"]);
    if calls_tools {
        if !policy.cache_tool_calls {
            return None;
        }
    } else {
        let text = match endpoint {
            Endpoint::Chat => &message["content"],
            Endpoint::Completions => &choice["text"],
        };
        let answered = text.as_str().is_some_and(|text| !text.trim().is_empty());
        if finish_reason != "stop" || !answered || !is_empty(&message["refusal"]) {
            return None;
        }
    }
    let tokens = |name: &str| response["usage"][name].as_u64()?.try_into().ok();
    Some(ResponseMeta {
        model: response["model"].as_str().unwrap_or_default().to_owned(),
        finish_reason: finish_reason.to_owned(),
        prompt_tokens: tokens("prompt_tokens"),
        completion_tokens: tokens("completion_tokens"),
    })
}

/// Whether a stored response gives the same answer as a new one, word for word.
pub fn same_answer(endpoint: Endpoint, stored: &[u8], new: &Value) -> bool {
    let text = |response: &Value| {
        let choice = &response["choices"][0];
        let text = match endpoint {
            Endpoint::Chat => &choice["message"]["content"],
            Endpoint::Completions => &choice["text"],
        };
        let text = text.as_str().map(|text| text.trim().to_owned());
        text.filter(|text| !text.is_empty())
    };
    let stored = serde_json::from_slice(stored).ok().as_ref().and_then(text);
    stored.is_some() && stored == text(new)
}

fn is_empty(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::String(text) => text.is_empty(),
        Value::Array(items) => items.is_empty(),
        _ => false,
    }
}

/// Whether a buffered stream ends with the `[DONE]` event.
pub fn is_done(stream: &[u8]) -> bool {
    let last_line = stream.trim_ascii_end().rsplit(|byte| *byte == b'\n').next();
    last_line
        .and_then(|line| line.strip_prefix(b"data:"))
        .is_some_and(|data| data.trim_ascii() == b"[DONE]")
}

/// Rebuilds the JSON response from a complete stream. `None` if the stream did
/// not end cleanly, or holds anything that cannot be rebuilt.
pub fn assemble(endpoint: Endpoint, stream: &[u8]) -> Option<Value> {
    let stream = std::str::from_utf8(stream).ok()?;
    let mut response = Map::new();
    let mut message = Map::new();
    let mut finish_reason = None;
    let mut done = false;
    for line in stream.lines() {
        // Other lines are comments, blank separators, or event names.
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if done {
            return None;
        }
        if data == "[DONE]" {
            done = true;
            continue;
        }
        let Ok(Value::Object(mut chunk)) = serde_json::from_str(data) else {
            return None;
        };
        if set(&chunk, "error").is_some() {
            return None;
        }
        let choices = chunk.remove("choices");
        chunk.remove("object");
        for (key, value) in chunk {
            // Usage arrives last, and some servers send a running total.
            if !value.is_null() && (key == "usage" || !response.contains_key(&key)) {
                response.insert(key, value);
            }
        }
        let choice = match choices
            .as_ref()
            .and_then(Value::as_array)
            .map(Vec::as_slice)
        {
            Some([]) => continue,
            Some([choice]) if choice["index"].as_u64().unwrap_or(0) == 0 => choice,
            _ => return None,
        };
        if !choice["logprobs"].is_null() {
            return None;
        }
        if let Some(reason) = choice["finish_reason"].as_str() {
            finish_reason = Some(reason.to_owned());
        }
        match endpoint {
            Endpoint::Chat => {
                if let Value::Object(delta) = &choice["delta"] {
                    merge(&mut message, delta)?;
                }
            }
            Endpoint::Completions => append(&mut message, "text", choice["text"].as_str()?)?,
        }
    }
    if !done {
        return None;
    }

    let mut choice = json!({"index": 0, "logprobs": null, "finish_reason": finish_reason?});
    match endpoint {
        Endpoint::Chat => {
            message.entry("content").or_insert(Value::Null);
            choice["message"] = Value::Object(message);
            response.insert("object".into(), "chat.completion".into());
        }
        Endpoint::Completions => {
            choice["text"] = message.remove("text")?;
            response.insert("object".into(), "text_completion".into());
        }
    }
    response.insert("choices".into(), json!([choice]));
    Some(Value::Object(response))
}

fn append(message: &mut Map<String, Value>, key: &str, text: &str) -> Option<()> {
    match message.entry(key).or_insert_with(|| "".into()) {
        Value::String(whole) => {
            whole.push_str(text);
            Some(())
        }
        _ => None,
    }
}

/// Adds one delta. Text fields grow, tool calls merge by index, and anything
/// else is refused.
fn merge(message: &mut Map<String, Value>, delta: &Map<String, Value>) -> Option<()> {
    for (key, value) in delta {
        match value {
            _ if is_empty(value) && key != "content" => {}
            Value::Null => {}
            // Some servers repeat the role in every chunk.
            Value::String(_) if key == "role" => {
                message.entry(key.as_str()).or_insert_with(|| value.clone());
            }
            Value::String(text) => append(message, key, text)?,
            Value::Array(calls) if key == "tool_calls" => {
                let whole = message.entry("tool_calls").or_insert_with(|| json!([]));
                let Value::Array(whole) = whole else {
                    return None;
                };
                for call in calls {
                    merge_tool_call(whole, call)?;
                }
            }
            _ => return None,
        }
    }
    Some(())
}

fn merge_tool_call(calls: &mut Vec<Value>, delta: &Value) -> Option<()> {
    let index = usize::try_from(delta["index"].as_u64()?).ok()?;
    if index == calls.len() {
        calls.push(json!({
            "id": delta["id"].as_str()?,
            "type": "function",
            "function": {"name": delta["function"]["name"].as_str()?, "arguments": ""},
        }));
    }
    let Value::String(arguments) = calls.get_mut(index)?.pointer_mut("/function/arguments")? else {
        return None;
    };
    arguments.push_str(delta["function"]["arguments"].as_str().unwrap_or_default());
    Some(())
}

/// Replays a stored response as a stream. `None` if it has no single choice.
pub fn replay(endpoint: Endpoint, response: &Value, include_usage: bool) -> Option<String> {
    let [choice] = response["choices"].as_array()?.as_slice() else {
        return None;
    };
    let mut base = response.as_object()?.clone();
    base.remove("choices");
    let usage = base.remove("usage");
    let content = match endpoint {
        Endpoint::Chat => {
            base.insert("object".into(), "chat.completion.chunk".into());
            let mut delta = choice["message"].as_object()?.clone();
            delta.retain(|key, value| key == "content" || !is_empty(value));
            if let Some(Value::Array(calls)) = delta.get_mut("tool_calls") {
                for (index, call) in calls.iter_mut().enumerate() {
                    call.as_object_mut()?.insert("index".into(), index.into());
                }
            }
            json!({"index": 0, "delta": delta, "logprobs": null, "finish_reason": null})
        }
        Endpoint::Completions => {
            json!({"index": 0, "text": choice["text"], "logprobs": null, "finish_reason": null})
        }
    };
    let mut last = match endpoint {
        Endpoint::Chat => json!({"index": 0, "delta": {}, "logprobs": null}),
        Endpoint::Completions => json!({"index": 0, "text": "", "logprobs": null}),
    };
    last["finish_reason"] = choice["finish_reason"].clone();

    let mut stream = String::new();
    let mut send = |choices: Value, usage: Option<Value>| {
        let mut chunk = base.clone();
        chunk.insert("choices".into(), choices);
        if let Some(usage) = usage {
            chunk.insert("usage".into(), usage);
        }
        stream.push_str(&format!("data: {}\n\n", Value::Object(chunk)));
    };
    send(json!([content]), None);
    send(json!([last]), None);
    if include_usage {
        send(json!([]), Some(usage?));
    }
    stream.push_str("data: [DONE]\n\n");
    Some(stream)
}

/// Accepts any JSON in which no object repeats a key.
struct UniqueKeys;

impl<'de> Deserialize<'de> for UniqueKeys {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(UniqueKeysVisitor)
    }
}

struct UniqueKeysVisitor;

impl<'de> Visitor<'de> for UniqueKeysVisitor {
    type Value = UniqueKeys;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JSON with no repeated keys")
    }

    fn visit_bool<E>(self, _: bool) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_i64<E>(self, _: i64) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_u64<E>(self, _: u64) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_f64<E>(self, _: f64) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_str<E>(self, _: &str) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_unit<E>(self) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<UniqueKeys, A::Error> {
        while items.next_element::<UniqueKeys>()?.is_some() {}
        Ok(UniqueKeys)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut fields: A) -> Result<UniqueKeys, A::Error> {
        let mut seen = HashSet::new();
        while let Some(key) = fields.next_key::<String>()? {
            if !seen.insert(key) {
                return Err(de::Error::custom("repeated key"));
            }
            fields.next_value::<UniqueKeys>()?;
        }
        Ok(UniqueKeys)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn chat(body: Value) -> Result<Parsed, &'static str> {
        parse(
            Endpoint::Chat,
            body.to_string().as_bytes(),
            &Policy::default(),
        )
    }

    fn with(extra: Value) -> Value {
        let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        body
    }

    /// RUSTSEC-2026-0650: this crashed the process, so a single request could
    /// stop the proxy for everyone.
    #[test]
    fn hidden_nesting_does_not_overflow_the_stack() {
        let mut nested = "1".to_owned();
        for _ in 0..400 {
            let text = format!("{}{nested}{}", "[".repeat(120), "]".repeat(120))
                .replace('\\', "\\u005c")
                .replace('"', "\\u0022");
            nested = format!(r#"{{"$serde_json::private::RawValue":"{text}"}}"#);
        }
        let body = format!(r#"{{"model":"m","messages":[],"x":{nested}}}"#);
        assert!(parse(Endpoint::Chat, body.as_bytes(), &Policy::default()).is_err());
    }

    #[test]
    fn requests_that_must_not_be_cached_say_why() {
        let image = json!([{"type": "image_url", "image_url": {"url": "x"}}]);
        let cases = [
            (json!({"temperature": 0.31}), "temperature too high"),
            (json!({"temperature": "0"}), "temperature too high"),
            (json!({"n": 2}), "n is not 1"),
            (json!({"tool_choice": "required"}), "forced tool choice"),
            (
                json!({"tool_choice": {"type": "function", "function": {"name": "f"}}}),
                "forced tool choice",
            ),
            (
                json!({"function_call": {"name": "f"}}),
                "forced tool choice",
            ),
            (json!({"logprobs": true}), "logprobs requested"),
            (json!({"store": true}), "asks upstream to store"),
            (json!({"stream": "yes"}), "stream is not a boolean"),
            (json!({"model": null}), "no model"),
            (json!({"messages": "hi"}), "no messages"),
            (json!({"messages": ["hi"]}), "not an object"),
            (json!({"messages": [{"content": "hi"}]}), "no role"),
            (
                json!({"messages": [{"role": "user", "content": image}]}),
                "not plain text",
            ),
        ];
        for (extra, expected) in cases {
            let reason = chat(with(extra.clone())).unwrap_err();
            assert!(reason.contains(expected), "{extra}: {reason}");
        }
        let policy = Policy::default();
        for body in ["", "[]", "{", r#"{"model": "a", "model": "b"}"#] {
            assert!(parse(Endpoint::Chat, body.as_bytes(), &policy).is_err());
        }
        let nested = r#"{"model":"m","messages":[{"role":"user","content":"a","content":"b"}]}"#;
        assert!(parse(Endpoint::Chat, nested.as_bytes(), &policy).is_err());
    }

    #[test]
    fn ordinary_requests_may_be_cached() {
        for extra in [
            json!({}),
            json!({"temperature": 0}),
            json!({"temperature": 0.3, "n": 1, "logprobs": false, "store": false}),
            json!({"temperature": null, "tool_choice": "auto", "stream": null}),
        ] {
            assert!(chat(with(extra.clone())).is_ok(), "{extra}");
        }
    }

    #[test]
    fn only_neutral_fields_share_an_entry() {
        let plain = chat(with(json!({}))).unwrap().isolation;
        for extra in [
            json!({"user": "u1"}),
            json!({"stream": true, "stream_options": {"include_usage": true}}),
            json!({"metadata": {"trace": "1"}}),
            json!({"seed": null}),
        ] {
            assert_eq!(
                chat(with(extra.clone())).unwrap().isolation,
                plain,
                "{extra}"
            );
        }
        for extra in [
            json!({"max_tokens": 5}),
            json!({"seed": 1}),
            json!({"response_format": {"type": "json_object"}}),
            json!({"reasoning_effort": "high"}),
            json!({"some_new_vendor_field": 1}),
            json!({"messages": [{"role": "user", "content": "hi", "name": "bob"}]}),
        ] {
            assert_ne!(
                chat(with(extra.clone())).unwrap().isolation,
                plain,
                "{extra}"
            );
        }

        let policy = Policy::default();
        let body = json!({"model": "m", "prompt": "hi"}).to_string();
        let completion = parse(Endpoint::Completions, body.as_bytes(), &policy).unwrap();
        assert_ne!(completion.isolation, plain);
    }

    #[test]
    fn text_parts_read_as_text() {
        let parts = json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]);
        let parsed = chat(with(
            json!({"messages": [{"role": "user", "content": parts}]}),
        ));
        assert_eq!(parsed.unwrap().messages[0].content, "a\nb");
    }

    #[test]
    fn earlier_messages_keep_everything_that_differs() {
        let history = |call: &str| {
            let parsed = chat(with(json!({"messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": call}]},
                {"role": "user", "content": "and tomorrow?"},
            ]})));
            parsed.unwrap().messages
        };
        assert_ne!(history("a")[1], history("b")[1]);
        assert_eq!(history("a")[2].content, "and tomorrow?");
    }

    fn answer(extra: Value) -> Value {
        let mut choice = json!({
            "index": 0,
            "message": {"role": "assistant", "content": "Paris"},
            "finish_reason": "stop",
        });
        for (key, value) in extra.as_object().unwrap() {
            choice[key] = value.clone();
        }
        json!({
            "id": "c1", "object": "chat.completion", "created": 1, "model": "m-1",
            "choices": [choice],
            "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9},
        })
    }

    #[test]
    fn only_complete_answers_are_storable() {
        let policy = Policy::default();
        let meta = storable(Endpoint::Chat, &answer(json!({})), &policy).unwrap();
        assert_eq!(meta.model, "m-1");
        assert_eq!(meta.completion_tokens, Some(2));

        let tool_call = json!({
            "finish_reason": "tool_calls",
            "message": {"role": "assistant", "content": null, "tool_calls": [{"id": "x"}]},
        });
        let mut two_choices = answer(json!({}));
        two_choices["choices"] = json!([{}, {}]);
        for response in [
            answer(json!({"finish_reason": "length"})),
            answer(json!({"finish_reason": "content_filter"})),
            answer(json!({"finish_reason": null})),
            answer(json!({"message": {"content": " "}})),
            answer(json!({"message": {"content": null}})),
            answer(json!({"message": {"content": "No.", "refusal": "No."}})),
            answer(tool_call.clone()),
            two_choices,
            json!({"error": {"message": "overloaded"}}),
            json!({}),
        ] {
            assert_eq!(
                storable(Endpoint::Chat, &response, &policy),
                None,
                "{response}"
            );
        }

        let policy = Policy {
            cache_tool_calls: true,
            ..policy
        };
        assert!(storable(Endpoint::Chat, &answer(tool_call), &policy).is_some());
    }

    const STREAM: &str = concat!(
        ": keep-alive\n\n",
        "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m-1\",",
        "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\r\n\r\n",
        "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Par\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"is\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2}}\n\n",
        "data: [DONE]\n\n",
    );

    #[test]
    fn a_stream_assembles_into_its_response() {
        let response = assemble(Endpoint::Chat, STREAM.as_bytes()).unwrap();
        assert_eq!(
            response,
            json!({
                "id": "c1", "object": "chat.completion", "created": 1, "model": "m-1",
                "choices": [{
                    "index": 0, "logprobs": null, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Paris"},
                }],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2},
            })
        );
        assert!(storable(Endpoint::Chat, &response, &Policy::default()).is_some());
    }

    #[test]
    fn a_stream_that_did_not_end_cleanly_is_refused() {
        let cut = STREAM.replace("data: [DONE]\n\n", "");
        let error = STREAM.replace(
            "data: [DONE]",
            "data: {\"error\":{\"message\":\"overloaded\"}}\n\ndata: [DONE]",
        );
        let after = format!("{STREAM}data: {{}}\n\n");
        let second_choice = STREAM.replacen("\"index\":0", "\"index\":1", 1);
        let audio = STREAM.replacen("\"content\":\"\"", "\"audio\":{\"id\":\"a\"}", 1);
        let call = "\"tool_calls\":[{\"index\":5,\"id\":\"a\",\"function\":{\"name\":\"f\"}}]";
        let sixth_call_first = STREAM.replacen("\"content\":\"\"", call, 1);
        for stream in [
            cut,
            error,
            after,
            second_choice,
            audio,
            sixth_call_first,
            "data: [DONE]".into(),
        ] {
            assert_eq!(
                assemble(Endpoint::Chat, stream.as_bytes()),
                None,
                "{stream}"
            );
        }
        assert_eq!(
            assemble(Endpoint::Chat, b"data: \xff\n\ndata: [DONE]\n\n"),
            None
        );
    }

    #[test]
    fn done_is_seen_only_as_the_last_event() {
        assert!(is_done(STREAM.as_bytes()));
        assert!(is_done(b"data:[DONE]"));
        assert!(!is_done(b""));
        assert!(!is_done(b"data: [DONE]\n\ndata: {}\n\n"));
        assert!(!is_done(b"data: {\"content\":\"data: [DONE]"));
    }

    #[test]
    fn a_replayed_stream_reassembles_to_the_stored_response() {
        let tool_calls = json!({
            "id": "c2", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{
                "index": 0, "logprobs": null, "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{\"x\":1}"}},
                    {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}},
                ]},
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        });
        let text = json!({
            "id": "c3", "object": "text_completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "logprobs": null, "finish_reason": "stop", "text": "Paris\n\nis"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        });
        let chat = assemble(Endpoint::Chat, STREAM.as_bytes()).unwrap();
        for (endpoint, stored) in [
            (Endpoint::Chat, chat),
            (Endpoint::Chat, tool_calls),
            (Endpoint::Completions, text),
        ] {
            let stream = replay(endpoint, &stored, true).unwrap();
            assert!(is_done(stream.as_bytes()));
            assert_eq!(assemble(endpoint, stream.as_bytes()).unwrap(), stored);

            let without_usage = replay(endpoint, &stored, false).unwrap();
            assert!(!without_usage.contains("usage"));
        }
    }

    /// Any JSON, made mostly of the names and values that the code looks for.
    fn any_json() -> impl Strategy<Value = Value> {
        let names = "model|messages|role|content|prompt|stream|n|temperature|tools|choices|delta\
            |message|index|finish_reason|text|usage|tool_calls|function|arguments|name|id|error";
        let texts = "stop|user|assistant|auto|text|\\PC{0,8}";
        let leaf = prop_oneof![
            Just(Value::Null),
            any::<bool>().prop_map(Value::from),
            (0..3u8).prop_map(Value::from),
            any::<f64>().prop_map(Value::from),
            texts.prop_map(Value::from),
        ];
        leaf.prop_recursive(5, 60, 6, move |inner| {
            prop_oneof![
                prop::collection::vec(inner.clone(), 0..3).prop_map(Value::from),
                prop::collection::hash_map(names, inner, 0..6)
                    .prop_map(|fields| Value::Object(fields.into_iter().collect())),
            ]
        })
    }

    /// A stored answer with this text.
    fn stored(endpoint: Endpoint, text: &str) -> Value {
        let mut choice = json!({"index": 0, "logprobs": null, "finish_reason": "stop"});
        let object = match endpoint {
            Endpoint::Chat => {
                choice["message"] = json!({"role": "assistant", "content": text});
                "chat.completion"
            }
            Endpoint::Completions => {
                choice["text"] = text.into();
                "text_completion"
            }
        };
        let usage = json!({"prompt_tokens": 7, "completion_tokens": 2});
        json!({"id": "c", "object": object, "model": "m", "choices": [choice], "usage": usage})
    }

    proptest! {
        #[test]
        fn no_input_makes_it_panic(json in any_json(), other in any_json(), noise: Vec<u8>) {
            let policy = Policy { cache_tool_calls: true, ..Policy::default() };
            let stream = format!("data: {json}\n\ndata: {other}\n\ndata: [DONE]\n\n");
            for endpoint in [Endpoint::Chat, Endpoint::Completions] {
                for body in [json.to_string().as_bytes(), &noise, stream.as_bytes()] {
                    let _ = parse(endpoint, body, &policy);
                    let _ = assemble(endpoint, body);
                    let _ = same_answer(endpoint, body, &other);
                }
                let _ = storable(endpoint, &json, &policy);
                let _ = replay(endpoint, &json, true);
            }
        }

        #[test]
        fn a_stream_is_done_only_after_its_last_event(text: String, cut: prop::sample::Index) {
            for endpoint in [Endpoint::Chat, Endpoint::Completions] {
                let answer = stored(endpoint, &text);
                let stream = replay(endpoint, &answer, true).unwrap();
                prop_assert_eq!(assemble(endpoint, stream.as_bytes()), Some(answer));

                let end = stream.trim_end().len();
                let cut = cut.index(stream.len() + 1);
                prop_assert_eq!(is_done(&stream.as_bytes()[..cut]), cut >= end, "{}", cut);
                if cut < end {
                    prop_assert_eq!(assemble(endpoint, &stream.as_bytes()[..cut]), None);
                }
            }
        }

        #[test]
        fn an_answer_is_the_same_however_it_is_split(parts: Vec<String>) {
            let choice = |part: &str| json!([{"index": 0, "delta": {"content": part}}]);
            let mut stream = String::new();
            for part in &parts {
                stream += &format!("data: {}\n\n", json!({"choices": choice(part)}));
            }
            stream += "data: {\"choices\":[{\"index\":0,\"finish_reason\":\"stop\"}]}\n\n";
            stream += "data: [DONE]\n\n";
            let answer = assemble(Endpoint::Chat, stream.as_bytes()).unwrap();
            let content = answer["choices"][0]["message"]["content"].as_str();
            prop_assert_eq!(content.unwrap_or_default(), parts.concat());
        }
    }
}
