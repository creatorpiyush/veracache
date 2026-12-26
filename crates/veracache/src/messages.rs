//! Reads OpenAI chat messages.

use serde_json::{Map, Value};
use veracache_core::ChatMessage;

/// Why a prompt with images, audio, or files is not cached.
pub(crate) const NOT_TEXT: &str = "the prompt is not plain text";

/// Converts OpenAI chat messages, and returns any extra fields of the final
/// prompt, which must go into the namespace. The error says why a conversation
/// cannot be cached.
///
/// Earlier messages are only hashed, so one that is more than a role and text
/// is hashed as its whole JSON.
pub fn chat_messages(
    messages: Vec<Value>,
) -> Result<(Vec<ChatMessage>, Map<String, Value>), &'static str> {
    let is_system =
        |message: &Value| matches!(message["role"].as_str(), Some("system" | "developer"));
    let prompt = messages.iter().rposition(|message| !is_system(message));
    let mut prompt_extras = Map::new();
    let mut converted = Vec::with_capacity(messages.len());
    for (index, message) in messages.into_iter().enumerate() {
        let Value::Object(fields) = &message else {
            return Err("a message is not an object");
        };
        let role = message["role"].as_str().ok_or("a message has no role")?;
        let text = plain_text(&message["content"]);
        let extras = fields
            .iter()
            .filter(|(key, value)| !matches!(key.as_str(), "role" | "content") && !value.is_null());
        let content = if Some(index) == prompt {
            prompt_extras = extras.map(|(k, v)| (k.clone(), v.clone())).collect();
            text.ok_or(NOT_TEXT)?
        } else {
            match text {
                Some(text) if extras.count() == 0 => text,
                _ => message.to_string(),
            }
        };
        converted.push(ChatMessage {
            role: role.to_owned(),
            content,
        });
    }
    Ok((converted, prompt_extras))
}

/// The text of a message's content, or `None` if it has anything but text.
fn plain_text(content: &Value) -> Option<String> {
    match content {
        Value::String(text) => Some(text.clone()),
        Value::Array(parts) => {
            let texts: Option<Vec<&str>> = parts
                .iter()
                .map(|part| match part["type"].as_str() {
                    Some("text") => part["text"].as_str(),
                    _ => None,
                })
                .collect();
            texts.map(|texts| texts.join("\n"))
        }
        _ => None,
    }
}
