//! Built-in tool argument validation.
//!
//! Every built-in tool's `ToolSchema::parameters` JSON schema is enforced
//! before dispatch so invalid arguments can never reach a handler and trigger
//! side effects (writing a file, spawning a shell, starting a Code-Mode
//! worker). Extension tools are deliberately not validated here: their
//! schemas and argument contracts belong to the extension bridge.
//!
//! The validator implements the JSON Schema subset the built-in schemas use:
//! object top-level arguments, `required` (must be present and non-null),
//! `type` (`string`/`integer`/`number`/`boolean`/`array`/`object`/`null`),
//! `properties`, `items`, `enum`, and `additionalProperties: false`.
//! Stringified JSON is rejected for typed fields because a string is not an
//! array/object.

use serde_json::Value;

use crate::engine::ToolSchema;

/// The canonical schema used to validate a built-in tool call.
///
/// Hidden dispatch aliases validate against their canonical merged schema
/// (`web_search`/`web_fetch` -> `web`, `job_output`/`job_list`/`job_kill` ->
/// `job`). Returns `None` for names that are not built-in tools (extension
/// tools and unknown names are left to the extension bridge / unknown-tool
/// error path).
pub(crate) fn builtin_validation_schema(name: &str) -> Option<ToolSchema> {
    match name {
        "delegate" => return Some(crate::tools::delegate::tool_schema()),
        #[cfg(feature = "ast")]
        "ast_search" => {
            return Some(ToolSchema {
                name: "ast_search".to_string(),
                description: String::new(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string" },
                        "lang": { "type": "string" },
                        "path": { "type": "string" }
                    },
                    "required": ["pattern", "lang"],
                    "additionalProperties": false
                }),
            });
        }
        #[cfg(feature = "ast")]
        "ast_replace" => {
            return Some(ToolSchema {
                name: "ast_replace".to_string(),
                description: String::new(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string" },
                        "replacement": { "type": "string" },
                        "lang": { "type": "string" },
                        "path": { "type": "string" }
                    },
                    "required": ["pattern", "replacement", "lang"],
                    "additionalProperties": false
                }),
            });
        }
        _ => {}
    }

    let base = match name {
        "web_search" | "web_fetch" => "web",
        "job_output" | "job_list" | "job_kill" => "job",
        other => other,
    };
    let mut schema = crate::tools::builtin_tool_schemas()
        .into_iter()
        .find(|schema| schema.name == base)?;
    schema.name = name.to_string();
    Some(schema)
}

/// Validate `args` against `schema`, returning a clear, parameter-oriented
/// error message on the first violation.
pub(crate) fn validate_tool_args(schema: &ToolSchema, args: &Value) -> Result<(), String> {
    let accepted = accepted_parameters(&schema.parameters);
    validate_value("", args, &schema.parameters).map_err(|problem| {
        if accepted.is_empty() {
            format!("invalid arguments for {}: {problem}", schema.name)
        } else {
            format!(
                "invalid arguments for {}: {problem}. Accepted parameters: {accepted}",
                schema.name
            )
        }
    })
}

fn accepted_parameters(schema: &Value) -> String {
    match schema.get("properties").and_then(Value::as_object) {
        Some(props) if !props.is_empty() => props.keys().cloned().collect::<Vec<_>>().join(", "),
        _ => String::new(),
    }
}

fn validate_value(path: &str, value: &Value, schema: &Value) -> Result<(), String> {
    // `enum` check first: it gives the most specific message for bad roles etc.
    if let Some(allowed) = schema.get("enum").and_then(Value::as_array)
        && !allowed.iter().any(|candidate| candidate == value)
    {
        let values = allowed
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "unsupported {} value {}; allowed values: {values}",
            if path.is_empty() { "arguments" } else { path },
            value
        ));
    }

    if let Some(type_spec) = schema.get("type") {
        let expected = expected_types(type_spec);
        if !expected.is_empty() && !expected.iter().any(|t| value_matches_type(value, t)) {
            let got = json_type_name(value);
            let expected_list = expected
                .iter()
                .map(|t| format!("{}{t}", type_article(t)))
                .collect::<Vec<_>>()
                .join(" or ");
            let stringified_hint =
                if value.is_string() && expected.iter().any(|t| t == "array" || t == "object") {
                    " (pass a JSON array/object directly, not a stringified one)"
                } else {
                    ""
                };
            return Err(format!(
                "{} must be {expected_list}, got {got}{stringified_hint}",
                display_path(path)
            ));
        }
    }

    match value {
        Value::Object(obj) => {
            if let Some(required) = schema.get("required").and_then(Value::as_array) {
                for req in required.iter().filter_map(Value::as_str) {
                    match obj.get(req) {
                        Some(Value::Null) | None => {
                            let full = join_path(path, req);
                            return Err(format!(
                                "{full}: missing required parameter '{req}' ('{req}' is required)"
                            ));
                        }
                        _ => {}
                    }
                }
            }
            if schema.get("additionalProperties") == Some(&Value::Bool(false)) {
                let mut unknown: Vec<&String> = obj
                    .keys()
                    .filter(|key| match schema.get("properties") {
                        Some(Value::Object(props)) => !props.contains_key(key.as_str()),
                        _ => true,
                    })
                    .collect();
                unknown.sort();
                if !unknown.is_empty() {
                    let listed = unknown
                        .iter()
                        .map(|k| k.as_str())
                        .collect::<Vec<_>>()
                        .join(", ");
                    return Err(format!(
                        "unknown parameter(s): {listed} (accepted parameters: {})",
                        accepted_parameters(schema)
                    ));
                }
            }
            if let Some(props) = schema.get("properties").and_then(Value::as_object) {
                for (key, sub_schema) in props {
                    if let Some(sub_value) = obj.get(key) {
                        // A present null is only accepted by an explicit null type.
                        if sub_value.is_null() {
                            let types = sub_schema
                                .get("type")
                                .map(expected_types)
                                .unwrap_or_default();
                            if !types.iter().any(|t| t == "null") {
                                validate_value(&join_path(path, key), sub_value, sub_schema)?;
                            }
                        } else {
                            validate_value(&join_path(path, key), sub_value, sub_schema)?;
                        }
                    }
                }
            }
        }
        Value::Array(items) => {
            if let Some(items_schema) = schema.get("items") {
                for (i, item) in items.iter().enumerate() {
                    validate_value(&format!("{path}[{i}]"), item, items_schema)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn join_path(base: &str, key: &str) -> String {
    if base.is_empty() {
        key.to_string()
    } else {
        format!("{base}.{key}")
    }
}

fn display_path(path: &str) -> String {
    if path.is_empty() {
        "arguments".to_string()
    } else {
        format!("'{path}'")
    }
}

fn expected_types(type_spec: &Value) -> Vec<String> {
    match type_spec {
        Value::String(t) => vec![t.clone()],
        Value::Array(items) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

fn type_article(ty: &str) -> &'static str {
    match ty {
        "integer" | "array" | "object" => "an ",
        _ => "a ",
    }
}

fn value_matches_type(value: &Value, expected: &str) -> bool {
    match expected {
        "string" => value.is_string(),
        "integer" => {
            value.is_i64()
                || value.is_u64()
                || value
                    .as_f64()
                    .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
        }
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        "null" => value.is_null(),
        // Unknown/unsupported schema keyword: do not reject on it.
        _ => true,
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                "integer"
            } else {
                "number"
            }
        }
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn bash_schema() -> ToolSchema {
        builtin_validation_schema("bash").expect("bash schema")
    }

    #[test]
    fn rejects_missing_required_and_accepts_valid() {
        assert!(validate_tool_args(&bash_schema(), &json!({"command": "echo hi"})).is_ok());

        let err = validate_tool_args(&bash_schema(), &json!({})).unwrap_err();
        assert!(err.contains("command"), "{err}");
        assert!(err.contains("required"), "{err}");
        assert!(err.contains("Accepted parameters"), "{err}");

        let err = validate_tool_args(&bash_schema(), &json!({"command": true})).unwrap_err();
        assert!(err.contains("'command' must be a string"), "{err}");
    }

    #[test]
    fn rejects_stringified_and_wrong_typed_values() {
        let schema = builtin_validation_schema("edit_file").unwrap();
        let err = validate_tool_args(
            &schema,
            &json!({"path": "a.txt", "edits": "[{\"old_string\":\"a\",\"new_string\":\"b\"}]"}),
        )
        .unwrap_err();
        assert!(err.contains("'edits' must be an array"), "{err}");
        assert!(err.contains("stringified"), "{err}");

        let err = validate_tool_args(
            &schema,
            &json!({"path": "a.txt", "edits": [{"old_string": 1, "new_string": "b"}]}),
        )
        .unwrap_err();
        assert!(err.contains("edits[0].old_string"), "{err}");
        assert!(err.contains("must be a string"), "{err}");
    }

    #[test]
    fn enforces_enum_and_additional_properties() {
        let schema = builtin_validation_schema("delegate").unwrap();
        let err =
            validate_tool_args(&schema, &json!({"prompt": "p", "role": "reviewer"})).unwrap_err();
        assert!(err.contains("unsupported role"), "{err}");

        let err = validate_tool_args(&schema, &json!({"prompt": "p", "bogus": 1})).unwrap_err();
        assert!(err.contains("unknown parameter"), "{err}");
    }

    #[test]
    fn rejects_non_object_arguments() {
        let schema = bash_schema();
        for bad in [json!(null), json!([]), json!("echo hi"), json!(42)] {
            let err = validate_tool_args(&schema, &bad).unwrap_err();
            assert!(
                err.contains("must be a object") || err.contains("must be an object"),
                "{err}"
            );
        }
    }
}
