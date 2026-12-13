//! Wire error envelopes: OpenAI `{"error": {...}}` and Anthropic
//! `{"type":"error","error":{...}}`.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;

use crate::backend::BackendError;

/// A protocol-neutral API failure. Each adapter renders it in its own envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    pub status: StatusCode,
    /// OpenAI `error.type` / Anthropic `error.type`.
    pub kind: &'static str,
    pub message: String,
    pub param: Option<String>,
    pub code: Option<String>,
}

#[derive(Serialize)]
struct ErrorEnvelope<'a> {
    error: ErrorDetail<'a>,
}

#[derive(Serialize)]
struct ErrorDetail<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    kind: &'a str,
    param: Option<&'a str>,
    code: Option<&'a str>,
}

#[derive(Serialize)]
struct AnthropicEnvelope<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    error: AnthropicDetail<'a>,
}

#[derive(Serialize)]
struct AnthropicDetail<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
    message: &'a str,
}

impl ApiError {
    pub fn new(
        status: StatusCode,
        kind: &'static str,
        message: impl Into<String>,
        param: Option<impl Into<String>>,
        code: Option<impl Into<String>>,
    ) -> Self {
        Self {
            status,
            kind,
            message: message.into(),
            param: param.map(Into::into),
            code: code.map(Into::into),
        }
    }

    pub fn invalid_request(message: impl Into<String>, param: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message,
            Some(param),
            None::<String>,
        )
    }

    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }

    pub fn invalid_json(detail: &str) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("We could not parse the JSON body of your request: {detail}"),
            None::<String>,
            Some("invalid_json"),
        )
    }

    pub fn payload_too_large(limit: usize) -> Self {
        Self::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            format!("Request body exceeds the {limit} byte limit"),
            None::<String>,
            Some("request_too_large"),
        )
    }

    pub fn model_not_found(model: &str) -> Self {
        Self::new(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            format!("The model '{model}' does not exist or you do not have access to it."),
            Some("model"),
            Some("model_not_found"),
        )
    }

    pub fn unsupported_content(part_type: &str, param: &str) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("Unsupported content part type '{part_type}'"),
            Some(param.to_string()),
            Some("unsupported_content_type"),
        )
    }

    pub fn server_error(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            message,
            None::<String>,
            Some("server_error"),
        )
    }

    pub fn unavailable(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            message,
            None::<String>,
            Some("model_unavailable"),
        )
    }

    pub fn overloaded(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::TOO_MANY_REQUESTS,
            "server_error",
            message,
            None::<String>,
            Some("engine_overloaded"),
        )
    }

    pub fn bad_gateway(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_GATEWAY,
            "server_error",
            message,
            None::<String>,
            Some("upstream_error"),
        )
    }

    pub fn unauthorized() -> Self {
        Self::new(
            StatusCode::UNAUTHORIZED,
            "invalid_request_error",
            "Missing or invalid API token",
            None::<String>,
            Some("invalid_api_key"),
        )
    }

    pub fn not_found() -> Self {
        Self::new(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "Not found",
            None::<String>,
            Some("not_found"),
        )
    }

    pub fn from_backend(err: &BackendError) -> Self {
        match err {
            BackendError::Unavailable(m) => Self::unavailable(m.clone()),
            BackendError::Overloaded(m) => Self::overloaded(m.clone()),
            BackendError::InvalidRequest { message, code } => Self::new(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                message.clone(),
                None::<String>,
                Some(code.clone()),
            ),
            BackendError::Internal(m) => Self::server_error(m.clone()),
        }
    }

    /// The OpenAI envelope as a JSON string, also used for mid-stream errors.
    pub fn envelope_json(&self) -> String {
        let envelope = ErrorEnvelope {
            error: ErrorDetail {
                message: &self.message,
                kind: self.kind,
                param: self.param.as_deref(),
                code: self.code.as_deref(),
            },
        };
        serde_json::to_string(&envelope).expect("error envelope is serializable")
    }

    /// Anthropic error type for this failure.
    fn anthropic_kind(&self) -> &'static str {
        match self.status.as_u16() {
            401 => "authentication_error",
            404 => "not_found_error",
            429 => "rate_limit_error",
            529 | 503 => "overloaded_error",
            400..=499 => "invalid_request_error",
            _ => "api_error",
        }
    }

    /// Anthropic envelope as a JSON string, also used for mid-stream errors.
    pub fn anthropic_envelope_json(&self) -> String {
        let envelope = AnthropicEnvelope {
            kind: "error",
            error: AnthropicDetail {
                kind: self.anthropic_kind(),
                message: &self.message,
            },
        };
        serde_json::to_string(&envelope).expect("error envelope is serializable")
    }

    pub fn anthropic_response(self) -> Response {
        let status = self.status;
        let body = AnthropicEnvelope {
            kind: "error",
            error: AnthropicDetail {
                kind: self.anthropic_kind(),
                message: &self.message,
            },
        };
        with_retry_after((status, Json(body)).into_response())
    }
}

/// Seconds a client should wait before retrying a `429` or `503`.
const RETRY_AFTER_SECS: &str = "1";

/// `Retry-After` on refusals that clear by themselves (a full queue, a model
/// still loading), so SDK retry loops back off instead of failing at once.
fn with_retry_after(mut response: Response) -> Response {
    if matches!(
        response.status(),
        StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE
    ) {
        response.headers_mut().insert(
            axum::http::header::RETRY_AFTER,
            axum::http::HeaderValue::from_static(RETRY_AFTER_SECS),
        );
    }
    response
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = self.status;
        let envelope = ErrorEnvelope {
            error: ErrorDetail {
                message: &self.message,
                kind: self.kind,
                param: self.param.as_deref(),
                code: self.code.as_deref(),
            },
        };
        with_retry_after((status, Json(envelope)).into_response())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openai_envelope_has_null_param_and_code() {
        let err = ApiError::server_error("boom");
        let json: serde_json::Value = serde_json::from_str(&err.envelope_json()).unwrap();
        assert_eq!(json["error"]["type"], "server_error");
        assert_eq!(json["error"]["message"], "boom");
        assert!(json["error"]["param"].is_null());
        assert_eq!(json["error"]["code"], "server_error");
    }

    #[test]
    fn anthropic_envelope_maps_status() {
        let err = ApiError::model_not_found("nope");
        let json: serde_json::Value = serde_json::from_str(&err.anthropic_envelope_json()).unwrap();
        assert_eq!(json["type"], "error");
        assert_eq!(json["error"]["type"], "not_found_error");
        assert!(json["error"]["message"].as_str().unwrap().contains("nope"));
    }
}
