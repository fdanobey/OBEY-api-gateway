//! Gemini REST v1beta front door (`generateContent` /
//! `streamGenerateContent`).
//!
//! Gateway-owned protocol types for the Gemini v1beta wire format,
//! mirroring the conventions of [`crate::anthropic`].

pub mod models;

pub use models::{
Candidate, CitationMetadata, Content, FunctionCall, FunctionCallingConfig, FunctionDeclaration,
FunctionResponse, GeminiModel, GeminiModelList, GeminiRequest, GeminiResponse, GeminiSseChunk,
GenerationConfig, InlineData, Part, PromptFeedback, Tool, ToolConfig, UsageMetadata,
new_response_id,
};

pub mod count_tokens;
pub mod errors;
pub mod passthrough;
pub mod synthesize_response;
pub mod synthesize_stream;
pub mod translate_request;
