"""Provider-agnostic model layer."""

from app.models.base import (
    ImagePart,
    LLMClient,
    LLMError,
    LLMErrorKind,
    LLMResponse,
    Message,
    Role,
    TextPart,
    ToolCall,
    ToolSpec,
    Usage,
)
from app.models.embeddings import EmbeddingClient
from app.models.registry import get_embeddings, get_llm

__all__ = [
    "EmbeddingClient",
    "ImagePart",
    "LLMClient",
    "LLMError",
    "LLMErrorKind",
    "LLMResponse",
    "Message",
    "Role",
    "TextPart",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "get_embeddings",
    "get_llm",
]
