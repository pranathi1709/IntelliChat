"""Custom exception hierarchy.

Each exception carries a ``user_message`` that is safe to show in the UI
(no stack traces, keys or file system paths).
"""


class IntelliChatError(Exception):
    """Base class for all application errors."""

    default_message = "Something went wrong. Please try again."

    def __init__(self, user_message: str | None = None, *, detail: str | None = None):
        self.user_message = user_message or self.default_message
        self.detail = detail
        super().__init__(self.user_message)


# --- Claude / LLM ---------------------------------------------------------
class ClaudeError(IntelliChatError):
    """Any chat-model failure (Claude or Ollama). ``LLMError`` is an alias."""

    default_message = "The AI service returned an error."


LLMError = ClaudeError


class MissingAPIKeyError(ClaudeError):
    default_message = (
        "No Anthropic API key is configured. Add ANTHROPIC_API_KEY to your .env file, "
        "or set LLM_PROVIDER=ollama to use a free local model instead."
    )


class InvalidAPIKeyError(ClaudeError):
    default_message = "The Anthropic API key was rejected. Please check ANTHROPIC_API_KEY in your .env file."


class RateLimitedError(ClaudeError):
    default_message = "The AI service is rate limiting requests. Please wait a moment and try again."


class NetworkError(ClaudeError):
    default_message = "Could not reach the AI service. Please check your internet connection."


class ProviderUnavailableError(ClaudeError):
    default_message = "The AI model service is not available."


class ModelRefusalError(ClaudeError):
    default_message = "The model declined to answer this request."


# --- Documents ------------------------------------------------------------
class DocumentError(IntelliChatError):
    default_message = "The document could not be processed."


class UnsupportedFileError(DocumentError):
    default_message = "Only PDF files are supported."


class FileTooLargeError(DocumentError):
    default_message = "The file is too large."


class EmptyDocumentError(DocumentError):
    default_message = "The PDF does not contain any extractable text."


class OCRRequiredError(EmptyDocumentError):
    default_message = (
        "This PDF appears to be scanned (image-only). OCR is required before its text can be used."
    )


class CorruptedPDFError(DocumentError):
    default_message = "The PDF file is corrupted or cannot be opened."


# --- Retrieval ------------------------------------------------------------
class EmbeddingError(IntelliChatError):
    default_message = "Failed to generate embeddings for the document."


class VectorStoreError(IntelliChatError):
    default_message = "The vector index could not be read or updated."


class NoDocumentsError(IntelliChatError):
    default_message = "No documents are available. Upload at least one PDF in Document Chat mode."


# --- Database / input -----------------------------------------------------
class DatabaseError(IntelliChatError):
    default_message = "The local database is unavailable."


class EmptyMessageError(IntelliChatError):
    default_message = "Please enter a message."


# --- Accounts -------------------------------------------------------------
class AuthError(IntelliChatError):
    default_message = "Login failed."
