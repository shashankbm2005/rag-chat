"""Core package for the RAG-Based Dataset Chatbot."""

from src.chatbot import ChatAnswer, DatasetChatbot
from src.data_loader import DatasetError, LoadedDataset, load_dataset, validate_columns
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingError, EmbeddingModel
from src.llm import GroqAnswerGenerator, LLMResponse, LLMStatus
from src.preprocessing import DocumentRecord, PreprocessingSummary, preprocess_dataset
from src.retriever import DatasetRetriever, FALLBACK_RESPONSE, RetrievalResult
from src.vector_store import FaissVectorStore, SearchResult, VectorStoreError

__all__ = [
    "ChatAnswer",
    "DatasetChatbot",
    "DatasetError",
    "DatasetRetriever",
    "DEFAULT_EMBEDDING_MODEL",
    "DocumentRecord",
    "EmbeddingError",
    "EmbeddingModel",
    "FALLBACK_RESPONSE",
    "FaissVectorStore",
    "GroqAnswerGenerator",
    "LLMResponse",
    "LLMStatus",
    "LoadedDataset",
    "PreprocessingSummary",
    "RetrievalResult",
    "SearchResult",
    "VectorStoreError",
    "load_dataset",
    "preprocess_dataset",
    "validate_columns",
]
