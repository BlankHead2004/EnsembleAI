import os
from typing import List
import pandas as pd
import pypdf
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .loaders import collect_documents
from .query import retrieval_query
from .tools import Tool, ToolResult


class RAGTool(Tool):
    def __init__(self, file_paths: List[str], chunk_size: int = 1000, chunk_overlap: int = 200):
        if isinstance(file_paths, (str, bytes)) or hasattr(file_paths, "__fspath__"):
            file_paths = [file_paths]
        file_paths = [os.fsdecode(path) for path in file_paths]
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
            raise ValueError("chunk_size must be an integer of at least 1")
        if not isinstance(chunk_overlap, int) or isinstance(chunk_overlap, bool) or chunk_overlap < 0:
            raise ValueError("chunk_overlap must be an integer of at least 0")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.file_paths = file_paths
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embeddings = None
        self.vector_store = None
        self.skipped = []
        self.load_errors = []
        self._initialize_vector_store()

    def _read_pdf(self, file_path: str) -> str:
        text = ""
        with open(file_path, "rb") as file:
            pdf_reader = pypdf.PdfReader(file)
            for page in pdf_reader.pages:
                text += (page.extract_text() or "") + "\n"
        return text

    def _read_csv(self, file_path: str) -> str:
        df = pd.read_csv(file_path)
        text = ""
        for _, row in df.iterrows():
            text += " | ".join(f"{col}: {row[col]}" for col in df.columns) + "\n"
        return text

    def _load_text(self, file_path: str):
        if file_path.lower().endswith(".pdf"):
            return self._read_pdf(file_path)
        if file_path.lower().endswith(".csv"):
            return self._read_csv(file_path)
        return None

    def _initialize_vector_store(self):
        texts, skipped, errors = collect_documents(self.file_paths, self._load_text)
        self.skipped.extend(skipped)
        self.load_errors.extend(errors)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        documents = []
        for text in texts:
            documents.extend(text_splitter.split_text(text))
        if not documents:
            return
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            self.vector_store = FAISS.from_texts(documents, self.embeddings)
        except Exception as exc:
            self.embeddings = None
            self.vector_store = None
            self.load_errors.append(f"Could not build the search index: {exc}")

    def _failure(self, message):
        return ToolResult(message, error=message)

    def use(self, agent, context="", n_results: int = 3) -> str:
        if not self.vector_store:
            parts = ["No documents have been processed. PDF and CSV files are supported."]
            if self.skipped:
                parts.append("Skipped: " + ", ".join(self.skipped) + ".")
            if self.load_errors:
                parts.append("Unreadable: " + "; ".join(self.load_errors) + ".")
            return self._failure(" ".join(parts))

        try:
            query = retrieval_query(agent.work, context)
            relevant_docs = self.vector_store.similarity_search(query, k=n_results)
        except Exception as exc:
            return self._failure(f"Retrieval failed: {exc}")
        chunks = "\n\n".join(doc.page_content for doc in relevant_docs)
        if not chunks.strip():
            return self._failure("No relevant passages found.")
        note = ""
        if self.load_errors:
            note = "Unreadable files: " + "; ".join(self.load_errors) + "\n\n"
        body = f"{note}Retrieved passages:\n{chunks}"
        if self.load_errors:
            return ToolResult(body, error="; ".join(self.load_errors))
        return body

    def add_document(self, file_path: str):
        file_path = os.fsdecode(file_path)
        try:
            text = self._load_text(file_path)
        except Exception as exc:
            message = f"{file_path}: {exc}"
            self.load_errors.append(message)
            return message
        if text is None:
            self.skipped.append(file_path)
            return "Unsupported file format. Please provide PDF or CSV files."
        if not str(text).strip():
            message = f"{file_path}: file is empty"
            self.load_errors.append(message)
            return message

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        chunks = text_splitter.split_text(text)
        if not chunks:
            message = f"{file_path}: file is empty"
            self.load_errors.append(message)
            return message
        try:
            if self.embeddings is None:
                self.embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
            if self.vector_store:
                self.vector_store.add_texts(chunks)
            else:
                self.vector_store = FAISS.from_texts(chunks, self.embeddings)
        except Exception as exc:
            message = f"Could not build the search index: {exc}"
            self.load_errors.append(message)
            return message
        self.file_paths.append(file_path)
        return f"Added {file_path}"
