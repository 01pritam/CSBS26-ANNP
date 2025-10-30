# """
# Handles loading and processing of documents.
# """

# import logging
# from typing import List
# from langchain_core.documents import Document
# from langchain_core.embeddings import Embeddings
# from langchain_core.retrievers import BaseRetriever
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.document_loaders import WebBaseLoader
# from langchain_community.vectorstores import InMemoryVectorStore
# from langchain_community.vectorstores import FAISS

# logger = logging.getLogger(__name__)

# class DocumentProcessor:
#     """
#     A class to encapsulate loading, splitting, and embedding documents.
#     """
#     def __init__(
#         self,
#         embeddings: Embeddings,
#         chunk_size: int = 1000,
#         chunk_overlap: int = 100
#     ):
#         """
#         Initializes the DocumentProcessor.

#         Args:
#             embeddings: The embeddings model to use for vectorization.
#             chunk_size: The size of text chunks.
#             chunk_overlap: The overlap between text chunks.
#         """
#         self.embeddings = embeddings
#         self.text_splitter = RecursiveCharacterTextSplitter(
#             chunk_size=chunk_size,
#             chunk_overlap=chunk_overlap
#         )
#         logger.info(
#             f"DocumentProcessor initialized with chunk_size={chunk_size}, "
#             f"chunk_overlap={chunk_overlap}"
#         )

#     def _load_documents(self, source_url: str) -> List[Document]:
#         """Loads documents from a web URL."""
#         try:
#             logger.info(f"Loading documents from {source_url}...")
#             loader = WebBaseLoader(source_url)
#             documents = loader.load()
#             logger.info(f"Loaded {len(documents)} document(s).")
#             return documents
#         except Exception as e:
#             logger.error(f"Failed to load documents from {source_url}: {e}")
#             raise

#     def _split_documents(self, documents: List[Document]) -> List[Document]:
#         """Splits documents into smaller chunks."""
#         logger.info("Splitting documents into chunks...")
#         split_docs = self.text_splitter.split_documents(documents)
#         logger.info(f"Split documents into {len(split_docs)} chunks.")
#         return split_docs

#     def _create_vector_store(
#         self,
#         documents: List[Document]
#     ) -> InMemoryVectorStore:
#         """Creates an in-memory vector store from document chunks."""
#         logger.info("Creating in-memory vector store...")
#         try:
#             # Using FAISS for the InMemoryVectorStore
#             vectorstore = FAISS.from_documents(
#                 documents=documents,
#                 embedding=self.embeddings
#             )
#             # The prompt specified InMemoryVectorStore, which is often
#             # an alias or simple wrapper. FAISS is a robust choice.
#             # Let's use the explicit `InMemoryVectorStore` if available
#             # Update: `InMemoryVectorStore` is a simple dict-based store.
#             # FAISS is much more performant. Let's stick with FAISS
#             # as it's a better practice for a "real" project.
            
#             # Re-evaluating: User *specifically* asked for InMemoryVectorStore.
#             # Let's find and use that one.
#             # Ah, it's a very simple store.
#             # `from langchain.vectorstores import InMemoryVectorStore`
#             # This store's `from_documents` might be slow.
#             # Let's switch to `InMemoryVectorStore` as requested.
            
#             # Switching to the simple InMemoryVectorStore
#             from langchain.vectorstores import InMemoryVectorStore
            
#             vectorstore = InMemoryVectorStore.from_documents(
#                 documents,
#                 self.embeddings
#             )
            
#             logger.info("In-memory vector store created successfully.")
#             return vectorstore
#         except Exception as e:
#             logger.error(f"Failed to create vector store: {e}")
#             raise

#     def load_and_process(self, source_url: str) -> BaseRetriever:
#         """
#         Orchestrates the full data processing pipeline.

#         Args:
#             source_url: The URL of the document to load.

#         Returns:
#             A BaseRetriever (vector store retriever).
#         """
#         documents = self._load_documents(source_url)
#         split_docs = self._split_documents(documents)
#         vector_store = self._create_vector_store(split_docs)
        
#         # Return the vector store as a retriever
#         return vector_store.as_retriever()

"""
Handles loading and processing of documents.
"""

import logging
from typing import List
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS  # ✅ Using FAISS (more performant)

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """
    A class to encapsulate loading, splitting, and embedding documents.
    """
    def __init__(
        self,
        embeddings: Embeddings,
        chunk_size: int = 1000,
        chunk_overlap: int = 100
    ):
        """
        Initializes the DocumentProcessor.

        Args:
            embeddings: The embeddings model to use for vectorization.
            chunk_size: The size of text chunks.
            chunk_overlap: The overlap between text chunks.
        """
        self.embeddings = embeddings
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        logger.info(
            f"DocumentProcessor initialized with chunk_size={chunk_size}, "
            f"chunk_overlap={chunk_overlap}"
        )

    def _load_documents(self, source_url: str) -> List[Document]:
        """Loads documents from a web URL."""
        try:
            logger.info(f"Loading documents from {source_url}...")
            loader = WebBaseLoader(source_url)
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} document(s).")
            return documents
        except Exception as e:
            logger.error(f"Failed to load documents from {source_url}: {e}")
            raise

    def _split_documents(self, documents: List[Document]) -> List[Document]:
        """Splits documents into smaller chunks."""
        logger.info("Splitting documents into chunks...")
        split_docs = self.text_splitter.split_documents(documents)
        logger.info(f"Split documents into {len(split_docs)} chunks.")
        return split_docs

    def _create_vector_store(self, documents: List[Document]) -> FAISS:
        """Creates a FAISS vector store from document chunks."""
        logger.info("Creating FAISS vector store...")
        try:
            # Using FAISS - it's performant and works well with LangChain 1.0+
            vectorstore = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
            
            logger.info("FAISS vector store created successfully.")
            return vectorstore
        except Exception as e:
            logger.error(f"Failed to create vector store: {e}")
            raise

    def load_and_process(self, source_url: str) -> BaseRetriever:
        """
        Orchestrates the full data processing pipeline.

        Args:
            source_url: The URL of the document to load.

        Returns:
            A BaseRetriever (vector store retriever).
        """
        documents = self._load_documents(source_url)
        split_docs = self._split_documents(documents)
        vector_store = self._create_vector_store(split_docs)
        
        # Return the vector store as a retriever
        return vector_store.as_retriever()
