"""
Implements the creation logic for all 7 RAG method chains.

Each function returns a runnable chain (or chain-like object) that
can be invoked with a query.
"""

from typing import Any
from langchain_core.runnables import Runnable  # or schema.runnable for older versions
from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.qa_with_sources import load_qa_with_sources_chain
from langchain.chains import RetrievalQA, MapRerankChain
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import (
    LLMChainExtractor,
    LongContextReorder
)
from langchain.retrievers.multi_query import MultiQueryRetriever
import logging

logger = logging.getLogger(__name__)

# --- 1. Stuff Method ---
def get_stuff_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever
) -> RetrievalQA:
    """
    Creates a RetrievalQA chain using the 'stuff' method.
    This method stuffs all retrieved documents into a single prompt.
    """
    logger.debug("Initializing Stuff chain")
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )

# --- 2. Refine Method ---
def get_refine_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever
) -> RetrievalQA:
    """
    Creates a RetrievalQA chain using the 'refine' method.
    This method iterates through documents, refining the answer with each one.
    """
    logger.debug("Initializing Refine chain")
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="refine",
        retriever=retriever,
        return_source_documents=True,
    )

# --- 3. Map-Reduce Method ---
def get_map_reduce_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever
) -> RetrievalQA:
    """
    Creates a RetrievalQA chain using the 'map_reduce' method.
    This method applies an LLM to each document (map) and then
    combines the results (reduce).
    """
    logger.debug("Initializing Map-Reduce chain")
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="map_reduce",
        retriever=retriever,
        return_source_documents=True,
    )

# --- 4. Map-Rerank Method ---
def get_map_rerank_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever
) -> MapRerankChain:
    """
    Creates a MapRerankChain.
    This method retrieves documents, runs an LLM on each to get a
    score, and returns the highest-scoring answer.
    """
    logger.debug("Initializing Map-Rerank chain")
    # Note: MapRerankChain is a different class, not from RetrievalQA
    return MapRerankChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
    )

# --- 5. Query Step-Down Method ---
def get_query_step_down_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever
) -> RetrievalQA:
    """
    Creates a chain using a MultiQueryRetriever (Query Step-Down).
    This generates variants of the user's query to retrieve a more
    diverse set of documents, then stuffs them.
    """
    logger.debug("Initializing Query Step-Down (MultiQueryRetriever) chain")
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=retriever,
        llm=llm
    )
    # Use the multi-query retriever with a standard 'stuff' chain
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=multi_query_retriever,
        return_source_documents=True,
    )

# --- 6. Reciprocal RAG (Re-ranking) Method ---
def get_reciprocal_rag_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever,
    embeddings: Embeddings
) -> RetrievalQA:
    """
    Creates a chain using Reciprocal Rank-like re-ordering.
    Uses LongContextReorder to re-order retrieved documents, placing
    the most relevant ones at the beginning and end of the context
    to combat the 'lost in the middle' problem.
    """
    logger.debug("Initializing Reciprocal RAG (LongContextReorder) chain")
    
    # Compressor using LongContextReorder
    reordering_compressor = LongContextReorder()
    
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=reordering_compressor,
        base_retriever=retriever
    )
    
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=compression_retriever,
        return_source_documents=True,
    )

# --- 7. Contextual Compression Method ---
def get_contextual_compression_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever
) -> RetrievalQA:
    """
    Creates a chain using a ContextualCompressionRetriever.
    Uses an LLMChainExtractor to pull out only the relevant sentences
    from the retrieved documents *before* passing them to the final LLM.
    """
    logger.debug("Initializing Contextual Compression (LLMChainExtractor) chain")
    
    # Compressor using an LLM to extract relevant parts
    compressor = LLMChainExtractor.from_llm(llm)
    
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=retriever
    )
    
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=compression_retriever,
        return_source_documents=True,
    )