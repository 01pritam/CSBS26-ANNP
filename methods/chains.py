# """
# Implements the creation logic for all 7 RAG method chains.
# Each function returns a runnable chain that can be invoked with a query.
# """

# from typing import Any, Dict, List
# import logging

# from langchain_core.runnables import Runnable, RunnablePassthrough, RunnableParallel
# from langchain_core.language_models import BaseChatModel
# from langchain_core.embeddings import Embeddings
# from langchain_core.retrievers import BaseRetriever
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# from langchain_core.documents import Document

# # ✅ CORRECT imports for LangChain 1.0 - retrievers are now in langchain-classic
# from langchain_community.document_transformers import LongContextReorder
# from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
# from langchain_classic.retrievers.document_compressors import LLMChainExtractor
# from langchain_classic.retrievers.multi_query import MultiQueryRetriever




# logger = logging.getLogger(__name__)


# logger = logging.getLogger(__name__)


# # Default prompt template
# DEFAULT_PROMPT = ChatPromptTemplate.from_messages([
#     ("system", "You are a helpful assistant. Answer the question based on the following context:\n\n{context}"),
#     ("human", "{question}")
# ])


# def format_docs(docs: List[Document]) -> str:
#     """Format documents into a single string."""
#     return "\n\n".join(doc.page_content for doc in docs)


# # --- 1. Stuff Method ---
# def get_stuff_chain(
#     llm: BaseChatModel,
#     retriever: BaseRetriever
# ) -> Runnable:
#     """
#     Creates a chain using the 'stuff' method.
#     This method stuffs all retrieved documents into a single prompt.
#     """
#     logger.debug("Initializing Stuff chain")
    
#     chain = (
#         RunnableParallel(
#             {
#                 "context": retriever | format_docs,
#                 "question": RunnablePassthrough()
#             }
#         )
#         | DEFAULT_PROMPT
#         | llm
#         | StrOutputParser()
#     )
    
#     # Wrap to return source documents
#     return RunnableParallel(
#         {
#             "result": chain,
#             "source_documents": retriever
#         }
#     )


# # --- 2. Refine Method ---
# def get_refine_chain(
#     llm: BaseChatModel,
#     retriever: BaseRetriever
# ) -> Runnable:
#     """
#     Creates a chain using the 'refine' method.
#     This method iterates through documents, refining the answer with each one.
#     """
#     logger.debug("Initializing Refine chain")
    
#     refine_prompt = ChatPromptTemplate.from_messages([
#         ("system", "You have an existing answer: {existing_answer}\n\n"
#                    "Refine it based on this additional context:\n{context}\n\n"
#                    "If the context is useful, refine the answer. Otherwise, return the existing answer."),
#         ("human", "{question}")
#     ])
    
#     initial_prompt = ChatPromptTemplate.from_messages([
#         ("system", "Answer the question based on this context:\n{context}"),
#         ("human", "{question}")
#     ])
    
#     async def refine_logic(inputs: Dict) -> Dict:
#         question = inputs["question"]
#         docs = await retriever.ainvoke(question)
        
#         # Initial answer from first doc
#         initial_answer = await (
#             initial_prompt
#             | llm
#             | StrOutputParser()
#         ).ainvoke({"context": docs[0].page_content, "question": question})
        
#         # Refine with remaining docs
#         current_answer = initial_answer
#         for doc in docs[1:]:
#             current_answer = await (
#                 refine_prompt
#                 | llm
#                 | StrOutputParser()
#             ).ainvoke({
#                 "existing_answer": current_answer,
#                 "context": doc.page_content,
#                 "question": question
#             })
        
#         return {"result": current_answer, "source_documents": docs}
    
#     return RunnablePassthrough() | refine_logic


# # --- 3. Map-Reduce Method ---
# def get_map_reduce_chain(
#     llm: BaseChatModel,
#     retriever: BaseRetriever
# ) -> Runnable:
#     """
#     Creates a chain using the 'map_reduce' method.
#     This method applies an LLM to each document (map) and then combines the results (reduce).
#     """
#     logger.debug("Initializing Map-Reduce chain")
    
#     map_prompt = ChatPromptTemplate.from_messages([
#         ("system", "Summarize this document in relation to the question:\n{context}"),
#         ("human", "{question}")
#     ])
    
#     reduce_prompt = ChatPromptTemplate.from_messages([
#         ("system", "Combine these summaries into a final answer:\n{summaries}"),
#         ("human", "{question}")
#     ])
    
#     async def map_reduce_logic(inputs: Dict) -> Dict:
#         question = inputs["question"]
#         docs = await retriever.ainvoke(question)
        
#         # Map: summarize each doc
#         summaries = []
#         for doc in docs:
#             summary = await (
#                 map_prompt
#                 | llm
#                 | StrOutputParser()
#             ).ainvoke({"context": doc.page_content, "question": question})
#             summaries.append(summary)
        
#         # Reduce: combine summaries
#         final_answer = await (
#             reduce_prompt
#             | llm
#             | StrOutputParser()
#         ).ainvoke({"summaries": "\n\n".join(summaries), "question": question})
        
#         return {"result": final_answer, "source_documents": docs}
    
#     return RunnablePassthrough() | map_reduce_logic


# # --- 4. Map-Rerank Method ---
# def get_map_rerank_chain(
#     llm: BaseChatModel,
#     retriever: BaseRetriever
# ) -> Runnable:
#     """
#     Creates a chain with map_rerank method.
#     This method retrieves documents, runs an LLM on each to get a score,
#     and returns the highest-scoring answer.
#     """
#     logger.debug("Initializing Map-Rerank chain")
    
#     rerank_prompt = ChatPromptTemplate.from_messages([
#         ("system", "Answer the question based on this context and provide a relevance score (0-100):\n{context}\n\n"
#                    "Format: Answer: <your answer>\nScore: <0-100>"),
#         ("human", "{question}")
#     ])
    
#     async def map_rerank_logic(inputs: Dict) -> Dict:
#         question = inputs["question"]
#         docs = await retriever.ainvoke(question)
        
#         best_answer = ""
#         best_score = -1
        
#         for doc in docs:
#             response = await (
#                 rerank_prompt
#                 | llm
#                 | StrOutputParser()
#             ).ainvoke({"context": doc.page_content, "question": question})
            
#             # Parse score
#             try:
#                 score_line = [line for line in response.split("\n") if "Score:" in line][0]
#                 score = int(score_line.split(":")[-1].strip())
#                 answer = response.split("Score:")[0].replace("Answer:", "").strip()
                
#                 if score > best_score:
#                     best_score = score
#                     best_answer = answer
#             except:
#                 continue
        
#         return {"result": best_answer, "source_documents": docs}
    
#     return RunnablePassthrough() | map_rerank_logic


# # --- 5. Query Step-Down Method ---
# def get_query_step_down_chain(
#     llm: BaseChatModel,
#     retriever: BaseRetriever
# ) -> Runnable:
#     """
#     Creates a chain using a MultiQueryRetriever (Query Step-Down).
#     This generates variants of the user's query to retrieve a more diverse set of documents.
#     """
#     logger.debug("Initializing Query Step-Down (MultiQueryRetriever) chain")
    
#     multi_query_retriever = MultiQueryRetriever.from_llm(
#         retriever=retriever,
#         llm=llm
#     )
    
#     chain = (
#         RunnableParallel(
#             {
#                 "context": multi_query_retriever | format_docs,
#                 "question": RunnablePassthrough()
#             }
#         )
#         | DEFAULT_PROMPT
#         | llm
#         | StrOutputParser()
#     )
    
#     return RunnableParallel(
#         {
#             "result": chain,
#             "source_documents": multi_query_retriever
#         }
#     )


# # --- 6. Reciprocal RAG (Re-ranking) Method ---
# def get_reciprocal_rag_chain(
#     llm: BaseChatModel,
#     retriever: BaseRetriever,
#     embeddings: Embeddings
# ) -> Runnable:
#     """
#     Creates a chain using Reciprocal Rank-like re-ordering.
#     Uses LongContextReorder to re-order retrieved documents.
#     """
#     logger.debug("Initializing Reciprocal RAG (LongContextReorder) chain")
    
#     reordering_compressor = LongContextReorder()
#     compression_retriever = ContextualCompressionRetriever(
#         base_compressor=reordering_compressor,
#         base_retriever=retriever
#     )
    
#     chain = (
#         RunnableParallel(
#             {
#                 "context": compression_retriever | format_docs,
#                 "question": RunnablePassthrough()
#             }
#         )
#         | DEFAULT_PROMPT
#         | llm
#         | StrOutputParser()
#     )
    
#     return RunnableParallel(
#         {
#             "result": chain,
#             "source_documents": compression_retriever
#         }
#     )


# # --- 7. Contextual Compression Method ---
# def get_contextual_compression_chain(
#     llm: BaseChatModel,
#     retriever: BaseRetriever
# ) -> Runnable:
#     """
#     Creates a chain using a ContextualCompressionRetriever.
#     Uses an LLMChainExtractor to pull out only the relevant sentences.
#     """
#     logger.debug("Initializing Contextual Compression (LLMChainExtractor) chain")
    
#     compressor = LLMChainExtractor.from_llm(llm)
#     compression_retriever = ContextualCompressionRetriever(
#         base_compressor=compressor,
#         base_retriever=retriever
#     )
    
#     chain = (
#         RunnableParallel(
#             {
#                 "context": compression_retriever | format_docs,
#                 "question": RunnablePassthrough()
#             }
#         )
#         | DEFAULT_PROMPT
#         | llm
#         | StrOutputParser()
#     )
    
#     return RunnableParallel(
#         {
#             "result": chain,
#             "source_documents": compression_retriever
#         }
#     )


"""
Implements the creation logic for all 7 RAG method chains.
Each function returns a runnable chain that can be invoked with a query.
"""

from typing import Any, Dict, List
import logging

from langchain_core.runnables import Runnable, RunnablePassthrough, RunnableParallel
from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

# Correct imports for LangChain 1.0+
from langchain_community.document_transformers import LongContextReorder
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

logger = logging.getLogger(__name__)


# Default prompt template
DEFAULT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer the question based on the following context:\n\n{context}"),
    ("human", "{question}")
])


def format_docs(docs: List[Document]) -> str:
    """Format documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


# --- 1. Stuff Method ---
def get_stuff_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever
) -> Runnable:
    """
    Creates a chain using the 'stuff' method.
    This method stuffs all retrieved documents into a single prompt.
    """
    logger.debug("Initializing Stuff chain")
    
    def stuff_chain(inputs: Dict) -> Dict:
        query = inputs.get("query", inputs) if isinstance(inputs, dict) else inputs
        docs = retriever.invoke(query)
        context = format_docs(docs)
        
        response = (
            DEFAULT_PROMPT
            | llm
            | StrOutputParser()
        ).invoke({"context": context, "question": query})
        
        return {"result": response, "source_documents": docs}
    
    return RunnablePassthrough() | stuff_chain


# --- 2. Refine Method ---
def get_refine_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever
) -> Runnable:
    """
    Creates a chain using the 'refine' method.
    This method iterates through documents, refining the answer with each one.
    """
    logger.debug("Initializing Refine chain")
    
    refine_prompt = ChatPromptTemplate.from_messages([
        ("system", "You have an existing answer: {existing_answer}\n\n"
                   "Refine it based on this additional context:\n{context}\n\n"
                   "If the context is useful, refine the answer. Otherwise, return the existing answer."),
        ("human", "{question}")
    ])
    
    initial_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question based on this context:\n{context}"),
        ("human", "{question}")
    ])
    
    def refine_logic(inputs: Dict) -> Dict:
        query = inputs.get("query", inputs) if isinstance(inputs, dict) else inputs
        docs = retriever.invoke(query)
        
        if not docs:
            return {"result": "No documents found.", "source_documents": []}
        
        # Initial answer from first doc
        initial_answer = (
            initial_prompt
            | llm
            | StrOutputParser()
        ).invoke({"context": docs[0].page_content, "question": query})
        
        # Refine with remaining docs
        current_answer = initial_answer
        for doc in docs[1:]:
            current_answer = (
                refine_prompt
                | llm
                | StrOutputParser()
            ).invoke({
                "existing_answer": current_answer,
                "context": doc.page_content,
                "question": query
            })
        
        return {"result": current_answer, "source_documents": docs}
    
    return RunnablePassthrough() | refine_logic


# --- 3. Map-Reduce Method ---
def get_map_reduce_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever
) -> Runnable:
    """
    Creates a chain using the 'map_reduce' method.
    This method applies an LLM to each document (map) and then combines the results (reduce).
    """
    logger.debug("Initializing Map-Reduce chain")
    
    map_prompt = ChatPromptTemplate.from_messages([
        ("system", "Summarize this document in relation to the question:\n{context}"),
        ("human", "{question}")
    ])
    
    reduce_prompt = ChatPromptTemplate.from_messages([
        ("system", "Combine these summaries into a final answer:\n{summaries}"),
        ("human", "{question}")
    ])
    
    def map_reduce_logic(inputs: Dict) -> Dict:
        query = inputs.get("query", inputs) if isinstance(inputs, dict) else inputs
        docs = retriever.invoke(query)
        
        if not docs:
            return {"result": "No documents found.", "source_documents": []}
        
        # Map: summarize each doc
        summaries = []
        for doc in docs:
            summary = (
                map_prompt
                | llm
                | StrOutputParser()
            ).invoke({"context": doc.page_content, "question": query})
            summaries.append(summary)
        
        # Reduce: combine summaries
        final_answer = (
            reduce_prompt
            | llm
            | StrOutputParser()
        ).invoke({"summaries": "\n\n".join(summaries), "question": query})
        
        return {"result": final_answer, "source_documents": docs}
    
    return RunnablePassthrough() | map_reduce_logic


# --- 4. Map-Rerank Method ---
def get_map_rerank_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever
) -> Runnable:
    """
    Creates a chain with map_rerank method.
    This method retrieves documents, runs an LLM on each to get a score,
    and returns the highest-scoring answer.
    """
    logger.debug("Initializing Map-Rerank chain")
    
    rerank_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question based on this context and provide a relevance score (0-100):\n{context}\n\n"
                   "Format: Answer: <your answer>\nScore: <0-100>"),
        ("human", "{question}")
    ])
    
    def map_rerank_logic(inputs: Dict) -> Dict:
        query = inputs.get("query", inputs) if isinstance(inputs, dict) else inputs
        docs = retriever.invoke(query)
        
        if not docs:
            return {"result": "No documents found.", "source_documents": []}
        
        best_answer = ""
        best_score = -1
        
        for doc in docs:
            response = (
                rerank_prompt
                | llm
                | StrOutputParser()
            ).invoke({"context": doc.page_content, "question": query})
            
            # Parse score
            try:
                score_line = [line for line in response.split("\n") if "Score:" in line][0]
                score = int(score_line.split(":")[-1].strip())
                answer = response.split("Score:")[0].replace("Answer:", "").strip()
                
                if score > best_score:
                    best_score = score
                    best_answer = answer
            except:
                continue
        
        return {"result": best_answer if best_answer else "No valid answer found.", "source_documents": docs}
    
    return RunnablePassthrough() | map_rerank_logic


# --- 5. Query Step-Down Method ---
def get_query_step_down_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever
) -> Runnable:
    """
    Creates a chain using a MultiQueryRetriever (Query Step-Down).
    This generates variants of the user's query to retrieve a more diverse set of documents.
    """
    logger.debug("Initializing Query Step-Down (MultiQueryRetriever) chain")
    
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=retriever,
        llm=llm
    )
    
    def multi_query_chain(inputs: Dict) -> Dict:
        query = inputs.get("query", inputs) if isinstance(inputs, dict) else inputs
        docs = multi_query_retriever.invoke(query)
        context = format_docs(docs)
        
        response = (
            DEFAULT_PROMPT
            | llm
            | StrOutputParser()
        ).invoke({"context": context, "question": query})
        
        return {"result": response, "source_documents": docs}
    
    return RunnablePassthrough() | multi_query_chain


# --- 6. Reciprocal RAG (Re-ranking) Method ---
def get_reciprocal_rag_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever,
    embeddings: Embeddings
) -> Runnable:
    """
    Creates a chain using document re-ordering.
    Uses LongContextReorder to re-order retrieved documents.
    """
    logger.debug("Initializing Reciprocal RAG (LongContextReorder) chain")
    
    def reorder_chain(inputs: Dict) -> Dict:
        query = inputs.get("query", inputs) if isinstance(inputs, dict) else inputs
        docs = retriever.invoke(query)
        
        # Reorder documents
        reordering = LongContextReorder()
        reordered_docs = reordering.transform_documents(docs)
        
        context = format_docs(reordered_docs)
        
        response = (
            DEFAULT_PROMPT
            | llm
            | StrOutputParser()
        ).invoke({"context": context, "question": query})
        
        return {"result": response, "source_documents": reordered_docs}
    
    return RunnablePassthrough() | reorder_chain


# --- 7. Contextual Compression Method ---
def get_contextual_compression_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever
) -> Runnable:
    """
    Creates a chain using a ContextualCompressionRetriever.
    Uses an LLMChainExtractor to pull out only the relevant sentences.
    """
    logger.debug("Initializing Contextual Compression (LLMChainExtractor) chain")
    
    compressor = LLMChainExtractor.from_llm(llm)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=retriever
    )
    
    def compression_chain(inputs: Dict) -> Dict:
        query = inputs.get("query", inputs) if isinstance(inputs, dict) else inputs
        docs = compression_retriever.invoke(query)
        context = format_docs(docs)
        
        response = (
            DEFAULT_PROMPT
            | llm
            | StrOutputParser()
        ).invoke({"context": context, "question": query})
        
        return {"result": response, "source_documents": docs}
    
    return RunnablePassthrough() | compression_chain
