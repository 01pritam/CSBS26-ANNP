"""
The core RAGComparator class that orchestrates the comparison.
"""

import logging
import time
from typing import List, Dict, Any, Tuple, Callable
from tqdm import tqdm
from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document

from methods import (
    get_stuff_chain,
    get_refine_chain,
    get_map_reduce_chain,
    get_map_rerank_chain,
    get_query_step_down_chain,
    get_contextual_compression_chain,
    get_reciprocal_rag_chain
)

class RAGComparator:
    """
    Orchestrates the execution and comparison of multiple RAG methods.
    """
    
    def __init__(
        self,
        llm: BaseChatModel,
        retriever: BaseRetriever,
        embeddings: Embeddings,
        logger: logging.Logger
    ):
        """
        Initializes the comparator with shared components.
        """
        self.llm = llm
        self.retriever = retriever
        self.embeddings = embeddings
        self.logger = logger
        self.methods: List[Tuple[str, Callable]] = []
        self._register_methods()

    def _register_methods(self):
        """Initializes and registers all RAG methods to be compared."""
        self.methods = [
            ("1. Stuff", lambda: get_stuff_chain(self.llm, self.retriever)),
            ("2. Refine", lambda: get_refine_chain(self.llm, self.retriever)),
            ("3. Map-Reduce", lambda: get_map_reduce_chain(self.llm, self.retriever)),
            ("4. Map-Rerank", lambda: get_map_rerank_chain(self.llm, self.retriever)),
            ("5. Query Step-Down (MultiQuery)", lambda: get_query_step_down_chain(self.llm, self.retriever)),
            ("6. Reciprocal RAG (Re-ranking)", lambda: get_reciprocal_rag_chain(self.llm, self.retriever, self.embeddings)),
            ("7. Contextual Compression", lambda: get_contextual_compression_chain(self.llm, self.retriever)),
        ]
        self.logger.info(f"Registered {len(self.methods)} RAG methods for comparison.")

    def _run_chain(
        self,
        method_name: str,
        chain: Any,
        query: str
    ) -> Dict[str, Any]:
        """
        Helper function to run a chain, time it, and handle outputs.
        """
        self.logger.info(f"--- Executing method: {method_name} ---")
        start_time = time.perf_counter()
        
        try:
            # Different chains have different input/output keys
            if method_name == "4. Map-Rerank":
                # MapRerankChain expects 'query' and 'input_documents'
                # We let it fetch its own docs via its retriever
                result = chain.invoke({"query": query})
                answer = result.get("answer", "No answer found.")
                docs = result.get("source_documents", [])
            else:
                # Most RetrievalQA chains expect 'query'
                result = chain.invoke({"query": query})
                answer = result.get("result", "No answer found.")
                docs = result.get("source_documents", [])
            
            end_time = time.perf_counter()
            exec_time = end_time - start_time
            self.logger.info(f"Method {method_name} finished in {exec_time:.4f}s.")
            
            return {
                "method": method_name,
                "answer": answer,
                "source_docs": docs,
                "num_source_docs": len(docs),
                "exec_time_s": round(exec_time, 4),
                "error": None,
            }
        
        except Exception as e:
            end_time = time.perf_counter()
            exec_time = end_time - start_time
            self.logger.error(
                f"Method {method_name} failed after {exec_time:.4f}s. Error: {e}",
                exc_info=True  # Log traceback
            )
            return {
                "method": method_name,
                "answer": "Error during execution.",
                "source_docs": [],
                "num_source_docs": 0,
                "exec_time_s": round(exec_time, 4),
                "error": str(e),
            }

    def run_comparison(self, query: str) -> List[Dict[str, Any]]:
        """
        Runs all registered RAG methods against the given query.

        Args:
            query: The user query to answer.

        Returns:
            A list of result dictionaries, one for each method.
        """
        self.logger.info(f"Starting RAG comparison for query: '{query}'")
        results = []

        # Use tqdm for a progress bar
        for name, chain_builder in tqdm(self.methods, desc="Comparing RAG Methods"):
            chain = chain_builder()
            result_data = self._run_chain(name, chain, query)
            results.append(result_data)
        
        self.logger.info("All RAG methods executed.")
        return results

    def print_results(self, results: List[Dict[str, Any]]) -> None:
        """
        Prints a formatted summary of the comparison results to the console.
        """
        print("\n" + "="*80)
        print(" RAG METHOD COMPARISON RESULTS")
        print("="*80 + "\n")

        # Sort by execution time (fastest first)
        sorted_results = sorted(results, key=lambda x: x["exec_time_s"])
        
        for i, res in enumerate(sorted_results):
            print(f"--- Rank {i+1}: {res['method']} ---")
            print(f"  Execution Time: {res['exec_time_s']:.4f} s")
            print(f"  Source Docs:    {res['num_source_docs']}")
            print(f"  Error:          {res['error'] if res['error'] else 'None'}")
            print(f"  Answer:         {res['answer'][:250]}...")
            print("-"*80 + "\n")

        # Highlight best performers
        fastest = sorted_results[0]
        slowest = sorted_results[-1]
        
        # Note: "Most accurate" is subjective and requires human evaluation
        # We can use "most documents" as a proxy for "most thorough"
        most_docs = max(results, key=lambda x: x["num_source_docs"])
        
        print("--- 📊 Summary Statistics ---")
        print(f"  ⚡ Fastest Method: {fastest['method']} ({fastest['exec_time_s']:.4f} s)")
        print(f"  🐢 Slowest Method: {slowest['method']} ({slowest['exec_time_s']:.4f} s)")
        print(f"  📚 Most Thorough (most docs): {most_docs['method']} ({most_docs['num_source_docs']} docs)")
        print("="*80)