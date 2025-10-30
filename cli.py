# """
# Command-Line Interface for the RAG Comparator project.
# """

# import argparse
# import logging
# from config.settings import settings
# from utils.logging_setup import setup_logging
# from utils.data_loader import DocumentProcessor
# from utils.result_exporter import save_results
# from rag_comparator import RAGComparator

# from langchain_google_genai import (
#     ChatGoogleGenerativeAI,
#     GoogleGenerativeAIEmbeddings
# )

# # Setup logger for this module
# logger = logging.getLogger(__name__)

# def main():
#     """
#     Main entry point for the CLI.
#     """
#     # 1. Setup Logging
#     setup_logging()
    
#     # 2. Setup Argument Parser
#     parser = argparse.ArgumentParser(
#         description="Compare 7 RAG methods using LangChain and Google Gemini.",
#         formatter_class=argparse.ArgumentDefaultsHelpFormatter
#     )
#     parser.add_argument(
#         "--url",
#         type=str,
#         default="https://lilianweng.github.io/posts/2023-06-23-agent/",
#         help="The URL of the web page to use as the data source."
#     )
#     parser.add_argument(
#         "--query",
#         type=str,
#         default="What are the main components of an LLM-powered autonomous agent?",
#         help="The query to ask the RAG models."
#     )
#     args = parser.parse_args()

#     logger.info("Starting RAG Comparator CLI...")
#     logger.info(f"Using URL: {args.url}")
#     logger.info(f"Using Query: {args.query}")

#     try:
#         # 3. Load Config and Initialize Models
#         logger.info("Loading configuration and initializing models...")
        
#         # Check if API key is set
#         if not settings.GOOGLE_API_KEY or "YOUR_API_KEY" in settings.GOOGLE_API_KEY:
#             logger.critical(
#                 "GOOGLE_API_KEY is not set. "
#                 "Please create a .env file and add your API key."
#             )
#             return

#         llm = ChatGoogleGenerativeAI(
#             model=settings.LLM_MODEL_NAME,
#             temperature=settings.LLM_TEMPERATURE,
#             max_retries=settings.LLM_MAX_RETRIES,
#             google_api_key=settings.GOOGLE_API_KEY
#         )
        
#         embeddings = GoogleGenerativeAIEmbeddings(
#             model=settings.EMBEDDING_MODEL_NAME,
#             google_api_key=settings.GOOGLE_API_KEY
#         )
#         logger.info("LLM and Embeddings models initialized.")

#         # 4. Load and Process Data
#         logger.info("Initializing DocumentProcessor...")
#         processor = DocumentProcessor(
#             embeddings=embeddings,
#             chunk_size=settings.CHUNK_SIZE,
#             chunk_overlap=settings.CHUNK_OVERLAP
#         )
        
#         # This is the long-running step
#         retriever = processor.load_and_process(args.url)
#         logger.info("Document processing complete. Retriever is ready.")

#         # 5. Initialize and Run Comparator
#         logger.info("Initializing RAGComparator...")
#         comparator = RAGComparator(
#             llm=llm,
#             retriever=retriever,
#             embeddings=embeddings,
#             logger=logger
#         )
        
#         results = comparator.run_comparison(args.query)

#         # 6. Print and Export Results
#         logger.info("Comparison complete. Printing and exporting results...")
#         comparator.print_results(results)
        
#         save_results(
#             results=results,
#             output_dir=settings.RESULTS_DIR,
#             filename_prefix=settings.RESULTS_FILENAME_PREFIX
#         )
        
#         logger.info("Process finished successfully.")

#     except Exception as e:
#         logger.critical(f"An unhandled error occurred: {e}", exc_info=True)

# if __name__ == "__main__":
#     main()


"""
Command-Line Interface for the RAG Comparator project.
"""

import argparse
import logging
from config.settings import settings
from utils.logging_setup import setup_logging
from utils.data_loader import DocumentProcessor
from utils.result_exporter import save_results
from rag_comparator import RAGComparator

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings  # ✅ Changed import

# Setup logger for this module
logger = logging.getLogger(__name__)

def main():
    """
    Main entry point for the CLI.
    """
    # 1. Setup Logging
    setup_logging()
    
    # 2. Setup Argument Parser
    parser = argparse.ArgumentParser(
        description="Compare 7 RAG methods using LangChain and Google Gemini.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--url",
        type=str,
        default="https://lilianweng.github.io/posts/2023-06-23-agent/",
        help="The URL of the web page to use as the data source."
    )
    parser.add_argument(
        "--query",
        type=str,
        default="What are the main components of an LLM-powered autonomous agent?",
        help="The query to ask the RAG models."
    )
    args = parser.parse_args()

    logger.info("Starting RAG Comparator CLI...")
    logger.info(f"Using URL: {args.url}")
    logger.info(f"Using Query: {args.query}")

    try:
        # 3. Load Config and Initialize Models
        logger.info("Loading configuration and initializing models...")
        
        # Check if API key is set (only needed for LLM now)
        if not settings.GOOGLE_API_KEY or "YOUR_API_KEY" in settings.GOOGLE_API_KEY:
            logger.critical(
                "GOOGLE_API_KEY is not set. "
                "Please create a .env file and add your API key."
            )
            return

        llm = ChatGoogleGenerativeAI(
            model=settings.LLM_MODEL_NAME,
            temperature=settings.LLM_TEMPERATURE,
            max_retries=settings.LLM_MAX_RETRIES,
            google_api_key=settings.GOOGLE_API_KEY
        )
        
        # ✅ Changed to HuggingFace embeddings (free, no quota limits)
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        logger.info("LLM and Embeddings models initialized.")

        # 4. Load and Process Data
        logger.info("Initializing DocumentProcessor...")
        processor = DocumentProcessor(
            embeddings=embeddings,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP
        )
        
        # This is the long-running step
        retriever = processor.load_and_process(args.url)
        logger.info("Document processing complete. Retriever is ready.")

        # 5. Initialize and Run Comparator
        logger.info("Initializing RAGComparator...")
        comparator = RAGComparator(
            llm=llm,
            retriever=retriever,
            embeddings=embeddings,
            logger=logger
        )
        
        results = comparator.run_comparison(args.query)

        # 6. Print and Export Results
        logger.info("Comparison complete. Printing and exporting results...")
        comparator.print_results(results)
        
        save_results(
            results=results,
            output_dir=settings.RESULTS_DIR,
            filename_prefix=settings.RESULTS_FILENAME_PREFIX
        )
        
        logger.info("Process finished successfully.")

    except Exception as e:
        logger.critical(f"An unhandled error occurred: {e}", exc_info=True)

if __name__ == "__main__":
    main()
