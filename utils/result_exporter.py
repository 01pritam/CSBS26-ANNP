"""
Handles exporting comparison results to files (JSON, CSV).
"""

import logging
import pandas as pd
import json
import os
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

def save_results(
    results: List[Dict[str, Any]],
    output_dir: str,
    filename_prefix: str
) -> None:
    """
    Saves the comparison results to both JSON and CSV formats.

    Args:
        results: A list of dictionaries, where each dict is a method's result.
        output_dir: The directory to save the files in.
        filename_prefix: The prefix for the output filenames (e.g., "rag_comparison").
    """
    # Ensure the results directory exists
    try:
        os.makedirs(output_dir, exist_ok=True)
    except OSError as e:
        logger.error(f"Failed to create output directory {output_dir}: {e}")
        return

    # --- Prepare data for export (flatten source docs) ---
    export_data = []
    for res in results:
        # Create a copy to avoid modifying the original
        data_point = res.copy()
        
        # Flatten source documents into a string for easier CSV/JSON viewing
        if "source_docs" in data_point and data_point["source_docs"]:
            sources = []
            for i, doc in enumerate(data_point["source_docs"]):
                source_str = f"Source {i+1} (Metadata: {doc.metadata}):\n"
                source_str += doc.page_content[:150] + "..." # Truncate for readability
                sources.append(source_str)
            data_point["source_docs_summary"] = "\n\n".join(sources)
        else:
            data_point["source_docs_summary"] = "No sources returned."
        
        # Remove the complex object
        if "source_docs" in data_point:
            del data_point["source_docs"]
        
        export_data.append(data_point)

    # --- Save to CSV ---
    csv_path = os.path.join(output_dir, f"{filename_prefix}_results.csv")
    try:
        df = pd.DataFrame(export_data)
        # Reorder columns for better readability
        cols = [
            "method",
            "exec_time_s",
            "num_source_docs",
            "answer",
            "source_docs_summary",
            "error"
        ]
        # Filter for columns that actually exist in the data
        final_cols = [c for c in cols if c in df.columns]
        df = df[final_cols]
        
        df.to_csv(csv_path, index=False, encoding="utf-8")
        logger.info(f"Successfully saved results to {csv_path}")
    except Exception as e:
        logger.error(f"Failed to save CSV results: {e}")

    # --- Save to JSON ---
    json_path = os.path.join(output_dir, f"{filename_prefix}_results.json")
    try:
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=4, ensure_ascii=False)
        logger.info(f"Successfully saved results to {json_path}")
    except Exception as e:
        logger.error(f"Failed to save JSON results: {e}")