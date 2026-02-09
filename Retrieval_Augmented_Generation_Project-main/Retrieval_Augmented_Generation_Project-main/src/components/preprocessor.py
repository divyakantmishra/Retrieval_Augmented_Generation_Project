from typing import List, Dict, Tuple, Union, Any
import re
import torch
# import io

from .preprocessor_modules import PDFExtractor, DOCXExtractor, TXTExtractor, HTMExtractor, Cleaner, SmartAdaptiveChunker

class Preprocessor:
    def __init__(self):
        self.pdf_extractor = PDFExtractor(ignore_header_footer_freq = 0.6)
        self.docx_extractor = DOCXExtractor()
        self.txt_extractor = TXTExtractor()
        self.htm_extractor = HTMExtractor()
        self.cleaner = Cleaner(min_words=3, min_similarity=0.88, strict=False)
        self.chunker = SmartAdaptiveChunker(model_name="bert-base-uncased", similarity_threshold=0.80)
        
        
    def execute(self, file_bytes: bytes, file_type: str, max_token_len: int, min_token_len: int) -> List[Dict[str, Any]]:
        """Full preprocessor pipeline: extract -> clean -> refine."""
        extracted_blocks = self.extract(file_bytes, file_type)
        cleaned_blocks = self.clean(extracted_blocks)
        refined_blocks = self.refine(cleaned_blocks, max_token_len, min_token_len)
        return refined_blocks

    def extract(self, file_bytes: bytes, file_type: str) -> List[Dict[str, str]]:
        """Dispatch to correct extractor."""
        file_type = file_type.lower()

        if file_type == "pdf":
            return self.pdf_extractor.run(file_bytes)
        elif file_type in ["docx", "doc"]:
            return self.docx_extractor.run(file_bytes)
        elif file_type == "txt":
            return self.txt_extractor.run(file_bytes)
        elif file_type in ["html", "htm"]:
            return self.htm_extractor.run(file_bytes)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
        
    def clean(self, blocks: List[Dict[str, str]]) -> List[Dict[str, str]]:
        return self.cleaner.execute(blocks)
    
    def refine(self, blocks: List[Dict[str, str]], max_token_len, min_token_len) -> List[Dict[str, Any]]:
        content = [b['content'] for b in blocks if b['content'].strip()]
        section_types = [b['section_type'] for b in blocks if b['content'].strip()]
        logical_blocks = self.chunker.delimiter_split(content, max_token_len, min_token_len)
        refined_blocks = self.chunker.semantic_refine(logical_blocks, section_types, max_token_len)
        return refined_blocks

"""
ok, regarding the context merging issue, I've thought of a method. You know in transformers, we use a positional encoding with the input that tells which neighbour token lies at how much proximity of the current token and the current context length includes before and after tokens of the current token.
So, My plan is to use a proximity based positional encoding with every doc, lets say of length m.
So while calculating  the context-similarity of semantically un-matched docs,  we will use positional encoding, along with semantic/cosine similarity, to determine which docs (any length) are very much in contextual similarity with the current doc.
Because Im relying on the fact that the words/statements more close to the current statement, will most likely to be related contextually, and more far ones are most likely to relating with other context.
and even if a contextual very similar statement is very far in the document, the semantic-similarity score will most  likely score it similar to the current doc.
Correct me if im wrong.

"""


"""

Option 1 — Self-Evaluating / Feedback-Loop RAG Idea: Build an automatic feedback loop where the model evaluates its own answers using an LLM-based “critic” (like a mini DeepSeek-R1 style system).
Option 2 — Adaptive Context Compression Idea: Before sending context to LLM, summarize or compress retrieved docs using another LLM, keeping only the most relevant chunks.
Option 3 — Active Learning from User Feedback Idea: Let users rate answers (thumbs up/down). The system retrains embeddings or adjusts context weighting accordingly.
Option 4 --- Semantic similarity clustering + context merging + redundancy reduction
Option 5 --- Contextual Reasoning Graph (Cognitive Map for RAG) Idea: Convert retrieved docs into nodes and edges, where edges represent reasoning relations like “supports”, “contradicts”, “explains”, “expands”.


"""
