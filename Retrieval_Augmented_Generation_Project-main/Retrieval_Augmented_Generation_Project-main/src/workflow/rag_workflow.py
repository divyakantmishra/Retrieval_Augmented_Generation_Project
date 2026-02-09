from typing import Optional, Tuple, List, Dict, Any
from ..models import RAGResponse
from ..components import (
    Preprocessor,
    # LLMRequestRouter,
    LLMQueryReformulator,
    VecOperator,
    LLMAnswerGenerator
)
from .base import BaseWorkflow
from ..logger.base import StepLog
from ..logger.json_logger import JsonLogger
from ..config import Settings
import uuid
import os

# Configure logging to write to stdout
logger = JsonLogger()

class Workflow(BaseWorkflow):
    # Class-level attributes
    preprocessor = None
    # router = None
    reformulator = None
    vec_operator = None
    answer_generator = None
    completion_threshold = None

    @classmethod
    def init(
        cls,
        completion_threshold: float = 0.7,
        OPENAI_API_KEY: str = None,
        tokenizer_model_name: str = "bert-base-uncased",
        similarity_threshold: float = 0.80
    ):
        """Initialize the workflow pipeline (call once at startup)."""
        settings = Settings()
        cls.preprocessor = Preprocessor()
        # cls.router = LLMRequestRouter(model=settings.router_model, api_key=OPENAI_API_KEY)
        cls.reformulator = LLMQueryReformulator(model=settings.reformulator_model, api_key=OPENAI_API_KEY)
        cls.vec_operator = VecOperator(embedding_model_name="all-MiniLM-L6-v2")
        cls.answer_generator = LLMAnswerGenerator(model=settings.answer_model, api_key=OPENAI_API_KEY)
        cls.completion_threshold = completion_threshold
        print("[Workflow] Initialized successfully")
    
    @classmethod
    def get_rag_response(cls, query: str, collection_name: str,
            top_k: int,
            temperature: float,
            maxTokens: int,
            includeMetadata: bool,
            enableReranking: bool,
    ) -> Tuple[Optional[RAGResponse], List[StepLog]]:
        step_logs: List[StepLog] = []
    
        # Step 1: Reformulate
        reformulated, reform_log = cls.reformulator.execute(query)
        logger.log_step(reform_log)
        step_logs.append(reform_log)

        # Step 2: Retrieve
        results, retrieve_log = cls.vec_operator.execute(reformulated.refined_text,
                collection_name=collection_name, top_k=top_k,
                includeMetadata=includeMetadata, enableReranking=enableReranking)
        logger.log_step(retrieve_log)
        step_logs.append(retrieve_log)

        # Step 3: Generate Answer
        context_texts = [res['content'] for res in results]
        context = " ".join(context_texts)
        response, generate_log = cls.answer_generator.execute(query, context, temperature, maxTokens)
        logger.log_step(generate_log)
        step_logs.append(generate_log)

        return response

    @classmethod
    def create_collection(cls, user_id: Optional[uuid.UUID]) -> None:
        return cls.vec_operator.create_collection(user_id = user_id)
    
    @classmethod
    async def process_document(cls, collection_name: str, file: Any, extension: str, max_token_len: int, min_token_len: int) -> Dict:
        """Process and store document chunks in vector DB."""
        print("[Workflow] process_document called")
        try:
            file_bytes = await file.read()
        except Exception as e:
            return {"status": "EXCEPTION", "status_code": 400, "detail": f"Cannot read Bytes: {e}"}
  
        docs = cls.preprocessor.execute(
            file_bytes=file_bytes,
            file_type=extension,
            max_token_len=max_token_len,
            min_token_len=min_token_len
        )
        # Step 4: Store in vector DB
        addDoc_response = cls.vec_operator.add_documents(collection_name, docs)
        return addDoc_response
    
    @classmethod
    def delete_collection(cls, collection_name: str) -> Dict:
        """Delete a collection from the vector DB."""
        if cls.vec_operator:
            return cls.vec_operator.delete_collection(collection_name)
        else:
            return {"status": "ERROR", "detail": "Vector operator not initialized."}

    @classmethod
    def close_weaviate_conn(cls, collection_name: Optional[str]):
        """Graceful shutdown."""
        if cls.vec_operator:
            cls.vec_operator.close_connection(collection_name=collection_name)
        print("[Workflow] Vector DB connection closed!")
        