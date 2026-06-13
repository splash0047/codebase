import asyncio
import os
import sys

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"), override=True)

# We need to mock settings before importing anything else
from unittest.mock import MagicMock

sys.modules['app.core.telemetry'] = MagicMock()
sys.modules['app.core.metrics'] = MagicMock()
sys.modules['app.db.redis_client'] = MagicMock()
sys.modules['app.ingestion.embedder'] = MagicMock()
sys.modules['app.query.classifier'] = MagicMock()
sys.modules['app.query.ranker'] = MagicMock()
sys.modules['app.query.retriever'] = MagicMock()
sys.modules['app.db.neo4j_client'] = MagicMock()
sys.modules['spacy'] = MagicMock()
sys.modules['numpy'] = MagicMock()

# Now we can safely import pipeline and context_builder
from app.query.pipeline import _call_llm
from app.query.context_builder import BuiltContext

# Make sure classification mock class works
class DummyClassification:
    intent = "explanation"
    normalised_query = "What does the code do?"
    confidence = 0.9
    zero_llm_safe = False

async def test():
    print("=====================================================")
    print("  Codebase Knowledge AI - Interactive CLI (Gemini)  ")
    print("=====================================================\n")
    print("Type 'exit' or 'quit' to stop.\n")
    
    # Create fake code context
    fake_chunk = "def authenticate_user(token: str) -> bool:\n    return verify_jwt(token)\n\ndef get_user_data(user_id):\n    return db.query('SELECT * FROM users WHERE id = ?', user_id)"
    context = BuiltContext(
        chunks=[fake_chunk], 
        total_tokens=100, 
        node_count=2,
        budget_used_pct=0.1
    )
    classification = DummyClassification()

    # Override timeout to be much longer for the test
    from app.core.config import get_settings
    get_settings().timeout_llm_ms = 15000
    
    while True:
        query = input("\nEnter your prompt: ")
        if query.lower() in ['exit', 'quit']:
            break
            
        print("\nSending code context to LLM (Gemini)...")
        try:
            result = await _call_llm(
                query=query,
                context=context,
                classification=classification,
                session_turns=[]
            )
            print("\n====== LLM RESPONSE ======")
            print(result)
            print("==========================")
        except Exception as e:
            print("\n====== ERROR ======")
            import traceback
            traceback.print_exc()
            print("===================")

if __name__ == "__main__":
    asyncio.run(test())
