#!/usr/bin/env python3
"""
Test script for the Q&A Agent.

Usage:
    PYTHONPATH=. python scripts/test_qa_agent.py
"""

from src.agents.qa_agent import QAAgent, QAAgentConfig
from src.rag.pipeline import RAGConfig
from src.rag.llm_client import LLMConfig, LLMProvider
from src.retrieval.hybrid_search import HybridConfig


def main():
    print("=" * 60)
    print("Testing Q&A Agent")
    print("=" * 60)

    # Configure
    rag_config = RAGConfig(
        llm_config=LLMConfig(
            provider=LLMProvider.OPENAI,
            model="gpt-4o-mini",
            temperature=0.1,
        ),
        hybrid_config=HybridConfig(
            top_k=5,
            sources=["tickets"],
        ),
    )

    agent_config = QAAgentConfig(rag_config=rag_config)

    # Initialize agent
    print("\n1. Initializing agent...")
    agent = QAAgent(config=agent_config)

    # Load indexes
    print("2. Loading indexes...")
    try:
        agent.load_indexes("results/indexes", sources=["tickets"])
        print("   Indexes loaded successfully")
    except Exception as e:
        print(f"   Warning: Could not load indexes: {e}")
        print("   Agent will run but won't find any results")

    # Test questions
    test_questions = [
        "¿Cómo reseteo mi contraseña?",
        "VPN connection not working",
        "Error 500 en la aplicación",
    ]

    print("\n3. Testing questions...\n")
    print("-" * 60)

    for question in test_questions:
        print(f"\nQ: {question}")
        try:
            response = agent.query(question)
            print(f"A: {response.answer[:300]}...")
            print(f"   [Context found: {response.context_found}, Results: {response.search_results_count}]")
        except Exception as e:
            print(f"   Error: {e}")
        print("-" * 60)

    print("\nDone!")


if __name__ == "__main__":
    main()
