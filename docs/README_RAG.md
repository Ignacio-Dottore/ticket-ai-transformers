human: # TicketAI - RAG Pipeline

Complete Retrieval-Augmented Generation (RAG) system for intelligent question answering.

## Overview

The RAG pipeline combines hybrid search with LLM generation to answer questions based on your knowledge base (documentation, tickets, and comments).

**Flow:**
```
User Question → Hybrid Search → Context Building → LLM → Answer with Citations
```

## Architecture

### Components

1. **Hybrid Search** ([src/retrieval/hybrid_search.py](src/retrieval/hybrid_search.py))
   - Dense (semantic) + Sparse (keyword) retrieval
   - Retrieves most relevant chunks from knowledge base

2. **Context Builder** ([src/rag/context_builder.py](src/rag/context_builder.py))
   - Formats retrieved chunks into structured context
   - Adds metadata, chunk numbers, and citations
   - Truncates long chunks for efficiency

3. **LLM Client** ([src/rag/llm_client.py](src/rag/llm_client.py))
   - Unified interface for OpenAI, Anthropic, and local models
   - Supports streaming responses
   - Handles API calls and errors

4. **Prompt Templates** ([src/rag/prompts.py](src/rag/prompts.py))
   - Different templates for different query types
   - Auto-selects appropriate template based on query
   - Optimized for technical support use case

5. **RAG Pipeline** ([src/rag/pipeline.py](src/rag/pipeline.py))
   - Orchestrates the complete flow
   - Returns answers with citations
   - Configurable for different use cases

## Setup

### 1. Install Dependencies

```bash
# Core dependencies (already installed if you did hybrid search setup)
pip install faiss-cpu pyarrow rank-bm25 sentence-transformers

# LLM providers (install what you need)
pip install openai              # For OpenAI (GPT-4, etc.)
pip install anthropic           # For Anthropic (Claude)
pip install transformers torch  # For local models
```

### 2. Set API Keys

```bash
# For OpenAI
export OPENAI_API_KEY="your-key-here"

# For Anthropic
export ANTHROPIC_API_KEY="your-key-here"

# Or set in config/rag.yaml
```

### 3. Build Indexes (if not already done)

```bash
PYTHONPATH=. python scripts/run_build_hybrid_indexes.py
```

## Usage

### Interactive Mode (Recommended)

```bash
# Using OpenAI (default)
PYTHONPATH=. python scripts/demo_rag.py --interactive

# Using Anthropic Claude
PYTHONPATH=. python scripts/demo_rag.py --interactive \
  --provider anthropic \
  --model claude-3-5-sonnet-20241022

# With streaming
PYTHONPATH=. python scripts/demo_rag.py --interactive --stream
```

**Interactive commands:**
```
/prompt <type>       - Set prompt type (technical_support, troubleshooting, how_to, etc.)
/fusion <method>     - Set fusion method (rrf, weighted, linear)
/sources <s>         - Set sources (e.g., docs tickets)
/context             - Toggle context display
/stream              - Toggle streaming mode
/quit                - Exit
```

### Single Query Mode

```bash
# Simple query
PYTHONPATH=. python scripts/demo_rag.py "How do I configure water sensors?"

# With options
PYTHONPATH=. python scripts/demo_rag.py \
  "Dashboard not showing data" \
  --provider openai \
  --model gpt-4o \
  --fusion rrf \
  --sources docs tickets \
  --show-context
```

### Programmatic Usage

```python
from pathlib import Path
from src.rag import RAGPipeline, RAGConfig, LLMProvider, PromptType
from src.rag.llm_client import LLMConfig
from src.retrieval.hybrid_search import HybridConfig

# Configure
hybrid_config = HybridConfig(
    top_k=10,
    fusion_method="rrf",
    sources=["docs", "tickets", "comments"],
)

llm_config = LLMConfig(
    provider=LLMProvider.OPENAI,
    model="gpt-4o-mini",
    temperature=0.1,
)

rag_config = RAGConfig(
    hybrid_config=hybrid_config,
    llm_config=llm_config,
)

# Initialize pipeline
pipeline = RAGPipeline(rag_config)
pipeline.load_indexes(Path("results/indexes"))

# Ask a question
response = pipeline.query("How to fix water sensor errors?")

print(f"Answer: {response.answer}")
print(f"Citations: {response.citations}")
print(f"Chunks used: {response.num_chunks_used}")

# Streaming mode
for chunk in pipeline.query_stream("Configure dashboard settings"):
    print(chunk, end='', flush=True)
```

## Configuration

### config/rag.yaml

```yaml
# LLM settings
llm:
  provider: "openai"  # openai, anthropic, or local
  model: "gpt-4o-mini"
  temperature: 0.1
  max_tokens: 1000

# Search settings
search:
  top_k: 10
  sources: [docs, tickets, comments]
  fusion_method: "rrf"
  enable_reranking: true

# Context settings
context:
  max_chunks: 5
  max_chars_per_chunk: 500
  include_metadata: true

# Prompt settings
prompts:
  default_prompt_type: "technical_support"
  auto_select_prompt: true
  include_citations: true
```

## Prompt Types

The system automatically selects the appropriate prompt based on your query:

### 1. **Technical Support** (Default)
For general technical questions
```
Query: "How do I access the admin panel?"
```

### 2. **Troubleshooting**
For error diagnosis and fixing issues
```
Query: "Dashboard not working"
Query: "Error connecting to database"
```

### 3. **How-To**
For step-by-step instructions
```
Query: "How to configure sensors"
Query: "Como configurar medidores"
```

### 4. **Explanation**
For understanding concepts
```
Query: "What is the difference between sensor types?"
Query: "Explain how data flows through the system"
```

### 5. **General**
Flexible all-purpose template

You can override auto-selection:
```bash
python scripts/demo_rag.py "your query" --prompt-type troubleshooting
```

## LLM Providers

### OpenAI

**Models:**
- `gpt-4o` - Best quality, more expensive
- `gpt-4o-mini` - Good balance (recommended)
- `gpt-4-turbo` - Previous gen, still good

**Usage:**
```bash
export OPENAI_API_KEY="sk-..."
python scripts/demo_rag.py --provider openai --model gpt-4o-mini
```

### Anthropic (Claude)

**Models:**
- `claude-3-5-sonnet-20241022` - Best quality (recommended)
- `claude-3-opus-20240229` - Previous best
- `claude-3-sonnet-20240229` - Balanced

**Usage:**
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python scripts/demo_rag.py --provider anthropic --model claude-3-5-sonnet-20241022
```

### Local Models

**Supported:**
- Any HuggingFace model compatible with transformers
- Examples: Llama, Mistral, Phi, etc.

**Usage:**
```bash
python scripts/demo_rag.py \
  --provider local \
  --model "microsoft/Phi-3-mini-4k-instruct"
```

**Note:** Local models require significant GPU memory (8-16GB+ depending on model size).

## Response Format

```python
RAGResponse(
    query="How to configure sensors?",
    answer="To configure sensors, follow these steps...",
    context="[Source 1] Document: manual.pdf...",
    citations=[
        {
            'chunk_num': 1,
            'source': 'docs',
            'doc_id': 'manual.pdf',
            'page_index': 5,
            'score': 0.87
        },
        ...
    ],
    prompt_type=PromptType.HOW_TO,
    num_chunks_used=5,
)
```

## Best Practices

### 1. **Choose the Right Model**
- **Development/Testing**: Use `gpt-4o-mini` (cheap, fast)
- **Production**: Use `gpt-4o` or `claude-3-5-sonnet-20241022` (best quality)
- **Privacy/Offline**: Use local models

### 2. **Optimize Retrieval First**
- Good retrieval = good answers
- Test with `get_retrieval_only()` to debug
- Tune fusion weights if needed

### 3. **Tune Context Size**
- More chunks ≠ better answers
- 3-5 chunks usually optimal
- Too many chunks can confuse the LLM

### 4. **Use Streaming for UX**
- Better user experience
- Shows progress
- Lower perceived latency

### 5. **Monitor Costs**
- Track API usage
- Use cheaper models for simple queries
- Cache frequent queries

### 6. **Evaluate Quality**
- Check if answers are faithful to context
- Use `evaluate_answer_faithfulness()` for quality control
- Collect user feedback

## Advanced Features

### Answer Faithfulness Checking

```python
# Generate answer
response = pipeline.query("How to fix sensor error?")

# Evaluate faithfulness
evaluation = pipeline.evaluate_answer_faithfulness(response)
print(evaluation)
```

### Retrieval-Only Mode

```python
# Just get search results without LLM
results = pipeline.get_retrieval_only(
    query="sensor configuration",
    top_k=5,
)
```

### Custom Prompts

```python
from src.rag.prompts import PromptTemplate

custom_template = PromptTemplate(
    system_prompt="You are a specialized assistant for...",
    user_prompt_template="""
Context: {context}
Question: {query}
Answer concisely:
"""
)

# Use in query
prompt = custom_template.format(query=query, context=context)
answer = pipeline.llm_client.generate(prompt)
```

### Bilingual Support

The system supports both English and Spanish queries:

```python
# English
response = pipeline.query("How to configure sensors?")

# Spanish
response = pipeline.query("¿Cómo configurar los sensores?")
# Answers in Spanish automatically
```

## Performance

### Latency

| Component | Time |
|-----------|------|
| Hybrid search | 10-20ms |
| Context building | <5ms |
| LLM generation | 1-5 seconds |
| **Total** | **~1-5 seconds** |

Streaming reduces perceived latency to ~500ms.

### Costs (per query)

| Provider | Model | Cost/query |
|----------|-------|------------|
| OpenAI | gpt-4o-mini | ~$0.001 |
| OpenAI | gpt-4o | ~$0.01 |
| Anthropic | claude-3-5-sonnet | ~$0.015 |
| Local | Any | $0 (GPU cost) |

*Estimates based on typical context (2K tokens) + answer (500 tokens)*

## Troubleshooting

### "No API key found"

```bash
# Set environment variable
export OPENAI_API_KEY="your-key"
# or
export ANTHROPIC_API_KEY="your-key"
```

### "Insufficient context"

- Check if indexes are loaded: `pipeline.search_engine.dense_indexes`
- Try different fusion method: `--fusion weighted`
- Expand sources: `--sources docs tickets comments`

### "Answer is not faithful to context"

- Lower temperature: `--temperature 0.0`
- Reduce max_chunks in config
- Use better retrieval (reranking enabled)

### Slow responses

- Use smaller model: `--model gpt-4o-mini`
- Enable streaming: `--stream`
- Reduce top_k: `--top-k 5`

### Out of memory (local models)

- Use smaller model
- Reduce max_tokens
- Use quantized models (4-bit, 8-bit)

## Examples

### Example 1: Technical Support

```bash
$ python scripts/demo_rag.py "How do I reset the admin password?"

QUESTION: How do I reset the admin password?

ANSWER: To reset the admin password, follow these steps:
1. Navigate to Settings → User Management
2. Click on "Reset Password" next to the admin user
3. A temporary password will be sent to the registered email
4. Log in with the temporary password and set a new one

SOURCES:
  [1] Document admin_guide.pdf (Page 12) - Score: 0.892
  [2] Ticket #15234 - Score: 0.756
```

### Example 2: Troubleshooting

```bash
$ python scripts/demo_rag.py "Dashboard shows no data"

QUESTION: Dashboard shows no data

ANSWER: Based on similar past issues, this is likely caused by:

1. Database connection issue - Check if the connection string in config.yaml is correct
2. Data refresh not running - Verify the cron job is active: `crontab -l`
3. Cache issue - Try clearing cache: `redis-cli FLUSHDB`

Similar Ticket #8901 was resolved by restarting the data sync service:
`systemctl restart data-sync`

SOURCES:
  [1] Ticket #8901 - Score: 0.921
  [2] Comment 45612 on Ticket #8901 - Score: 0.876
```

## Next Steps

1. **Build test set** - Create evaluation queries with expected answers
2. **Evaluate quality** - Measure faithfulness, relevance, and user satisfaction
3. **Fine-tune prompts** - Customize for your domain
4. **Add features** - Query expansion, multi-turn conversation, etc.
5. **Deploy** - Build API/web interface for production use

## Related Documentation

- [README_HYBRID_RETRIEVAL.md](README_HYBRID_RETRIEVAL.md) - Hybrid search system
- [README_PHASE1_OPTIMIZATIONS.md](README_PHASE1_OPTIMIZATIONS.md) - Performance optimizations
- [config/rag.yaml](config/rag.yaml) - Configuration reference
