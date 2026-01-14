# Multi-Source RAG Integration

The integrated triage system now searches across **multiple sources**: tickets, documentation, and comments.

**Default:** Tickets + Docs (comments index is very large and optional)

## What Changed

### Before
```python
# Only searched tickets
sources=["tickets"]
```

### After
```python
# Searches tickets + docs by default
sources=["tickets", "docs"]

# Comments available but optional (707k vectors, requires significant RAM)
sources=["tickets", "docs", "comments"]
```

## Why This Improves Triage

### 1. **Tickets** - Historical Cases
- Similar past issues
- Team routing patterns
- Resolution history

### 2. **Documentation** - Knowledge Base
- Configuration guides
- Troubleshooting steps
- Best practices
- Technical specifications

### 3. **Comments** - Detailed Context
- Detailed discussions
- Solutions tried
- Expert explanations
- Hidden insights

## Index Sizes

Understanding the scale of each index:

| Source | Vectors | Size | RAM Usage | Load Time |
|--------|---------|------|-----------|-----------|
| **Tickets** | 80,276 | Medium | ~2GB | ~15s |
| **Docs** | 4,790 | Small | ~200MB | ~1s |
| **Comments** | 707,503 | **Very Large** | **~15GB** | **~30s** |

**Recommendation:** Use tickets + docs for most cases. Only add comments if you have sufficient RAM (16GB+) and need that level of detail.

## Usage

### Default: Tickets + Docs (Recommended)
```bash
# Searches tickets + docs (balanced performance and coverage)
python scripts/demo_triage_integrated.py --interactive
```

### Specific Sources Only
```bash
# Only documentation (for "how to" questions)
python scripts/demo_triage_integrated.py \
  "How to configure water sensors?" \
  --sources docs

# Only tickets (for routing decisions, fastest)
python scripts/demo_triage_integrated.py \
  "Database timeout in production" \
  --sources tickets

# Include comments (requires sufficient RAM ~16GB+)
python scripts/demo_triage_integrated.py \
  "Complex troubleshooting issue" \
  --sources tickets docs comments
```

## Example Output

Now you'll see results from all three sources:

```
SIMILAR CONTENT      (Found 5)
  [1] Ticket INC-12345 (score: 0.892)
      Base de datos no responde en producción...

  [2] Doc manual-admin p42 (score: 0.856)
      Configuración de base de datos: Para resolver problemas de conexión...

  [3] Comment 98765 on Ticket INC-23456 (score: 0.834)
      Tuve el mismo problema. Solución: verificar firewall y reiniciar...

  [4] Ticket INC-34567 (score: 0.812)
      Timeout en consultas SQL...

  [5] Doc troubleshooting p15 (score: 0.798)
      Solución de problemas de rendimiento: 1) Verificar índices...
```

## Benefits

### More Context for LLM
The LLM now has access to:
- **Historical cases** (tickets) - "Similar tickets were escalated to DB team"
- **Official solutions** (docs) - "According to the manual, check firewall rules"
- **Community knowledge** (comments) - "User PERSON_123 solved this by..."

### Better Reasoning
```
ANALYSIS

Based on the similar content found:
1. Similar tickets (INC-12345, INC-34567) were escalated to BBDD team
2. Documentation suggests checking database connection settings (manual-admin p42)
3. Previous resolution involved firewall configuration (comment on INC-23456)

RECOMMENDED ACTIONS
1. Escalate to BBDD (Soporte N2) immediately
2. Check firewall rules as per documentation
3. Verify database indices as mentioned in troubleshooting guide
4. Reference solution from comment 98765 on similar issue
```

### Flexibility
Choose sources based on query type:
- **Triage/Routing**: `--sources tickets` (faster, focused on routing)
- **How-to Questions**: `--sources docs` (technical guidance)
- **Troubleshooting**: `--sources tickets comments` (real solutions)
- **Complete Context**: `--sources tickets docs comments` (default, comprehensive)

## Code Changes

### 1. Demo Script ([scripts/demo_triage_integrated.py](scripts/demo_triage_integrated.py))
- Added `--sources` argument (default: all three)
- Passes sources to RAG configuration
- Updated documentation

### 2. Triage Pipeline ([src/triage/pipeline.py](src/triage/pipeline.py))
- `_retrieve_similar_tickets()` now uses configured sources
- Renamed internally to "similar content" (not just tickets)

### 3. Response Display ([src/triage/response.py](src/triage/response.py))
- Shows "SIMILAR CONTENT" instead of "SIMILAR TICKETS"
- Formats differently based on source type:
  - Tickets: "Ticket INC-123"
  - Docs: "Doc manual-admin p42"
  - Comments: "Comment 456 on Ticket INC-789"

## Performance Impact

**With all sources:**
- Retrieval time: ~3-5 seconds (was ~2-3s with tickets only)
- More comprehensive results
- Better LLM reasoning

**Quick mode (ML only):**
- No change: still ~10ms
- RAG not used

## When to Use Which Sources

### Tickets Only (Fast Triage)
```bash
--sources tickets
```
**Use for:** Quick routing decisions, high volume triage

### Docs Only (Knowledge Lookup)
```bash
--sources docs
```
**Use for:** "How to" questions, configuration help, reference lookup

### All Sources (Complete Analysis)
```bash
--sources tickets docs comments  # or omit (default)
```
**Use for:** Complex issues, thorough investigation, when accuracy matters more than speed

## Example Scenarios

### Scenario 1: Production Incident
```bash
python scripts/demo_triage_integrated.py \
  "Base de datos caída en producción - URGENTE" \
  --sources tickets  # Fast, focused on routing
```
Result: Quickly finds similar incidents, routes to BBDD team

### Scenario 2: Configuration Question
```bash
python scripts/demo_triage_integrated.py \
  "Cómo configurar sensores de agua en GoAiAgua?" \
  --sources docs  # Search knowledge base
```
Result: Finds configuration guide, step-by-step instructions

### Scenario 3: Complex Troubleshooting
```bash
python scripts/demo_triage_integrated.py \
  "API timeout intermitente después de actualización" \
  # Uses all sources by default
```
Result:
- Tickets: Similar post-update issues
- Docs: API configuration reference
- Comments: Workarounds tried by other users

## Testing

### Test All Sources
```bash
PYTHONPATH=. python scripts/demo_triage_integrated.py --interactive

# Try these queries:
Ticket summary> problemas con base de datos
Ticket summary> cómo configurar sensores
Ticket summary> error de autenticación en SAP
```

### Test Specific Sources
```bash
# Only docs
PYTHONPATH=. python scripts/demo_triage_integrated.py \
  "manual de usuario GoAiAgua" \
  --sources docs

# Only tickets
PYTHONPATH=. python scripts/demo_triage_integrated.py \
  "servidor caído" \
  --sources tickets
```

## Summary

✅ **Now searches:** Tickets + Docs + Comments (default)

✅ **Flexible:** Can specify which sources to use

✅ **Better context:** LLM has more information to work with

✅ **Smarter routing:** Combines historical data + official docs + community knowledge

✅ **Backward compatible:** Can still use tickets-only for fast triage

The triage system now provides richer, more comprehensive analysis by leveraging all available knowledge sources!
