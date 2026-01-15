# Demo Script Improvements

Based on ChatGPT's code review feedback, the following improvements were made to [demo_triage_integrated.py](scripts/demo_triage_integrated.py):

## Issues Fixed

### 1. Boolean Flags Always True
**Problem**: `--retrieve-similar` and `--show-similar` used `store_true` + `default=True`, making them always True with no way to disable.

**Solution**: Changed to negative flags:
- `--no-retrieve-similar` - Disables similar tickets retrieval (enabled by default)
- `--no-show-similar` - Hides similar tickets in output (shown by default)

**Usage**:
```bash
# Default: retrieval and display enabled
python scripts/demo_triage_integrated.py "My issue"

# Disable retrieval
python scripts/demo_triage_integrated.py "My issue" --no-retrieve-similar

# Disable display only (still retrieves for LLM context)
python scripts/demo_triage_integrated.py "My issue" --no-show-similar
```

### 2. Quick Mode Not Truly "ML Only"
**Problem**: Quick mode (`--quick`) only disabled LLM reasoning but still loaded RAG and performed retrieval in interactive mode.

**Solution**:
- Quick mode now skips RAG loading entirely
- No retrieval happens in quick mode
- Updated help text: "Quick mode: ML predictions only, no RAG retrieval or LLM analysis"

**Before**:
```python
# Load RAG (if not quick mode)
if not args.quick:
    system.load_rag(...)
# But retrieval still happened if config allowed
```

**After**:
```python
# RAG is never loaded in quick mode
# Retrieval is skipped even if called
```

### 3. Interactive Mode Can't Enable RAG/LLM Later
**Problem**: Starting with `--quick` meant RAG was never loaded and couldn't be enabled later with `/quick` toggle.

**Solution**: Added `/rag` command in interactive mode:
- Lazy-loads RAG on first use if not loaded at startup
- Toggles RAG on/off if already loaded
- Shows status: "RAG: Available/Not loaded"

**New Interactive Commands**:
```
/quick   - Toggle quick mode (ML only, no RAG/LLM)
/similar - Toggle similar tickets display
/rag     - Toggle RAG on/off (lazy loads if needed)
/quit    - Exit
```

**Usage Flow**:
```bash
# Start in quick mode (no RAG loaded)
python scripts/demo_triage_integrated.py --interactive --quick

# In interactive mode:
> /rag             # Loads RAG on-demand
> /quick           # Toggle between ML-only and ML+RAG+LLM
> /similar         # Toggle display
```

### 4. Confusing --rag-top-k Parameter
**Problem**: `--rag-top-k` didn't affect triage retrieval (which uses `--num-similar`), creating confusion about which parameter controls what.

**Solution**: Removed `--rag-top-k` entirely:
- Internal RAG retrieval uses fixed `top_k=20` for initial retrieval
- User-facing control is only `--num-similar` (default: 5)
- Re-ranking happens internally to select top N

**Before**:
```bash
--rag-top-k 10      # Confusing: doesn't affect num results shown
--num-similar 5     # Actual control for results
```

**After**:
```bash
--num-similar 5     # Only parameter needed
```

## Summary of Changes

| Issue | Before | After |
|-------|--------|-------|
| Boolean flags | `--retrieve-similar` always True | `--no-retrieve-similar` to disable |
| Quick mode | Loaded RAG, did retrieval | Truly ML-only, no RAG |
| Interactive toggle | Can't enable RAG later | `/rag` command lazy-loads |
| Top-k confusion | Two parameters | One parameter (`--num-similar`) |

## Benefits

1. **Clearer semantics**: Users can actually disable features when needed
2. **True quick mode**: Fast ML-only predictions without RAG overhead
3. **Flexible interactive**: Start quick, enable RAG only when needed
4. **Simpler API**: One parameter controls retrieval count, not two

## Testing

All changes maintain backward compatibility for default behavior:
- Default: RAG enabled, retrieval on, similar tickets shown
- `--quick`: Fast ML-only mode
- `--no-retrieve-similar`: Disables retrieval completely
- `--no-show-similar`: Shows predictions but hides similar tickets section

## Code Quality Improvements

- More intuitive flag naming (negative flags for opt-out behavior)
- Better separation of concerns (quick mode = no RAG at all)
- Improved interactive flexibility (dynamic RAG loading)
- Reduced parameter confusion (removed redundant --rag-top-k)
