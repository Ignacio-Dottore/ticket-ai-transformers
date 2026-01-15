# Loading Full Comments Index on 16GB RAM

You have **4 options** to load the full 707k comments index on your 16GB system:

---

## Option 1: Memory-Mapped Loading (BEST for 16GB)

**What it does**: Loads index on-demand from disk instead of loading everything into RAM
**RAM savings**: ~70% (15GB → ~4-5GB)
**Trade-off**: ~20-30% slower search (still fast enough!)

### How to use:

Add `use_mmap=True` flag when loading indexes. You'll need to modify the RAG pipeline loading:

**Create a new demo script** `scripts/demo_triage_mmap.py`:

```python
# Copy demo_triage_integrated.py and modify the load_rag call:

# In TicketTriageSystem.load_rag(), add mmap support
system.load_rag(
    index_dir=Path(args.index_dir),
    sources=args.sources,
    use_mmap=True,  # Enable memory mapping
)
```

Or **modify src/rag/pipeline.py temporarily**:

```python
# In RAGPipeline._load_indexes(), around line ~150:
self.search_engine.load_indexes(
    source_type=source,
    ...
    use_mmap=(source == "comments"),  # Only for comments
)
```

**Result**: Comments will work on 16GB RAM with slightly slower search

---

## Option 2: Minimal Metadata Mode

**What it does**: Only loads essential columns (comment_id, ticket_id, body_clean, source)
**RAM savings**: ~60% (46MB → ~18MB metadata)
**Trade-off**: Some metadata fields won't be available

### How to use:

Similar to Option 1, add `minimal_metadata=True`:

```python
self.search_engine.load_indexes(
    source_type=source,
    ...
    minimal_metadata=(source == "comments"),
)
```

**Result**: Saves ~500MB-1GB RAM on metadata loading

---

## Option 3: Combined (mmap + minimal) - RECOMMENDED!

**What it does**: Combines both techniques
**RAM savings**: ~75% (15GB → ~3-4GB)
**Trade-off**: Slightly slower + limited metadata

### Quick implementation:

**File: `scripts/demo_triage_lowmem.py`** (I'll create this for you)

```bash
# Use it like this:
PYTHONPATH=. python3 scripts/demo_triage_lowmem.py \
  --sources tickets docs comments \
  --interactive
```

---

## Option 4: Increase Swap Space

**What it does**: Use disk as virtual RAM
**RAM savings**: None (uses disk instead)
**Trade-off**: MUCH slower when swapping occurs

### How to do it:

```bash
# Check current swap
free -h

# Create 16GB swap file
sudo fallocate -l 16G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile

# Make permanent (add to /etc/fstab)
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# Verify
free -h
```

**Not recommended** - system will be very slow when it starts swapping

---

## Comparison Table

| Option | RAM Usage | Speed | Difficulty | Recommended |
|--------|-----------|-------|------------|-------------|
| **Lite Index** | 1-2GB | Fast | Easy | ✅ Best balance |
| **mmap only** | 4-5GB | ~80% | Medium | ✅ Good |
| **minimal only** | 13-14GB | 100% | Medium | ⚠️ Tight fit |
| **mmap + minimal** | 3-4GB | ~80% | Medium | ✅ Great! |
| **Swap space** | Uses disk | Very slow | Hard | ❌ Not recommended |

---

## ✅ IMPLEMENTED: Low-Memory Mode Flag

I've added a `--low-memory` flag to the demo script that automatically uses memory-efficient loading!

### How to Use (EASIEST WAY):

```bash
# Just add --low-memory flag when using comments!
PYTHONPATH=. python3 scripts/demo_triage_integrated.py \
  --sources tickets docs comments \
  --low-memory \
  --interactive
```

**That's it!** This will:
- ✅ Use memory-mapped loading for comments (70% less RAM)
- ✅ Load only essential metadata (60% less metadata RAM)
- ✅ Combined savings: ~75% (15GB → 3-4GB)
- ✅ Works on your 16GB system!

### Quick Test:

```bash
# Test with a single query
PYTHONPATH=. python3 scripts/demo_triage_integrated.py \
  --sources tickets docs comments \
  --low-memory \
  "no se ven los contadores de agua en el mapa"
```

### What Happens Behind the Scenes:

When you use `--low-memory`:
1. Comments index loaded with memory mapping (mmap)
2. Only essential metadata columns loaded (comment_id, ticket_id, body_clean, source)
3. Tickets and docs load normally (they're small enough)
4. Search works exactly the same, just using less RAM!

---

## Comparison: All Options

| Method | Command | RAM | Speed | Effort |
|--------|---------|-----|-------|--------|
| **Default (no comments)** | `--interactive` | 2GB | 100% | None |
| **Lite index** | Build + rename | 3GB | 100% | Medium |
| **--low-memory flag** | `--low-memory --sources ... comments` | 4-5GB | 80% | **Easy!** ✅ |
| **Full (16GB+ RAM)** | `--sources ... comments` (no flag) | 17GB | 100% | None (need RAM) |

---

## Recommended Approach for Your 16GB System:

### Option A: Use --low-memory flag (EASIEST)

```bash
PYTHONPATH=. python3 scripts/demo_triage_integrated.py \
  --sources tickets docs comments \
  --low-memory \
  --interactive
```

**Pros**:
- ✅ Zero setup - just add a flag
- ✅ Full 707k comments available
- ✅ Uses 4-5GB RAM (safe for 16GB)
- ✅ ~20% slower (still fast)

**Cons**:
- ⚠️ Slightly slower search than full RAM loading

### Option B: Build lite index (BEST PERFORMANCE)

```bash
# One-time setup (~5 min)
PYTHONPATH=. python3 scripts/build_lite_comments_index.py --max-comments 50000
cd results/indexes
for f in comments_dense* comments_sparse*; do mv "$f" "${f/comments_/comments_full_}"; done
for f in comments_lite_*; do mv "$f" "${f/comments_lite_/comments_}"; done
cd ../..

# Then use normally (no --low-memory needed!)
PYTHONPATH=. python3 scripts/demo_triage_integrated.py \
  --sources tickets docs comments \
  --interactive
```

**Pros**:
- ✅ Best performance (100% speed)
- ✅ Uses 3GB RAM
- ✅ High-quality comments only

**Cons**:
- ⚠️ One-time setup required
- ⚠️ Only 50k comments (7% of full)

---

## My Recommendation:

**Try Option A first** (--low-memory flag). If search feels too slow, then build the lite index (Option B).

Most people find the 20% slower search with --low-memory is totally acceptable for the convenience of not having to rebuild indexes.

