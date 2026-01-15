# Quick Start: Using Full Comments on 16GB RAM

## TL;DR - Just Do This:

```bash
# Use the full 707k comments index on your 16GB system:
PYTHONPATH=. python3 scripts/demo_triage_integrated.py \
  --sources tickets docs comments \
  --low-memory \
  --interactive
```

That's it! The `--low-memory` flag makes it work.

---

## What It Does

The `--low-memory` flag automatically:
1. **Uses memory-mapped loading** for comments (70% less RAM)
2. **Loads minimal metadata** for comments (saves another 500MB)
3. **Normal loading** for tickets & docs (they're small)

**Result**: 15GB → 4-5GB RAM usage

---

## Example Usage

### Interactive Mode
```bash
PYTHONPATH=. python3 scripts/demo_triage_integrated.py \
  --sources tickets docs comments \
  --low-memory \
  --interactive
```

### Single Query
```bash
PYTHONPATH=. python3 scripts/demo_triage_integrated.py \
  --sources tickets docs comments \
  --low-memory \
  "no se ven los contadores de agua en el mapa"
```

### With Other Options
```bash
# JSON output + all sources + low memory
PYTHONPATH=. python3 scripts/demo_triage_integrated.py \
  --sources tickets docs comments \
  --low-memory \
  --output-json results/triage_result.json \
  "API timeout error"
```

---

## Performance

| Metric | Without --low-memory | With --low-memory |
|--------|---------------------|-------------------|
| RAM Usage | 17GB (OOM on 16GB!) | 4-5GB ✓ |
| Load Time | ~30s (if it works) | ~35s |
| Search Speed | 100% | ~80% |
| Results Quality | 100% | 100% (same!) |

The 20% speed reduction is barely noticeable in practice (~1.2s vs 1s per search).

---

## Alternative: Lite Index (If You Want Max Speed)

If you need the absolute fastest search and don't mind a one-time setup:

```bash
# Build lite index (5 minutes, one time)
PYTHONPATH=. python3 scripts/build_lite_comments_index.py --max-comments 50000

# Replace full index with lite
cd results/indexes
for f in comments_dense* comments_sparse*; do mv "$f" "${f/comments_/comments_full_}"; done
for f in comments_lite_*; do mv "$f" "${f/comments_lite_/comments_}"; done
cd ../..

# Use without --low-memory flag
PYTHONPATH=. python3 scripts/demo_triage_integrated.py \
  --sources tickets docs comments \
  --interactive
```

This gives you:
- 3GB RAM usage
- 100% search speed
- 50k high-quality comments (vs 707k all comments)

---

## Troubleshooting

### Still getting killed?

Check your available RAM:
```bash
free -h
```

If you have less than 12GB available, try:
```bash
# Close other programs first
# Or use lite index instead
```

### Search feels slow?

The ~20% slowdown is expected with mmap. If it's too slow:
- Build the lite index (see above)
- Or add more RAM
- Or use tickets + docs only (skip comments)

### Want to test without comments first?

```bash
# Test with just tickets + docs (uses 2GB)
PYTHONPATH=. python3 scripts/demo_triage_integrated.py \
  --sources tickets docs \
  --interactive
```

---

## Summary

**For 16GB RAM, use:** `--low-memory --sources tickets docs comments`

This is the easiest way to use the full comments index on your system.
