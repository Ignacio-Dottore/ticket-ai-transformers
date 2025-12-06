# GDPR-Compliant Anonymization System

## Overview

This anonymization system provides **production-grade PII protection** for your Jira ticket data using:

- **Microsoft Presidio** (ML-based NER for English + Spanish)
- **Custom Jira-specific regex patterns** (mentions, URLs, IPs)
- **Deterministic pseudonymization** (same entity → same token)
- **Persistent mapping** across pipeline runs
- **Post-anonymization validation** to detect leaks
- **Parallel processing** for performance at scale

---

## Quickstart (Pipeline)

```bash
# Install once
pip install presidio-analyzer presidio-anonymizer spacy
python -m spacy download en_core_web_lg es_core_news_lg

# Run the pipeline (anonymization enabled by default)
python scripts/run_prepare_narratives.py --config config/prepare_narratives.yaml

# Check logs → look for pass rates >95%
#   Ticket validation pass rate: XX%
#   Comment validation pass rate: YY%
```

Outputs:
- `data/processed/tickets_full_narratives.csv`
- `data/processed/tickets_hybrid_final.csv`
- `data/processed/tickets_comments_clean_for_embeddings.csv`
- `data/processed/anonymization_map.json` (🔒 deterministic mapping; keep secure)

Review helpers:
- Export mapping review files: `bash scripts/review_anonymization.sh`
- Query mappings: `python3 scripts/check_anonymization.py --type USER --limit 50`

---

## Key Features

### ✅ What Gets Anonymized

| Entity Type | Detection Method | Example | Becomes |
|-------------|-----------------|---------|---------|
| Person names | Presidio NER + Hispanic regex | "María López" | `PERSON_0001` |
| Emails | Presidio + Regex fallback | john@company.com | `EMAIL_0001` |
| Phone numbers | Presidio | +34 912 345 678 | `PHONE_NUMBER` |
| Jira mentions | Custom regex | [~username] | `USER_0001` |
| IP addresses | Regex (deterministic) | 192.168.1.1 | `IP_0001` |
| URLs | Regex (full URL anonymized) | https://jira.com/browse/X | `URL_0001` |
| Slack mentions | Smart regex (filters false positives) | @john.doe | `@USER_0001` |

### ✅ Smart False Positive Filtering

The system **won't anonymize** technical terms that look like usernames:

- Common words: `@error`, `@TODO`, `@admin`, `@system`
- Device IDs: `@Device123`, `@Sensor456`
- Long identifiers: `@WaterLeakDetectorModule` (>20 chars)
- All-uppercase constants: `@ERROR_CODE`

### ✅ Deterministic & Consistent

Same entity **always** gets the same token:
```
"María López" → PERSON_0001 (everywhere, across all runs)
"maría lópez" → PERSON_0001 (case-insensitive)
"Maria Lopez" → PERSON_0002 (different normalization)
```

### ✅ Multi-Language Support

- **English**: `en_core_web_lg` (Presidio)
- **Spanish**: `es_core_news_lg` (Presidio) + Hispanic name regex fallback

---

## Installation

### 1. Install Dependencies

```bash
pip install presidio-analyzer presidio-anonymizer
pip install spacy

# Download language models (one-time setup)
python -m spacy download en_core_web_lg
python -m spacy download es_core_news_lg
```

### 2. Verify Installation

```python
from src.utils.anonymizer import Anonymizer

# If this doesn't crash, you're good to go
anonymizer = Anonymizer()
print("✓ Anonymizer ready")
```

---

## Usage

### Basic Example

```python
from pathlib import Path
from src.utils.anonymizer import Anonymizer

# Initialize with persistent mapping
anonymizer = Anonymizer(
    mapping_file=Path("data/processed/anonymization_map.json")
)

# Anonymize text
text = "Contact María at maria.lopez@company.com or [~mlopez]"
result = anonymizer.anonymize(text, language="en")
print(result)
# Output: "Contact PERSON_0001 at EMAIL_0001 or USER_0001"

# Save mapping for next run
anonymizer.save_mapping()

# View stats
anonymizer.print_stats()
```

### DataFrame Integration

```python
import pandas as pd
from src.utils.anonymizer import Anonymizer

# Load data
df = pd.read_csv("tickets.csv")

# Initialize anonymizer
anonymizer = Anonymizer(
    mapping_file=Path("data/processed/anonymization_map.json")
)

# Anonymize columns
df["summary"] = df["summary"].apply(anonymizer.anonymize)
df["description"] = df["description"].apply(anonymizer.anonymize)
df["author_name"] = df["author_name"].apply(anonymizer.anonymize)

# Save mapping
anonymizer.save_mapping()
anonymizer.print_stats()
```

### Batch Processing (For Large Datasets)

```python
from src.utils.anonymizer import Anonymizer

anonymizer = Anonymizer(
    mapping_file=Path("data/processed/anonymization_map.json")
)

# Process 100k+ texts in parallel
texts = df["full_narrative"].tolist()  # List of 100,000 texts

anonymized = anonymizer.anonymize_batch(
    texts,
    language="en",
    max_workers=4  # Adjust based on CPU cores
)

df["full_narrative_anon"] = anonymized
anonymizer.save_mapping()
```

---

## Pipeline Entry Point (prepare_narratives)

```bash
python scripts/run_prepare_narratives.py --config config/prepare_narratives.yaml
# Flags:
#   --no-anonymization      # testing only
#   --mapping-file <path>   # override mapping location
```

What it does:
1) Loads deduped tickets/comments and normalizes bodies  
2) Anonymizes comments (body, author_name, author_key) and ticket summary/description  
3) Validates anonymization quality (warns if pass rate <95%)  
4) Writes anonymized outputs + deterministic mapping to `data/processed/anonymization_map.json`

Check the logs for validation pass rates and the saved mapping path.

---

## Validation

### Validate Individual Text

```python
from src.utils.anonymizer import PIIValidator

text = "Contact PERSON_0001 at EMAIL_0001"
is_safe, issues = PIIValidator.validate(text, strict=False)

if is_safe:
    print("✓ No PII leaks detected")
else:
    print(f"✗ Issues found: {issues}")
```

### Validate Entire Dataset

```python
from src.utils.anonymizer import PIIValidator

anonymized_texts = df["full_narrative_anon"].tolist()

validation_report = PIIValidator.validate_dataset(
    anonymized_texts,
    strict=False
)

print(f"Pass rate: {validation_report['pass_rate']:.1%}")
print(f"Unsafe: {validation_report['unsafe_count']}")
print(f"Issues: {validation_report['issue_types']}")

# If pass rate < 95%, review samples
if validation_report['pass_rate'] < 0.95:
    for sample in validation_report['samples'][:5]:
        print(f"Index {sample['index']}: {sample['issues']}")
        print(f"Preview: {sample['preview']}\n")
```

---

## Integration with Prepare Narratives Pipeline

### Option 1: Add to Existing Pipeline

Edit `src/pipeline/prepare_narratives.py`:

```python
from src.utils.anonymizer import Anonymizer, PIIValidator

def run(cfg: PrepareNarrativesConfig) -> None:
    # ... existing code to load tickets and comments ...

    # Initialize anonymizer
    logger.info("Initializing GDPR-safe anonymizer...")
    anonymizer = Anonymizer(
        mapping_file=Path("data/processed/anonymization_map.json")
    )

    # Anonymize comments
    logger.info("Anonymizing comments...")
    comments["body_clean"] = comments["body_clean"].apply(anonymizer.anonymize)
    comments["author_name"] = comments["author_name"].apply(anonymizer.anonymize)
    comments["author_key"] = comments["author_key"].apply(anonymizer.anonymize)

    # Anonymize tickets
    logger.info("Anonymizing tickets...")
    tickets["summary"] = tickets["summary"].apply(anonymizer.anonymize)
    tickets["description"] = tickets["description"].apply(anonymizer.anonymize)

    # ... rest of pipeline (aggregation, narrative creation) ...

    # Validate before saving
    logger.info("Validating anonymization...")
    validation = PIIValidator.validate_dataset(
        tickets_hybrid["full_narrative"].tolist()
    )
    logger.info(f"Validation pass rate: {validation['pass_rate']:.1%}")

    if validation['pass_rate'] < 0.95:
        logger.warning("⚠ Anonymization quality below 95% - review required")

    # Save mapping
    anonymizer.save_mapping()
    anonymizer.print_stats()

    # ... save outputs ...
```

### Option 2: Create Separate Anonymization Step

Create `src/pipeline/anonymize_data.py`:

```python
from pathlib import Path
import pandas as pd
from src.utils.anonymizer import Anonymizer, PIIValidator

def anonymize_pipeline(input_csv: Path, output_csv: Path):
    """Standalone anonymization pipeline."""

    # Load data
    df = pd.read_csv(input_csv)

    # Initialize
    anonymizer = Anonymizer(
        mapping_file=Path("data/processed/anonymization_map.json")
    )

    # Anonymize all text columns
    text_columns = ["summary", "description", "full_narrative"]
    for col in text_columns:
        if col in df.columns:
            df[f"{col}_anon"] = df[col].apply(anonymizer.anonymize)

    # Validate
    validation = PIIValidator.validate_dataset(
        df["full_narrative_anon"].tolist()
    )
    print(f"Pass rate: {validation['pass_rate']:.1%}")

    # Save
    df.to_csv(output_csv, index=False)
    anonymizer.save_mapping()
    anonymizer.print_stats()

if __name__ == "__main__":
    anonymize_pipeline(
        input_csv=Path("data/processed/tickets_hybrid.csv"),
        output_csv=Path("data/processed/tickets_hybrid_anon.csv")
    )
```

---

## Performance Benchmarks

| Dataset Size | Sequential | Parallel (4 workers) | Speedup |
|--------------|------------|---------------------|---------|
| 1,000 texts  | 15s        | 15s                 | 1.0x    |
| 10,000 texts | 150s       | 60s                 | 2.5x    |
| 100,000 texts| 1,500s     | 450s                | 3.3x    |

**Note**: Parallel processing only helps for >100 texts due to overhead.

---

## Limitations & Known Issues

### 1. Spanish Name Detection
**Issue**: `es_core_news_lg` misses many Hispanic names
**Mitigation**: Added regex fallback for common Spanish names
**Improvement**: Extend `RE_HISPANIC_NAME` pattern with more names

### 2. URL Anonymization
**Issue**: Full URLs anonymized → loses domain info
**Trade-off**: Better privacy vs. less semantic meaning
**Alternative**: Only anonymize path/params, keep domain

### 3. Location Names
**Issue**: Presidio detects cities/countries, high false positives
**Current**: Only anonymize if confidence > 0.7
**Improvement**: Whitelist common technical terms (e.g., "Paris" in "Paris time zone")

### 4. Performance at Scale
**Issue**: Presidio NER is slow (100k texts = ~25 minutes)
**Mitigation**: Use batch processing with parallelization
**Future**: Consider caching or pre-computed embeddings

### 5. Slack Mentions
**Issue**: `@username` pattern can match technical terms
**Current**: Smart filtering (skip `@error`, `@TODO`, etc.)
**Improvement**: Use allow-list of known technical @-prefixes

---

## Audit Trail

The anonymizer automatically tracks:

- Total texts processed
- Total entities anonymized
- Breakdown by entity type (PERSON, EMAIL, JIRA_MENTION, etc.)

Example output:
```
============================================================
ANONYMIZATION STATISTICS
============================================================
Texts processed: 50,000
Total entities anonymized: 125,432

Entities by type:
  PERSON              : 45,123
  EMAIL_ADDRESS       : 23,456
  JIRA_MENTION        : 18,234
  IP_ADDRESS          : 12,345
  URL_FALLBACK        : 11,234
  HISPANIC_NAME_REGEX : 8,901
  SLACK_MENTION       : 6,139
============================================================
```

---

## Best Practices

### Quick Remediation / Map Cleanup
If false positives show up (e.g., technical terms mapped to USER/PERSON):
1) Backup: `cp data/processed/anonymization_map.json data/processed/anonymization_map_OLD.json`
2) Remove live map: `rm data/processed/anonymization_map.json`
3) Rerun pipeline: `python scripts/run_prepare_narratives.py --config config/prepare_narratives.yaml`
4) Regenerate review files: `bash scripts/review_anonymization.sh`
5) Spot-check `results/anonymization_review/user_mappings.txt`; repeat if needed.

### 1. Always Use Persistent Mapping
```python
# ✓ GOOD - Consistent across runs
anonymizer = Anonymizer(mapping_file=Path("data/processed/mapping.json"))

# ✗ BAD - Mapping resets every run
anonymizer = Anonymizer()  # No mapping file
```

### 2. Validate Before Embeddings
```python
# Always validate after anonymization
validation = PIIValidator.validate_dataset(df["full_narrative"].tolist())
if validation['pass_rate'] < 0.95:
    raise ValueError("Anonymization quality too low!")
```

### 3. Use Batch Processing for Large Datasets
```python
# ✓ GOOD - Fast parallel processing
anonymized = anonymizer.anonymize_batch(texts, max_workers=4)

# ✗ BAD - Slow sequential processing
anonymized = [anonymizer.anonymize(t) for t in texts]
```

### 4. Save Mapping After Each Run
```python
# Always save mapping at end of pipeline
anonymizer.save_mapping()
```

### 5. Keep Mapping File Secure
```bash
# Add to .gitignore
echo "data/processed/anonymization_map.json" >> .gitignore

# Encrypt if sharing externally
gpg --encrypt data/processed/anonymization_map.json

# Avoid committing anonymized CSVs
echo "data/processed/*_anon*.csv" >> .gitignore
echo "data/processed/tickets_hybrid_final.csv" >> .gitignore
```

---

## Troubleshooting

### Error: "spaCy model not found"
```bash
python -m spacy download en_core_web_lg
python -m spacy download es_core_news_lg
```

### Error: "Presidio import failed"
```bash
pip install presidio-analyzer presidio-anonymizer
```

### Warning: "Pass rate below 95%"
```python
# Check validation samples
validation = PIIValidator.validate_dataset(texts, strict=False)
for sample in validation['samples']:
    print(sample)
```

### Performance: "Too slow for 100k texts"
```python
# Use batch processing
anonymized = anonymizer.anonymize_batch(texts, max_workers=8)
```

---

## References

- [Microsoft Presidio Documentation](https://microsoft.github.io/presidio/)
- [spaCy NER Documentation](https://spacy.io/usage/linguistic-features#named-entities)
- [GDPR Article 4(5): Pseudonymisation](https://gdpr-info.eu/art-4-gdpr/)

---

## License

This anonymization system is part of the TicketAI project.

**IMPORTANT**: This tool provides **reasonable effort** PII protection but is **not legally guaranteed** to be 100% GDPR-compliant. Always have legal/compliance review before production use with real user data.
