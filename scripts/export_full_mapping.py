#!/usr/bin/env python3
"""
Export complete anonymization mapping to readable text files
"""

import json
from pathlib import Path
from collections import defaultdict

# Load mapping
mapping_file = Path('data/processed/anonymization_map.json')
with open(mapping_file, 'r', encoding='utf-8') as f:
    mapping = json.load(f)

# Group by type
by_type = defaultdict(list)
for key, token in mapping.items():
    entity_type = key.split(':', 1)[0] if ':' in key else "UNKNOWN"
    original = key.split(':', 1)[1] if ':' in key else key
    by_type[entity_type].append((original, token))

# Export to separate files
output_dir = Path('results/anonymization_review')
output_dir.mkdir(parents=True, exist_ok=True)

print(f"Total mappings: {len(mapping):,}")
print(f"\nExporting to: {output_dir}/")

for entity_type in sorted(by_type.keys()):
    items = by_type[entity_type]
    output_file = output_dir / f"{entity_type.lower()}_mappings.txt"

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"{'='*80}\n")
        f.write(f"{entity_type} MAPPINGS ({len(items):,} total)\n")
        f.write(f"{'='*80}\n\n")

        for original, token in sorted(items, key=lambda x: x[1]):
            f.write(f"{original:60s} → {token}\n")

    print(f"  ✓ {entity_type:10s}: {len(items):,} mappings → {output_file}")

# Create combined file
combined_file = output_dir / "all_mappings.txt"
with open(combined_file, 'w', encoding='utf-8') as f:
    f.write(f"{'='*80}\n")
    f.write(f"COMPLETE ANONYMIZATION MAPPING\n")
    f.write(f"{'='*80}\n")
    f.write(f"Total mappings: {len(mapping):,}\n\n")

    for entity_type in sorted(by_type.keys()):
        items = by_type[entity_type]
        f.write(f"\n{'='*80}\n")
        f.write(f"{entity_type} ({len(items):,} mappings)\n")
        f.write(f"{'='*80}\n\n")

        for original, token in sorted(items, key=lambda x: x[1]):
            f.write(f"{original:60s} → {token}\n")

print(f"\n  ✓ Combined file: {combined_file}")
print(f"\n{'='*80}")
print(f"Export complete! Review files in: {output_dir}/")
print(f"{'='*80}")
