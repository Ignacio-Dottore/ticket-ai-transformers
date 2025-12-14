import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.utils.anonymizer import Anonymizer

logger = logging.getLogger(__name__)


# =====================================================================
# CONFIG STRUCTURE
# =====================================================================

@dataclass
class PrepareDocsStrictConfig:
    paths: dict
    cleaning: dict


# =====================================================================
# NOISE REMOVAL HELPERS
# =====================================================================

def compile_patterns(patterns):
    return [re.compile(p, flags=re.IGNORECASE) for p in patterns]

def remove_noise_lines(text, remove_patterns, remove_if_standalone):
    cleaned_lines = []
    for line in text.split("\n"):
        stripped = line.strip()

        # remove standalone noise
        if any(p.fullmatch(stripped) for p in remove_if_standalone):
            continue

        # remove inline fragments
        for patt in remove_patterns:
            line = patt.sub(" ", line)

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def strict_clean_text(t, patterns, standalone, normalize_ws, cfg, anonymizer: Anonymizer = None):
    if not isinstance(t, str) or not t.strip():
        return ""

    # 1 — Remove UI/metadata/log noise
    t = remove_noise_lines(t, patterns, standalone)

    # 1.5 — Fix common fused words from PDF extraction (e.g., "SolicitantePEDRO" → "Solicitante PEDRO")
    # Add space before ALL CAPS words that follow lowercase letters
    t = re.sub(r'([a-z])([A-ZÁÉÍÓÚÑ]{3,})', r'\1 \2', t)

    # 2 — Convert ALL CAPS sequences to Title Case for better name detection
    # This prevents the anonymizer from matching too many words in ALL CAPS text
    # (where every word looks like it could be a surname)
    if anonymizer:
        # Convert sequences of 2+ ALL CAPS words to Title Case
        # Includes Spanish articles (DE, DEL, LA, LAS, LOS) and regular words
        def title_case_caps(match):
            words = match.group(0).split()
            result = []
            for word in words:
                # Keep Spanish articles lowercase for proper names
                if word.lower() in {'de', 'del', 'la', 'las', 'los'}:
                    result.append(word.lower())
                else:
                    result.append(word.title())
            return ' '.join(result)

        # Match 2+ consecutive ALL CAPS words (2+ letters each, to include articles)
        t = re.sub(r'\b[A-ZÁÉÍÓÚÑ]{2,}(?:\s+[A-ZÁÉÍÓÚÑ]{2,})+\b', title_case_caps, t)

        # Also convert single ALL CAPS words that are likely first names (3-15 letters)
        # This handles mixed-case names like "PEDRO Villaplana Rico"
        def single_caps_to_title(match):
            word = match.group(0)
            # Don't convert 2-letter words (could be abbreviations like "IP", "DB")
            # Don't convert very long words (likely technical terms/IDs)
            if 3 <= len(word) <= 15:
                return word.title()
            return word

        # Match standalone ALL CAPS words (not part of a sequence)
        t = re.sub(r'\b[A-ZÁÉÍÓÚÑ]{3,15}\b(?!\s+[A-ZÁÉÍÓÚÑ]{2,})', single_caps_to_title, t)

    # 3 — Anonymization (names, emails, usernames, phones)
    if anonymizer:
        t = anonymizer.anonymize(t)

    # 4 — Normalize whitespace
    if normalize_ws:
        t = re.sub(r"\s+", " ", t).strip()

    return t


# =====================================================================
# MAIN PIPELINE
# =====================================================================

def run(cfg: PrepareDocsStrictConfig) -> None:

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    log = logging.getLogger(__name__)

    input_path = Path(cfg.paths["input_csv"])
    output_path = Path(cfg.paths["output_clean_csv"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    log.info(f"Loading documentation chunks → {input_path}")
    df = pd.read_csv(input_path)
    log.info(f"Loaded {len(df):,} rows")

    # compile regex
    remove_patterns = compile_patterns(cfg.cleaning.get("remove_patterns", []))
    remove_if_standalone = compile_patterns(cfg.cleaning.get("remove_if_standalone", []))
    normalize_ws = cfg.cleaning.get("normalize_whitespace", True)
    min_len = cfg.cleaning.get("min_char_length", 40)

    # Shared anonymizer (consistent with narratives/tickets)
    anon_cfg = cfg.cleaning.get("anonymize", {})
    anon_enabled = anon_cfg if isinstance(anon_cfg, bool) else anon_cfg.get("enabled", True)
    mapping_file = Path(
        (anon_cfg.get("mapping_file") if isinstance(anon_cfg, dict) else None)
        or "data/processed/anonymization_map.json"
    )
    anonymizer = None
    if anon_enabled:
        log.info(f"Initializing shared anonymizer with mapping → {mapping_file}")
        anonymizer = Anonymizer(mapping_file=mapping_file)

    log.info("Applying cleaning + anonymization…")

    df["clean_text"] = df["chunk_text"].apply(
        lambda t: strict_clean_text(
            t,
            remove_patterns,
            remove_if_standalone,
            normalize_ws,
            cfg.cleaning,
            anonymizer,
        )
    )

    # Remove useless chunks but KEEP domain tokens like goaigua.sensor_data
    def is_useful(s):
        if not isinstance(s, str):
            return False
        s = s.strip()
        if len(s) >= min_len:
            return True
        # preserve domain identifiers (table.field)
        if re.search(r"[A-Za-z_]+\.[A-Za-z_]+", s):
            return True
        return False

    before = len(df)
    df = df[df["clean_text"].apply(is_useful)]
    removed = before - len(df)

    log.info(f"Removed {removed:,} useless chunks")
    log.info(f"Remaining clean chunks: {len(df):,}")

    df[["doc_id", "page_index", "chunk_index", "clean_text"]].to_csv(output_path, index=False)

    log.info(f"Saved cleaned documentation → {output_path}")

    if anonymizer:
        anonymizer.save_mapping()
        log.info(f"Saved anonymization mapping → {anonymizer.mapper.mapping_file}")
