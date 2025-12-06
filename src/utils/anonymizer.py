"""
GDPR-Compliant Anonymization using Microsoft Presidio + Custom Rules

Features:
- Multi-language NER (English + Spanish)
- Jira-specific pattern detection
- Deterministic pseudonymization
- Audit logging
- Persistent mapping across runs
"""

import re
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache

from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import SpacyNlpEngine
from presidio_analyzer import RecognizerResult

logger = logging.getLogger(__name__)


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class AnonymizerStats:
    """Track anonymization statistics for audit."""
    total_texts_processed: int = 0
    total_entities_found: int = 0
    entities_by_type: Dict[str, int] = field(default_factory=dict)

    def record(self, entity_type: str):
        self.total_entities_found += 1
        self.entities_by_type[entity_type] = self.entities_by_type.get(entity_type, 0) + 1


# ============================================================
# PRESIDIO ENGINE (LAZY INITIALIZATION)
# ============================================================

_ANALYZER: Optional[AnalyzerEngine] = None


def get_analyzer() -> AnalyzerEngine:
    """Lazy initialization of Presidio analyzer with error handling."""
    global _ANALYZER

    if _ANALYZER is None:
        try:
            logger.info("Initializing Presidio analyzer with spaCy models...")

            # Try to initialize with default configuration first
            try:
                _ANALYZER = AnalyzerEngine()
                logger.info("✓ Presidio analyzer ready (using default spaCy models)")
            except Exception as e:
                # Fallback: try loading models explicitly
                logger.warning(f"Default initialization failed: {e}")
                logger.info("Attempting to load spaCy models explicitly...")

                import spacy
                # Load models manually
                try:
                    nlp_en = spacy.load("en_core_web_lg")
                    logger.info("✓ Loaded en_core_web_lg")
                except:
                    nlp_en = spacy.load("en_core_web_sm")
                    logger.warning("Fallback to en_core_web_sm")

                # Initialize with simple configuration
                _ANALYZER = AnalyzerEngine()
                logger.info("✓ Presidio analyzer ready")

        except Exception as e:
            logger.error(f"Failed to initialize Presidio: {e}")
            logger.error("Install: pip install presidio-analyzer presidio-anonymizer spacy")
            logger.error("Download models: python -m spacy download en_core_web_lg es_core_news_lg")
            raise

    return _ANALYZER


# ============================================================
# DETERMINISTIC MAPPING (WITH PERSISTENCE)
# ============================================================

class PersonMapper:
    """Manages deterministic person-to-token mapping with persistence."""

    def __init__(self, mapping_file: Optional[Path] = None):
        self.mapping_file = mapping_file
        self.map: Dict[str, str] = {}

        if mapping_file and mapping_file.exists():
            self.load()

    def get_token(self, entity_text: str, entity_type: str = "PERSON") -> str:
        """Get or create deterministic token for entity."""
        # Normalize key
        key = f"{entity_type}:{entity_text.strip().lower()}"

        if key not in self.map:
            prefix = entity_type.replace("_", "")
            self.map[key] = f"{prefix}_{len(self.map)+1:04d}"

        return self.map[key]

    def save(self):
        """Save mapping to disk for persistence across runs."""
        if self.mapping_file:
            self.mapping_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.mapping_file, 'w') as f:
                json.dump(self.map, f, indent=2)
            logger.info(f"Saved {len(self.map)} mappings → {self.mapping_file}")

    def load(self):
        """Load existing mapping from disk."""
        if self.mapping_file and self.mapping_file.exists():
            with open(self.mapping_file, 'r') as f:
                self.map = json.load(f)
            removed = [
                k for k in list(self.map.keys())
                if self._should_prune_key(k)
            ]
            for k in removed:
                self.map.pop(k, None)

            logger.info(f"Loaded {len(self.map)} existing mappings from {self.mapping_file}")
            if removed:
                logger.info(f"Pruned {len(removed)} unsafe USER mappings from {self.mapping_file}")

    @staticmethod
    def _should_prune_key(key: str) -> bool:
        """Drop USER mappings that look like technical/version tokens."""
        if not isinstance(key, str) or ":" not in key:
            return False

        entity_type, original = key.split(":", 1)
        if entity_type != "USER":
            return False

        return should_skip_username_candidate(original)


# ============================================================
# CUSTOM REGEX PATTERNS (JIRA-SPECIFIC + FALLBACKS)
# ============================================================

RE_JIRA_MENTION = re.compile(r"\[~([a-zA-Z0-9._-]+)\]")
RE_IP_ADDRESS = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
RE_URL_USERNAME = re.compile(r"https?://[^/\s]+/~([a-zA-Z0-9._-]+)")
RE_URL_FULL = re.compile(r"https?://[^\s]+")
RE_EMAIL = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
RE_SLACK_MENTION = re.compile(r"@([a-zA-Z0-9._-]{3,})")

# Spanish/Hispanic name patterns (ONLY explicit known first names + surnames)
# REMOVED catch-all pattern [A-ZÁÉÍÓÚÑ][a-záéíóúñ]{2,} to prevent false positives
RE_HISPANIC_NAME = re.compile(
    r"\b(José|Juan|María|Carlos|Ana|Luis|Antonio|Francisco|Manuel|Pedro|Diego|Javier|Miguel|"
    r"Rafael|Daniel|Sergio|Jorge|Alberto|Andrés|Fernando|Pablo|Alejandro|David|Raúl|"
    r"Carmen|Dolores|Isabel|Pilar|Teresa|Rosa|Josefa|Concepción|Francisca|Mercedes|"
    r"González|Rodríguez|García|Martínez|López|Hernández|Pérez|Sánchez|Ramírez|Torres|"
    r"Fernández|Flores|Rivera|Gómez|Díaz|Cruz|Morales|Reyes|Gutiérrez|Ortiz|Jiménez|"
    r"Ruiz|Muñoz|Álvarez|Romero|Alonso|Gutiérrez|Navarro|Castillo|Vázquez|Ramos)\b",
    re.IGNORECASE  # Case insensitive to catch both "José" and "josé"
)

# Common false-positive words that look like usernames or names
# This includes Spanish stopwords, common verbs, technical terms, etc.
COMMON_TECHNICAL_WORDS = {
    # Technical/system words
    "error", "warning", "info", "debug", "trace", "fatal",
    "todo", "fixme", "note", "important", "deprecated",
    "admin", "user", "system", "config", "settings",
    "device", "sensor", "server", "client", "service",
    "administrador", "administrator", "customer",

    # Company/product names (case-insensitive matching)
    "idrica", "jira", "confluence", "bitbucket", "emasesa",
    "permisator", "avalon", "globalomnium", "aqlara",

    # Spanish greetings/salutations
    "hola", "buenas", "buenos", "gracias", "saludos",
    "buenos", "muchas", "perdona", "disculpa",

    # Spanish articles & determiners
    "el", "la", "los", "las", "un", "una", "unos", "unas",
    "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas",
    "aquel", "aquella", "aquellos", "aquellas",

    # Spanish prepositions
    "de", "a", "en", "por", "para", "con", "sin", "sobre",
    "desde", "hasta", "hacia", "entre", "contra", "mediante",

    # Spanish pronouns
    "yo", "tú", "él", "ella", "nosotros", "nosotras",
    "vosotros", "vosotras", "ellos", "ellas",
    "me", "te", "se", "nos", "os", "le", "les", "lo", "la",

    # Spanish conjunctions
    "y", "o", "pero", "aunque", "porque", "cuando", "si", "como",

    # Spanish adjectives (common)
    "otro", "otra", "otros", "otras", "mismo", "misma", "mismos", "mismas",
    "todo", "toda", "todos", "todas", "poco", "poca", "pocos", "pocas",
    "mucho", "mucha", "muchos", "muchas", "tanto", "tanta", "tantos", "tantas",
    "perfecto", "perfecta", "nuevo", "nueva", "antiguos", "antiguo",

    # Spanish common verbs (infinitives + conjugations that get capitalized)
    "ver", "hay", "hacer", "tener", "poder", "poner", "dar", "estar", "ir", "ser",
    "voy", "vas", "vamos", "va", "van", "estoy", "estamos", "está", "están",
    "continúa", "continuar", "seguir", "sigue", "siguen", "sigo",
    "sacar", "grabar", "abrir", "cerrar", "eliminar", "borrar",
    "actualizar", "modificar", "cambiar", "editar",
    "puede", "pueden", "podemos", "podría", "podrían", "podrías", "puedo", "puedes",
    "tiene", "tienen", "tenemos", "tengo", "tienes", "tendría",
    "hace", "hacen", "hacemos", "hago", "haces", "haría",
    "debe", "deben", "debemos", "debo", "debes", "debería",
    "quiere", "quieren", "queremos", "quiero", "quieres", "querría",
    "dice", "dicen", "decimos", "digo", "dices", "diría",
    "acaba", "acabar", "acabado", "acabo",
    "parece", "parecen", "parezco",
    "llega", "llegan", "llegar", "llego",

    # Spanish adverbs
    "muy", "más", "menos", "también", "tampoco", "nunca", "siempre",
    "aquí", "ahí", "allí", "donde", "cuando", "cómo", "ahora", "luego",
    "ya", "aún", "todavía", "apenas", "solo", "sólo", "solamente",
    "bien", "mal", "mejor", "peor", "antes", "después", "ayer", "hoy", "mañana",

    # Spanish common nouns (not names)
    "caso", "casos", "cosa", "cosas", "vez", "veces", "día", "días",
    "problema", "problemas", "error", "errores",
    "dato", "datos", "información", "informe", "informes",
    "trabajo", "trabajos", "tarea", "tareas",
    "archivo", "archivos", "documento", "documentos",
    "mensaje", "mensajes", "correo", "correos",
    "actual", "anterior", "siguiente", "próximo", "último",
    "posible", "imposible", "necesario", "importante",
    "bueno", "malo", "grande", "pequeño",
    "abierto", "abierta", "cerrado", "cerrada",

    # Spanish question words
    "qué", "quién", "quiénes", "cuál", "cuáles", "cuándo", "cómo", "dónde", "cuánto",

    # Spanish months and days
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
    "lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo",

    # Technical/business terms (Spanish)
    "factura", "facturas", "listado", "listados", "licencia", "licencias",
    "usuario", "usuarios", "pantalla", "pantallas", "anual", "anuales",
    "abonado", "abonados", "captura", "capturas", "imputación",
    "explotación", "instalación", "configuración", "gestión",
    "solicitud", "solicitudes", "incidencia", "incidencias", "soporte",
    "petición", "peticiones", "ticket", "tickets",
    "sistema", "sistemas", "servidor", "servidores",
    "base", "bases", "tabla", "tablas", "campo", "campos",
    "aplicación", "aplicaciones", "programa", "programas",
    "conexión", "conexiones", "red", "redes",
    "proceso", "procesos", "servicio", "servicios",
    "contabilidad", "devolución", "devuelve",

    # English common words
    "copy", "paste", "delete", "update", "create", "edit",
    "about", "above", "after", "again", "account", "accept",
}

# Guardrails for usernames coming from mentions/URLs
USERNAME_FALSE_POSITIVES = {
    # Versions / build metadata
    "version", "project.version", "project.artifactid",
    "timestamp", "snapshot", "release", "final",
    "metric-service", "dev-product",
    # Framework annotations / code keywords
    "order", "orderby", "controlleradvice", "controlleradvice.",
    "initbinder", "initbinder_", "initbinderpublic", "base-package",
    "jsonignore", "jsonignore.", "joincolumn", "notnull", "tostring",
    "override", "transient", "sequencegenerator", "columnresult.",
    "manytoone", "onetomany", "entitylisteners", "putmapping",
    "deletemapping", "types", "import", "async", "asyn",
    "component", "configuration", "autowired", "bean",
    "transactional", "requestmapping", "restcontroller",
    "jsonbackreference", "jsonproperties", "jsonbproperty",
    "jsonbdateformat", "jsonformat", "setter", "accessors",
    "grpcservice", "cacheable", "enableretry",
    "schema", "entity", "entities", "param", "value", "value.",
    "tag", "transaction", "schedule", "prepersist", "postmapping",
    "requestbody", "getter", "restcontroller", "controller",
    "jsonb", "json", "component", "resource",
    # Common technical nouns/verbs we see misclassified
    "configuration", "component", "modifying", "design", "designcity",
    "formdata", "firma", "contabilidad", "devops", "cypress",
    "schema", "entity_type", "object_id", "object_id2",
    "transaction", "transactional", "cacheable", "requestbody",
    "getter", "setter", "param", "value", "min",
}

USERNAME_DOMAIN_TLDS = {
    "com", "es", "org", "net", "cat", "eu", "info", "io", "qa",
    "gov", "local", "dev", "co", "uk", "cl", "ca", "br", "cn", "pl",
    "us", "ro", "biz", "pt", "de", "fr", "nl", "at", "hk", "cz",
}

USERNAME_FILE_EXTS = (
    ".java", ".kt", ".ts", ".tsx", ".js", ".jsx", ".py", ".rb",
    ".go", ".cs", ".cpp", ".c", ".json", ".yaml", ".yml", ".conf",
    ".xml", ".html", ".sql", ".msg",
)

RE_VERSION_LIKE = re.compile(
    r"^\d+(?:[._-]\d+){1,3}(?:[._-]?(?:rc\d+|final|snapshot))?$",
    re.IGNORECASE,
)
RE_HEX_LIKE = re.compile(r"^[0-9a-f]{8,}$")
RE_PUNCT_USERNAME = re.compile(r"^[._-]{3,}$")
RE_DOMAIN_TLD = re.compile(rf"\.(?:{'|'.join(USERNAME_DOMAIN_TLDS)})(?:$|[^a-z])")

def canonicalize_project_name(name: str) -> str:
    """Normalize project/client names so variants like goaigua/go-aigua collapse."""
    if not isinstance(name, str):
        return ""
    lower = name.strip().lower()
    canonical = re.sub(r"[^a-z0-9]+", "", lower)
    return canonical or lower

PROJECT_KEYWORDS = {
    # Company / client brands
    "idrica", "globalomnium", "aqlara",
    "aguasdevalencia", "valenciasmart", "goaigua", "go-aigua",
    "gohub", "go-hub",
    # Projects / customers
    "emaya", "emacsa", "sacmex", "emivasa", "emimet", "brabantwater",
    "apavital", "hotsprings", "dohawest", "qatar", "merida", "belforest",
    "aiguesdetort", "bw", "onaigua", "gaquality", "goaigua_data",
    "eps", "sapal", "chino", "gwinnet", "pn5g", "taigua", "aljarafesa",
    "workorders", "toronto",
}
PROJECT_KEYWORDS_CANON = {canonicalize_project_name(k) for k in PROJECT_KEYWORDS}
PROJECT_INFRA_HINTS = {"swarm", "vm", "dbvm", "mysql", "pgsql", "ftp", "nifi"}


def should_skip_username_candidate(username: str) -> bool:
    """Return True if the candidate looks like a technical/token string, not a user."""
    if not isinstance(username, str):
        return True

    uname = username.strip()
    if not uname:
        return True

    lower = uname.lower()

    # Generic notification words
    if lower in {"here", "channel", "everyone", "all"}:
        return True

    # Common stopwords / known false positives
    if lower in COMMON_TECHNICAL_WORDS or lower in USERNAME_FALSE_POSITIVES:
        return True

    # Versions / numeric-only / punctuation-only tokens
    if RE_VERSION_LIKE.match(lower):
        return True
    if RE_PUNCT_USERNAME.match(uname):
        return True
    if re.match(r"^[0-9._-]+$", lower) and not re.search("[a-z]", lower):
        return True
    if RE_HEX_LIKE.match(lower):
        return True

    # Domains, files, or infrastructure-looking strings
    if any(lower.endswith(f".{tld}") for tld in USERNAME_DOMAIN_TLDS):
        return True
    if RE_DOMAIN_TLD.search(lower):
        return True
    if lower.endswith(USERNAME_FILE_EXTS):
        return True
    if "-" in lower and any(
        part in {"dev", "pre", "prod", "stage", "staging", "qa", "vm", "swarm", "db"}
        for part in lower.split("-")
    ):
        return True

    # Very long tokens or all-caps constants
    if len(uname) > 30:
        return True
    if uname.isupper() and len(uname) > 4:
        return True

    return False


def detect_project_candidate(username: str) -> str:
    """Heuristic: detect project/client/host strings; return canonical name if matched."""
    if not isinstance(username, str):
        return ""
    uname = username.strip()
    if not uname:
        return ""

    canonical = canonicalize_project_name(uname)
    if not canonical:
        return ""

    if canonical in PROJECT_KEYWORDS_CANON:
        return canonical

    if any(hint in canonical for hint in PROJECT_INFRA_HINTS):
        return canonical

    if RE_DOMAIN_TLD.search(uname.lower()):
        return canonical

    return ""


def apply_regex_fallbacks(text: str, mapper: PersonMapper, stats: AnonymizerStats) -> str:
    """Apply regex-based anonymization for patterns Presidio might miss."""

    # Hispanic/Spanish names (fallback for weak es_core_news_lg)
    def replace_hispanic_name(m):
        name = m.group(0)
        # Skip if it's a known company/product name
        if name.lower() in COMMON_TECHNICAL_WORDS:
            return name
        stats.record("HISPANIC_NAME_REGEX")
        return mapper.get_token(name, "PERSON")
    text = RE_HISPANIC_NAME.sub(replace_hispanic_name, text)

    # Jira mentions: [~username]
    def replace_jira_mention(m):
        username = m.group(1)

        project = detect_project_candidate(username)
        if project:
            stats.record("PROJECT")
            return mapper.get_token(project, "PROJECT")

        if should_skip_username_candidate(username):
            return m.group(0)

        stats.record("JIRA_MENTION")
        return mapper.get_token(username, "USER")
    text = RE_JIRA_MENTION.sub(replace_jira_mention, text)

    # URL usernames: https://jira.com/~username (extract username first)
    def replace_url_username(m):
        username = m.group(1)

        project = detect_project_candidate(username)
        if project:
            stats.record("PROJECT")
            return mapper.get_token(project, "PROJECT")

        if should_skip_username_candidate(username):
            return m.group(0)

        stats.record("URL_USERNAME")
        return "URL/" + mapper.get_token(username, "USER")
    text = RE_URL_USERNAME.sub(replace_url_username, text)

    # Full URLs (anonymize entire URL to prevent ID leaks)
    def replace_url(m):
        url = m.group(0)
        stats.record("URL_FALLBACK")
        return mapper.get_token(url, "URL")
    text = RE_URL_FULL.sub(replace_url, text)

    # Slack mentions: @username (with smart filtering)
    def replace_slack_mention(m):
        raw_username = m.group(1)
        username = raw_username.lower()

        project = detect_project_candidate(raw_username)
        if project:
            stats.record("PROJECT")
            return "@" + mapper.get_token(project, "PROJECT")

        if should_skip_username_candidate(raw_username):
            return m.group(0)

        # Skip common English/Spanish technical keywords
        if username in {"test", "table", "query", "value", "latest", "admin",
                       "config", "default", "sample", "example", "demo"}:
            return m.group(0)

        # Skip domain names (contains .com, .es, .org, etc.)
        if re.search(r'\.(com|es|org|net|cat|eu|info|io)', username):
            return m.group(0)

        # Skip placeholders (underscores, dashes only)
        if re.match(r'^[_-]+$', username):
            return m.group(0)

        # Skip if ends with digits (likely device ID like @Device123)
        if re.search(r'\d{2,}$', username):
            return m.group(0)

        # Skip if too long (likely identifier, not username)
        if len(username) > 20:
            return m.group(0)

        # Skip if all uppercase (likely constant/enum)
        if raw_username.isupper() and len(raw_username) > 4:
            return m.group(0)

        stats.record("SLACK_MENTION")
        return "@" + mapper.get_token(raw_username, "USER")
    text = RE_SLACK_MENTION.sub(replace_slack_mention, text)

    # Emails (fallback if Presidio misses)
    def replace_email(m):
        stats.record("EMAIL_FALLBACK")
        return mapper.get_token(m.group(0), "EMAIL")
    text = RE_EMAIL.sub(replace_email, text)

    # IP addresses (deterministic mapping instead of generic replacement)
    def replace_ip(m):
        ip = m.group(0)
        stats.record("IP_ADDRESS")
        return mapper.get_token(ip, "IP")
    text = RE_IP_ADDRESS.sub(replace_ip, text)

    return text


# ============================================================
# MAIN ANONYMIZATION FUNCTION
# ============================================================

def anonymize_text(
    text: str,
    mapper: PersonMapper,
    stats: AnonymizerStats,
    language: str = "en",
    use_presidio: bool = False  # Disable for large datasets (7M+ records) - regex is much faster
) -> str:
    """
    Anonymize PII in text using Presidio + custom regex rules.

    Args:
        text: Input text to anonymize
        mapper: PersonMapper instance for consistent tokens
        stats: Stats tracker for audit
        language: Language code ('en' or 'es')
        use_presidio: Enable Presidio NER (slower but more accurate)

    Returns:
        Anonymized text
    """
    if not isinstance(text, str) or not text.strip():
        return text

    stats.total_texts_processed += 1

    # ------------------------------------------------------------
    # STEP 1: Presidio NER-based detection (OPTIONAL - slow)
    # ------------------------------------------------------------
    if use_presidio:
        try:
            analyzer = get_analyzer()
            entities: List[RecognizerResult] = analyzer.analyze(
                text=text,
                language=language,
                entities=[
                    "PERSON",
                    "EMAIL_ADDRESS",
                    "PHONE_NUMBER",
                    "IP_ADDRESS",
                    "URL",
                    "LOCATION",
                    "NRP",  # Nationalities/religious/political groups
                    "CREDIT_CARD",
                    "IBAN_CODE",
                    "CRYPTO"
                ]
            )

            # Sort reverse to avoid index shifting during replacement
            entities = sorted(entities, key=lambda e: e.start, reverse=True)

            for ent in entities:
                entity_text = text[ent.start:ent.end]
                stats.record(ent.entity_type)

                # Choose replacement strategy by entity type
                if ent.entity_type in ["PERSON", "NRP"]:
                    replacement = mapper.get_token(entity_text, "PERSON")

                elif ent.entity_type == "EMAIL_ADDRESS":
                    replacement = mapper.get_token(entity_text, "EMAIL")

                elif ent.entity_type == "PHONE_NUMBER":
                    replacement = "PHONE_NUMBER"

                elif ent.entity_type in ["IP_ADDRESS"]:
                    replacement = "IP_ADDRESS"

                elif ent.entity_type == "URL":
                    replacement = "URL"

                elif ent.entity_type == "LOCATION":
                    # Only anonymize if confidence is high
                    if ent.score > 0.7:
                        replacement = mapper.get_token(entity_text, "LOCATION")
                    else:
                        replacement = entity_text  # Keep it

                elif ent.entity_type in ["CREDIT_CARD", "IBAN_CODE", "CRYPTO"]:
                    replacement = ent.entity_type

                else:
                    # Generic fallback
                    replacement = mapper.get_token(entity_text, ent.entity_type)

                # Replace in text
                text = text[:ent.start] + replacement + text[ent.end:]

        except Exception as e:
            logger.warning(f"Presidio analysis failed: {e}")
            # Continue with regex fallbacks only

    # ------------------------------------------------------------
    # STEP 2: Regex-based anonymization (FAST, Jira-specific)
    # ------------------------------------------------------------
    text = apply_regex_fallbacks(text, mapper, stats)

    return text


# ============================================================
# CONVENIENCE WRAPPER
# ============================================================

class Anonymizer:
    """High-level anonymizer with persistent mapping and stats."""

    def __init__(self, mapping_file: Optional[Path] = None):
        self.mapper = PersonMapper(mapping_file)
        self.stats = AnonymizerStats()

    def anonymize(self, text: str, language: str = "en") -> str:
        """Anonymize a single text."""
        return anonymize_text(text, self.mapper, self.stats, language)

    def anonymize_batch(
        self,
        texts: List[str],
        language: str = "en",
        max_workers: int = 4
    ) -> List[str]:
        """
        Anonymize multiple texts in parallel for better performance.

        Args:
            texts: List of texts to anonymize
            language: Language code
            max_workers: Number of parallel workers

        Returns:
            List of anonymized texts in same order
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # For small batches, sequential is faster
        if len(texts) < 100:
            return [self.anonymize(t, language) for t in texts]

        # Parallel processing for large batches
        results = [None] * len(texts)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(self.anonymize, text, language): idx
                for idx, text in enumerate(texts)
            }

            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    logger.error(f"Failed to anonymize text at index {idx}: {e}")
                    results[idx] = texts[idx]  # Return original on error

        return results

    def save_mapping(self):
        """Persist the mapping to disk."""
        self.mapper.save()

    def print_stats(self):
        """Print anonymization statistics."""
        logger.info("=" * 60)
        logger.info("ANONYMIZATION STATISTICS")
        logger.info("=" * 60)
        logger.info(f"Texts processed: {self.stats.total_texts_processed:,}")
        logger.info(f"Total entities anonymized: {self.stats.total_entities_found:,}")
        logger.info("\nEntities by type:")
        for ent_type, count in sorted(self.stats.entities_by_type.items(), key=lambda x: -x[1]):
            logger.info(f"  {ent_type:20s}: {count:,}")
        logger.info("=" * 60)


# ============================================================
# PII VALIDATION (POST-ANONYMIZATION SAFETY CHECK)
# ============================================================

class PIIValidator:
    """Validates that anonymization didn't miss any PII."""

    # Patterns for detecting leaked PII
    EMAIL_PATTERN = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
    PHONE_PATTERN = re.compile(r"\+?\d[\d\s\-]{7,}\d")
    JIRA_MENTION_PATTERN = re.compile(r"\[~[a-zA-Z0-9._-]+\]")
    IP_PATTERN = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    URL_PATTERN = re.compile(r"https?://[^\s]+")

    # Common name patterns (high-confidence only)
    NAME_PATTERN = re.compile(
        r"\b[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}\b"  # FirstName LastName
    )

    @staticmethod
    def validate(text: str, strict: bool = False) -> Tuple[bool, List[str]]:
        """
        Check if text contains potential PII leaks.

        Args:
            text: Anonymized text to validate
            strict: If True, also check for names (higher false positive rate)

        Returns:
            (is_safe, list_of_found_pii)
        """
        if not isinstance(text, str):
            return True, []

        issues = []

        # Check for emails
        if PIIValidator.EMAIL_PATTERN.search(text):
            issues.append("EMAIL_LEAK")

        # Check for phone numbers
        if PIIValidator.PHONE_PATTERN.search(text):
            issues.append("PHONE_LEAK")

        # Check for Jira mentions
        if PIIValidator.JIRA_MENTION_PATTERN.search(text):
            issues.append("JIRA_MENTION_LEAK")

        # Check for raw IP addresses (not mapped)
        ip_matches = PIIValidator.IP_PATTERN.findall(text)
        # Filter out tokens like IP_0001
        raw_ips = [ip for ip in ip_matches if not ip.startswith("IP_")]
        if raw_ips:
            issues.append(f"IP_LEAK: {raw_ips[0]}")

        # Check for URLs (should all be anonymized)
        url_matches = PIIValidator.URL_PATTERN.findall(text)
        # Filter out tokens like URL_0001
        raw_urls = [u for u in url_matches if not u.startswith("URL_")]
        if raw_urls:
            issues.append(f"URL_LEAK: {raw_urls[0][:50]}")

        # Strict mode: check for names (higher false positive rate)
        if strict:
            name_matches = PIIValidator.NAME_PATTERN.findall(text)
            # Filter out known safe patterns like "PERSON_0001" or technical terms
            potential_names = [
                n for n in name_matches
                if not n.startswith(("PERSON_", "EMAIL_", "USER_"))
                and n.lower() not in COMMON_TECHNICAL_WORDS
            ]
            if potential_names:
                issues.append(f"NAME_LEAK: {potential_names[0]}")

        is_safe = len(issues) == 0
        return is_safe, issues

    @staticmethod
    def validate_dataset(texts: List[str], strict: bool = False) -> Dict[str, any]:
        """
        Validate entire dataset and return summary.

        Args:
            texts: List of anonymized texts
            strict: Strict validation mode

        Returns:
            Dictionary with validation results
        """
        total = len(texts)
        unsafe_count = 0
        all_issues = []

        for idx, text in enumerate(texts):
            is_safe, issues = PIIValidator.validate(text, strict)
            if not is_safe:
                unsafe_count += 1
                all_issues.append({
                    "index": idx,
                    "issues": issues,
                    "preview": text[:100] + "..." if len(text) > 100 else text
                })

        # Count by issue type
        issue_types = {}
        for item in all_issues:
            for issue in item["issues"]:
                issue_type = issue.split(":")[0]
                issue_types[issue_type] = issue_types.get(issue_type, 0) + 1

        return {
            "total_texts": total,
            "unsafe_count": unsafe_count,
            "safe_count": total - unsafe_count,
            "pass_rate": (total - unsafe_count) / total if total > 0 else 0,
            "issue_types": issue_types,
            "samples": all_issues[:10]  # First 10 issues
        }
