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

try:
    from unidecode import unidecode
except ImportError:  # pragma: no cover
    import unicodedata

    def unidecode(text):
        """Fallback transliteration when python-unidecode is not installed."""
        if not isinstance(text, str):
            return text
        return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")

try:
    from presidio_analyzer import AnalyzerEngine, RecognizerResult
    from presidio_analyzer.nlp_engine import SpacyNlpEngine
except ImportError:  # pragma: no cover
    AnalyzerEngine = None
    RecognizerResult = None
    SpacyNlpEngine = None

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

    if AnalyzerEngine is None:
        raise ImportError(
            "presidio-analyzer is not installed. Install it to enable Presidio NER "
            "(pip install presidio-analyzer presidio-anonymizer spacy)."
        )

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
        cleaned = normalize_person_key(entity_text.strip().lower()) if entity_type == "PERSON" else entity_text.strip().lower()
        key = f"{entity_type}:{cleaned}"

        # Check if this key should be pruned (e.g., single names, compound first names without surname)
        if self._should_prune_key(key):
            # Return original text unchanged - don't anonymize invalid names
            return entity_text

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
        if entity_type == "EMAIL_USER":
            return should_skip_username_candidate(original)
        if entity_type == "USER":
            return should_skip_username_candidate(original)

        if entity_type == "PERSON":
            return _should_prune_person_key(original)

        return False


# ============================================================
# CUSTOM REGEX PATTERNS (JIRA-SPECIFIC + FALLBACKS)
# ============================================================

RE_JIRA_MENTION = re.compile(r"\[~([a-zA-Z0-9._-]+)\]")
RE_IP_ADDRESS = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
RE_URL_USERNAME = re.compile(r"https?://[^/\s]+/~([a-zA-Z0-9._-]+)")
RE_URL_FULL = re.compile(r"https?://[^\s]+")
RE_EMAIL = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
RE_SLACK_MENTION = re.compile(r"@([a-zA-Z0-9._-]{3,})")

# Spanish ID documents (DNI and NIE)
RE_DNI = re.compile(r"\b\d{8}[A-Za-z]\b")  # 8 digits + letter
RE_NIE = re.compile(r"\b[XYZxyz]\d{7}[A-Za-z]\b")  # X/Y/Z + 7 digits + letter

# Spanish phone numbers
RE_PHONE_ES = re.compile(r"(?<![\d-])(?:\+34\s?)?[6789]\d{8}\b")  # Skip OT codes like 7-54972810

# Email patterns - match both standard and partially-anonymized emails
RE_EMAIL_WITH_PROJECT = re.compile(r"\b([a-zA-Z0-9._%+-]+)@(PROJECT_\d+)\b")  # Already has PROJECT domain
RE_EMAIL_LOCALPART = re.compile(r"\b([a-zA-Z]+)\.([a-zA-Z]+)@")  # firstname.lastname@ pattern

# Spanish/Hispanic name patterns
SPANISH_FIRST_NAMES = {
    # Common first names (accented + unaccented)
    "José", "Jose", "Juan", "María", "Maria", "Carlos", "Ana", "Luis", "Antonio",
    "Francisco", "Manuel", "Pedro", "Diego", "Javier", "Miguel", "Rafael", "Daniel",
    "Sergio", "Jorge", "Alberto", "Andrés", "Andres", "Fernando", "Pablo",
    "Alejandro", "David", "Raúl", "Raul", "Carmen", "Dolores", "Isabel", "Pilar",
    "Teresa", "Rosa", "Josefa", "Concepción", "Concepcion", "Francisca", "Mercedes",
    # Extra names seen in docs
    "Federico", "Oriol", "Xavier", "Jordi", "Marc", "Sergi",
    # Common abbreviations and variants
    "Jesús", "Jesus", "Mª", "M", "Christian", "Cristina", "Constanza", "Adriana",
    "Naya", "Hugo", "Kamil", "Sebastian", "Omar", "Angel", "Vicent", "Matilde",
    "Ruben", "Aaron", "Aarón", "Joan", "Susana", "Marta", "Roberto", "Josep",
    "Rosana", "Vanessa", "Patricia", "Raquel", "Gloria", "Lourdes", "Eva", "Anna",
    "Dori", "Sonia", "Renzo", "Beatriz", "Esteban", "Salvador", "Santiago", "Nacho",
    "Paula", "Silvia", "Victoria", "Julia", "Lorena", "Elena", "Andrea", "Irene",
    "Sofia", "Alba", "Oscar", "Miriam", "Yolanda", "Ainhoa",
    # Additional names found leaking in tickets/docs
    "Julio", "Natalia", "Eduardo", "Mario", "Vicente", "Rashmin", "Keziah",
    "Rebeca", "Damian", "Damián", "Juanfran", "Victor", "Víctor", "Alfredo", "Pau",
    "Joe", "Sandra", "Pol", "Tomas", "Tomás", "Natanael", "Francesc", "Joaquin", "Joaquín",
    "Xavi", "Ignacio", "Amparo", "Guillermo", "Jaime", "Jairo",
    "Román", "Roman", "Tamara", "Olga", "Renzo", "Teresa", "Manuel",
    # Names/nicknames observed leaking in narratives/docs
    "Lucía", "Lucia", "Alicia", "Enrique", "Ricardo", "Mateo", "Ibai", "Igor",
    "Paco", "Rafa", "Carles", "Ferran", "Inma", "Noemí", "Noemi", "Óscar", "Oscar",
    "Jessica", "Alex", "Pascual", "César", "Cesar", "Sinuhe", "Manuela", "Rodrigo",
    "Orlando", "Alfonso", "Adrián", "Adrian", "Mari", "Sheila", "Elías", "Elias",
    "Samuel", "Julian", "Julián", "Iago", "Benjamin", "Benjamín", "Xabier", "Alexander",
    "Mirtha", "Gimena", "Lazzaro", "Manoli", "Pons", "Borrego", "López", "Lopez",
    "Ortiz", "Martínez", "Martinez", "Galera", "Begoña", "Begona", "Ethan",
    "Amelia", "Ismael", "Kevin", "Clara", "Fabian", "Emilio", "Abraham", "Iván",
    "Ivan", "Faustino", "Severino", "Ruth", "Aparicio", "Forés", "Fores",
    "Lahuerta", "Climent", "Yandros", "Radoika", "Inmaculada", "Celia", "Lola",
    "Avelino", "Maica", "Thalia", "Delfi", "Andross", "Capilla", "Palomes",
    "Luque", "García", "Garcia", "Salas", "Giménez", "Gimenez", "Cuenca",
    "Belloso", "Iglesias", "Ortega", "Sancho", "Sara", "Yael", "Goyo",
    "Rubén", "Alvaro", "Álvaro", "Nehemias", "Atilio", "Gomis", "Belloch",
    "Camarasa", "Sáez", "Saez", "Toth", "Malvido", "Ramirez", "Cynthia",
    "Luz", "Carina", "Gemma", "Ferrán", "Bernardo", "Elisabeth", "Mara",
    "Calatrava", "Loarte", "Ferrer", "Rodríguez", "Rodriguez", "Álvarez",
    "Alvarez", "Manzana", "Oliver", "Florian", "Margarita", "Tino",
    "Navarro", "Grau",
    # Newly observed leaking names
    "Alejandra", "Neyder", "Néstor", "Nestor", "Solange", "Adolfo",
    "Marcos", "Lara", "Antoni", "Félix", "Felix", "Patxi", "Paloma",
    "Laura", "Mónica", "Monica", "Rocío", "Rocio", "Bruno", "Patricio",
    "Elisa", "Renato", "Nilsen", "Borja", "Jon", "Tania", "Ángela",
    "Angela", "Roger", "Higinio", "Ramón", "Ramon", "Ander", "Arnau",
    "Andreu", "Aitor",
}

HISPANIC_NAME_TOKENS_CAPITALIZED = {
    # Common surnames
    "González", "Rodríguez", "García", "Martínez", "López", "Hernández", "Pérez",
    "Sánchez", "Ramírez", "Torres", "Fernández", "Flores", "Rivera", "Gómez", "Díaz",
    "Cruz", "Morales", "Reyes", "Gutiérrez", "Ortiz", "Jiménez", "Ruiz", "Muñoz",
    "Álvarez", "Romero", "Alonso", "Navarro", "Castillo", "Vázquez", "Ramos",
    # Unaccented variants + surnames observed in PDFs
    "Gonzalez", "Rodriguez", "Garcia", "Martinez", "Lopez", "Hernandez", "Perez",
    "Sanchez", "Ramirez", "Fernandez", "Jimenez", "Alvarez", "Vazquez",
    "Orduna", "Orduña", "Rubio", "Cascales", "Mingo", "Pico", "Zomeno", "Breitenstein",
    # Additional surnames found in data
    "Mateo", "Cazalla", "Delgado", "Balsera", "Nicasio", "Varea", "Ferradás",
    "Cousillas", "Fejtek", "Fabiani", "Galvez", "Valera", "Talavera", "Adell",
    "Milian", "Bosca", "Galiana", "Escriche", "Gorrita", "Cortés", "Perpiña",
    "Ramon", "Raro", "Aznar", "Luna", "Lazaro", "Tomas", "Dominguez", "Oliver",
    # Common words we don't want as names
    "prioridad", "permisos", "medicion", "medidores", "macrosector",
}

# Include both capitalized and lowercase versions for case-insensitive matching
HISPANIC_NAME_TOKENS = (
    set(SPANISH_FIRST_NAMES)
    | HISPANIC_NAME_TOKENS_CAPITALIZED
    | {s.lower() for s in HISPANIC_NAME_TOKENS_CAPITALIZED}
    | {s.lower() for s in SPANISH_FIRST_NAMES}
)

FIRST_NAMES_UPPER = {n.upper() for n in SPANISH_FIRST_NAMES}

RE_HISPANIC_NAME = re.compile(
    r"\b(" + "|".join(sorted(HISPANIC_NAME_TOKENS, key=lambda s: len(s), reverse=True)) + r")\b",
    re.IGNORECASE,
)

# Case-insensitive surname pattern - matches any case (ponz, Ponz, PONZ)
SPANISH_SURNAME_PART = r"[A-Za-zÁÉÍÓÚÑáéíóúñü][A-Za-zÁÉÍÓÚÑáéíóúñü-]{2,}"
# Spanish articles that can appear in names (NOT including "y"/"and" which connects separate people)
# Case-insensitive to match "DE LA", "de la", "De La", etc.
SPANISH_ARTICLE = r"(?:[Dd][Ee]|[Dd][Ee][Ll]|[Ll][Aa]|[Ll][Aa][Ss]|[Ll][Oo][Ss])"
# Name part: either an article or a surname
SPANISH_NAME_PART = r"(?:" + SPANISH_ARTICLE + r"|" + SPANISH_SURNAME_PART + r")"

# Build case-insensitive version of each first name for the pattern
# This allows matching "MARIA", "Maria", "maria", etc. while keeping surname pattern case-sensitive
_FIRST_NAMES_CASE_INSENSITIVE = "|".join(
    "(?:" + "".join(f"[{c.upper()}{c.lower()}]" for c in name) + ")"
    for name in sorted(SPANISH_FIRST_NAMES, key=lambda s: len(s), reverse=True)
)

RE_SPANISH_FULL_NAME = re.compile(
    r"\b("
    + _FIRST_NAMES_CASE_INSENSITIVE
    + r")(?:\s+"
    + SPANISH_NAME_PART
    + r"){1,5}\b",  # First name + 1-5 parts (allows "Maria de los Angeles Surname Surname" = 6 words)
)

# Uppercase fused tokens (e.g., "SERGIOGALERA" or "SERGIOGALERA RODRIGUEZ")
RE_UPPERCASE_FUSED = re.compile(r"\b[A-ZÁÉÍÓÚÑ]{8,}\b")
RE_FUSED_WITH_SURNAME = re.compile(r"\b([A-ZÁÉÍÓÚÑ]{6,})\s+([A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ-]{2,})\b")
# Uppercase fused + surname with trailing lowercase noise (e.g., "RODRIGUEZlog")
RE_FUSED_WITH_SURNAME_TRAILING = re.compile(r"\b([A-ZÁÉÍÓÚÑ]{6,})\s+([A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ-]{2,})([a-z]{1,6})\b")
# Mixed-case fused tokens after title-casing (e.g., "Sergiogalera")
RE_FUSED_MIXED = re.compile(r"\b[A-Za-zÁÉÍÓÚÑáéíóúñ]{8,}\b")

# Order/OT codes like 7-54972810 or 13-65415737
RE_ORDER_CODE = re.compile(r"\b\d{1,2}-\d{7,8}\b")

# Leftover names that precede an already-anonymized token (e.g., "ALEJANDRA PERSON_0127")
RE_NAME_BEFORE_TOKEN = re.compile(
    r"\b([A-ZÁÉÍÓÚÑ][A-Za-zÁÉÍÓÚÑñáéíóúü]{2,}(?:\s+[A-ZÁÉÍÓÚÑ][A-Za-zÁÉÍÓÚÑñáéíóúü]{2,}){0,2})\s+"
    r"((?:PERSON|USER|EMAILUSER|PROJECT|ORDER|URL|PHONE|IP)_\d{3,})"
)

# Bare usernames (author fields) like "jdeluque", "jfmarlo"
RE_BARE_USERNAME = re.compile(r"^[A-Za-z0-9._-]{3,}$")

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
    "ante", "mediante",  # Additional prepositions from review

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
    "dijo", "hizo", "tras",  # Additional Spanish verbs/prepositions
    # Extended Spanish verbs from comprehensive review
    "abrio", "abrió", "actualizado", "actualizo", "actualizó", "anadido", "añadido",
    "anadio", "añadió", "anadir", "añadir", "cerro", "cerró", "comentando", "comentar",
    "comento", "comentó", "comprobado", "comprobar", "confirmando", "crear", "creo", "creó",
    "dado", "dicho", "dio", "doy", "eliminado", "elimino", "eliminó", "enviar",
    "era", "esta", "está", "estaba", "estado", "estan", "están", "fue",
    "informando", "informar", "modificado", "modificando", "modificar", "modifico", "modificó",
    "pasa", "pasaba", "pasado", "paso", "pasó", "pongo", "puesto",
    "revisar", "reviso", "revisó", "sabe", "sabemos", "sale", "sera", "será",
    "seria", "sería", "solicitando", "son", "veo",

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
    "cual", "cuales", "cuanto",  # Unaccented versions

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
    # Additional English verbs/modals
    "can", "could", "did", "had", "has", "made", "said",
    "should", "told", "will", "would",
    # Extended English verbs from comprehensive review
    "added", "asking", "asks", "getting", "going", "seeing", "seemed",
    "thinking", "trying", "updated", "use", "wanted",

    # Technical terms that look like names
    "api", "config", "database", "dev", "test", "true",
}

PERSON_TRAILING_NOISE = {
    # Words that should not be part of a name and sometimes get glued
    "equipo", "registrado", "registrada", "resuelta", "resuelto",
    "confirmamos", "confirmado", "confirmada", "comentado", "comentada",
    "pendiente", "asunto", "gracias", "hola", "buenas", "urgente",
    "telf", "teléfono", "telefono", "observacion", "observación",
    "descripcion", "descripción", "detalle", "solicita", "solicitado",
    "solicitada", "ticket", "jira", "cierre", "cerrado", "cerrada",
    "cerrar", "aprobado", "aprobada", "enviado", "enviada",
    # Extra verbs/phrases seen attached to names
    "esperando", "thanks", "here", "han", "envía", "envia", "hemos",
    "tenia", "tenía", "cual", "hablando", "reabrimos", "disculpen",
    "técnico", "tecnico", "revisa", "vemos", "seguimos",
    "genial", "verificado", "adicionalmente", "periodos", "cierro",
    "solucionamos", "necesito", "confirmo", "solicito", "anular",
    "hallo", "hablo", "eliminación", "eliminacion", "además", "ademas",
    "informante", "revisando", "realizadas", "incluir", "llamo",
    "confirmado", "afecta", "afectaría", "afectaria", "remitidos",
    "tras", "que", "comenta", "prueba", "solicite", "solicita",
    "continua", "modifica", "pregunta", "comprueba", "parametrizamos",
    "verifica", "reescala",
    # More verbs/phrases seen attached to names
    "efectivamente", "escalamos", "escalado", "recibimos", "recibido",
    "consulto", "localizo", "instalamos", "desbloqueamos",
    "realizamos", "creamos", "opino", "hecho", "pruebas", "hemos",
    "revisado", "confirmado", "siguiendo", "necesitamos", "actualmente",
    "adelante", "faltan", "ostras", "referente", "procesados",
    "devoluciones", "realiza", "realiza.", "realizad", "realizado",
    "solicitamos", "dentro", "correcto", "falta", "haga", "cvb", "devol",
    "cobros", "perdon", "cuadrado", "entiendo", "cuadres", "comentario",
    "agradeceria", "ficheros", "procesado", "bon", "persona", "contacto",
    "visto", "corregido", "disculpas", "creado", "creados", "probado",
    "desbloqueo", "escribo", "responde", "transporte",
    # Additional trailing words/phrases
    "igual", "departamento", "segun", "según", "intentando", "damos",
    "rechazo", "w-mtm", "wmtm",
    "filezilla", "mostrar", "los", "copiando", "material", "materiales",
    "confirma", "confirmar", "confirmada", "confirmado",
    "medioambientales", "ambientales", "medioambiental",
    "multiplicar", "procesa", "pasamos", "indica", "avisa",
    "metros", "revisados", "motoruedas", "manteniemiento", "mantenimiento",
    "mantenimiento", "sensorizacion", "sensores", "sensorización",
    "mmuela", "str", "habia", "había", "migracion", "migración",
    "migrados", "evaluados", "multipolygon", "afraid", "sorry", "asked",
    "gets", "was", "w-bw", "bw", "modbus", "tcp",
    "permisos", "permiso", "trendingdown-service", "vrp-alquerieta",
    "gam-aljarafesa", "mediante", "usuario", "facturas", "reporta",
    "reporte", "aprueba", "apruebe", "modificando", "ajustes",
    "respondiendo", "pues", "queda", "revisamos", "gestiono",
    "esto", "muestran", "datos", "muestra", "repetido", "evidencio",
    "modificacion", "modificación", "hecha", "realice", "informa",
    "termine", "aire", "canon", "modificaciones", "medioambiente",
    "del", "llama", "llamar", "termina", "terminar", "crea", "consulta",
    "contesta", "envie", "envío", "envio", "informo", "mostrar", "camaras",
    "activos", "mas",
    # Extra trailing verbs/phrases to drop from PERSON keys
    "creo", "administracion", "administración", "consultara", "estuvieron", "ten", "pueda", "necesita",
    "conmigo", "confirman", "dejamos", "cuales",
    # More Spanish verbs/phrases that shouldn't end a name
    "adjunto", "solucionado", "cerramos", "comprobado", "disculpad",
    "podeis", "vale", "hablamos", "funciona", "respecto", "acceso", "son",
    "indicando", "tambien", "tal", "muchisimas", "finalmente", "anadir",
    "revisar", "necesitaria", "actualizado", "via", "mis",
    # Additional trailing noise tokens to drop
    "true", "teams", "dni", "quedamos", "and", "nombre", "vuelve",
    "comprobamos", "indico", "excel", "actualizacion", "continuamos",
    "hello", "listo", "dado", "for", "seria", "enviamos", "volvemos",
    "buen", "req", "inc", "good", "doy", "dejo", "tenga", "has", "eso",
    # More trailing verbs/phrases spotted in mappings
    "cuenta", "apunta", "tenian", "tenían",
    # Additional verbs/phrases from recent review
    "derivamos", "confirmando", "observamos", "nos", "manana", "mañana",
    # More Spanish verbs from latest review
    "comento", "estaba", "mandado",
    # Newly observed trailing verbs/typos to drop
    "cconfirma", "reclamamos", "estais", "era",
    # Recent trailing verbs/phrases
    "nada", "elimina",
    # Additional trailing noise from problematic mapping review
    "all", "and", "bajo", "both", "con", "cuando", "del", "esta", "este",
    "for", "from", "how", "las", "los", "such", "sus", "the", "this", "when",
    # Additional Spanish/English verbs that get glued to names
    "dijo", "hizo", "told", "can", "could", "did", "durante",
    # Extended Spanish verbs from comprehensive review
    "abrio", "abrió", "actualizado", "actualizo", "actualizó", "anadido", "añadido",
    "anadio", "añadió", "anadir", "añadir", "cerro", "cerró", "comentando", "comentar",
    "comento", "comentó", "comprobado", "comprobar", "confirmando", "crear", "creo", "creó",
    "dado", "dicho", "dio", "doy", "eliminado", "elimino", "eliminó", "enviar",
    "era", "estaba", "estado", "estan", "están", "fue",
    "informando", "informar", "modificado", "modificando", "modificar", "modifico", "modificó",
    "pasa", "pasaba", "pasado", "paso", "pasó", "pongo", "puesto",
    "revisar", "reviso", "revisó", "sabe", "sabemos", "sale", "sera", "será",
    "seria", "sería", "solicitando", "son", "veo",
    # Extended English verbs from comprehensive review
    "added", "asking", "asks", "getting", "going", "seeing", "seemed",
    "thinking", "trying", "updated", "use", "wanted",
    # Additional prepositions/question words
    "ante", "mediante", "cual", "cuales", "cuanto", "quien", "quienes",
    # Technical terms that get glued to names
    "api", "config", "database", "dev", "test", "true",
    # URL/technical fragments
    "have", "https", "http",
    # Additional verbs found in second review
    "llegaron",
    # Newly observed trailing tokens that should not be part of names
    "preguntamos", "faltaria", "faltaría", "borramos", "support", "pre",
}

PERSON_SINGLE_TOKEN_PRUNE = {
    # Single-word names we prefer not to map alone (require surname)
    "luis", "nacho", "migrados", "evaluados", "multipolygon",
    "ma", "m", "ana", "eva",
    "material", "materiales", "medioambientales", "multiplicar",
    "mantenimiento", "manteniemiento", "motoruedas", "modifica",
    "prioridad", "permisos", "gorrita", "alberto",
    "rodriguez", "perez", "raquel", "constanza", "sergio",
    # Additional single names/surnames from comprehensive review (need full name)
    "navarro", "ramos", "fabiani", "mateo", "cazalla", "ferradas",
    "sanchez", "castillo", "gonzalez", "delgado", "carlos", "javier",
    "david", "omar", "carmen", "cruz", "cristina", "adriana",
    # Technical words that look like single names
    "api", "config", "database", "dev", "test",
    # Single first names that require surname (78 total)
    "aaron", "alejandro", "andres", "angel", "anna", "antonio", "beatriz",
    "christian", "concepcion", "daniel", "diego", "dolores",
    "elena", "esteban", "federico", "fernando", "francisco", "gloria",
    "hugo", "irene", "isabel", "jesus", "joan", "jordi", "jorge", "jose",
    "josep", "juan", "julia", "lorena", "lourdes", "manuel", "maria",
    "marta", "mercedes", "miguel", "miriam", "montserrat", "naya",
    "oscar", "pablo", "patricia", "paula", "pedro", "pilar", "rafael",
    "ramon", "raul", "roberto", "rosa", "ruben", "salvador", "santiago",
    "sebastian", "silvia", "sofia", "sonia", "susana", "teresa", "tomas",
    "xavier", "yolanda",
    # Single surnames that require first name (41 total)
    "alba", "alonso", "alvarez", "cortes", "diaz", "dominguez",
    "fernandez", "flores", "garcia", "gomez", "gutierrez", "hernandez",
    "jimenez", "lazaro", "lopez", "luna", "martinez", "morales", "munoz",
    "oliver", "ortiz", "ramirez", "reyes", "rivera", "romero", "rubio",
    "ruiz", "torres",
}

# Compound first names (two first names, no surname) that should be pruned
PERSON_COMPOUND_FIRST_NAMES = {
    # Common Spanish compound first names that require surname
    # Examples: "juan carlos", "maria jose", "jose antonio"
    "alberto carlos", "alberto manuel", "alberto miguel", "alejandro esteban",
    "ana isabel", "ana maria", "ana pascual", "andres felipe", "andres montserrat",
    "angel andres", "angel bernardo", "anna maria", "antonio angel", "antonio felipe",
    "antonio javier", "antonio jesus", "antonio jose", "antonio manuel", "antonio miguel",
    "antonio rafael", "antonio vicente", "carlos alberto", "carlos andres", "carlos eduardo",
    "carlos enrique", "carlos marcos", "christian miguel", "christian tomas",
    "daniel alberto", "daniel alejandro", "daniel andres", "daniel vicente",
    "david antonio", "david manuel", "david marcos", "david miguel", "david vicente",
    "diego angel", "diego esteban", "diego fernando", "diego nicolas", "diego raul",
    "elena carmen", "eva maria", "federico guillermo", "fernando andres", "fernando miguel",
    "francisco borja", "francisco eduardo", "francisco javier", "francisco jose",
    "francisco juan", "francisco luis", "francisco manuel", "francisco miguel",
    "francisco pascual", "francisco ramon", "isabel maria", "javier antonio",
    "javier rafael", "javier sebastian", "jesus angel", "jesus enrique", "jesus ignacio",
    "jesus mateo", "jesus rafael", "joan carles", "joan francesc", "joan josep",
    "joan manuel", "jordi andreu", "jorge alberto", "jorge andres", "jorge francisco",
    "jorge juan", "jorge luis", "jorge vicente", "jose alberto", "jose angel",
    "jose antonio", "jose carlos", "jose daniel", "jose david", "jose emilio",
    "jose enrique", "jose francisco", "jose guillermo", "jose ignacio", "jose javier",
    "jose jesus", "jose joaquin", "jose juan", "jose luis", "jose manuel",
    "jose maria", "jose miguel", "jose pascual", "jose pedro", "jose ramon",
    "jose vicente", "jose victor", "josep alfonso", "josep andreu", "josep borja",
    "josep carles", "josep francesc", "josep maria", "juan andres", "juan angel",
    "juan antonio", "juan carlos", "juan daniel", "juan david", "juan diego",
    "juan enrique", "juan fernando", "juan francisco", "juan ignacio", "juan javier",
    "juan jose", "juan leon", "juan lucas", "juan luis", "juan manuel",
    "juan miguel", "juan pablo", "juan ramon", "juan salvador", "juan tomas",
    "juan vicente", "julia maria", "lorena pascual", "lourdes vicente",
    "luis alberto", "luis carlos", "luis eduardo", "luis fabian", "luis felipe",
    "luis ignacio", "luis javier", "luis jesus", "luis jose", "luis maria",
    "luis mateo", "luis miguel", "luis pascual", "luis ricardo", "luis salvador",
    "ma amparo", "ma carmen", "ma dolores", "ma eugenia", "ma francisca",
    "ma gloria", "ma isabel", "ma jesus", "ma jose", "ma luisa",
    "ma paz", "ma rocio", "manuel alejandro", "manuel angel", "manuel fernando",
    "manuel francisco", "manuel jesus", "manuel joaquin", "manuel jose",
    "manuel mateo", "manuel ricardo", "manuel sergio", "marcos enrique",
    "maria carmen", "maria cristina", "maria dolores", "maria isabel", "maria jesus",
    "maria jose", "maria juan", "maria julia", "maria laura", "maria luisa",
    "maria mateo", "maria mercedes", "maria pedro", "maria pilar", "maria rosa",
    "maria teresa", "maria trinidad", "maria valeria", "maria virginia",
    "miguel alberto", "miguel andres", "miguel angel", "miguel enrique", "miguel lucas",
    "miguel luis", "miguel pascual", "miguel sebastian", "miguel vicente",
    "oscar david", "oscar omar", "oscar roberto", "oscar tomas",
    "pablo jose", "pablo rodrigo", "pablo vicente", "pedro antonio", "pedro carlos",
    "pedro jesus", "pedro jose", "pedro pablo", "rafael david", "rafael esteban",
    "rafael maria", "rafael miguel", "rafael pascual", "rafael ramon",
    "raul alberto", "raul miguel", "roberto carlos", "roberto pascual",
    "rosa isabel", "rosa maria", "ruben dario", "salvador benito",
    "santiago agustin", "santiago francisco", "sebastian felipe", "sergio alvaro",
    "sergio eduardo", "sergio pascual", "sofia vicente", "sonia lourdes",
    # Additional rare compound patterns from final review (31 patterns)
    "ana jorge", "ana mateo", "ana miguel", "ana ramon", "andres andres",
    "anna mateo", "carlos bernardo", "concepcion sandra", "constanza marcos",
    "cristina maria", "cristina natalia", "diego irene", "diego lourdes",
    "elena tomas", "javier lorenzo", "jesus ernesto", "jorge arturo",
    "jorge ruben", "matias manuel", "mercedes agustin", "mercedes pilar",
    "miriam jose", "nacho lorenzo", "omar antonio", "oscar benito",
    "pedro begona", "pilar marta", "rosa david", "rosa esther",
    "santiago blanca", "xavier jorge",
    # Additional firstname+firstname patterns found in second review (16 patterns)
    "adriana karina", "alba sergio", "ana belen", "ana victoria",
    "andrea natalia", "carlos gabriel", "carmen victoria", "cristina alba",
    "francisco alfredo", "jorge alfredo", "jose gabriel", "jose julian",
    "jose mar", "maria belen", "maria mar", "maria victoria",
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
    "requestbody", "requesbody", "getter", "restcontroller", "controller",
    "jsonb", "json", "component", "resource",
    # Common technical nouns/verbs we see misclassified
    "configuration", "component", "modifying", "design", "designcity",
    "formdata", "firma", "contabilidad", "devops", "cypress",
    "schema", "entity_type", "object_id", "object_id2",
    "transaction", "transactional", "cacheable", "requestbody",
    "getter", "setter", "param", "value", "min",
    # Short acronyms/company codes often mis-tagged
    "aig", "withmockuser",
    # NPM packages / libraries
    "react-keycloak", "fontsource", "typescript-eslint", "material-ui",
    "some-rabbit", "belikesoftware", "esetresearch", "sinsinology", "summoningteam",
    # Java/Spring annotations
    "preauthorize", "noargsconstructor", "notempty", "generatedvalue",
    "requestheader", "requestparam", "activatedproperties",
    # Code/config identifiers
    "currentfield", "actionid", "lote_id", "prioridad_queue", "orden_en_campo",
    "ipmaquina", "secret-file", "scheduled", "scheduled.", "preauthorize.",
    # System/infrastructure
    "localhost", "tmp", "exception", "repository", "ews",
    "ciberseguridad", "ils.", "null", "app.get",
    # Email domains/services
    "gmail", "mail.ru", "gwc.global", "phhp.ufl.edu",
    # Spanish technical words
    "parte",  # "part" in Spanish - common technical term
    # Single first-name tokens we don't want as USER mappings
    "mario",
    # Project-specific partial names that are not users
    "ga_servicios_pre", "gitlab_gitlab-ee", "radio_particular",
    "html.namefor", "radio_empresa",
    # Mail server prefixes (not projects)
    "mailbr", "mailcn", "mailpl", "mailes", "mailfr", "mailuk",
    # Very short tokens/acronyms
    "getmapping", "mapping",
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

PROJECT_KEYWORDS = {
    "idrica", "globalomnium", "goaigua", "gohub", "go-hub", "go-aigua",
    "emaya", "emacsa", "sacmex", "emivasa", "emimet", "brabant",
    "apavital", "hotsprings", "dohawest", "qatar", "merida", "belforest",
    "aiguesdetort", "bw", "onaigua", "gaquality", "goaigua_data","aguasdevalencia",
    "eps", "sapal", "chino", "gwinnet", "pn5g", "taigua", "aljarafesa", "workorders", "toronto"
}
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

    # Technical package keywords (e.g., servlet/undertow/jboss components)
    TECH_PACKAGES = {"undertow", "servlet", "jboss", "threads", "extension", "jsp", "api", "core"}
    if any(tok in TECH_PACKAGES for tok in re.split(r"[._-]", lower)):
        return True

    # Truncated project names (like "glo...", "glob...", "global...")
    # These should be caught by detect_project_candidate instead
    if lower.endswith("...") or lower.endswith(".."):
        return True

    # IP address-like patterns (ip-xxx-xxx-xxx-xxx)
    if lower.startswith("ip-") and lower.count("-") >= 4:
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
    if uname.isupper() and len(uname) > 8:
        return True

    return False


def _should_prune_person_key(original: str) -> bool:
    """Heuristic pruning for PERSON keys that accidentally captured trailing text."""
    tokens = [t for t in original.split() if t]
    if not tokens:
        return True

    # Disallow single-token entries (require at least a name + surname)
    if len(tokens) == 1:
        lower = tokens[0].lower()
        # Allow known person-like tokens (first names/surnames) to be anonymized
        if lower in HISPANIC_NAME_TOKENS and lower not in COMMON_TECHNICAL_WORDS:
            return False
        # Otherwise, keep strict pruning for single tokens
        return True

    # Tokens ending with a dangling hyphen are usually truncated words
    if any(tok.endswith("-") for tok in tokens):
        return True

    # Overly long phrases are unlikely to be just a name
    # Allow up to 6 words for Spanish names with articles (e.g., "Maria de los Angeles Surname Surname")
    if len(tokens) > 6:
        return True

    # If there are extra tokens beyond first/last name, ensure they look like names
    if len(tokens) > 2:
        # Spanish articles that are valid in names (NOT "y"/"and" which connects separate people)
        VALID_NAME_ARTICLES = {'de', 'del', 'la', 'las', 'los'}

        for t in tokens[2:]:
            low = t.lower()

            # Skip Spanish articles - they're valid in compound names
            if low in VALID_NAME_ARTICLES:
                continue

            # Reject if it's clearly trailing noise
            if low in PERSON_TRAILING_NOISE:
                return True
            # Reject if it's a common technical word
            if low in COMMON_TECHNICAL_WORDS:
                return True
            # Note: We don't check HISPANIC_NAME_TOKENS here because that list is incomplete
            # If the regex matched a 3+ word name, we trust it's a valid full name

    # Two-token cases where the second token is clearly noise
    if len(tokens) == 2 and tokens[1].lower() in PERSON_TRAILING_NOISE:
        return True

    if len(tokens) == 2:
        full_name = " ".join(tokens).lower()

        # Allow anonymizing common compound first names (privacy > precision here)
        if full_name in PERSON_COMPOUND_FIRST_NAMES:
            return False

        # Two-token cases that look like dual first-names without surname
        NO_SURNAME_TOKENS = {"maria", "jose", "jesus", "juan", "ana", "ma", "m"}
        if tokens[1].lower() in NO_SURNAME_TOKENS and tokens[0].lower() in NO_SURNAME_TOKENS:
            return True
        if tokens[0].lower() in {"ma", "m"}:
            return True

    # Single-token or two-token cases where the token is clearly noise
    if len(tokens) <= 2 and tokens[-1].lower() in {
        "prioridad", "permisos", "medicion", "medidores", "macrosector",
        "muestra", "muestran", "checking", "including",
        "realiza", "solicitamos", "correcto", "falta", "haga", "cvb",
        "devol", "cobros", "perdon", "cuadrado", "entiendo", "cuadres",
        "comentario", "agradeceria", "ficheros", "procesado", "bon",
        "persona", "contacto", "visto", "corregido", "disculpas",
        "creado", "creados", "probado", "desbloqueo", "escribo",
        "responde", "transporte", "dentro", "habia", "había",
        "migracion", "migración", "migrados", "evaluados",
        "multipolygon", "afraid", "sorry", "asked", "gets", "was",
        "modbus", "tcp", "pues", "queda", "revisamos", "gestiono",
        "esto", "evidencio", "modificacion", "modificación", "hecha",
        "termina", "terminar", "llama", "llamar", "crea", "consulta",
        "contesta", "envie", "envío", "informo", "mostrar", "camaras",
        "activos", "mas",
    }:
        return True

    return False


def normalize_person_key(text: str) -> str:
    """
    Normalize person key to avoid duplicates from accents/tilde/ñ and trailing noise.

    Special handling for "del":
    - Remove "del" if it's trailing (e.g., "pablo del" -> "pablo")
    - Preserve "del" if followed by capitalized word (e.g., "Maria del Carmen" -> keep)
    - Also preserve "del" if it's part of common compound names like "del Mar", "del Carmen"
    """
    # Known compound name parts that follow "del" in Spanish names
    KNOWN_DEL_COMPOUNDS = {
        "mar", "carmen", "valle", "rio", "pla", "pilar", "rosario", "remedios",
        "rocio", "sol", "angeles", "socorro"
    }

    # Remove accents/diacritics
    normalized = unidecode(text)
    # Remove trailing noise tokens
    parts = [p for p in normalized.split() if p]

    # Remove trailing noise, with special handling for "del"
    while parts and parts[-1].lower() in PERSON_TRAILING_NOISE:
        last_word = parts[-1].lower()

        # Special case: "del" might be part of a compound Spanish name
        if last_word == "del" and len(parts) >= 2:
            # If "del" is in the middle (not last), check if it's part of compound name
            # e.g., "Maria del Carmen" - "del" is followed by "Carmen" (capitalized)
            # But here we're checking the last word, so if "del" is last, remove it
            # e.g., "pablo del" -> remove "del"
            parts.pop()
        else:
            parts.pop()

    # Additionally, check for "del" in the middle of the name
    # Preserve "del" if it's followed by a capitalized word (compound surname)
    # e.g., "maria del carmen" -> if original had "del Carmen", preserve structure
    result_parts = []
    i = 0
    while i < len(parts):
        current = parts[i]

        # If current word is "del" and not the last word
        if current.lower() == "del" and i < len(parts) - 1:
            next_word = parts[i + 1]
            next_word_lower = next_word.lower()

            # Preserve "del" if:
            # 1. Next word is capitalized (e.g., "del Valle"), OR
            # 2. Next word is a known compound name part (e.g., "del mar" -> "del Mar")
            if (next_word and next_word[0].isupper()) or next_word_lower in KNOWN_DEL_COMPOUNDS:
                result_parts.append(current)
                result_parts.append(next_word)
                i += 2
                continue
            else:
                # "del" followed by other lowercase word = remove "del"
                i += 1
                continue

        result_parts.append(current)
        i += 1

    return " ".join(result_parts) if result_parts else normalized


def detect_project_candidate(username: str) -> bool:
    """Heuristic: detect project/client/host strings that should be anonymized but not as USER."""
    if not isinstance(username, str):
        return False
    uname = username.strip().strip("._-").lower()
    if not uname:
        return False

    # Skip truncated names entirely - they're not useful for analysis
    # Examples: "glo...", "glob...", "global...", etc.
    if uname.endswith("...") or uname.endswith(".."):
        return False

    # Skip very short prefixes (≤5 chars) - too ambiguous to be useful
    # Examples: "glo", "glob", "globa"
    if len(uname) <= 5:
        return False

    # Skip mail server patterns (mailXX format)
    if uname.startswith("mail") and len(uname) <= 7:
        return False

    # Exact or substring match with known project keywords (must be substantial)
    if any(kw in uname for kw in PROJECT_KEYWORDS):
        return True

    # Infrastructure hints
    if any(hint in uname for hint in PROJECT_INFRA_HINTS):
        return True

    # Domain TLDs
    if RE_DOMAIN_TLD.search(uname):
        return True

    return False


def apply_regex_fallbacks(text: str, mapper: PersonMapper, stats: AnonymizerStats) -> str:
    """Apply regex-based anonymization for patterns Presidio might miss."""

    def _is_nameish(token: str) -> bool:
        lower = token.lower()
        return (
            lower in HISPANIC_NAME_TOKENS
            or token[:1].isupper()
            or token.isupper()
        )

    def _trim_name_tokens(parts):
        # Common Spanish words/phrases that should not be part of names
        NON_NAME_WORDS = {
            # Greetings
            'buenos', 'buenas', 'gracias', 'saludos', 'saludo', 'hola',
            # Common verbs (present/past participles often capitalized in sentences)
            'nos', 'comunicamos', 'aviso', 'avisa', 'informo', 'informa',
            'solicito', 'solicita', 'confirmo', 'confirma', 'comento', 'comenta',
            'esta', 'está', 'estan', 'están', 'estaba', 'estaban',
            'escalada', 'escalado', 'escaladas', 'escalados',
            'copio', 'transportamos', 'asignamos', 'debido',
            # Adverbs/temporal words
            'aun', 'aún', 'todavia', 'todavía', 'pendiente', 'abordar',
            'tardes', 'dias', 'días', 'noches', 'mañana', 'tarde', 'noche',
            # Adjectives/descriptive words
            'mejora', 'estupendo', 'excelente', 'perfecto', 'genial', 'urgente', 'urge',
            'importante', 'critico', 'crítico',
            # Technical/project words that get capitalized
            'sga', 'software', 'amparo', 'fichero', 'centro', 'direccion', 'dirección',
            # Pronouns/articles/prepositions
            'con', 'para', 'por', 'sin', 'sobre', 'entre', 'desde', 'hasta',
            'que', 'cual', 'quien', 'donde', 'cuando', 'como',
            # Other common words
            'muy', 'mas', 'menos', 'todo', 'todos', 'toda', 'todas',
        }

        # Remove trailing obvious noise words
        while len(parts) > 2 and parts[-1].lower() in PERSON_TRAILING_NOISE:
            parts.pop()
        # Remove trailing non-name words
        while len(parts) > 2 and parts[-1].lower() in NON_NAME_WORDS:
            parts.pop()
        # Remove trailing tokens that don't look like surnames/names
        while len(parts) > 2 and not _is_nameish(parts[-1]):
            parts.pop()
        # Final pass: remove any remaining non-name words from the end
        while len(parts) > 2 and parts[-1].lower() in NON_NAME_WORDS:
            parts.pop()

        # If any trailing noise/non-name remains in the tail, drop everything after it
        if len(parts) > 2:
            cutoff = None
            for i in range(len(parts) - 1, -1, -1):
                token = parts[i]
                low = token.lower()
                if low in PERSON_TRAILING_NOISE or low in NON_NAME_WORDS or low in COMMON_TECHNICAL_WORDS or not _is_nameish(token):
                    cutoff = i - 1
                    break
            if cutoff is not None and cutoff + 1 < len(parts):
                parts = parts[: max(cutoff + 1, 0)]

        # Also filter out NON_NAME_WORDS from middle positions (keep only first 2 + valid surname tokens)
        if len(parts) > 2:
            # Keep first 2 tokens (first name + first surname), filter the rest
            first_two = parts[:2]
            rest = [p for p in parts[2:] if p.lower() not in NON_NAME_WORDS]
            parts = first_two + rest

        return parts

    # ===== PRIORITY 1: Critical PII (DNI, NIE, Phones, Email Local-Parts) =====

    # Spanish DNI (8 digits + letter)
    def replace_dni(m):
        dni = m.group(0)
        stats.record("DNI")
        return mapper.get_token(dni, "DNI")
    text = RE_DNI.sub(replace_dni, text)

    # Spanish NIE (X/Y/Z + 7 digits + letter)
    def replace_nie(m):
        nie = m.group(0)
        stats.record("NIE")
        return mapper.get_token(nie, "NIE")
    text = RE_NIE.sub(replace_nie, text)

    # Spanish phone numbers
    def replace_phone(m):
        phone = m.group(0)
        stats.record("PHONE")
        return mapper.get_token(phone, "PHONE")
    text = RE_PHONE_ES.sub(replace_phone, text)

    # OT / order codes (prevent them from being treated as phone numbers)
    def replace_order(m):
        code = m.group(0)
        stats.record("ORDER_CODE")
        return mapper.get_token(code, "ORDER")
    text = RE_ORDER_CODE.sub(replace_order, text)

    # Email local-parts with names (firstname.lastname@... or similar patterns)
    # MUST come before general email anonymization
    def replace_email_localpart(m):
        """Anonymize email local-part containing names like firstname.lastname@"""
        first_part = m.group(1)
        second_part = m.group(2)
        # Check if parts look like names (not technical terms)
        if (first_part.lower() not in COMMON_TECHNICAL_WORDS and
            second_part.lower() not in COMMON_TECHNICAL_WORDS):
            stats.record("EMAIL_LOCALPART_NAME")
            localpart_token = mapper.get_token(f"{first_part}.{second_part}", "EMAIL_USER")
            return f"{localpart_token}@"
        return m.group(0)
    text = RE_EMAIL_LOCALPART.sub(replace_email_localpart, text)

    # Emails with already-anonymized PROJECT domains (e.g., user@PROJECT_12345)
    def replace_email_with_project(m):
        """Anonymize local-part when domain is already a PROJECT token"""
        localpart = m.group(1)
        project_domain = m.group(2)
        stats.record("EMAIL_WITH_PROJECT")
        localpart_token = mapper.get_token(localpart, "EMAIL_USER")
        return f"{localpart_token}@{project_domain}"
    text = RE_EMAIL_WITH_PROJECT.sub(replace_email_with_project, text)

    # ===== PRIORITY 2: Names =====

    def _get_firstname_prefix(token: str) -> Optional[str]:
        if not isinstance(token, str):
            return None
        upper = token.upper()
        for fname in FIRST_NAMES_UPPER:
            if upper.startswith(fname) and len(upper) - len(fname) >= 3:
                return fname
        return None

    # Uppercase fused names with trailing surname (e.g., "SERGIOGALERA RODRIGUEZ")
    def replace_fused_with_surname(m):
        fused = m.group(1)
        surname = m.group(2)
        prefix = _get_firstname_prefix(fused)
        if not prefix:
            return m.group(0)

        remainder = fused[len(prefix):]
        if remainder.lower() in COMMON_TECHNICAL_WORDS:
            return m.group(0)

        stats.record("HISPANIC_FUSED_FULL_REGEX")
        return mapper.get_token(f"{fused} {surname}", "PERSON")
    text = RE_FUSED_WITH_SURNAME.sub(replace_fused_with_surname, text)

    # Uppercase fused single token (e.g., "SERGIOGALERA")
    def replace_fused_single(m):
        fused = m.group(0)
        prefix = _get_firstname_prefix(fused)
        if not prefix:
            return fused

        remainder = fused[len(prefix):]
        if remainder.lower() in COMMON_TECHNICAL_WORDS:
            return fused

        stats.record("HISPANIC_FUSED_SINGLE_REGEX")
        return mapper.get_token(fused, "PERSON")
    text = RE_UPPERCASE_FUSED.sub(replace_fused_single, text)

    # Uppercase fused + surname with trailing lowercase noise (e.g., "SERGIOGALERA RODRIGUEZlog")
    def replace_fused_with_surname_trailing(m):
        fused = m.group(1)
        surname = m.group(2)
        prefix = _get_firstname_prefix(fused)
        if not prefix:
            return m.group(0)

        remainder = fused[len(prefix):]
        if remainder.lower() in COMMON_TECHNICAL_WORDS:
            return m.group(0)

        stats.record("HISPANIC_FUSED_FULL_REGEX")
        return mapper.get_token(f"{fused} {surname}", "PERSON")
    text = RE_FUSED_WITH_SURNAME_TRAILING.sub(replace_fused_with_surname_trailing, text)

    # Mixed-case fused single token (e.g., "Sergiogalera")
    def replace_fused_single_mixed(m):
        fused = m.group(0)
        prefix = _get_firstname_prefix(fused)
        if not prefix:
            return fused

        remainder = fused[len(prefix):]
        if len(remainder) < 3 or remainder.lower() in COMMON_TECHNICAL_WORDS:
            return fused

        stats.record("HISPANIC_FUSED_SINGLE_MIXED_REGEX")
        return mapper.get_token(fused, "PERSON")
    text = RE_FUSED_MIXED.sub(replace_fused_single_mixed, text)

    # Multi-word Hispanic/Spanish names (first name + up to 3 surnames)
    def replace_spanish_full_name(m):
        full_name = m.group(0)
        parts = [p for p in re.split(r"\s+", full_name) if p]
        parts = _trim_name_tokens(parts)

        if len(parts) < 2:
            return full_name

        cleaned = " ".join(parts)

        # Avoid anonymizing if any part is a technical/common word
        # BUT allow it if the word is:
        # 1. Also a valid first name (e.g., "Julio" is both a month and a name)
        # 2. A valid Spanish article in names (de, del, la, las, los)
        VALID_ARTICLES = {'de', 'del', 'la', 'las', 'los'}
        for p in parts:
            lower = p.lower()
            # Skip if it's a valid article or first name
            if lower in VALID_ARTICLES or lower in {n.lower() for n in SPANISH_FIRST_NAMES}:
                continue
            # Reject if it's a technical word
            if lower in COMMON_TECHNICAL_WORDS:
                return full_name

        stats.record("HISPANIC_FULL_NAME_REGEX")
        return mapper.get_token(cleaned, "PERSON")
    text = RE_SPANISH_FULL_NAME.sub(replace_spanish_full_name, text)

    # Hispanic/Spanish single name tokens (fallback for weak es_core_news_lg)
    def replace_hispanic_name(m):
        name = m.group(0)
        # Skip if it's a known company/product name
        if name.lower() in COMMON_TECHNICAL_WORDS:
            return name
        stats.record("HISPANIC_NAME_REGEX")
        return mapper.get_token(name, "PERSON")
    text = RE_HISPANIC_NAME.sub(replace_hispanic_name, text)

    # Cleanup: names that remain right before an anonymized token (e.g., "ALEJANDRA PERSON_0127")
    def drop_name_before_token(m):
        name_chunk = m.group(1)
        parts = name_chunk.split()
        first_token = parts[0].lower()

        if first_token in {"customer", "copy"}:
            # Preserve the marker but drop the leaked name
            if len(parts) > 1:
                return parts[0] + " " + m.group(2)
            return m.group(0)

        stats.record("NAME_BEFORE_TOKEN")
        return m.group(2)
    text = RE_NAME_BEFORE_TOKEN.sub(drop_name_before_token, text)

    # Jira mentions: [~username]
    def replace_jira_mention(m):
        username = m.group(1)

        if detect_project_candidate(username):
            stats.record("PROJECT")
            return mapper.get_token(username, "PROJECT")

        if should_skip_username_candidate(username):
            return m.group(0)

        stats.record("JIRA_MENTION")
        return mapper.get_token(username, "USER")
    text = RE_JIRA_MENTION.sub(replace_jira_mention, text)

    # URL usernames: https://jira.com/~username (extract username first)
    def replace_url_username(m):
        username = m.group(1)

        if detect_project_candidate(username):
            stats.record("PROJECT")
            return mapper.get_token(username, "PROJECT")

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

        if detect_project_candidate(raw_username):
            stats.record("PROJECT")
            return "@" + mapper.get_token(raw_username, "PROJECT")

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

    # Author-name style bare usernames (no markers) e.g., "jdeluque"
    stripped = text.strip()
    if RE_BARE_USERNAME.fullmatch(stripped):
        lower = stripped.lower()
        if detect_project_candidate(stripped):
            return text
        if should_skip_username_candidate(stripped) and not lower.startswith("jirauser"):
            return text
        stats.record("BARE_USERNAME")
        return mapper.get_token(stripped, "USER")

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
    PHONE_PATTERN = re.compile(r"(?<![\d-])(?:\+34\s?)?[6789]\d{8}\b")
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
