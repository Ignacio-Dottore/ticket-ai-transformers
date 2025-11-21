from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Static helpers / defaults extracted from the notebook
# ----------------------------------------------------------------------

NOTEBOOK_COLUMN_ORDER = [
    "id", "key", "applications", "classification", "epic_link", "group",
    "escalated_incident", "resolved", "created", "acceptance_criteria",
    "updated", "description", "summary", "devices", "organizations",
    "due_date", "epic_name", "resolution_id", "resolution_name",
    "customer_id", "customer_value", "product_id", "product_value",
    "escalate_to_id", "escalate_to_key", "escalate_to_name", "proyecto_id",
    "proyecto_key", "requested_by_key", "requested_by_name", "assignee_key",
    "assignee_name", "creator_key", "creator_name", "issue_type_id",
    "issue_type_name", "issue_type_description", "project_id", "project_key",
    "project_name", "status_id", "status_name", "internal_external_id",
    "internal_external_value", "impact_id", "impact_value",
    "development_request_id", "development_request_value",
    "project_systems_id", "project_systems_value", "progress_progress",
    "progress_total", "progress_percent", "parent_summary", "priority_name",
    "priority_id", "status_name_clean", "labels_list", "labels",
    "is_resolved", "customer_missing", "group_missing", "project_missing",
    "components_id", "components_name", "components_description",
    "fix_version_id", "fix_version_name", "fix_version_description",
    "resolved_missing_updated_present", "work_ratio",
]

DROP_COLUMNS = [
    "expand", "self", "Satisfacción", "Escalado SYM", "Sprint",
    "Fecha de fin prevista", "Aprobaciones", "Team", "Remaining Estimate",
    "Σ Original Estimate", "Σ Remaining Estimate", "Σ Progress", "Σ Time Spent",
    "Original Estimate", "Tiempo primera respuesta", "Aprobador", "Reporter",
    "ValorProyecto", "Revisión", "Sub-Tasks", "Watchers",
    "Fecha de la satisfacción", "Pending reason", "Tiempo hasta resolución",
    "Puesto de trabajo", "Impact", "Usuario del Dispositivo", "Change type",
    "Usuarios a notificar", "Change risk", "Change reason",
    "Change start date", "Participantes de la solicitud",
    "Incidentes graves enlazados", "Tipo de solicitudes portal",
    "Change completion date", "Tipo de solicitud del cliente", "Proyectos IT",
    "Urgency", "Delega en", "Product categorization", "Delegado",
    "Operational categorization", "Source", "Last Viewed", "Aprobación App",
    "Aplicaciones_text", "Delegado_text", "Delega en_text",
    "Delegación aprobado", "URL link", "Usuario del Dispositivo_text",
    "Proyecto Aplicación", "Dispositivos_text", "Cerrar Incidencia Aprobacion",
    "Type of Support", "Program Increment", "First response WO",
    "Resolution time  WT", "FR WT", "Risk consequence", "Baseline start date",
    "ValorTareaMadre", "First Response WO", "Baseline end date", "ChangedEpic",
    "First Response EMPROACSA", "ChangedTarea", "Task progress",
    "First response Wt", "ValorAnteriorTareaMadreEpica", "Task mode",
    "ValorAnteriorProyecto", "Resolution time EMPROACSA",
    "ProyectoAnteriorEnviarBC", "TareaMadreEnviarBc", "ValorEpicaTarea",
    "Time to first response", "Time to resolution", "First Response WT",
    "Risk probability", "Incidencias Esval", "Escalate SYM-GO",
    "Resolución SYM-GO", "Tareas Madre", "First Response",
    "Resolution Time", "Votes", "Sistema KO - Esval", "SLA Bajas",
    "Pedir información a", "CiberIncidente",
    "Clase-Tipo de CiberIncidente", "Flagged", "Show in dashboard",
    "Parent Link", "Target start", "Target end", "Original story points",
    "Desarrollo", "Tareas Madres", "Change managers",
    "Tiempo hasta primera respuesta", "Servidores", "issueFunction", "CAB",
    "Linked Issues", "Environment", "Investigation reason", "Facturación",
    "Root cause", "Workaround", "Time to close after resolution",
    "Time to approve normal change", "Puntos de Historia", "Estado de épica",
    "Color de épica", "Escalar a producto", "Aprobadores", "Consultados",
    "Informed", "Áreas de conocimiento", "Analista funcional", "Accountable",
    "Notas de versión WO", "Plan de contingencia", "Tipo de despliegue",
    "Tipo", "Solicitud Averia", "Criticidad", "Servicio de Ciberseguridad",
    "Falso positivo", "Work Ratio", "affects_version",
]

RENAME_MAP = {
    "Fix Version/s": "fix_version",
    "Affects Version/s": "affects_version",
    "Component/s": "components",
    "Organizaciones": "organisations",
    "Organización": "organizaciones",
    "Aplicaciones": "applications",
    "Clasificación": "classification",
    "Enlace de épica": "epic_link",
    "Grupo": "group",
    "Incidencia Escalada": "escalated_incident",
    "Work Ratio": "work_ratio",
    "Start date": "start_date",
    "End date": "end_date",
    "Progress": "progress",
    "Fecha de inicio": "fecha_de_inicio",
    "Labels": "labels",
    "Project/Systems": "project_systems",
    "Time Spent": "time_spend",
    "Fecha de cierre": "fecha_de_cierre",
    "Resolved": "resolved",
    "Usuario del Dispositivo": "device_user",
    "Created": "created",
    "Criterios de aceptación": "acceptance_criteria",
    "Updated": "updated",
    "Description": "description",
    "Summary": "summary",
    "Dispositivos": "devices",
    "Due Date": "due_date",
    "Nombre de épica": "epic_name",
    "Nombre Proyecto": "nombre_proyecto",
    "Clave de Proyecto": "clave_proyecto",
    "Resolution": "resolution",
    "Priority": "priority",
    "Customer": "customer",
    "Product": "product",
    "Escalar a_key": "escalate_to_key",
    "Escalar a": "escalate_to",
    "Proyecto": "proyecto",
    "Solicitada por": "requested_by",
    "Assignee": "assignee",
    "Creator": "creator",
    "Issue Type": "issue_type",
    "Project": "project",
    "Status": "status",
    "Internal/external": "internal_external",
    "Impacto": "impact",
    "Solicitud Desarrollo": "development_request",
    "parent": "parent",
}

DICT_COLUMNS = [
    "resolution", "priority", "customer", "product", "escalate_to",
    "proyecto", "requested_by", "assignee", "creator", "issue_type",
    "project", "status", "internal_external", "impact",
    "development_request", "project_systems", "progress",
]

DICT_KEYS = {
    "resolution": ("id", "name"),
    "priority": ("id", "name"),
    "customer": ("id", "value"),
    "product": ("id", "value"),
    "escalate_to": ("id", "key", "name"),
    "proyecto": ("id", "key", "name"),
    "requested_by": ("key", "name"),
    "assignee": ("key", "name"),
    "creator": ("key", "name"),
    "issue_type": ("id", "name", "description"),
    "project": ("id", "key", "name"),
    "status": ("id", "name"),
    "internal_external": ("id", "value"),
    "impact": ("id", "value"),
    "development_request": ("id", "value"),
    "project_systems": ("id", "value"),
    "progress": ("progress", "total", "percent"),
}

DATE_COLS = ["fecha_de_inicio", "start_date", "end_date", "fecha_de_cierre", "due_date"]
TIMESTAMP_COLS = ["created", "updated", "resolved"]
RESOLVED_FILL_ORDER = ["resolved", "end_date", "fecha_de_cierre"]

TEXT_NORMALIZE_COLS = [
    "description", "summary", "resolution_name", "issue_type_name",
    "issue_type_description", "development_request_value",
    "project_systems_value", "parent_summary", "components_name",
    "components_description", "fix_version_name", "fix_version_description",
]

PRIORITY_NAME_MAP: Dict[str, str] = {
    "Highest": "highest",
    "High": "high",
    "Medium": "medium",
    "Low": "low",
    "Lowest": "lowest",
    "Blocker": "highest",
    "Bloqueante": "highest",
    "Crítico": "highest",
    "Muy Alto": "highest",
    "Muy Alta": "highest",
    "Alto": "high",
    "Medio": "medium",
    "Minor": "low",
    "Bajo": "low",
    "Baja": "low",
    "No Priority": "no priority",
}
PRIORITY_ID_MAP: Dict[str, int] = {
    "-1": -1,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "10000": 1,
    "10103": 1,
    "10104": 1,
    "10200": 1,
    "10203": 1,
    "10001": 4,
    "10102": 2,
    "10101": 3,
    "10100": 4,
    "10201": 4,
  }
STATUS_STAGE_MAP: Dict[str, str] = {
    "done": "done",
    "closed": "done",
    "resolved": "done",
    "validacion final": "done",
    "validada": "done",
    "analysis completed": "done",
    "ready to go live": "done",
    "subido a pro": "done",
    "pending version dev": "done",
    "pending version pre": "done",
    "subido a pre": "done",
    "subido a dev": "done",
    "ready for release": "done",
    "unable to reproduce": "done",
    "ux validation": "done",
    "acceptance test": "done",
    "en pruebas": "done",
    "to do": "to do",
    "backlog": "to do",
    "open": "to do",
    "abierta": "to do",
    "selected for development": "to do",
    "ready for develop": "to do",
    "refinement": "to do",
    "analysis": "to do",
    "in analysis": "to do",
    "en análisis": "to do",
    "subido a dev": "to do",
    "in progress": "in progress",
    "ready for qa": "in progress",
    "ready for release": "in progress",
    "escalado a otros departamentos": "in progress",
    "validación del desarrollo": "in progress",
    "code review": "in progress",
    "pendiente de aprobación": "in progress",
    "pendiente de aprobación nivel 1": "in progress",
    "pendiente de validación": "in progress",
    "implantación": "in progress",
    "waiting for reporter clarifications": "in progress",
    "awaiting implementation": "in progress",
    "ready for ux": "in progress",
    "pending version": "in progress",
    "mandar respuesta": "in progress",
    "in review": "in progress",
    "blocked": "on hold",
    "pendiente de información": "on hold",
    "waiting for the client": "on hold",
    "customer pending": "on hold",
    "priorization pending": "on hold",
    "esperando otros desarrollos": "on hold",
    "pending of external": "on hold",
    "pendiente de aprobación opcional": "on hold",
    "scaling": "on hold",
    "pending customer validation": "on hold",
    "test (qa)": "testing",
    "test dev": "testing",
    "test qa": "testing",
    "cancelled": "cancelled",
    "canceled": "cancelled",
    "declined": "cancelled",
    "rechazada": "cancelled",
    "returned": "cancelled",
}

IMPACT_VALUE_MAP = {
    "Crítico": "highest",
    "Muy alto": "highest",
    "Alto": "high",
    "Medio": "medium",
    "Bajo": "low",
    "No Impact": "no impact",
}
IMPACT_ID_MAP = {-1: -1, 11300: 11300, 11301: 11301, 11302: 11302, 11407: 11407, 11408: 11407}

LIST_DICT_COLUMNS = ["components", "fix_version"]
LIST_DICT_DEFAULTS = {
    "components": {"id": "-1", "name": "no component", "description": "no description"},
    "fix_version": {"id": "-1", "name": "no version", "description": "no description"},
}
LISTLIKE_COLUMNS = ["applications", "devices"]
LISTLIKE_DEFAULTS = {"applications": "no applications", "devices": "no devices"}


# ----------------------------------------------------------------------
# Config + helpers
# ----------------------------------------------------------------------

@dataclass
class DataCleaningConfig:
    raw_tickets_path: Path
    output_clean_path: Path
    drop_columns: List[str] = None
    rename_map: Dict[str, str] = None

    def __post_init__(self):
        self.drop_columns = self.drop_columns or DROP_COLUMNS
        self.rename_map = self.rename_map or RENAME_MAP


def _literal_eval_safe(val):
    if pd.isna(val):
        return {}
    if isinstance(val, (dict, list)):
        return val
    try:
        return ast.literal_eval(str(val))
    except (SyntaxError, ValueError):
        return {}


def expand_literal_dict_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in DICT_COLUMNS:
        if col not in out.columns:
            continue
        parsed = out[col].apply(_literal_eval_safe)
        for key in DICT_KEYS[col]:
            field = f"{col}_{key}"
            out[field] = parsed.apply(lambda value: value.get(key))
        out = out.drop(columns=col)
    return out


def extract_parent_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "parent" not in df.columns:
        return df
    parsed = df["parent"].apply(_literal_eval_safe)
    df["parent_summary"] = parsed.apply(lambda d: d.get("fields", {}).get("summary"))
    return df.drop(columns="parent")


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    text_defaults = {
        "resolution_name": "no resolution",
        "priority_name": "no priority",
        "customer_value": "no customer",
        "product_value": "no product",
        "escalate_to_name": "not escalated",
        "proyecto_name": "no proyecto",
        "requested_by_name": "no requester",
        "assignee_name": "unassigned",
        "creator_name": "no creator",
        "issue_type_name": "no issue type",
        "issue_type_description": "no description",
        "project_name": "no project",
        "status_name": "no status",
        "internal_external_value": "no value",
        "development_request_value": "no development request",
        "impact_value": "no impact",
        "project_systems_value": "no project or system",
        "parent_summary": "no summary",
        "parent_priority": "no priority",
    }
    key_defaults = {
        "escalate_to_key": "not_escalated",
        "proyecto_key": "no_proyecto",
        "requested_by_key": "no_requester",
        "assignee_key": "unassigned",
        "creator_key": "no_creator",
        "project_key": "no_project",
    }

    for col, default in text_defaults.items():
        if col in df.columns:
            df[col] = (
                df[col]
                .fillna(default)
                .astype(str)
                .str.strip()
                .replace("", default)
            )

    numeric_cols = [
        "resolution_id", "priority_id", "customer_id", "product_id",
        "organisations_id", "escalate_to_id", "proyecto_id", "issue_type_id",
        "project_id", "status_id", "internal_external_id", "impact_id",
        "project_systems_id", "development_request_id",
        "progress_progress", "progress_total", "progress_percent",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Notebook-style numeric defaults
    fill_minus_one = [
        "resolution_id", "priority_id", "customer_id", "product_id",
        "organisations_id", "escalate_to_id", "proyecto_id", "issue_type_id",
        "project_id", "status_id", "internal_external_id", "impact_id",
        "project_systems_id", "development_request_id",
        "components_id", "fix_version_id",
    ]
    for col in fill_minus_one:
        if col in df.columns:
            df[col] = df[col].fillna(-1).astype("Int64")

    fill_zero = ["progress_progress", "progress_total", "progress_percent"]
    for col in fill_zero:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype("Int64")

    for col, default in key_defaults.items():
        if col in df.columns:
            df[col] = df[col].fillna(default).astype(str)
    return df


def normalize_text_series(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.lower()
        .str.strip()
    )


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "organisations" in df.columns:
        def extract_org(value):
            parsed = _literal_eval_safe(value)
            if isinstance(parsed, list) and parsed:
                parsed = parsed[0]
            if isinstance(parsed, dict):
                return parsed.get("name")
            return None

        df["organisations"] = df["organisations"].apply(extract_org)

    if {"organisations", "organizaciones"}.issubset(df.columns):
        mask_missing = df["organizaciones"].isna() & df["organisations"].notna()
        df.loc[mask_missing, "organizaciones"] = df.loc[mask_missing, "organisations"]
        mask_atos = df["organisations"].str.contains("Atos", case=False, na=False)
        df.loc[mask_atos, "organizaciones"] = df.loc[mask_atos, "organisations"]
        df = df.drop(columns=["organisations"])
        df = df.rename(columns={"organizaciones": "organizations"})

    if {"nombre_proyecto", "project_name"}.issubset(df.columns):
        mask_missing = df["project_name"].isna() & df["nombre_proyecto"].notna()
        df.loc[mask_missing, "project_name"] = df.loc[mask_missing, "nombre_proyecto"]
        mask_override = df["project_name"].eq("Crear Proyectos Global Omnium") & df["nombre_proyecto"].notna()
        df.loc[mask_override, "project_name"] = df.loc[mask_override, "nombre_proyecto"]
        df = df.drop(columns=["nombre_proyecto", "proyecto_name"], errors="ignore")

    if {"clave_proyecto", "project_key"}.issubset(df.columns):
        mask_missing = df["project_key"].isna() & df["clave_proyecto"].notna()
        df.loc[mask_missing, "project_key"] = df.loc[mask_missing, "clave_proyecto"]
        mask_override = df["project_key"].eq("CPGO") & df["clave_proyecto"].notna()
        df.loc[mask_override, "project_key"] = df.loc[mask_override, "clave_proyecto"]
        df = df.drop(columns=["clave_proyecto"])

    return df


def expand_list_dicts(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in LIST_DICT_COLUMNS:
        if col not in out.columns:
            continue
        defaults = LIST_DICT_DEFAULTS[col]
        parsed = out[col].apply(
            lambda x: _literal_eval_safe(x) if isinstance(_literal_eval_safe(x), list) else []
        )
        parsed = parsed.apply(lambda lst: lst if lst else [defaults])
        for key in defaults.keys():
            out[f"{col}_{key}"] = parsed.apply(
                lambda lst: "; ".join(str(item.get(key, defaults[key])) for item in lst)
            )
    return out.drop(columns=LIST_DICT_COLUMNS, errors="ignore")


def clean_listlike_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in LISTLIKE_COLUMNS:
        if col not in out.columns:
            continue
        default = LISTLIKE_DEFAULTS[col]
        out[col] = (
            out[col]
            .fillna("[]")
            .apply(
                lambda x: "; ".join(ast.literal_eval(x))
                if isinstance(_literal_eval_safe(x), list) and _literal_eval_safe(x)
                else default
            )
            )
    if "labels" in out.columns:
        parsed = (
            out["labels"]
            .fillna("[]")
            .apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])
        )
        parsed = parsed.apply(lambda lst: lst if lst else ["no_label"])
        out["labels_list"] = parsed
        out["labels"] = parsed.apply(lambda lst: "; ".join(lst))
    return out


def normalize_priorities(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "priority_name" in df.columns:
        name_std = (
            df["priority_name"]
            .astype(str)
            .str.strip()
            .map(PRIORITY_NAME_MAP)
            .fillna(df["priority_name"])
        )
        df["priority_name"] = name_std
    if "priority_id" in df.columns:
        id_std = (
            df["priority_id"]
            .astype(str)
            .str.strip()
            .map(PRIORITY_ID_MAP)
        )
        # fall back to numeric coercion when mapping misses
        fallback = pd.to_numeric(df["priority_id"], errors="coerce")
        df["priority_id"] = id_std.fillna(fallback).astype("Int64")
    return df


def normalize_status_impact(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    def normalize_status_text(val):
        if pd.isna(val):
            return val
        s = str(val).strip().lower()
        return (
            s.replace("á", "a")
             .replace("é", "e")
             .replace("í", "i")
             .replace("ó", "o")
             .replace("ú", "u")
        )

    if "status_name" in df.columns:
        df["status_name_clean"] = df["status_name"].apply(normalize_status_text)
        normalized_map = {normalize_status_text(k): v for k, v in STATUS_STAGE_MAP.items()}
        df["status_name"] = df["status_name_clean"].map(normalized_map)
        df["status_name"] = df["status_name"].fillna(df["status_name_clean"])  # keep original when unmapped

    if "impact_value" in df.columns:
        df["impact_value"] = df["impact_value"].map(IMPACT_VALUE_MAP)
    if "impact_id" in df.columns:
        df["impact_id"] = df["impact_id"].map(IMPACT_ID_MAP).astype("Int64")
    return df



def fill_invariants(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_resolved"] = df["resolution_id"].notna() if "resolution_id" in df.columns else False
    df["customer_missing"] = df["customer_id"].isna() if "customer_id" in df.columns else False
    df["group_missing"] = df["group"].isna() if "group" in df.columns else False
    fill_defaults = {
        "group": "no group",
        "acceptance_criteria": "no criteria",
        "nombre_proyecto": "no criteria",
        "epic_link": "no epic link",
        "epic_name": "no epic name",
        "project_systems_value": "no project or system",
        "description": "Sin descripcion adicional.",
    }
    for col, default in fill_defaults.items():
        if col in df.columns:
            df[col] = df[col].fillna(default)

    if "escalated_incident" in df.columns:
        df["escalated_incident"] = (
            df["escalated_incident"]
            .replace({"O365S-209": "escalated", "Escalada": "escalated"})
            .fillna("not escalated")
        )
    if "project_key" in df.columns:
        df["project_missing"] = df["project_key"].isna().astype(int)
    return df


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for ts_col in TIMESTAMP_COLS:
        if ts_col in df.columns:
            df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
    for date_col in DATE_COLS:
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce").dt.tz_localize("UTC")
    if set(RESOLVED_FILL_ORDER).issubset(df.columns):
        fill_series = df[RESOLVED_FILL_ORDER].bfill(axis=1)["resolved"]
        df.loc[df["resolved"].isna(), "resolved"] = fill_series
        df["resolved_missing_updated_present"] = df["resolved"].isna() & df["updated"].notna()

    drop_cols = ["end_date", "fecha_de_cierre", "start_date", "fecha_de_inicio", "time_spend"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df


def compute_progress(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols = ["progress_progress", "progress_total"]
    if all(col in df.columns for col in cols):
        ratio = df["progress_progress"] / df["progress_total"]
        df["work_ratio"] = (
            ratio.mul(100)
            .clip(upper=100)
            .where(df["progress_total"].gt(0))
        )
    if "progress_percent" in df.columns:
        df["progress_percent"] = df["progress_percent"].replace({-1: 0})
    return df


def normalize_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in TEXT_NORMALIZE_COLS:
        if col in df.columns:
            df[col] = normalize_text_series(df[col])
    return df


def load_tickets(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def save_tickets(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def run(config: DataCleaningConfig) -> pd.DataFrame:
    df = load_tickets(config.raw_tickets_path)
    df = df.drop(columns=[c for c in config.drop_columns if c in df.columns])
    df = df.rename(columns=config.rename_map)

    df = expand_literal_dict_columns(df)
    df = extract_parent_summary(df)
    df = clean_columns(df)
    df = normalize_columns(df)
    df = expand_list_dicts(df)
    df = clean_listlike_columns(df)
    df = normalize_priorities(df)
    df = normalize_status_impact(df)
    df = fill_invariants(df)
    df = parse_dates(df)
    df = compute_progress(df)
    df = normalize_text_columns(df)

    df = df[[c for c in NOTEBOOK_COLUMN_ORDER if c in df.columns]]

    save_tickets(df, config.output_clean_path)
    return df
