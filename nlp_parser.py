from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from intent_model import MIN_CONFIDENCE


CLAUSE_TRAINING_SAMPLES: list[tuple[str, str]] = [
    ("soy cynthia moreno", "manager_name"),
    ("el hiring manager es miguel silva", "manager_name"),
    ("gerente de contratacion fermin moctezuma", "manager_name"),
    ("ya tengo aprobacion del hrbp y del second level manager", "approval_confirmed"),
    ("no tengo aprobacion del hrbp todavia", "approval_confirmed"),
    ("es un puesto nuevo", "request_type"),
    ("quiero duplicar un puesto existente", "request_type"),
    ("la referencia es gpid 7781 revenue analyst", "reference_position"),
    ("duplicar posicion gpid 5520", "reference_position"),
    ("necesito 2 vacantes", "vacancies"),
    ("son 3 posiciones", "vacancies"),
    ("la ubicacion es habitat mex", "work_location"),
    ("trabajara en monterrey", "work_location"),
    ("el centro de costos es cc mex 0005000671", "cost_center"),
    ("cost center cc 10002", "cost_center"),
    ("el titulo del puesto es revenue analyst", "job_title"),
    ("la vacante se publicara como senior developer", "job_title"),
    ("no aplica reubicacion", "relocation_approved"),
    ("si acepta reubicacion", "relocation_approved"),
    ("publicala interna y externa", "posting_scope"),
    ("solo interna", "posting_scope"),
    ("necesita laptop windows", "computer_type"),
    ("requiere computadora portatil", "computer_type"),
    ("informacion adicional: prioridad alta", "additional_info"),
    ("comentario extra para talent acquisition", "additional_info"),
    ("hola como estas", "irrelevant"),
    ("gracias por tu ayuda", "irrelevant"),
]

FIELD_CONFIDENCE = 0.28
FIELD_LABELS = {
    "manager_name",
    "approval_confirmed",
    "request_type",
    "reference_position",
    "vacancies",
    "work_location",
    "cost_center",
    "job_title",
    "relocation_approved",
    "posting_scope",
    "computer_type",
    "additional_info",
}

YES_VALUES = {"si", "sí", "yes", "true", "1", "confirmado", "aprobado"}
NO_VALUES = {"no", "false", "0", "pendiente"}


@dataclass(frozen=True)
class ClausePrediction:
    field_name: str
    confidence: float
    clause: str


@lru_cache(maxsize=1)
def get_clause_classifier() -> Pipeline:
    texts = [text for text, _ in CLAUSE_TRAINING_SAMPLES]
    labels = [label for _, label in CLAUSE_TRAINING_SAMPLES]
    return Pipeline(
        [
            (
                "vectorizer",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    ).fit(texts, labels)


def split_into_clauses(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text.strip())
    if not normalized:
        return []
    parts = re.split(r"[.\n;]+|,\s+| y además | ademas | pero | tambien ", normalized, flags=re.IGNORECASE)
    return [part.strip(" -") for part in parts if part.strip(" -")]


def parse_yes_no(text: str) -> bool | None:
    normalized = text.strip().lower()
    negative_patterns = [
        r"\bno\b",
        r"\bno aplica\b",
        r"\bsin aprobacion\b",
        r"\bsin aprobación\b",
        r"\bpendiente\b",
    ]
    positive_patterns = [
        r"\bsi\b",
        r"\bsí\b",
        r"\bya\b.*\baprob",
        r"\bconfirmad",
        r"\baprobad",
    ]
    for pattern in negative_patterns:
        if re.search(pattern, normalized):
            return False
    for pattern in positive_patterns:
        if re.search(pattern, normalized):
            return True
    return None


def classify_clause(clause: str) -> ClausePrediction:
    heuristic_field = detect_field_from_keywords(clause)
    if heuristic_field:
        return ClausePrediction(field_name=heuristic_field, confidence=max(FIELD_CONFIDENCE, MIN_CONFIDENCE), clause=clause)
    model = get_clause_classifier()
    probabilities = model.predict_proba([clause])[0]
    classes = [str(label) for label in model.classes_]
    scored = {label: float(score) for label, score in zip(classes, probabilities)}
    field_name = max(scored, key=scored.get)
    confidence = scored[field_name]
    if field_name not in FIELD_LABELS or confidence < FIELD_CONFIDENCE:
        return ClausePrediction(field_name="irrelevant", confidence=confidence, clause=clause)
    return ClausePrediction(field_name=field_name, confidence=confidence, clause=clause)


def detect_field_from_keywords(clause: str) -> str | None:
    lowered = clause.lower()
    keyword_map = [
        ("manager_name", ["soy ", "hiring manager", "gerente de contratacion", "gerente de contratación", "manager "]),
        ("approval_confirmed", ["aprobacion", "aprobación", "hrbp", "second level manager"]),
        ("request_type", ["puesto nuevo", "nuevo puesto", "duplicar", "puesto existente"]),
        ("reference_position", ["gpid", "referencia", "posición", "posicion"]),
        ("vacancies", ["vacantes", "posiciones", "plazas"]),
        ("work_location", ["ubicacion", "ubicación", "locacion", "locación", "trabajara en", "trabajará en"]),
        ("cost_center", ["centro de costos", "cost center", "cc-"]),
        ("job_title", ["titulo", "título", "job title", "rol "]),
        ("relocation_approved", ["reubicacion", "reubicación"]),
        ("posting_scope", ["interna", "externa", "publicacion", "publicación"]),
        ("computer_type", ["laptop", "portatil", "portátil", "desktop", "escritorio", "computadora"]),
        ("additional_info", ["informacion adicional", "información adicional", "comentario", "nota", "detalle extra"]),
    ]
    for field_name, keywords in keyword_map:
        if any(keyword in lowered for keyword in keywords):
            return field_name
    return None


def parse_request_type(text: str) -> str | None:
    lowered = text.lower()
    if "duplic" in lowered or "existente" in lowered:
        return "duplicar puesto existente"
    if "nuevo" in lowered:
        return "nuevo puesto"
    return None


def parse_posting_scope(text: str) -> str | None:
    lowered = text.lower()
    if "extern" in lowered or "fuera" in lowered:
        return "interna y externa"
    if "interna" in lowered:
        return "interna"
    return None


def extract_manager_name(text: str) -> str | None:
    match = re.search(
        r"(?:soy|hiring manager(?: es)?|gerente(?: de contratacion)?(?: es)?|manager(?: es)?)\s+"
        r"([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){1,3})",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
    return None


def extract_reference(text: str) -> str | None:
    lowered = text.lower()
    missing_reference_patterns = [
        r"\bno tengo\b.*\breferencia\b",
        r"\bsin referencia\b",
        r"\bfalta\b.*\breferencia\b",
        r"\bpendiente\b.*\breferencia\b",
    ]
    if any(re.search(pattern, lowered) for pattern in missing_reference_patterns):
        return None

    gpid = re.search(r"(GPID[-\s:]?\w+.*)", text, flags=re.IGNORECASE)
    if gpid:
        candidate = gpid.group(1).strip()
        if re.fullmatch(r"GPID[-\s:]?$", candidate, flags=re.IGNORECASE):
            return None
        return candidate
    match = re.search(r"(?:referencia|posicion|posición|puesto)\s*(?:es|:)?\s*(.+)", text, flags=re.IGNORECASE)
    if not match:
        return None
    candidate = match.group(1).strip(" .")
    if candidate.lower() in {"del gpid", "gpid", "del puesto", "de la posicion", "de la posición"}:
        return None
    return candidate


def extract_vacancies(text: str) -> int | None:
    match = re.search(r"(\d+)", text)
    return int(match.group(1)) if match else None


def extract_work_location(text: str) -> str | None:
    match = re.search(
        r"(?:ubicacion|ubicación|locacion|locación|trabajara en|trabajará en|base en)\s*(?:es|:)?\s*(.+)",
        text,
        flags=re.IGNORECASE,
    )
    return match.group(1).strip() if match else None


def extract_cost_center(text: str) -> str | None:
    code = re.search(r"(CC[-\s]?[A-Z0-9-]+)", text, flags=re.IGNORECASE)
    if code:
        return code.group(1).replace(" ", "-").upper()
    match = re.search(r"(?:centro de costos|cost center)\s*(?:es|:)?\s*(.+)", text, flags=re.IGNORECASE)
    return match.group(1).strip() if match else None


def extract_job_title(text: str) -> str | None:
    explicit_match = re.search(
        r"(?:titulo del puesto|título del puesto|job title|titulo|título|rol)\s*(?:es|:|seria|sería)?\s*(.+)",
        text,
        flags=re.IGNORECASE,
    )
    if explicit_match:
        candidate = explicit_match.group(1).strip()
        candidate = re.split(
            r",\s*(?:ya tengo|ya cuento|ser[aá]n|ubicaci[oó]n|centro de costos|publicaci[oó]n|requiere|no aplica|si aplica)\b",
            candidate,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" .")
        if candidate:
            return candidate

    inferred_match = re.search(
        r"(?:vacantes?|posiciones?)\s+para\s+([A-ZÁÉÍÓÚÑ][A-Za-zÁÉÍÓÚÑáéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][A-Za-zÁÉÍÓÚÑáéíóúñ]+){1,4})",
        text,
    )
    if inferred_match:
        return inferred_match.group(1).strip(" .")

    trailing_title = re.search(
        r"para\s+([A-ZÁÉÍÓÚÑ][A-Za-zÁÉÍÓÚÑáéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][A-Za-zÁÉÍÓÚÑáéíóúñ]+){1,4})[.]?$",
        text,
    )
    if trailing_title:
        return trailing_title.group(1).strip(" .")

    return None


def extract_computer_type(text: str) -> str | None:
    lowered = text.lower()
    if "laptop" in lowered or "portatil" in lowered or "portátil" in lowered:
        return "computadora portatil"
    if "desktop" in lowered or "escritorio" in lowered:
        return "computadora de escritorio"
    if "mac" in lowered:
        return "computadora mac"
    return text.strip() if "computadora" in lowered else None


def extract_additional_info(text: str) -> str | None:
    match = re.search(
        r"(?:informacion adicional|información adicional|comentario|nota|detalle extra)\s*(?::|es)?\s*(.+)",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
    return text.strip()


def extract_value_for_field(field_name: str, clause: str) -> object | None:
    if field_name == "manager_name":
        return extract_manager_name(clause)
    if field_name in {"approval_confirmed", "relocation_approved"}:
        return parse_yes_no(clause)
    if field_name == "request_type":
        return parse_request_type(clause)
    if field_name == "reference_position":
        return extract_reference(clause)
    if field_name == "vacancies":
        return extract_vacancies(clause)
    if field_name == "work_location":
        return extract_work_location(clause)
    if field_name == "cost_center":
        return extract_cost_center(clause)
    if field_name == "job_title":
        return extract_job_title(clause)
    if field_name == "posting_scope":
        return parse_posting_scope(clause)
    if field_name == "computer_type":
        return extract_computer_type(clause)
    if field_name == "additional_info":
        return extract_additional_info(clause)
    return None


def extract_fields_from_text(text: str, draft: dict[str, object] | None = None) -> dict[str, object]:
    extracted: dict[str, object] = {}
    clauses = split_into_clauses(text)
    for clause in clauses:
        prediction = classify_clause(clause)
        if prediction.field_name == "irrelevant":
            continue
        value = extract_value_for_field(prediction.field_name, clause)
        if value in (None, ""):
            continue
        if prediction.field_name == "reference_position":
            request_type = extracted.get("request_type") or (draft or {}).get("request_type")
            if request_type != "duplicar puesto existente" and "gpid" not in clause.lower():
                continue
        extracted[prediction.field_name] = value

    # Refuerzos por patrones globales cuando el clasificador no capturo algo obvio.
    backup_extractors = {
        "manager_name": extract_manager_name(text),
        "request_type": parse_request_type(text),
        "posting_scope": parse_posting_scope(text),
        "approval_confirmed": parse_yes_no(text) if "aprob" in text.lower() else None,
        "relocation_approved": parse_yes_no(text) if "reubic" in text.lower() else None,
        "vacancies": extract_vacancies(text) if "vacante" in text.lower() or "posicion" in text.lower() else None,
        "work_location": extract_work_location(text),
        "cost_center": extract_cost_center(text),
        "job_title": extract_job_title(text),
        "reference_position": extract_reference(text) if "gpid" in text.lower() else None,
        "computer_type": extract_computer_type(text),
    }
    for field_name, value in backup_extractors.items():
        if field_name not in extracted and value not in (None, ""):
            extracted[field_name] = value

    # Evita llenar referencia si no es un duplicado.
    request_type = extracted.get("request_type") or (draft or {}).get("request_type")
    if request_type != "duplicar puesto existente":
        extracted.pop("reference_position", None)

    return extracted


def format_extracted_fields(extracted: dict[str, object], labels: dict[str, dict[str, str]]) -> str | None:
    if not extracted:
        return None
    lines = ["Identifique esta informacion en tu mensaje:"]
    for field_name, value in extracted.items():
        label = labels.get(field_name, {}).get("label", field_name)
        rendered = "Si" if value is True else "No" if value is False else value
        lines.append(f"- {label}: {rendered}")
    return "\n".join(lines)
