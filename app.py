from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import streamlit as st

from intent_model import INTENT_RESPONSES, predict_intent, should_start_flow
from nlp_parser import extract_fields_from_text


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DRAFTS_FILE = DATA_DIR / "hirebot_drafts.json"

YES_VALUES = {"si", "s", "yes", "y", "true", "1", "confirmo", "claro"}
NO_VALUES = {"no", "n", "false", "0"}
FIELD_ORDER = [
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
]

FIELD_CONFIG: dict[str, dict[str, Any]] = {
    "manager_name": {
        "label": "Nombre del hiring manager",
        "question": "Para empezar, dime el nombre completo del hiring manager.",
        "required": True,
    },
    "approval_confirmed": {
        "label": "Aprobacion previa",
        "question": (
            "Antes de avanzar, confirma si ya cuentas con aprobacion del HRBP y del "
            "second level manager. Responde si o no."
        ),
        "required": True,
    },
    "request_type": {
        "label": "Tipo de solicitud",
        "question": (
            "Que tipo de solicitud quieres levantar? Puedes responder: "
            "'duplicar puesto existente' o 'nuevo puesto'."
        ),
        "required": True,
    },
    "reference_position": {
        "label": "Referencia de posicion",
        "question": (
            "Comparte la referencia o descripcion del puesto a duplicar "
            "(por ejemplo GPID, nombre o job title)."
        ),
        "required": True,
        "depends_on": "request_type",
    },
    "vacancies": {
        "label": "Numero de vacantes",
        "question": "Cuantas vacantes necesitas cubrir?",
        "required": True,
    },
    "work_location": {
        "label": "Ubicacion de trabajo",
        "question": "Cual es la ubicacion de trabajo de la posicion?",
        "required": True,
    },
    "cost_center": {
        "label": "Centro de costos",
        "question": "Cual es el centro de costos asociado a la posicion?",
        "required": True,
    },
    "job_title": {
        "label": "Titulo del puesto",
        "question": "Que titulo quieres mostrar en la publicacion de la vacante?",
        "required": True,
    },
    "relocation_approved": {
        "label": "Reubicacion aprobada",
        "question": "El rol esta aprobado para reubicacion? Responde si o no.",
        "required": True,
    },
    "posting_scope": {
        "label": "Tipo de publicacion",
        "question": (
            "Prefieres publicar la vacante solo dentro de la empresa o dentro y fuera? "
            "Responde 'interna' o 'interna y externa'."
        ),
        "required": True,
    },
    "computer_type": {
        "label": "Equipo de computo",
        "question": "Que tipo de computadora requiere la nueva persona?",
        "required": True,
    },
    "additional_info": {
        "label": "Informacion adicional",
        "question": (
            "Comparte informacion adicional relevante para Talent Acquisition. "
            "Si no hay, escribe 'ninguna'."
        ),
        "required": False,
    },
}

DEFAULT_DRAFT = {
    "manager_name": None,
    "approval_confirmed": None,
    "request_type": None,
    "reference_position": None,
    "vacancies": None,
    "work_location": None,
    "cost_center": None,
    "job_title": None,
    "relocation_approved": None,
    "posting_scope": None,
    "computer_type": None,
    "additional_info": None,
    "status": "draft",
}


def ensure_storage() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DRAFTS_FILE.exists():
        DRAFTS_FILE.write_text("{}", encoding="utf-8")


def load_drafts() -> dict[str, Any]:
    ensure_storage()
    try:
        return json.loads(DRAFTS_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_drafts(all_drafts: dict[str, Any]) -> None:
    ensure_storage()
    DRAFTS_FILE.write_text(
        json.dumps(all_drafts, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def append_message(role: str, content: str) -> None:
    st.session_state.messages.append({"role": role, "content": content})


def reset_conversation() -> None:
    reset_request_state()
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hola, soy HireBot AI. Puedo ayudarte a iniciar una contratacion, "
                "pedir la informacion faltante y validar la solicitud antes de enviarla. "
                "Tambien puedo ayudarte a retomar un borrador guardado."
            ),
        }
    ]


def reset_request_state() -> None:
    st.session_state.draft = deepcopy(DEFAULT_DRAFT)
    st.session_state.current_field = None
    st.session_state.started = False
    st.session_state.last_saved_key = None
    st.session_state.last_intent = None


def should_ask_reference_position(draft: dict[str, Any]) -> bool:
    return draft.get("request_type") == "duplicar puesto existente"


def parse_yes_no(value: str) -> bool | None:
    normalized = value.strip().lower()
    if normalized in YES_VALUES:
        return True
    if normalized in NO_VALUES:
        return False
    return None


def parse_request_type(value: str) -> str | None:
    normalized = value.strip().lower()
    if "duplic" in normalized or "existente" in normalized:
        return "duplicar puesto existente"
    if "nuevo" in normalized:
        return "nuevo puesto"
    return None


def parse_posting_scope(value: str) -> str | None:
    normalized = value.strip().lower()
    if "fuera" in normalized or "extern" in normalized:
        return "interna y externa"
    if "interna" in normalized:
        return "interna"
    return None


def parse_vacancies(value: str) -> int | None:
    match = re.search(r"\d+", value)
    if not match:
        return None
    return int(match.group())


def parse_field(field_name: str, raw_value: str) -> Any:
    value = raw_value.strip()
    if not value:
        return None

    if field_name in {"approval_confirmed", "relocation_approved"}:
        return parse_yes_no(value)
    if field_name == "request_type":
        return parse_request_type(value)
    if field_name == "posting_scope":
        return parse_posting_scope(value)
    if field_name == "vacancies":
        return parse_vacancies(value)
    if field_name == "additional_info" and value.lower() == "ninguna":
        return "Sin informacion adicional"
    return value


def is_required(field_name: str, draft: dict[str, Any]) -> bool:
    if field_name == "reference_position":
        return should_ask_reference_position(draft)
    return FIELD_CONFIG[field_name]["required"]


def validate_field(field_name: str, draft: dict[str, Any]) -> str | None:
    value = draft.get(field_name)
    label = FIELD_CONFIG[field_name]["label"]

    if is_required(field_name, draft):
        if value in (None, "", []):
            return f"Falta capturar {label.lower()}."

    if field_name == "approval_confirmed" and value is False:
        return (
            "No puedo avanzar sin confirmar la aprobacion del HRBP y del second level manager."
        )
    if field_name == "vacancies":
        if value is None:
            return "Indica un numero de vacantes valido."
        if not isinstance(value, int) or value <= 0:
            return "El numero de vacantes debe ser un entero mayor a 0."
    if field_name == "cost_center" and value:
        if len(str(value).strip()) < 4:
            return "El centro de costos parece incompleto."
    if field_name == "job_title" and value:
        if len(str(value).strip()) < 3:
            return "El titulo del puesto es demasiado corto."
    if field_name == "reference_position" and should_ask_reference_position(draft):
        if not value:
            return "Debes compartir la referencia del puesto a duplicar."
    if field_name == "posting_scope" and value not in {None, "interna", "interna y externa"}:
        return "El tipo de publicacion debe ser 'interna' o 'interna y externa'."
    return None


def next_pending_field(draft: dict[str, Any]) -> str | None:
    for field_name in FIELD_ORDER:
        if not is_required(field_name, draft) and field_name != "additional_info":
            continue
        if draft.get(field_name) in (None, ""):
            return field_name
    for field_name in FIELD_ORDER:
        error = validate_field(field_name, draft)
        if error:
            return field_name
    return None


def validation_errors(draft: dict[str, Any]) -> list[str]:
    errors = []
    for field_name in FIELD_ORDER:
        error = validate_field(field_name, draft)
        if error:
            errors.append(error)
    return errors


def save_current_draft() -> None:
    manager_name = st.session_state.draft.get("manager_name")
    if not manager_name:
        return
    draft_key = normalize_name(manager_name)
    drafts = load_drafts()
    drafts[draft_key] = st.session_state.draft
    save_drafts(drafts)
    st.session_state.last_saved_key = draft_key


def merge_extracted_fields(user_input: str) -> dict[str, Any]:
    extracted = extract_fields_from_text(user_input, st.session_state.draft)
    applied: dict[str, Any] = {}
    for field_name, value in extracted.items():
        if value in (None, ""):
            continue
        current_value = st.session_state.draft.get(field_name)
        if current_value in (None, "", "Sin informacion adicional") or field_name == st.session_state.current_field:
            st.session_state.draft[field_name] = value
            applied[field_name] = value
    if applied:
        save_current_draft()
    return applied


def format_bool(value: bool | None) -> str:
    if value is True:
        return "Si"
    if value is False:
        return "No"
    return "Pendiente"


def render_value(value: Any) -> str:
    if value is True:
        return "Si"
    if value is False:
        return "No"
    if value in (None, ""):
        return "Pendiente"
    return str(value)


def format_extracted_fields(extracted: dict[str, Any]) -> str | None:
    if not extracted:
        return None
    lines = ["Identifique esta informacion en tu mensaje:"]
    for field_name, value in extracted.items():
        label = FIELD_CONFIG.get(field_name, {}).get("label", field_name)
        error = validate_field(field_name, st.session_state.draft)
        rendered = render_value(value)
        if error:
            lines.append(f"- {label}: {rendered} (requiere correccion)")
        else:
            lines.append(f"- {label}: {rendered}")
    return "\n".join(lines)


def format_detected_issues() -> str | None:
    errors = validation_errors(st.session_state.draft)
    if not errors:
        return None
    return "Encontre algunos puntos por corregir antes de continuar:\n- " + "\n- ".join(errors)


def fatal_validation_errors(draft: dict[str, Any]) -> list[str]:
    fatal_errors: list[str] = []
    approval_error = validate_field("approval_confirmed", draft)
    vacancies_error = validate_field("vacancies", draft) if draft.get("vacancies") is not None else None
    if approval_error:
        fatal_errors.append(approval_error)
    if vacancies_error:
        fatal_errors.append(vacancies_error)
    return fatal_errors


def reject_current_request(errors: list[str]) -> None:
    st.session_state.draft["status"] = "rejected"
    save_current_draft()
    append_message(
        "assistant",
        "La solicitud fue rechazada por un error fatal y debe iniciarse nuevamente desde cero:\n- "
        + "\n- ".join(errors),
    )
    reset_request_state()
    append_message(
        "assistant",
        "Cuando quieras intentarlo de nuevo, escribe una nueva solicitud de contratacion con la informacion corregida.",
    )


def draft_summary(draft: dict[str, Any]) -> str:
    return "\n".join(
        [
            "Resumen de solicitud:",
            f"- Hiring manager: {render_value(draft.get('manager_name'))}",
            f"- Aprobacion previa: {format_bool(draft.get('approval_confirmed'))}",
            f"- Tipo de solicitud: {render_value(draft.get('request_type'))}",
            f"- Referencia de posicion: {draft.get('reference_position') or 'No aplica'}",
            f"- Vacantes: {render_value(draft.get('vacancies'))}",
            f"- Ubicacion: {render_value(draft.get('work_location'))}",
            f"- Centro de costos: {render_value(draft.get('cost_center'))}",
            f"- Titulo del puesto: {render_value(draft.get('job_title'))}",
            f"- Reubicacion: {format_bool(draft.get('relocation_approved'))}",
            f"- Publicacion: {render_value(draft.get('posting_scope'))}",
            f"- Equipo de computo: {render_value(draft.get('computer_type'))}",
            f"- Informacion adicional: {draft.get('additional_info') or 'Sin registrar'}",
            f"- Estado: {draft.get('status')}",
        ]
    )


def start_request_flow(initial_text: str | None = None) -> None:
    st.session_state.started = True
    append_message(
        "assistant",
        "Perfecto. Vamos a levantar tu solicitud de contratacion paso a paso.",
    )
    extracted = merge_extracted_fields(initial_text or "") if initial_text else {}
    extracted_summary = format_extracted_fields(extracted)
    if extracted_summary:
        append_message("assistant", extracted_summary)
    fatal_errors = fatal_validation_errors(st.session_state.draft)
    if fatal_errors:
        reject_current_request(fatal_errors)
        return
    detected_issues = format_detected_issues()
    if detected_issues:
        append_message("assistant", detected_issues)
    st.session_state.current_field = next_pending_field(st.session_state.draft)
    if st.session_state.current_field:
        append_message("assistant", FIELD_CONFIG[st.session_state.current_field]["question"])
    else:
        handle_completed_flow()


def handle_completed_flow() -> None:
    fatal_errors = fatal_validation_errors(st.session_state.draft)
    if fatal_errors:
        reject_current_request(fatal_errors)
        return
    errors = validation_errors(st.session_state.draft)
    if errors:
        st.session_state.draft["status"] = "needs_correction"
        st.session_state.current_field = next_pending_field(st.session_state.draft)
        append_message(
            "assistant",
            "Encontre algunos puntos por corregir antes de continuar:\n- "
            + "\n- ".join(errors),
        )
        if st.session_state.current_field:
            append_message(
                "assistant",
                FIELD_CONFIG[st.session_state.current_field]["question"],
            )
        save_current_draft()
        return

    st.session_state.draft["status"] = "ready_for_submission"
    st.session_state.current_field = None
    save_current_draft()
    append_message(
        "assistant",
        "La solicitud esta completa y validada. Queda lista para pasar a la siguiente etapa.",
    )
    append_message("assistant", draft_summary(st.session_state.draft))


def handle_field_response(user_input: str) -> None:
    field_name = st.session_state.current_field
    extracted = merge_extracted_fields(user_input)
    extracted_summary = format_extracted_fields(extracted)
    if extracted_summary:
        append_message("assistant", extracted_summary)
        fatal_errors = fatal_validation_errors(st.session_state.draft)
        if fatal_errors:
            reject_current_request(fatal_errors)
            return
        detected_issues = format_detected_issues()
        if detected_issues:
            append_message("assistant", detected_issues)

    if field_name and st.session_state.draft.get(field_name) not in (None, ""):
        field_error = validate_field(field_name, st.session_state.draft)
        if field_error:
            append_message("assistant", field_error)
            append_message("assistant", FIELD_CONFIG[field_name]["question"])
            return
        next_field = next_pending_field(st.session_state.draft)
        if next_field:
            st.session_state.current_field = next_field
            append_message("assistant", FIELD_CONFIG[next_field]["question"])
            return
        handle_completed_flow()
        return

    parsed_value = parse_field(field_name, user_input)

    if parsed_value is None and is_required(field_name, st.session_state.draft):
        append_message(
            "assistant",
            f"No pude interpretar la respuesta para {FIELD_CONFIG[field_name]['label'].lower()}. "
            f"{FIELD_CONFIG[field_name]['question']}",
        )
        return

    st.session_state.draft[field_name] = parsed_value
    save_current_draft()

    field_error = validate_field(field_name, st.session_state.draft)
    if field_error:
        fatal_errors = fatal_validation_errors(st.session_state.draft)
        if fatal_errors:
            reject_current_request(fatal_errors)
            return
        append_message("assistant", field_error)
        append_message("assistant", FIELD_CONFIG[field_name]["question"])
        return

    next_field = next_pending_field(st.session_state.draft)
    if next_field:
        st.session_state.current_field = next_field
        append_message("assistant", FIELD_CONFIG[next_field]["question"])
        return

    handle_completed_flow()


def load_selected_draft(draft_key: str) -> None:
    drafts = load_drafts()
    stored = drafts.get(draft_key)
    if not stored:
        return
    st.session_state.draft = stored
    st.session_state.started = True
    st.session_state.current_field = next_pending_field(st.session_state.draft)
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Borrador recuperado correctamente.",
        },
        {
            "role": "assistant",
            "content": draft_summary(st.session_state.draft),
        },
    ]
    if st.session_state.current_field:
        append_message(
            "assistant",
            "Retomemos donde te quedaste.",
        )
        append_message(
            "assistant",
            FIELD_CONFIG[st.session_state.current_field]["question"],
        )
    else:
        append_message(
            "assistant",
            "Este borrador ya esta completo y validado.",
        )


def build_sidebar() -> None:
    st.sidebar.header("HireBot AI")
    st.sidebar.write(
        "Asistente conversacional para iniciar solicitudes de contratacion, completar informacion faltante y validar datos antes del envio."
    )

    drafts = load_drafts()
    draft_keys = sorted(drafts.keys())

    if draft_keys:
        selected_draft = st.sidebar.selectbox(
            "Recuperar borrador",
            options=[""] + draft_keys,
            format_func=lambda key: key.replace("_", " ").title() if key else "Selecciona un borrador",
        )
        if st.sidebar.button("Cargar borrador", use_container_width=True) and selected_draft:
            load_selected_draft(selected_draft)
            st.rerun()

    if st.sidebar.button("Nueva solicitud", use_container_width=True):
        reset_conversation()
        st.rerun()

    current_status = st.session_state.draft.get("status", "draft")
    st.sidebar.caption(f"Estado actual: {current_status}")

    if st.session_state.last_saved_key:
        st.sidebar.caption(
            f"Ultimo borrador guardado: {st.session_state.last_saved_key.replace('_', ' ').title()}"
        )


def main() -> None:
    st.set_page_config(page_title="HireBot AI", layout="centered")
    st.title("PepsiCo HireBot AI")
    st.caption("Asistente conversacional para solicitudes de contratacion")

    if "messages" not in st.session_state:
        reset_conversation()

    build_sidebar()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_input = st.chat_input("Escribe tu mensaje")
    if not user_input:
        return

    append_message("user", user_input)

    if not st.session_state.started:
        prediction = predict_intent(user_input)
        st.session_state.last_intent = prediction.intent
        if should_start_flow(prediction):
            start_request_flow(user_input)
        elif prediction.intent in INTENT_RESPONSES:
            append_message("assistant", INTENT_RESPONSES[prediction.intent])
        else:
            append_message(
                "assistant",
                "Puedo ayudarte con una solicitud de contratacion. Escribe algo como "
                "'quiero contratar a alguien' o 'necesito abrir una vacante'.",
            )
        st.rerun()

    if st.session_state.current_field:
        handle_field_response(user_input)
        st.rerun()

    append_message(
        "assistant",
        "Tu solicitud ya esta validada. Si quieres iniciar otra, usa 'Nueva solicitud' en la barra lateral.",
    )
    st.rerun()


if __name__ == "__main__":
    main()
