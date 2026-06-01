from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class IntentPrediction:
    intent: str
    confidence: float
    probabilities: dict[str, float]


TRAINING_SAMPLES: list[tuple[str, str]] = [
    ("quiero contratar a alguien", "start_hiring"),
    ("necesito abrir una vacante", "start_hiring"),
    ("ayudame a contratar personal", "start_hiring"),
    ("quiero iniciar una contratacion", "start_hiring"),
    ("necesito cubrir un puesto", "start_hiring"),
    ("quiero abrir una posicion", "start_hiring"),
    ("busco levantar una solicitud de contratacion", "start_hiring"),
    ("quiero contratar un analista", "start_hiring"),
    ("necesito reclutar a alguien", "start_hiring"),
    ("quiero gestionar una vacante", "start_hiring"),
    ("tengo una posicion abierta", "start_hiring"),
    ("podemos iniciar el proceso de contratacion", "start_hiring"),
    ("quiero retomar mi solicitud", "resume_request"),
    ("quiero continuar con mi borrador", "resume_request"),
    ("deseo recuperar una solicitud guardada", "resume_request"),
    ("necesito seguir con el registro que deje pendiente", "resume_request"),
    ("abre mi borrador", "resume_request"),
    ("quiero cargar mi solicitud anterior", "resume_request"),
    ("hola", "greeting"),
    ("buenos dias", "greeting"),
    ("buenas tardes", "greeting"),
    ("hello", "greeting"),
    ("que tal", "greeting"),
    ("necesito ayuda", "help"),
    ("como funciona esto", "help"),
    ("que puedes hacer", "help"),
    ("explicame el proceso", "help"),
    ("que informacion necesitas", "help"),
    ("gracias", "smalltalk"),
    ("perfecto gracias", "smalltalk"),
    ("muy bien", "smalltalk"),
    ("ok gracias", "smalltalk"),
    ("solo estoy probando", "unknown"),
    ("quiero ver reportes", "unknown"),
    ("necesito consultar candidatos", "unknown"),
    ("quiero revisar accesos", "unknown"),
    ("quiero cambiar mi contrasena", "unknown"),
]


INTENT_RESPONSES = {
    "greeting": (
        "Hola. Puedo ayudarte a iniciar una solicitud de contratacion o retomar un borrador guardado."
    ),
    "help": (
        "Puedo iniciar solicitudes de contratacion, pedir informacion faltante, validar datos y retomar borradores."
    ),
    "resume_request": (
        "Puedes recuperar un borrador desde la barra lateral en la opcion 'Recuperar borrador'."
    ),
    "smalltalk": "Con gusto. Si quieres, puedo ayudarte a abrir una nueva solicitud.",
    "unknown": (
        "Puedo ayudarte con solicitudes de contratacion. Prueba con frases como "
        "'quiero abrir una vacante' o 'quiero contratar a alguien'."
    ),
}

START_FLOW_INTENTS = {"start_hiring"}
MIN_CONFIDENCE = 0.24


@lru_cache(maxsize=1)
def get_intent_classifier() -> Pipeline:
    texts = [text for text, _ in TRAINING_SAMPLES]
    labels = [label for _, label in TRAINING_SAMPLES]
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


def predict_intent(text: str) -> IntentPrediction:
    model = get_intent_classifier()
    probabilities = model.predict_proba([text])[0]
    classes = list(model.classes_)
    scored = {str(label): float(score) for label, score in zip(classes, probabilities)}
    top_intent = max(scored, key=scored.get)
    top_confidence = scored[top_intent]
    if top_intent != "unknown" and top_confidence < MIN_CONFIDENCE:
        top_intent = "unknown"
        top_confidence = scored.get("unknown", top_confidence)
    return IntentPrediction(
        intent=top_intent,
        confidence=top_confidence,
        probabilities=scored,
    )


def should_start_flow(prediction: IntentPrediction) -> bool:
    return prediction.intent in START_FLOW_INTENTS and prediction.confidence >= MIN_CONFIDENCE
