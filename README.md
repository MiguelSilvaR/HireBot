# HireBot AI

Aplicacion en Python para gestionar solicitudes de contratacion mediante una experiencia conversacional.

## Funcionalidades

- Inicia una solicitud de contratacion mediante chat.
- Puede leer un solo parrafo con varios datos y completar automaticamente los campos detectados.
- Detecta y solicita automaticamente informacion faltante.
- Valida la informacion capturada antes de marcar la solicitud como lista.
- Clasifica intenciones con un modelo de machine learning entrenado localmente.

## Requisitos

- Python 3.10 o superior
- Dependencias de `requirements.txt`

## Ejecucion

```bash
python3 -m pip install -r requirements.txt
streamlit run app.py
```

## Flujo de uso

1. Escribe una intencion como `quiero contratar a alguien`.
2. Responde las preguntas guiadas del chat.
3. El sistema guarda borradores por manager.
4. Si detecta datos faltantes o inconsistentes, los solicita o bloquea el avance.
5. Cuando todo esta correcto, marca la solicitud como `ready_for_submission`.

## Clasificacion de intenciones

La aplicacion usa un clasificador de intenciones basado en `TF-IDF + Logistic Regression` para enrutar mensajes iniciales del usuario.

- `start_hiring`: inicia el flujo de contratacion
- `resume_request`: orienta a retomar un borrador
- `help`: explica capacidades
- `greeting`: responde un saludo
- `smalltalk` y `unknown`: manejan mensajes fuera del flujo

## Persistencia

Los borradores se guardan en `data/hirebot_drafts.json`.
