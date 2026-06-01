from intent_model import predict_intent, should_start_flow


def run_smoke_tests() -> None:
    start = predict_intent("quiero abrir una vacante para finanzas")
    assert start.intent == "start_hiring", start
    assert should_start_flow(start), start

    resume = predict_intent("quiero continuar con mi borrador")
    assert resume.intent == "resume_request", resume

    help_request = predict_intent("que informacion necesitas")
    assert help_request.intent == "help", help_request

    unknown = predict_intent("quiero cambiar mi contrasena")
    assert unknown.intent == "unknown", unknown


if __name__ == "__main__":
    run_smoke_tests()
    print("intent model smoke tests passed")
