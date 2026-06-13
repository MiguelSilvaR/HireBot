from nlp_parser import extract_fields_from_text


def run_smoke_tests() -> None:
    text = (
        "Hola, soy Cynthia Moreno y quiero contratar a alguien. "
        "Ya tengo aprobacion del HRBP y del second level manager. "
        "Es un puesto nuevo con 2 vacantes, ubicacion HABITAT-MEX, "
        "centro de costos CC-MEX-0005000671, titulo Revenue Analyst, "
        "publicacion interna y externa, requiere laptop y no aplica reubicacion."
    )
    extracted = extract_fields_from_text(text, {})
    assert extracted["manager_name"] == "Cynthia Moreno", extracted
    assert extracted["approval_confirmed"] is True, extracted
    assert extracted["request_type"] == "nuevo puesto", extracted
    assert extracted["vacancies"] == 2, extracted
    assert extracted["cost_center"] == "CC-MEX-0005000671", extracted
    assert extracted["posting_scope"] == "interna y externa", extracted
    assert extracted["relocation_approved"] is False, extracted

    title_text = (
        "quiero abrir una vacante nueva para operaciones, ya tengo aprobacion, "
        "seran 3 vacantes para Logistics Analyst."
    )
    title_extracted = extract_fields_from_text(title_text, {})
    assert title_extracted["job_title"] == "Logistics Analyst", title_extracted
    assert "manager_name" not in title_extracted, title_extracted

    duplicate_text = (
        "Soy Cynthia Moreno, quiero duplicar un puesto existente, ya tengo aprobacion, "
        "necesito 0 vacantes y no tengo todavia la referencia del GPID."
    )
    duplicate_extracted = extract_fields_from_text(duplicate_text, {})
    assert duplicate_extracted["manager_name"] == "Cynthia Moreno", duplicate_extracted
    assert duplicate_extracted["request_type"] == "duplicar puesto existente", duplicate_extracted
    assert duplicate_extracted["approval_confirmed"] is True, duplicate_extracted
    assert duplicate_extracted["vacancies"] == 0, duplicate_extracted
    assert "reference_position" not in duplicate_extracted, duplicate_extracted


if __name__ == "__main__":
    run_smoke_tests()
    print("nlp parser smoke tests passed")
