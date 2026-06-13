from __future__ import annotations

from pathlib import Path


OUTPUT_DIR = Path("/Users/migsilva/Documents/HIREBOT/docs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATES = [
    "2026-06-01",
    "2026-06-02",
    "2026-06-03",
    "2026-06-04",
    "2026-06-05",
    "2026-06-06",
    "2026-06-07",
    "2026-06-08",
    "2026-06-09",
    "2026-06-10",
    "2026-06-11",
    "2026-06-12",
]

TOTAL_HOURS = 60.0
FINAL_PROJECTED_REMAINING = 9.0

# Actual remaining hours inferred from the Scrum board:
# HU1=20h, HU2=24h, HU3=16h.
# Completed tasks per visible dates produce this cumulative burn.
ACTUAL_REMAINING = {
    "2026-06-01": 60.0,
    "2026-06-02": 60.0,
    "2026-06-03": 60.0,
    "2026-06-04": 60.0,
    "2026-06-05": 56.0,
    "2026-06-06": 54.0,
    "2026-06-07": 54.0,
    "2026-06-08": 37.0,
    "2026-06-09": 37.0,
    "2026-06-10": 23.0,
    "2026-06-11": 11.0,
    "2026-06-12": 9.0,
}

IDEAL_REMAINING = {
    date: round(TOTAL_HOURS - index * (TOTAL_HOURS / (len(DATES) - 1)), 2)
    for index, date in enumerate(DATES)
}

SNAPSHOTS = [
    {
        "slug": "planning",
        "label": "Creado en Sprint Planning",
        "snapshot_date": "2026-06-01",
        "projection_end": 0.0,
        "note": "Escenario inicial comprometido en planning con 60 horas totales.",
    },
    {
        "slug": "update_2026_06_09",
        "label": "Actualizado al 9 de junio",
        "snapshot_date": "2026-06-09",
        "projection_end": FINAL_PROJECTED_REMAINING,
        "note": "Se incorporan tareas HU1/HU2/HU3 marcadas como Done hasta el 9 de junio.",
    },
    {
        "slug": "update_2026_06_10",
        "label": "Actualizado al 10 de junio",
        "snapshot_date": "2026-06-10",
        "projection_end": FINAL_PROJECTED_REMAINING,
        "note": "El board muestra más avance en integraciones y contexto conversacional.",
    },
    {
        "slug": "update_2026_06_11",
        "label": "Actualizado al 11 de junio",
        "snapshot_date": "2026-06-11",
        "projection_end": FINAL_PROJECTED_REMAINING,
        "note": "Se agregan pruebas multi-turno y mensajes de error ya completados.",
    },
]


def date_index(date: str) -> int:
    return DATES.index(date)


def actual_series_for_snapshot(snapshot_date: str) -> list[float | None]:
    cutoff = date_index(snapshot_date)
    series: list[float | None] = []
    for index, date in enumerate(DATES):
        series.append(ACTUAL_REMAINING[date] if index <= cutoff else None)
    return series


def forecast_series(snapshot_date: str, projection_end: float) -> list[float | None]:
    cutoff = date_index(snapshot_date)
    start_value = ACTUAL_REMAINING[snapshot_date]
    remaining_steps = len(DATES) - 1 - cutoff
    series: list[float | None] = [None] * len(DATES)
    series[cutoff] = start_value
    if remaining_steps <= 0:
        return series
    step = (start_value - projection_end) / remaining_steps
    for offset in range(1, remaining_steps + 1):
        series[cutoff + offset] = round(start_value - step * offset, 2)
    return series


def make_svg(snapshot: dict[str, str | float]) -> str:
    width, height = 1300, 760
    ml, mr, mt, mb = 95, 45, 85, 110
    plot_w = width - ml - mr
    plot_h = height - mt - mb
    max_y = TOTAL_HOURS

    actual_series = actual_series_for_snapshot(str(snapshot["snapshot_date"]))
    forecast_series_data = forecast_series(
        str(snapshot["snapshot_date"]),
        float(snapshot["projection_end"]),
    )

    def x(index: int) -> float:
        return ml + (plot_w * index / (len(DATES) - 1))

    def y(value: float) -> float:
        return mt + plot_h - (value / max_y) * plot_h

    def polyline(series: list[float | None]) -> str:
        points = [
            f"{x(index):.1f},{y(value):.1f}"
            for index, value in enumerate(series)
            if value is not None
        ]
        return " ".join(points)

    ideal_points = " ".join(
        f"{x(index):.1f},{y(IDEAL_REMAINING[date]):.1f}" for index, date in enumerate(DATES)
    )
    actual_points = polyline(actual_series)
    forecast_points = polyline(forecast_series_data)

    snapshot_remaining = ACTUAL_REMAINING[str(snapshot["snapshot_date"])]
    projected_end = float(snapshot["projection_end"])
    variance = projected_end - 0.0

    parts: list[str] = []
    parts.append(
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>"
    )
    parts.append(
        "<defs>"
        "<linearGradient id='bg' x1='0' y1='0' x2='1' y2='1'>"
        "<stop offset='0%' stop-color='#fffaf3'/>"
        "<stop offset='100%' stop-color='#f3f9ff'/>"
        "</linearGradient>"
        "</defs>"
    )
    parts.append("<rect width='100%' height='100%' fill='url(#bg)'/>")
    parts.append(
        "<text x='95' y='45' font-family='Helvetica, Arial, sans-serif' font-size='30' font-weight='700' fill='#1f2937'>Sprint 1 Burndown Chart</text>"
    )
    parts.append(
        f"<text x='95' y='68' font-family='Helvetica, Arial, sans-serif' font-size='16' fill='#4b5563'>{snapshot['label']}</text>"
    )
    parts.append(
        f"<text x='95' y='90' font-family='Helvetica, Arial, sans-serif' font-size='13' fill='#6b7280'>{snapshot['note']}</text>"
    )

    for tick in range(0, 61, 10):
        yy = y(float(tick))
        parts.append(
            f"<line x1='{ml}' y1='{yy:.1f}' x2='{width-mr}' y2='{yy:.1f}' stroke='#e5e7eb' stroke-width='1'/>"
        )
        parts.append(
            f"<text x='{ml-14}' y='{yy+5:.1f}' text-anchor='end' font-family='Helvetica, Arial, sans-serif' font-size='12' fill='#6b7280'>{tick}</text>"
        )

    parts.append(
        f"<line x1='{ml}' y1='{mt}' x2='{ml}' y2='{height-mb}' stroke='#9ca3af' stroke-width='1.5'/>"
    )
    parts.append(
        f"<line x1='{ml}' y1='{height-mb}' x2='{width-mr}' y2='{height-mb}' stroke='#9ca3af' stroke-width='1.5'/>"
    )

    for index, date in enumerate(DATES):
        xx = x(index)
        label = date[5:]
        parts.append(
            f"<line x1='{xx:.1f}' y1='{mt}' x2='{xx:.1f}' y2='{height-mb}' stroke='#f3f4f6' stroke-width='1'/>"
        )
        parts.append(
            f"<text x='{xx:.1f}' y='{height-mb+28}' text-anchor='middle' font-family='Helvetica, Arial, sans-serif' font-size='11' fill='#6b7280'>{label}</text>"
        )

    parts.append(
        f"<polyline fill='none' stroke='#94a3b8' stroke-width='3' stroke-dasharray='8 6' points='{ideal_points}'/>"
    )
    if actual_points:
        parts.append(
            f"<polyline fill='none' stroke='#0f766e' stroke-width='4' points='{actual_points}'/>"
        )
    if forecast_points:
        parts.append(
            f"<polyline fill='none' stroke='#ea580c' stroke-width='4' stroke-dasharray='10 7' points='{forecast_points}'/>"
        )

    for index, value in enumerate(actual_series):
        if value is None:
            continue
        parts.append(
            f"<circle cx='{x(index):.1f}' cy='{y(value):.1f}' r='4.6' fill='#0f766e'/>"
        )

    legend_x, legend_y = width - 360, 92
    parts.append(
        f"<rect x='{legend_x}' y='{legend_y}' width='290' height='96' rx='12' fill='#ffffffd8' stroke='#e5e7eb'/>"
    )
    parts.append(
        f"<line x1='{legend_x+18}' y1='{legend_y+24}' x2='{legend_x+66}' y2='{legend_y+24}' stroke='#0f766e' stroke-width='4'/>"
    )
    parts.append(
        f"<text x='{legend_x+80}' y='{legend_y+29}' font-family='Helvetica, Arial, sans-serif' font-size='13' fill='#374151'>Trabajo real acumulado</text>"
    )
    parts.append(
        f"<line x1='{legend_x+18}' y1='{legend_y+48}' x2='{legend_x+66}' y2='{legend_y+48}' stroke='#94a3b8' stroke-width='3' stroke-dasharray='8 6'/>"
    )
    parts.append(
        f"<text x='{legend_x+80}' y='{legend_y+53}' font-family='Helvetica, Arial, sans-serif' font-size='13' fill='#374151'>Linea ideal</text>"
    )
    parts.append(
        f"<line x1='{legend_x+18}' y1='{legend_y+72}' x2='{legend_x+66}' y2='{legend_y+72}' stroke='#ea580c' stroke-width='4' stroke-dasharray='10 7'/>"
    )
    parts.append(
        f"<text x='{legend_x+80}' y='{legend_y+77}' font-family='Helvetica, Arial, sans-serif' font-size='13' fill='#374151'>Proyeccion actualizada</text>"
    )

    info_x, info_y = width - 360, 205
    parts.append(
        f"<rect x='{info_x}' y='{info_y}' width='290' height='116' rx='12' fill='#ffffffd8' stroke='#e5e7eb'/>"
    )
    parts.append(
        f"<text x='{info_x+18}' y='{info_y+28}' font-family='Helvetica, Arial, sans-serif' font-size='13' font-weight='700' fill='#1f2937'>Corte del tablero</text>"
    )
    parts.append(
        f"<text x='{info_x+18}' y='{info_y+54}' font-family='Helvetica, Arial, sans-serif' font-size='13' fill='#374151'>Horas restantes al corte: {snapshot_remaining:.0f} h</text>"
    )
    parts.append(
        f"<text x='{info_x+18}' y='{info_y+78}' font-family='Helvetica, Arial, sans-serif' font-size='13' fill='#374151'>Proyeccion al cierre: {projected_end:.0f} h</text>"
    )
    parts.append(
        f"<text x='{info_x+18}' y='{info_y+102}' font-family='Helvetica, Arial, sans-serif' font-size='13' fill='#374151'>Desviacion contra ideal: {variance:.0f} h</text>"
    )

    parts.append(
        "<text x='28' y='370' transform='rotate(-90 28 370)' font-family='Helvetica, Arial, sans-serif' font-size='13' fill='#374151'>Horas restantes</text>"
    )
    parts.append(
        f"<text x='{width/2:.1f}' y='{height-28}' text-anchor='middle' font-family='Helvetica, Arial, sans-serif' font-size='13' fill='#374151'>Fecha</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def write_outputs() -> None:
    summary_lines = ["snapshot,date,remaining_hours,projection_end"]
    for snapshot in SNAPSHOTS:
        svg_path = OUTPUT_DIR / f"burndown_{snapshot['slug']}.svg"
        svg_path.write_text(make_svg(snapshot), encoding="utf-8")
        summary_lines.append(
            f"{snapshot['slug']},{snapshot['snapshot_date']},{ACTUAL_REMAINING[str(snapshot['snapshot_date'])]:.2f},{float(snapshot['projection_end']):.2f}"
        )
    (OUTPUT_DIR / "burndown_snapshots_summary.csv").write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )


if __name__ == "__main__":
    write_outputs()
    print("Generated burndown chart snapshots in", OUTPUT_DIR)
