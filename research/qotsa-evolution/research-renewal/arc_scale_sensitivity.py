#!/usr/bin/env python3
"""Rebuild sensitivity of paired arc dispersion to profile scale and case selection."""

import json
import sys
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import fmean, pvariance

HERE = Path(__file__).resolve().parent
WINDOWS = (1, 3, 6)
CONTRAST_CASES = ("CP01", "CP02", "CP03")
PERSISTENCE_CASES = ("CP04", "CP05", "CP06")
CASES = CONTRAST_CASES + PERSISTENCE_CASES


def identity(row):
    return row["encoder"], row["prototype_set"], row["case_id"], row["window"]


def read(name, fingerprints):
    data = (HERE / name).read_bytes()
    fingerprints[name] = sha256(data).hexdigest()
    return json.loads(data)


def decompose(case_values):
    groups = {
        "contrast": [case_values[case] for case in CONTRAST_CASES],
        "persistence": [case_values[case] for case in PERSISTENCE_CASES],
    }
    overall_mean = fmean(case_values.values())
    overall_variance = pvariance(case_values.values())
    subgroup_stats = {}
    within = between = 0.0
    for label, values in groups.items():
        mean = fmean(values)
        variance = pvariance(values)
        weight = len(values) / len(case_values)
        within += weight * variance
        between += weight * (mean - overall_mean) ** 2
        subgroup_stats[label] = {"n": len(values), "mean": mean, "variance": variance}
    if not isclose(overall_variance, within + between, abs_tol=1e-12):
        raise ValueError("Variance decomposition failed")

    return {
        "values": case_values,
        "mean": overall_mean,
        "variance": overall_variance,
        "variance_without_fortress": pvariance(
            value for case, value in case_values.items() if case != "CP03"
        ),
        "subgroups": subgroup_stats,
        "within_group_variance": within,
        "between_group_variance": between,
        "between_group_fraction": between / overall_variance if overall_variance else None,
    }


def build():
    fingerprints = {}
    raw = read("context-probe-results.json", fingerprints)
    geometry = read("narrative-nlp-geometry.json", fingerprints)
    manifest = read("context-probe-input-manifest.json", fingerprints)
    displacements = {identity(row): row for row in geometry["paired_displacements"]}
    bases = {
        (row["encoder"], row["prototype_set"], row["case_id"]): row["difference_norm"]
        for row in geometry["bases"]
    }
    observed_rows = [row for row in raw["rows"] if row["window"] in WINDOWS]
    measurements = {}
    for row in observed_rows:
        encoder, formulation, case, window = key = identity(row)
        delta = row["late"]["margin_B_minus_A"] - row["early"]["margin_B_minus_A"]
        unit_projection = displacements[key]["contrast_coordinate_change"]
        profile_scale = bases[encoder, formulation, case]
        if not isclose(delta, row["delta_margin"], abs_tol=1e-12):
            raise ValueError(f"Raw paired margin does not match endpoints for {key}")
        if not isclose(delta, profile_scale * unit_projection, abs_tol=1e-12):
            raise ValueError(f"Unit-axis projection cannot reconstruct raw margin for {key}")
        measurements[key] = {"margin": delta, "unit_projection": unit_projection}
    if len(measurements) != len(observed_rows) or measurements.keys() != displacements.keys():
        raise ValueError("Raw and geometric records differ in coverage")

    windows = {
        (row["case_id"], row["window"], row["position"]): row["text_sha256"]
        for row in manifest["records"] if row["kind"] == "window"
    }
    identical = [
        {"case_id": case, "window": window}
        for case in CASES for window in WINDOWS
        if windows[case, window, "early"] == windows[case, window, "late"]
    ]
    conditions = []
    for encoder in raw["encoders"]:
        for formulation in ("A", "B"):
            for metric in ("margin", "unit_projection"):
                observations = {
                    window: decompose({
                        case: measurements[encoder, formulation, case, window][metric]
                        for case in CASES
                    })
                    for window in WINDOWS
                }
                conditions.append({
                    "encoder": encoder,
                    "prototype_set": formulation,
                    "metric": metric,
                    "windows": observations,
                    "peak_window": max(WINDOWS, key=lambda w: observations[w]["variance"]),
                    "peak_window_without_fortress": max(
                        WINDOWS, key=lambda w: observations[w]["variance_without_fortress"]
                    ),
                })
    output = {
        "schema": "qotsa-arc-scale-sensitivity-v1",
        "scope": "Descriptive sensitivity across six selected comparisons and two preselected groups",
        "inputs_sha256": fingerprints,
        "formulas": {
            "margin": "delta_margin = delta_vector dot (B - A)",
            "unit_projection": "delta_projection = delta_margin / norm(B - A)",
            "variance": "population variance across six cases, denominator 6",
            "decomposition": "Var(delta) = sum_g p_g Var(delta | g) + sum_g p_g (mean_g - mean)^2",
        },
        "limits": [
            "Unit length controls profile separation. Contrast directions remain case-specific.",
            "The two groups were chosen for textual contrast and persistence, not sampled.",
            "Some early and late windows use identical input and have zero change by design.",
        ],
        "verified_paired_rows": len(measurements),
        "identical_early_late_windows": identical,
        "conditions": conditions,
    }
    (HERE / "arc-scale-sensitivity.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    )
    return output


def draw_decomposition(conditions, *, mobile):
    import renewal_figures as plot

    plot.OUT = HERE / "specialist_figures"
    plot.QA = Path("/private/tmp/qotsa-arc-scale-qa")
    width = 388 if mobile else 1000
    pad = 19 if mobile else 30
    body = width - 2 * pad
    panel_width = body if mobile else (body - 18) / 2
    panel_height = 210
    ops = []
    title = "De dónde sale la varianza"
    y = plot.text(ops, pad, pad, title, body, font=23 if mobile else 29, weight="bold", gap=8)
    y = plot.text(
        ops, pad, y,
        "OpenAI large · redacción I. Cada barra descompone la varianza de las seis comparaciones.",
        body, font=13, color=plot.MUTED, gap=10,
    )
    y = plot.text(
        ops, pad, y, "Azul = dispersión dentro de los grupos",
        body, font=12, color=plot.BLUE, weight="bold", gap=1,
    )
    y = plot.text(
        ops, pad, y, "Verde = aporte de la diferencia entre las medias",
        body, font=12, color=plot.TEAL, weight="bold", gap=12,
    )
    for index, (metric, label) in enumerate((
        ("margin", "Cambio de margen"),
        ("unit_projection", "Cambio sobre un eje unitario"),
    )):
        condition = next(
            row for row in conditions
            if (row["encoder"], row["prototype_set"], row["metric"]) == ("large", "A", metric)
        )
        x = pad if mobile else pad + index * (panel_width + 18)
        top = y + index * (panel_height + 12) if mobile else y
        plot.box(ops, x, top, panel_width, panel_height)
        plot.text(ops, x + 14, top + 12, label, panel_width - 28, font=15, weight="bold")
        start = x + 76
        span = panel_width - 110
        for i, window in enumerate(WINDOWS):
            values = condition["windows"][window]
            line_y = top + 57 + i * 45
            within = values["within_group_variance"]
            between = values["between_group_variance"]
            total = values["variance"]
            inner_end = start + span * within / .012
            outer_end = start + span * (within + between) / .012
            lines = "línea" if window == 1 else "líneas"
            plot.text(ops, x + 14, line_y - 6, f"{window} {lines}", 59, font=11)
            plot.line(ops, start, line_y, inner_end, line_y, color=plot.BLUE, width=12)
            plot.line(ops, inner_end, line_y, outer_end, line_y, color=plot.TEAL, width=12)
            total_label = f"{total:.5f}".replace(".", ",")
            share = f"{values['between_group_fraction']:.0%}"
            plot.text(ops, start, line_y + 10, f"{total_label} total · {share} entre grupos",
                      span + 24, font=10, color=plot.MUTED)
        plot.text(ops, x + 14, top + 185, "El largo de la barra representa varianza.",
                  panel_width - 28, font=10, color=plot.MUTED)
    y += (2 * panel_height + 12 if mobile else panel_height) + 14
    y = plot.text(
        ops, pad, y,
        "Con una línea, predomina la diferencia entre los grupos. "
        "Las tres persistencias tienen entradas idénticas en ambos pasajes con esa ventana. "
        "Con tres líneas, el mayor aporte viene de diferencias dentro de los grupos. "
        "El patrón se mantiene al llevar cada eje a longitud uno.",
        body, font=13, color=plot.MUTED, gap=10,
    )
    plot.save(
        ops, width, y + 10, "arc-scale-decomposition" + ("-mobile" if mobile else ""),
        title, "Componentes dentro y entre los dos grupos de casos elegidos.", mobile=mobile,
    )


if __name__ == "__main__":
    result = build()
    if "--figures" in sys.argv[1:]:
        for mobile in (False, True):
            draw_decomposition(result["conditions"], mobile=mobile)
