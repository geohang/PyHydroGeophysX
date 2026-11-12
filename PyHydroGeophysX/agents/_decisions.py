"""The report section that hands the open questions to the geophysicist.

A computed number and a judgement the computation cannot make are different
things, and a report that mixes them leaves the reader to sort one from the
other. Every report therefore has a section, "Decisions for the geophysicist",
apart from the computed results, listing what this run could not settle: an
inversion the quality assessment did not pass, the uncertainty the changes were
not tested against, where the petrophysical relation does not fit, what the
temperature did. The survey reports of other
methods (TEM) add their own items through the same section.
"""

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

HEADING = "Decisions for the geophysicist"

INTRO = ("The computation does not settle the items below. Each needs a geophysicist's "
         "judgement before the results in this report are used.")


def decisions_section(items: Sequence[str]) -> str:
    """The section as Markdown, or "" when there is nothing to decide.

    >>> decisions_section([]) == ""
    True
    >>> decisions_section(["**A.** B."]).splitlines()[0]
    '## Decisions for the geophysicist'
    """
    items = [item for item in items if item]
    if not items:
        return ""
    lines = "\n".join(f"{number}. {item}" for number, item in enumerate(items, 1))
    return f"## {HEADING}\n\n{INTRO}\n\n{lines}\n"


def quality_item(evaluation: Optional[Mapping[str, Any]], chi2_values: Any = None) -> str:
    """An inversion the quality assessment did not pass: accepting it is a judgement.

    Empty without a score, or when the assessment passed.

    >>> item = quality_item({"status": "needs_review", "quality_score": 42.63,
    ...                      "quality_threshold": 70}, [133.052, 4.0801])
    >>> "42.6 out of 100, below the threshold of 70" in item and "4.08" in item
    True
    >>> quality_item({"status": "success", "quality_score": 81.0})
    ''
    """
    from ._chi2 import chi2_history

    evaluation = evaluation or {}
    score = evaluation.get("quality_score")
    if score is None or evaluation.get("status") == "success":
        return ""
    threshold = evaluation.get("quality_threshold")
    if threshold is None:
        outcome = "which does not pass the threshold configured for this workflow"
    elif float(score) < float(threshold):
        outcome = f"below the threshold of {float(threshold):g} configured for this workflow"
    else:
        outcome = (f"above the threshold of {float(threshold):g}, but the data fit or the "
                   f"physical plausibility falls short of its own minimum")
    history = chi2_history(chi2_values)
    fit = (f" The final chi-squared is {history[-1]:.2f}, against a target of 1."
           if history else "")
    return (f"**Inversion quality.** The automated quality assessment scored the inversion "
            f"{float(score):.1f} out of 100, {outcome}.{fit} The score is a heuristic built "
            f"from four checks: data fit, model smoothness, physical plausibility and "
            f"convergence. Whether to accept these models, or to change the data errors, the "
            f"regularisation or the mesh and invert again, is the geophysicist's call.")


def change_item(changes: Optional[Sequence[Mapping[str, Any]]],
                inversion_drawn: bool = False) -> str:
    """The section-mean changes with their paired-draw uncertainty, none called resolved.

    ``changes`` are the rows of ``water_content_change`` (survey 1 included,
    with zero change). Empty when there is no repeat survey.

    >>> rows = [{"survey": 1, "date": "2017-11-05", "change": 0.0, "paired_sd": 0.0},
    ...         {"survey": 2, "date": "2018-05-30", "change": 0.0107, "paired_sd": 0.0004}]
    >>> "+0.0107" in change_item(rows) and "resolved" in change_item(rows)
    True
    """
    repeats = [row for row in (changes or []) if int(row.get("survey", 0)) > 1]
    if not repeats:
        return ""
    values = [float(row["change"]) for row in repeats]
    sds = [float(row["paired_sd"]) for row in repeats]
    largest = max(repeats, key=lambda row: abs(float(row["change"])))
    when = f" on {largest['date']}" if largest.get("date") else f" in survey {largest['survey']}"
    span = (f"by {values[0]:+.4f} m³/m³" if len(values) == 1 else
            f"by {min(values):+.4f} to {max(values):+.4f} m³/m³ "
            f"(largest {float(largest['change']):+.4f}{when})")
    sd_span = (f"{sds[0]:.4f}" if len(sds) == 1 else f"{min(sds):.4f} to {max(sds):.4f}")
    covered = ("the petrophysical parameters and the inversion's linearised uncertainty"
               if inversion_drawn else "the petrophysical parameters only")
    left_out = ("the data errors beyond the inversion's linearisation and the temperature "
                "effect" if inversion_drawn else
                "the inversion error, the data errors and the temperature effect")
    return (f"**Uncertainty of the changes.** The section-mean water content changed from the "
            f"baseline {span}. The standard deviation of each change across paired Monte Carlo "
            f"draws (the same parameter draws in both surveys) is {sd_span} m³/m³; it covers "
            f"{covered}. The dominant error sources are not included: {left_out}. This "
            f"report therefore calls no change resolved. Whether a change exceeds those "
            f"errors is the geophysicist's call, for example from repeat or reciprocal "
            f"measurements or a synthetic test with the same noise.")


def capped_item(capped: Optional[Mapping[str, Any]], n_surveys: int = 1) -> str:
    """Where the relation gives a saturation above 1, so the petrophysical model needs review.

    >>> capped = {"any": True, "surveys": [{"survey": 1, "cells": 101, "n_cells": 832,
    ...           "fraction": 0.1214}], "min_fraction": 0.1214, "max_fraction": 0.1214}
    >>> "12.1%" in capped_item(capped)
    True
    >>> capped_item({"any": False, "surveys": []})
    ''
    """
    if not capped or not capped.get("any"):
        return ""
    rows = capped.get("surveys") or []
    first = rows[0] if rows else {}
    where = (f"{100 * float(first.get('fraction', 0)):.1f}% of the cells "
             f"({first.get('cells')} of {first.get('n_cells')})")
    if len(rows) > 1:
        where += (f" in the first survey, {100 * float(capped['min_fraction']):.1f}% to "
                  f"{100 * float(capped['max_fraction']):.1f}% across the {len(rows)} surveys")
    return (f"**Petrophysical model.** The relation gives a saturation above 1, capped at 1, "
            f"in {where} (cells capped in at least half of the Monte Carlo draws). There the "
            f"inverted resistivity is lower than the relation allows at full saturation: the "
            f"relation does not fit the inverted resistivity, and the water content reported "
            f"there is the porosity, not an estimate. The petrophysical model (its parameters, "
            f"layering and surface conduction) needs the geophysicist's review before the "
            f"water content in those cells is used.")


def temperature_item(weather: Optional[Mapping[str, Any]]) -> str:
    """The air temperature over the surveys, the surveys after frost, and the correction it needs.

    Empty without weather data, or when the models were corrected for
    temperature.

    >>> item = temperature_item({"temperature_range_c": [-9.4, 10.5], "n_surveys": 7,
    ...                          "after_frost": ["2017-11-05"], "temperature_days": 7})
    >>> "-9.4 to 10.5" in item and "soil-temperature record" in item
    True
    """
    if not weather or weather.get("temperature_corrected"):
        return ""
    span = weather.get("temperature_range_c")
    days = weather.get("temperature_days") or 7
    n = int(weather.get("n_surveys") or 0)
    frost = list(weather.get("after_frost") or [])
    if not span:
        return ""
    low, high = (float(v) for v in span)
    text = ("**Temperature.** The mean air temperature over the "
            f"{days} days before " + (f"the survey was {low:.1f} °C" if n == 1 else
                                      f"each survey ranged from {low:.1f} to {high:.1f} °C"))
    if frost:
        text += (f"; {len(frost)} of {n} surveys ({', '.join(frost)}) followed a day with a "
                 f"mean air temperature below 0 °C, so the ground may have been frozen"
                 if n > 1 else "; the survey followed a day with a mean air temperature "
                 "below 0 °C, so the ground may have been frozen")
    text += (". The models are not corrected for temperature, and resistivity changes by "
             "about 2% per °C, more where the ground freezes. A ground-temperature correction "
             "is recommended; it needs a soil-temperature record at the site, through the "
             "depths the survey resolves and over the survey dates.")
    return text


def ert_decisions(results: Optional[Mapping[str, Any]],
                  weather: Optional[Mapping[str, Any]] = None,
                  evaluation: Optional[Mapping[str, Any]] = None) -> List[str]:
    """The items an ERT report hands to the geophysicist, in order.

    ``evaluation`` is the ERT quality assessment; it counts only beside ERT
    inversion results, as other methods are scored by other checks.
    """
    if not results:
        evaluation = None
    results = results or {}
    steps = results.get("time_lapse_water_content") or []
    drawn = bool(results.get("inversion_uncertainty")) or bool(
        steps and isinstance(steps[0], Mapping) and steps[0].get("inversion_uncertainty"))
    changes = results.get("water_content_change")
    if not changes and len(steps) > 1:
        changes = paired_changes(steps)
    return [item for item in (
        quality_item(evaluation, results.get("chi2_values")),
        change_item(changes, drawn),
        capped_item(results.get("saturation_capped"), len(steps) or 1),
        temperature_item(weather),
    ) if item]


def paired_changes(steps: Sequence[Mapping[str, Any]],
                   dates: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Changes from the first survey with their paired-draw sd, from per-draw section means.

    >>> steps = [{"section_mean_draws": [0.20, 0.22]}, {"section_mean_draws": [0.21, 0.23]}]
    >>> [round(row["change"], 3) for row in paired_changes(steps)]
    [0.0, 0.01]
    """
    if not steps:
        return []
    base = np.asarray(steps[0].get("section_mean_draws"), dtype=float).ravel()
    rows = []
    for index, step in enumerate(steps):
        draws = np.asarray(step.get("section_mean_draws"), dtype=float).ravel()
        if not draws.size or draws.size != base.size:
            continue
        difference = draws - base
        rows.append({"survey": index + 1,
                     "date": dates[index] if dates and index < len(dates) else "",
                     "section_mean": float(np.mean(draws)), "level_sd": float(np.std(draws)),
                     "change": float(np.mean(difference)),
                     "paired_sd": float(np.std(difference)), "draws": int(draws.size)})
    return rows
