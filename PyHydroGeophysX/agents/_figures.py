"""Which figures a report should carry, decided from the request.

The figure set is compared against what the request implies, so that a run
asking for water content does not end with resistivity figures only. The
request is read by the model - the same model that parses it for the rest of
the run - and turned into a set of *topics*. Topics are matched against the
figures whose data the run actually produced, and the result says three things
rather than one:

- ``draw``: figures to render, ordered so the requested topics come first.
- ``omitted``: figures deliberately left out, each with the reason, so a
  narrow request ("just the resistivity section") gets a short report instead
  of everything the code can plot.
- ``missing``: a topic the user asked about for which no data exists. It
  becomes a warning the user sees, rather than a silent absence in the figure
  list.

The asymmetry is deliberate and matches :mod:`PyHydroGeophysX.agents._intent`:
a topic is included on weak evidence and excluded only on explicit evidence.
Drawing a figure nobody asked for costs a scroll; omitting one they did ask for
is the failure this exists to prevent. So when the model cannot be reached, or
answers unusably, every available figure is drawn.
"""

import re
from typing import Any, Callable, Dict, List, Optional, Sequence

from PyHydroGeophysX._internal.utils import parse_json_object as _parse_json_object

#: Figure key -> the topic it belongs to and how to describe it. The keys are
#: the ones the report agent stores in its ``vis_files`` mapping. ``also``
#: names further topics, comma-separated, that the figure answers as well.
FIGURE_CATALOG: Dict[str, Dict[str, str]] = {
    "raw_apparent_resistivity": {
        "topic": "data",
        "caption": "Apparent resistivity of the surveys as read, each reading at the "
                   "midpoint of its four electrodes and a pseudo-depth of 0.19 of their "
                   "spread, on one colour scale: the data the inversion fitted.",
    },
    "baseline_resistivity": {
        "topic": "resistivity",
        "caption": "Recovered resistivity model for the baseline survey.",
    },
    "timelapse_all_resistivity": {
        "topic": "resistivity",
        "caption": "Recovered resistivity model for each survey, on a shared "
                   "colour scale.",
    },
    "timelapse_changes_percent": {
        "topic": "change",
        "caption": "Resistivity change relative to the baseline, as a percentage.",
    },
    "timelapse_changes_absolute": {
        "topic": "change",
        "caption": "Resistivity change relative to the baseline, in ohm-m.",
    },
    "timelapse_water_content": {
        "topic": "water_content",
        "caption": "Volumetric water content derived from each resistivity "
                   "model, on a shared colour scale.",
    },
    "water_content": {
        "topic": "water_content",
        "caption": "Volumetric water content derived from the resistivity model.",
    },
    # The uncertainty of a water content travels with it: it is drawn whenever
    # the water content is, whatever the request named.
    "water_content_uncertainty": {
        "topic": "water_content",
        "also": "uncertainty",
        "caption": "Standard deviation of the water-content estimate from the "
                   "Monte Carlo ensemble.",
    },
    "timelapse_water_content_uncertainty": {
        "topic": "water_content",
        "also": "uncertainty",
        "caption": "Standard deviation of the water content in each survey from the "
                   "Monte Carlo draws of the petrophysical parameters, on one colour "
                   "scale from zero. It is the uncertainty of each level; the "
                   "uncertainty of a change between surveys is the paired-draw "
                   "standard deviation in the Water Content section.",
    },
    "weather_comparison": {
        "topic": "climate",
        "also": "water_content",
        "caption": "Daily precipitation and mean air temperature over the monitoring "
                   "period, the surveys marked (top), and the change in section-mean water "
                   "content from the first survey, with error bars from the paired "
                   "Monte Carlo draws of the petrophysical parameters (bottom).",
    },
    "climate_correlation": {
        "topic": "climate",
        "caption": "Meteorological series over the monitoring period against "
                   "the recovered resistivity.",
    },
    "workflow_summary": {
        "topic": "workflow",
        "caption": "Summary of the workflow that produced this report.",
    },
}

#: The topic drawn whatever the request names: the measurements themselves.
ALWAYS_SHOWN = "data"

#: Topic -> what it means, for the prompt and for the warning text.
FIGURE_TOPICS: Dict[str, str] = {
    "data": "the measurements as read, before inversion",
    "resistivity": "the recovered resistivity model or section",
    "change": "how resistivity changed between surveys",
    "water_content": "water content, moisture or saturation",
    "uncertainty": "the uncertainty or spread of an estimate",
    "climate": "precipitation, temperature or other meteorological series",
    "workflow": "a diagram of the processing workflow itself",
}

FIGURES_PROMPT = """You decide which figures a geophysics report should show.

Read the request and answer with JSON only - no prose, no code fence:
{"topics": ["resistivity", "water_content"], "only_these": false,
 "style": {"size": null, "colormap": null, "length_unit": null}}

topics: the subjects the user wants to SEE plotted. Choose from:
- resistivity: the recovered resistivity model or section
- change: how resistivity changed between surveys
- water_content: water content, moisture or saturation
- uncertainty: the uncertainty or spread of an estimate
- climate: precipitation, temperature or other meteorological series
- workflow: a diagram of the processing workflow itself

Include a topic whenever the request asks for that quantity at all, whether or
not it says "plot" or "figure" - someone who asks you to estimate water content
wants to see it. If the request does not narrow things down, list the topics it
involves and leave the rest out.

only_these: true ONLY if the user explicitly limited what they want shown, for
example "just the resistivity section" or "no uncertainty plots". false in every
other case, including when you are unsure. Setting it true suppresses figures,
so set it true only on explicit instruction.

style: how the figures should look, when the request says. Every field is null
unless the request actually asks.
- size: "compact", "normal" or "large". Use it for "make the figures bigger",
  "smaller plots", "these are huge".
- colormap: a matplotlib colormap name the request asks for by name, such as
  "viridis" or "cividis". Do not invent one and do not choose on the user's
  behalf; an unrecognised name is ignored.
- length_unit: "ft" when the request wants distances and depths in feet
  ("in feet", "use ft", "imperial units", "英尺"); "m" when it asks for metres
  explicitly. Null otherwise.

The request may be in any language and may contain misspellings; judge what the
user means, not how they spelled it.

Request:
{request}"""


def llm_figure_topics(user_request: str, query: Callable[[str], str]
                      ) -> Optional[Dict[str, Any]]:
    """Ask the model which subjects the request wants plotted.

    Parameters
    ----------
    user_request : str
        The request in the user's own words, in any language.
    query : callable
        Takes a prompt and returns the model's reply. Anything it raises is
        treated as "no answer": a missing key or a failed call must not decide
        the figure set.

    Returns
    -------
    dict or None
        ``{"topics": set, "only_these": bool}``, or None when the model could
        not be reached or did not answer usably.

    Raises
    ------
    None

    Examples
    --------
    >>> reply = '{"topics": ["water_content"], "only_these": false}'
    >>> answer = llm_figure_topics('estimate water content', lambda p: reply)
    >>> sorted(answer['topics']), answer['only_these'], answer['style']
    (['water_content'], False, {})
    >>> llm_figure_topics('x', lambda p: 'no idea') is None
    True
    """
    if not str(user_request or "").strip():
        return None
    try:
        reply = query(FIGURES_PROMPT.replace("{request}", str(user_request)))
    except Exception:  # noqa: BLE001 - no key, no network, rate limit: all "no answer"
        return None
    answer = _parse_json_object(reply)
    if not isinstance(answer, dict):
        return None
    raw = answer.get("topics")
    if not isinstance(raw, (list, tuple)):
        return None
    topics = {str(t).strip().lower() for t in raw if str(t).strip().lower()
              in FIGURE_TOPICS}
    if not topics:
        return None
    return {"topics": topics, "only_these": bool(answer.get("only_these")),
            "style": _style_request(answer.get("style"))}


def _style_request(style: Any) -> Dict[str, Any]:
    """Style preferences the request expressed, in the shape the style reads.

    A colormap is not assigned to a quantity here: "use cividis" means the
    magnitude plots, since a diverging map is what a change plot needs and
    replacing it with a sequential one would hide the sign of the change.
    :func:`PyHydroGeophysX.agents._figstyle.style_from_config` drops anything
    it does not recognise, so a name the model invented changes nothing.

    Examples
    --------
    >>> _style_request({'size': 'large', 'colormap': 'cividis'})
    {'size': 'large', 'resistivity_cmap': 'cividis', 'water_content_cmap': 'cividis'}
    >>> _style_request({'size': None, 'colormap': None})
    {}
    >>> _style_request({'length_unit': 'ft'})
    {'length_unit': 'ft'}
    >>> _style_request('not a dict')
    {}
    """
    if not isinstance(style, dict):
        return {}
    out: Dict[str, Any] = {}
    size = style.get("size")
    if isinstance(size, str) and size.strip():
        out["size"] = size.strip().lower()
    colormap = style.get("colormap")
    if isinstance(colormap, str) and colormap.strip():
        out["resistivity_cmap"] = colormap.strip()
        out["water_content_cmap"] = colormap.strip()
    unit = style.get("length_unit")
    if isinstance(unit, str) and unit.strip():
        out["length_unit"] = unit.strip().lower()
    return out


#: Offline fallback for :func:`length_unit_from_text`: ways a request says
#: feet. The model reads the request when there is one; this only covers runs
#: without an API key.
_FEET_PATTERN = re.compile(
    r"(?<![a-z])(?:ft|feet|foot|imperial)(?![a-z])|英尺|英制", re.IGNORECASE)


def length_unit_from_text(user_request: str) -> Optional[str]:
    """``'ft'`` when a request asks for feet, else None - the offline fallback.

    Examples
    --------
    >>> length_unit_from_text("plot the ERT section in feet")
    'ft'
    >>> length_unit_from_text("深度用英尺表示")
    'ft'
    >>> length_unit_from_text("a soft clay layer") is None
    True
    """
    return "ft" if _FEET_PATTERN.search(str(user_request or "")) else None


def plan_figures(available: Sequence[str], user_request: str = "",
                 query: Optional[Callable[[str], str]] = None,
                 topics: Optional[Dict[str, Any]] = None) -> Dict[str, List[str]]:
    """Which figures to show, which to leave out, and which are missing.

    Parameters
    ----------
    available : sequence of str
        Figure keys the run actually produced, as stored in ``vis_files``.
    user_request : str, optional
        The request in the user's own words. Without it nothing can be judged,
        so every available figure is drawn.
    query : callable, optional
        The model, as taken by :func:`llm_figure_topics`. Omit to skip the
        model entirely - useful when the caller has already asked.
    topics : dict, optional
        An answer already obtained from :func:`llm_figure_topics`, to avoid a
        second call.

    Returns
    -------
    dict
        ``{"draw": [...], "omitted": [...], "missing": [...]}``. ``draw`` is
        ordered with the requested topics first. ``missing`` holds topic names,
        not figure keys: the user asked to see something the run has no data
        for, which is a fact about the run rather than about plotting.

    Raises
    ------
    None

    Examples
    --------
    >>> plan = plan_figures(['baseline_resistivity', 'timelapse_water_content'])
    >>> plan['draw']
    ['baseline_resistivity', 'timelapse_water_content']
    >>> asked = {'topics': {'water_content'}, 'only_these': True}
    >>> plan = plan_figures(['baseline_resistivity', 'timelapse_water_content'],
    ...                     topics=asked)
    >>> plan['draw'], plan['omitted']
    (['timelapse_water_content'], ['baseline_resistivity'])
    >>> plan = plan_figures(['baseline_resistivity', 'raw_apparent_resistivity'], topics=asked)
    >>> plan['draw'], plan['omitted']      # the data as read, first and always
    (['raw_apparent_resistivity'], ['baseline_resistivity'])
    >>> plan_figures([], topics={'topics': {'water_content'}, 'only_these': False})
    {'draw': [], 'omitted': [], 'missing': ['water_content']}
    >>> plan_figures(['timelapse_water_content_uncertainty'],
    ...              topics={'topics': {'uncertainty'}})['missing']   # it shows the spread
    []
    """
    keys = [k for k in available if k]
    if topics is None and query is not None:
        topics = llm_figure_topics(user_request, query)
    if not topics or not topics.get("topics"):
        # Nothing was established about intent, so nothing is suppressed.
        return {"draw": list(keys), "omitted": [], "missing": []}

    wanted = set(topics["topics"])
    only = bool(topics.get("only_these"))

    def topic_of(key: str) -> str:
        return FIGURE_CATALOG.get(key, {}).get("topic", "")

    def topics_of(key: str) -> set:
        entry = FIGURE_CATALOG.get(key, {})
        return {topic_of(key), *filter(None, entry.get("also", "").split(","))}

    # The data as read are always shown, first: they are what every other
    # figure was fitted to, whatever the request wanted to see.
    data = [k for k in keys if topic_of(k) == ALWAYS_SHOWN]
    keys = [k for k in keys if topic_of(k) != ALWAYS_SHOWN]
    requested = data + [k for k in keys if topics_of(k) & wanted]
    others = [k for k in keys if not topics_of(k) & wanted]
    draw = requested + ([] if only else others)
    omitted = others if only else []
    present = set().union(*map(topics_of, keys + data))
    missing = sorted(t for t in wanted if t not in present)
    return {"draw": draw, "omitted": omitted, "missing": missing}


def missing_figure_warnings(missing: Sequence[str]) -> List[str]:
    """One sentence per topic the user wanted to see and the run cannot show.

    Parameters
    ----------
    missing : sequence of str
        Topic names, as returned by :func:`plan_figures`.

    Returns
    -------
    list of str
        Warnings for the run's warning list, empty when nothing is missing.

    Raises
    ------
    None

    Examples
    --------
    >>> missing_figure_warnings(['water_content'])
    ['The request asked to see water content, moisture or saturation, but the run produced no data to plot for it.']
    >>> missing_figure_warnings([])
    []
    """
    return [f"The request asked to see {FIGURE_TOPICS.get(topic, topic)}, but "
            f"the run produced no data to plot for it."
            for topic in missing]
