"""What the user asked for, and whether the run actually produced it.

A workflow that quietly drops a requested product is worse than one that fails:
the report still looks complete, so nobody checks. This module is the guard
against that. A request such as

    "help me processs ERT data and estimate the water conent"

must produce water content or a statement that it was not delivered. Two
things have to hold for that:

1. Intent is not decided by substring matching against a keyword list alone:
   the typo "conent" matches none of the phrases - not ``water content``, not
   ``moisture``, nothing - and the workflow would read "no".
2. Every branch of a workflow that can be asked for a product has the step
   that makes it; intent read correctly is not enough if no step follows.

Reading intent is a job for the model, not for a phrase list: a list only ever
recognises the wordings someone thought of in advance, and "I want to know how
wet the soil is" is not on it. :func:`llm_deliverables` is therefore the primary
path - the request parser asks the model one small structured question and the
answer becomes ``convert_to_water_content`` on the config.

Matching remains underneath it, for runs with no API key and for calls that
fail. :func:`wants_water_content` resolves in that order: the explicit flag, then
supplied parameters, then *fuzzy* phrase matching that survives a typo and
covers Chinese as well as English. Where it is genuinely ambiguous it answers
yes, because computing a product nobody wanted costs some time while skipping
one somebody asked for costs them the result.

:func:`unmet_requests` addresses the second failure, as a safety net that does
not care which branch ran or how intent was decided: it compares what was asked
for against what came back, and names anything missing so the caller can warn
instead of claiming success.
"""

import contextvars
import re
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# Models wrap JSON in prose or a code fence often enough that requiring a bare
# object would throw away good answers.
from PyHydroGeophysX._internal.utils import parse_json_object as _parse_json_object

#: Phrases that mean "convert resistivity to water content". Matched fuzzily,
#: so near-misses and ordinary misspellings still count.
WATER_CONTENT_PHRASES = (
    "water content", "watercontent", "moisture", "saturation", "petrophysics",
    "petrophysical", "archie", "porosity", "rho_sat", "soil water",
    # The user writes requests in Chinese as often as English. These are matched
    # as plain substrings; the fuzzy path below is word-based and does not apply
    # to a script without spaces between words.
    "含水量", "含水率", "水分", "饱和度", "岩石物理",
)

#: Phrases that mean "stop at the resistivity model".
RESISTIVITY_ONLY_PHRASES = (
    "ert inversion only", "resistivity only", "just inversion", "only invert",
    "inversion only", "resistivity imaging", "只做反演", "只要电阻率",
)

#: How close a phrase in the request has to be to count as a match. 0.85 accepts
#: "water conent" (0.96 against "water content") and ordinary plural or spacing
#: differences, while still rejecting unrelated words.
_SIMILARITY = 0.85


def _mentions(text: str, phrases) -> bool:
    """Whether ``text`` contains any of ``phrases``, tolerating a typo.

    Exact substring first, then a sliding comparison over word windows of the
    same length as each phrase, so a misspelling inside an otherwise matching
    phrase still registers.
    """
    lowered = (text or "").lower()
    if any(phrase in lowered for phrase in phrases):
        return True
    words = lowered.replace("-", " ").split()
    for phrase in phrases:
        span = len(phrase.split())
        for start in range(len(words) - span + 1):
            window = " ".join(words[start:start + span])
            if SequenceMatcher(None, window, phrase).ratio() >= _SIMILARITY:
                return True
    return False


#: Words that rule out the term right after them ("not TDEM", "no seismic").
NEGATIONS = ("no", "not", "without", "except", "excluding", "skip", "never", "nor",
             "don't", "dont", "doesn't", "isn't")
#: Two-word phrases that do the same ("ERT instead of TDEM").
_NEGATION_PHRASES = ("instead of", "rather than")
#: The same in Chinese, matched immediately before the term. Not "除了":
#: "除了TDEM之外，还要…" means besides as often as it means except.
_NEGATIONS_ZH = ("不", "不要", "不用", "无", "没有", "非", "别",
                 "不需要", "无需", "不做", "不必", "不进行")
#: Questions and suggestions that end in a negation and rule nothing out:
#: "要不TDEM也做一下" (how about TDEM too), "有没有TDEM数据" (is there any).
_NOT_NEGATIONS_ZH = ("要不", "有没有", "是不是", "能不能", "可不可以")
#: Where a clause ends. A negation does not reach past it: in "No ERT, TDEM
#: only" the "No" is about ERT.
_CLAUSE_END = re.compile(r"[,;:!?，。；：！？]|\.(?=\s|$)")
#: A refusal written after the term that ends its clause: "TDEM is not needed.",
#: "TDEM数据不需要，…". In "TDEM不需要单独处理" (needs no separate processing)
#: or "TDEM不要忘了" (do not forget it) the negation is of what follows.
_NEGATED_AFTER = re.compile(
    r"\s*(?:(?:data|files?|soundings?|surveys?)\s+)?"
    r"(?:(?:is|are)\s+not|isn't|aren't|not)\s+(?:needed|required|necessary|wanted)"
    r"(?:\s+(?:here|now|anymore|either|for\s+(?:this|now)\b[\w\s]*?))?"
    r"(?=\s*(?:$|[,;:!?，。；：！？]|\.(?:\s|$)))"
    r"|\s*(?:数据|文件)?\s*就?(?:不需要|不用|不要|无需|不做|不必)(?:做|处理|反演)?[了的啦吧]?"
    r"(?=\s*(?:$|[,;:!?，。；：！？.]))")


def names_unnegated(text: str, term: str, prefix: bool = False) -> bool:
    """Whether ``text`` names ``term`` other than to rule it out.

    A substring test reads "ERT on line2.dat, not TDEM" as a request for TDEM.
    An occurrence counts unless, within its own clause, one of the three words
    before it is a negation ("not only" and "don't forget" are not), the two
    before are "instead of" or "rather than", a Chinese negation immediately
    precedes it, or a refusal follows it and ends the clause ("TDEM is not
    needed.", "TDEM不需要，"). Reading a refusal where there is none drops a
    product the user asked for, so the refusals are read narrowly. The term
    must stand as a word; with ``prefix`` it may begin a longer one ("seismic"
    in "seismics" or "SeismicAgent").

    Examples
    --------
    >>> names_unnegated("Invert the TDEM sounding", "tdem")
    True
    >>> names_unnegated("ERT on line2.dat, not TDEM", "tdem")
    False
    >>> names_unnegated("Do not use TDEM here", "tdem")
    False
    >>> names_unnegated("不要TDEM，只做ERT", "tdem")
    False
    >>> names_unnegated("只做ERT反演，不需要TDEM", "tdem")
    False
    >>> names_unnegated("Invert a.ohm. TDEM is not needed.", "tdem")
    False
    >>> names_unnegated("Run ERT instead of TDEM", "tdem")
    False
    >>> names_unnegated("Use TDEM instead of ERT", "tdem")
    True
    >>> names_unnegated("no seismic, but a TDEM file", "tdem")
    True
    >>> names_unnegated("No ERT, TDEM only: sounding.csv", "tdem")
    True
    >>> names_unnegated("TDEM不需要单独处理，和ERT一起反演", "tdem")
    True
    >>> names_unnegated("Don't forget the TDEM sounding", "tdem")
    True
    >>> names_unnegated("Run the SeismicAgent", "seismic", prefix=True)
    True
    >>> names_unnegated("an aseismic site", "seismic", prefix=True)
    False
    """
    lowered = str(text or "").lower()
    target = term.lower()
    ending = "" if prefix else r"(?![a-z0-9])"
    for match in re.finditer(r"(?<![a-z0-9])" + re.escape(target) + ending, lowered):
        before = _CLAUSE_END.split(lowered[max(0, match.start() - 40):match.start()])[-1]
        words = re.findall(r"[a-z']+", before)
        if (any(word in NEGATIONS for word in words[-3:])
                and words[-2:] != ["not", "only"] and "forget" not in words[-3:]):
            continue
        if " ".join(words[-2:]) in _NEGATION_PHRASES:
            continue
        chinese = before.rstrip()
        if chinese.endswith(_NEGATIONS_ZH) and not chinese.endswith(_NOT_NEGATIONS_ZH):
            continue
        if _NEGATED_AFTER.match(lowered, match.end()):
            continue
        return True
    return False


def names_tdem(text: str) -> bool:
    """Whether ``text`` asks for TDEM, under any of the names a request uses.

    Examples
    --------
    >>> names_tdem("Invert a.ohm and the TEM sounding")
    True
    >>> names_tdem("a time-domain electromagnetics survey in tem.csv")
    True
    >>> names_tdem("ERT only, not TDEM; check the system temperature")
    False
    >>> names_tdem("处理TEM2Go数据"), names_tdem("瞬变电磁数据反演")
    (True, True)
    """
    return (names_unnegated(text, "tdem") or names_unnegated(text, "tem")
            # The instruments by name: "TEM2Go" is not the word "TEM".
            or names_unnegated(text, "tem2go") or names_unnegated(text, "ttem")
            or names_unnegated(text, "瞬变电磁")
            or names_unnegated(text, "time-domain electromagnetic", prefix=True)
            or names_unnegated(text, "transient electromagnetic", prefix=True))


def names_gravmag(text: str) -> Optional[str]:
    """``'gravity'``, ``'magnetics'`` or None: the potential field a request asks for.

    None also when it names both, since a run takes one station file and the
    file's own header then decides. "Magnetotelluric" and "electromagnetic" are
    not magnetics.

    Examples
    --------
    >>> names_gravmag("invert the Bouguer gravity anomaly in stations.csv")
    'gravity'
    >>> names_gravmag("process the aeromagnetic survey")
    'magnetics'
    >>> names_gravmag("invert the magnetotelluric sites and the electromagnetic sounding") is None
    True
    >>> names_gravmag("重力数据反演"), names_gravmag("航磁数据处理")
    ('gravity', 'magnetics')
    """
    gravity = (any(names_unnegated(text, term, prefix=True)
                   for term in ("gravity", "gravimetr", "bouguer"))
               or names_unnegated(text, "重力"))
    magnetic = (any(names_unnegated(text, term, prefix=True)
                    for term in ("magnetic", "aeromagnetic", "magnetometer"))
                or any(names_unnegated(text, term) for term in ("磁法", "磁测", "航磁", "磁异常")))
    if gravity == magnetic:
        return None
    return "gravity" if gravity else "magnetics"


def names_gpr(text: str) -> bool:
    """Whether ``text`` asks for ground-penetrating radar, under the names a request uses.

    The fallback for a request no model read; with a model, its ``gpr`` aspect
    decides. "Radar" alone is not enough: radar rainfall is climate data.

    Examples
    --------
    >>> names_gpr("process the GPR line in line1.sgy")
    True
    >>> names_gpr("a ground-penetrating radar survey"), names_gpr("探地雷达数据处理")
    (True, True)
    >>> names_gpr("ERT only, no GPR")
    False
    >>> names_gpr("use the radar rainfall for the site")
    False
    """
    return (names_unnegated(text, "gpr") or names_unnegated(text, "georadar", prefix=True)
            or names_unnegated(text, "radargram", prefix=True)
            or any(names_unnegated(text, term, prefix=True)
                   for term in ("ground-penetrating radar", "ground penetrating radar",
                                "ground probing radar"))
            or any(names_unnegated(text, term) for term in ("探地雷达", "地质雷达", "雷达剖面")))


#: Words that ask for the survey in plan view rather than along its lines.
_SPATIAL_TERMS = ("spatial", "plan view", "plan-view", "map view", "depth slice", "depth-slice",
                  "horizontal slice", "lateral distribution", "distribution map")
_SPATIAL_TERMS_ZH = ("空间分布", "空间", "平面", "地图", "切片", "分布图", "展布")


def wants_spatial_map(config: Any) -> bool:
    """Whether the request asks for the spatial (plan-view) distribution of a property.

    ``config`` is the workflow configuration, read for ``user_request`` and an
    explicit ``spatial_maps``, or the request text itself.

    Examples
    --------
    >>> wants_spatial_map("help me process the TEM2go data and give me spatial resistivity")
    True
    >>> wants_spatial_map("给出电阻率的空间分布"), wants_spatial_map("plot depth slices on a map")
    (True, True)
    >>> wants_spatial_map("invert the line and show the section")
    False
    >>> wants_spatial_map({"user_request": "invert it", "spatial_maps": True})
    True
    """
    if isinstance(config, Mapping):
        if config.get("spatial_maps") is not None:
            return bool(config.get("spatial_maps"))
        text = str(config.get("user_request") or config.get("request") or "")
    else:
        text = str(config or "")
    return (any(names_unnegated(text, term, prefix=True) for term in _SPATIAL_TERMS)
            or names_unnegated(text, "map") or names_unnegated(text, "maps")
            or any(names_unnegated(text, term) for term in _SPATIAL_TERMS_ZH))


#: "mt" or "amt" in any case but the upper one: "Mt." is a mountain, "MT" the method.
_NOT_MT = re.compile(r"(?<![A-Za-z0-9])(?!A?MT(?![A-Za-z0-9]))[Aa]?[Mm][Tt](?![A-Za-z0-9])")


def names_mt(text: str) -> bool:
    """Whether ``text`` asks for magnetotellurics, under any of the names a request uses.

    Examples
    --------
    >>> names_mt("Invert the MT sites in edi/")
    True
    >>> names_mt("an AMT sounding beside the well")
    True
    >>> names_mt("大地电磁测深数据反演")
    True
    >>> names_mt("ERT only, no MT")
    False
    >>> names_mt("the survey on Mt. Hood")
    False
    """
    text = str(text or "")
    upper_only = _NOT_MT.sub("--", text)
    return (names_unnegated(upper_only, "mt") or names_unnegated(upper_only, "amt")
            or names_unnegated(text, "magnetotelluric", prefix=True)
            or names_unnegated(text, "大地电磁"))


def infer_instrument(text: str) -> Optional[str]:
    """The ERT instrument that ``text`` names, or ``None`` when it names none.

    Used for a request and for a data file's header alike: both mention the
    instrument by name, and both contain ordinary words that hold one. The names
    are therefore matched as whole words - "existing" holds "sting", "compares"
    "ares", "Albert" "bert" and "Canadas" "das", and a substring test read each
    of those as an instrument, so a file was handed to the wrong reader. The
    boundaries are ASCII, so a name written straight into Chinese text
    ("用Syscal测的") still counts.

    Parameters
    ----------
    text : str
        A request, or the opening lines of a data file.

    Returns
    -------
    str or None
        The canonical instrument name the loaders use.

    Examples
    --------
    >>> infer_instrument("DAS-1 data")
    'DAS-1'
    >>> infer_instrument("invert the existing survey; Albert compares Canadas lines") is None
    True
    >>> infer_instrument("用SuperSting测的数据")
    'Sting'
    >>> infer_instrument("ABEM Terrameter LS 2")
    'ABEM-Lund'
    """
    lower = (text or "").lower()

    def named(word: str, prefix: bool = False) -> bool:
        ending = "" if prefix else r"(?![a-z0-9])"
        return re.search(r"(?<![a-z0-9])" + word + ending, lower) is not None

    # The company's name, not the word "subsurface", which half of all
    # requests contain.
    if re.search(r"sub\s*surface[\s-]*insight|subinsight", lower):
        return "Subsurface Insights"
    if named("abem") or named("terr?ameters?"):
        return "ABEM-Lund"
    if named("syscal", prefix=True):
        return "Syscal"
    if named("e4d"):
        return "E4D"
    if named("das"):
        return "DAS-1"
    if named("(?:py)?bert"):
        return "BERT"
    if named(r"(?:super\s*)?sting"):
        return "Sting"
    if named("ares"):
        return "ARES"
    if named(r"protocol\s*dc"):
        return "Protocol DC"
    # The word "prime" alone is ordinary English; BGS's name, a PRIME .tab's
    # own header line or RESIMGR is not.
    if named(r"bgs[\s-]*prime") or named("resimgr") or re.search(r"#\s*prime\s*:", lower):
        return "PRIME/RESIMGR"
    return None


def wants_water_content(config: Dict[str, Any]) -> bool:
    """Whether this run should convert resistivity to water content.

    Parameters
    ----------
    config : dict
        Workflow configuration. ``convert_to_water_content`` is honoured first
        when present (the request parser or the user set it deliberately), then
        non-empty ``petrophysical_params`` or ``layer_params`` (parameters
        given per named layer), then the wording of ``user_request``.

    Returns
    -------
    bool
        True when the product was asked for, explicitly or in words.

    Raises
    ------
    None

    Examples
    --------
    >>> wants_water_content({"user_request": "estimate the water conent"})
    True
    >>> wants_water_content({"user_request": "just inversion, no conversion"})
    False
    >>> wants_water_content({"user_request": "帮我算含水量"})
    True
    >>> wants_water_content({"convert_to_water_content": False,
    ...                      "user_request": "water content please"})
    False
    >>> wants_water_content({"layer_params": {"regolith": {"n_range": [1.3, 2.2]}}})
    True
    """
    explicit = config.get("convert_to_water_content")
    if explicit is not None:
        return bool(explicit)
    params = config.get("petrophysical_params") or config.get("layer_params") or {}
    if params:
        return True
    request = str(config.get("user_request", ""))
    # Asymmetric on purpose. Recognising a request is fuzzy, because missing one
    # costs the user their result; recognising a refusal is exact, because a
    # false positive there skips the deliverable - which is the whole failure
    # this module exists to prevent. ("resistivity to" scores 0.87 against
    # "resistivity only", which is close enough to have silently opted a user
    # out of the product they asked for in the same sentence.)
    if any(phrase in request.lower() for phrase in RESISTIVITY_ONLY_PHRASES):
        return False
    return _mentions(request, WATER_CONTENT_PHRASES)


#: Words that mean "bring meteorology into this" when no flag says. Matched as
#: whole words, unlike the water-content phrases: "weather" inside "weathered
#: bedrock" or "the weathering front" is geology, and a fuzzy comparison scores
#: "weathered" 0.875 against it. The Chinese ones are plain substrings.
CLIMATE_PHRASES = (
    "climate", "climatic", "precipitation", "rainfall", "rain", "weather",
    "meteorology", "meteorological", "evapotranspiration", "temperature",
    "snowmelt", "snowfall", "daymet", "open-meteo", "era5",
    "气象", "降水", "降雨", "蒸散", "气温", "融雪",
)

#: The long words, where a misspelling is still read as the word: nothing else
#: in a survey request comes within the similarity threshold of them.
_CLIMATE_LONG_WORDS = ("precipitation", "evapotranspiration", "meteorology",
                       "meteorological")

#: A temperature *correction* of the resistivity reads the ground's temperature
#: from a logger or a model; it is not a request for weather data, and matching
#: "temperature" in it switched the climate step on for every corrected series.
_TEMPERATURE_CORRECTION = re.compile(
    r"temperature[\s-]*(?:correct|compensat|normali[sz]|adjust)\w*"
    r"|(?:correct|compensat|normali[sz]|adjust)\w*(?:\s+\w+){0,4}?\s+(?:for|to)\s+"
    r"(?:the\s+|a\s+)?(?:\w+\s+)?temperature"
    r"|reference\s+temperature",
    re.IGNORECASE)


def _names_climate(request: str) -> bool:
    """Whether the wording of ``request`` asks for meteorological data."""
    text = _TEMPERATURE_CORRECTION.sub(" ", (request or "").lower())
    for phrase in CLIMATE_PHRASES:
        if not phrase.isascii():
            if phrase in text:
                return True
        elif re.search(rf"(?<![a-z0-9]){re.escape(phrase)}s?(?![a-z0-9])", text):
            return True
    return any(SequenceMatcher(None, word, phrase).ratio() >= _SIMILARITY
               for word in re.findall(r"[a-z]{8,}", text)
               for phrase in _CLIMATE_LONG_WORDS)


def wants_climate(config: Dict[str, Any]) -> bool:
    """Whether this run should retrieve and correlate meteorological data.

    Parameters
    ----------
    config : dict
        Workflow configuration. ``use_climate``, when present, decides - the
        request parser's model or the user set it. Otherwise a supplied
        ``climate_config`` means yes, and last the wording of ``user_request``
        is read, whole words only.

    Returns
    -------
    bool
        True when meteorological integration was asked for.

    Raises
    ------
    None

    Examples
    --------
    >>> wants_climate({"use_climate": True})
    True
    >>> wants_climate({"user_request": "compare the changes against rainfall"})
    True
    >>> wants_climate({"user_request": "just invert the surveys"})
    False
    >>> wants_climate({"user_request": "map the depth to weathered bedrock"})
    False
    >>> wants_climate({"user_request": "time-lapse ERT with temperature correction"})
    False
    >>> wants_climate({"use_climate": False, "user_request": "compare with rainfall"})
    False
    """
    explicit = config.get("use_climate")
    if explicit is not None:
        # A decision is not outvoted by a keyword: an explicit False must not
        # fall through to the matching below, or the step would run whenever
        # the wording said "weather" or "temperature" in any sense.
        return bool(explicit)
    if config.get("climate_config"):
        return True
    return _names_climate(str(config.get("user_request", "")))


def climate_blocker(config: Dict[str, Any]) -> Optional[str]:
    """Why meteorological data cannot be retrieved, in the user's terms.

    The reanalysis is sampled at a point, so a position is required. A survey in a local
    coordinate frame has none - the electrode "y" values are elevations, not
    latitudes - and that is a fixable situation the user can only act on if they
    are told which piece is missing.

    Parameters
    ----------
    config : dict
        Workflow configuration.

    Returns
    -------
    str or None
        A sentence naming the obstacle, or None when nothing blocks retrieval.

    Raises
    ------
    None

    Examples
    --------
    >>> climate_blocker({"climate_config": {"coords": [-106.2, 41.4]}}) is None
    True
    >>> climate_blocker({"crs": "local"})
    'no site coordinates: the survey is in a local coordinate frame (crs="local"), which carries no longitude or latitude, and the request did not name the site'
    >>> climate_blocker({"crs": "local", "site_location": "Nowhere Creek"})
    'no site coordinates: the site was given as "Nowhere Creek" but that name could not be resolved to a position'
    """
    from ._geocode import coords_from_config

    if coords_from_config(config) is not None:
        return None
    crs = str(config.get("crs", "") or "").strip().lower()
    place = str(config.get("site_location", "") or "").strip()
    if place:
        # A name was read from the request but did not resolve, which is a
        # different problem from never having said where the site is.
        detail = (f'the site was given as "{place}" but that name could not be '
                  "resolved to a position")
    elif crs in ("local", "none", ""):
        detail = (f'the survey is in a local coordinate frame (crs="{crs or "unset"}"), '
                  "which carries no longitude or latitude, and the request did not "
                  "name the site")
    else:
        detail = (f'the survey coordinates are in "{crs}" but no site longitude and '
                  "latitude were supplied or resolved")
    return f"no site coordinates: {detail}"


#: What each product a request can name is called in a report.
PRODUCTS = {"water_content": "Water content", "climate": "Meteorological data",
            "weather_comparison": "Comparison with the weather",
            "spatial_map": "Plan-view maps"}


def unmet_products(config: Dict[str, Any], results: Dict[str, Any],
                   why: Optional[Dict[str, str]] = None) -> List[Tuple[str, Optional[str]]]:
    """``(product, reason)`` for each product the request named and the results lack.

    ``product`` is a key of :data:`PRODUCTS`. ``reason`` is the caller's, from
    ``why``, when it knows one - a failed step's error, say; otherwise, for
    meteorological data, the obstacle :func:`climate_blocker` finds, and None.

    Examples
    --------
    >>> unmet_products({"user_request": "estimate water content"}, {},
    ...                why={"water_content": "no resistivity model was recovered"})
    [('water_content', 'no resistivity model was recovered')]
    >>> unmet_products({"use_climate": True, "climate_config": {"coords": [-106.2, 41.4]}}, {})
    [('climate', None)]

    A series retrieved is not the comparison the request asked for. A caller
    whose results can hold one passes ``weather_comparison``, None when missing:

    >>> unmet_products({"use_climate": True},
    ...                {"climate_data": {"metadata": {}}, "weather_comparison": None})
    [('weather_comparison', None)]
    """
    missing: List[Tuple[str, Optional[str]]] = []
    if not isinstance(results, dict):
        return missing
    why = why or {}
    if wants_water_content(config):
        produced = (results.get("water_content_mean") is not None
                    or results.get("water_content") is not None
                    or bool(results.get("petrophysics_results"))
                    or bool(results.get("time_lapse_water_content")))
        if not produced:
            missing.append(("water_content", why.get("water_content")))
    if wants_climate(config) and not results.get("climate_data"):
        missing.append(("climate", why.get("climate") or climate_blocker(config)))
    elif (wants_climate(config) and "weather_comparison" in results
          and not results.get("weather_comparison")):
        missing.append(("weather_comparison", why.get("weather_comparison")))
    # Asked of a sounding survey only: an ERT line answers "spatial" with its
    # section, and would otherwise be reported short of a map it never drew.
    if results.get("survey") and wants_spatial_map(config) and not results.get("map_figure"):
        missing.append(("spatial_map", why.get("spatial_map")))
    return missing


def unmet_requests(config: Dict[str, Any], results: Dict[str, Any],
                   why: Optional[Dict[str, str]] = None) -> List[str]:
    """Products the request named that the results do not contain.

    The safety net, deliberately independent of which workflow branch ran: it
    reads the request and the finished results, not the plan. A caller turns
    each entry into a warning so the run is not reported as a clean success.

    Parameters
    ----------
    config : dict
        Workflow configuration, including ``user_request``.
    results : dict
        The finished workflow results.
    why : dict, optional
        Why each product is missing, by :data:`PRODUCTS` key, when the caller
        knows. A sentence that says only that a product is missing leaves the
        user nothing to act on.

    Returns
    -------
    list of str
        One plain-English sentence per missing product, with its reason when
        one is known; empty when the run delivered everything it was asked for.

    Raises
    ------
    None

    Examples
    --------
    >>> unmet_requests({"user_request": "estimate water content"}, {"status": "success"})
    ['Water content was requested but this run produced none.']
    >>> unmet_requests({"user_request": "invert the ERT data"}, {"status": "success"})
    []
    >>> unmet_requests({"user_request": "water content"}, {},
    ...                why={"water_content": "the TDEM inversion failed."})
    ['Water content was requested but this run produced none: the TDEM inversion failed.']
    """
    sentences: List[str] = []
    for product, reason in unmet_products(config, results, why):
        reason = str(reason or "").strip().rstrip(".")
        if product == "water_content":
            sentences.append("Water content was requested but this run produced none"
                             + (f": {reason}." if reason else "."))
        elif product == "weather_comparison":
            sentences.append("A comparison with the weather was requested; the series was "
                             "retrieved but not compared with the surveys"
                             + (f": {reason}." if reason else "."))
        elif product == "spatial_map":
            sentences.append("Plan-view maps of the spatial distribution were requested but "
                             "none were drawn" + (f": {reason}." if reason else "."))
        else:
            sentences.append("Meteorological data were requested but none were "
                             "retrieved" + (f" ({reason})." if reason else "."))
    return sentences


#: What the model is asked about the request. Deliberately small and closed: one
#: question, a fixed answer shape, and an explicit "not stated" option so the
#: model is never pushed into guessing. Phrased to survive misspellings and any
#: language, which is the whole reason this beats a keyword list.
DELIVERABLES_PROMPT = """You decide which products a geophysics user is asking for.

Read the request and answer with JSON only - no prose, no code fence:
{"water_content": true, "resistivity_only": false, "site_location": null,
 "spatial_map": false, "length_unit": null,
 "aspects": {"climate": false, "fusion": false, "tdem": false,
             "seismic": false, "hydro_model": false, "gpr": false}}

Fields:
- water_content: true if they want water content, moisture, saturation or a
  petrophysical conversion estimated from the resistivity. false if they clearly
  do not want it. null if the request does not say either way.
- resistivity_only: true if they explicitly want to stop at the resistivity
  model and not convert it. Otherwise false.
- spatial_map: true if they want a property shown in plan view - its spatial
  distribution on a map, depth slices, how it varies across the area. false if
  they want sections along the lines only, or do not ask for maps.
- length_unit: "ft" if they want lengths and depths in feet, "m" if they ask for
  metres, null if they do not say. A place name such as "Imperial Valley" is not
  a request for feet.
- site_location: the place the survey is from, as a NAME a map service could
  look up - "Medicine Bow, Wyoming", "Reynolds Creek, Idaho". null if the
  request does not say where. Do NOT give latitude or longitude: a name that is
  looked up can be checked, a remembered coordinate cannot.
- aspects: which topics this request involves, so that only the matching
  configuration is extracted. Each is true or false:
    climate     - meteorological data: precipitation, air temperature, PET, snow
                  (a temperature correction of the resistivity is not climate)
    fusion     - combining two or more geophysical methods in one interpretation
    tdem        - time-domain or transient electromagnetic soundings
    seismic     - seismic refraction, travel times, velocity models
    hydro_model - outputs of a hydrological model such as MODFLOW or ParFlow
    gpr         - ground-penetrating radar (GPR, georadar) lines or radargrams
                  (radar rainfall is climate, not GPR)
  Mark one false only when the request clearly does not involve it. If in doubt,
  mark it true: an extra question costs a moment, a missed one loses settings the
  user asked for. Two cases that are doubt, not clear: rain, snow, drought, a
  season or the weather named as a cause or a time ("after it rains") involves
  climate; and a request that does not say what its data are ("process the data
  in survey/") leaves tdem, seismic and gpr open, so mark them true.

The request may be in any language and may contain misspellings; judge what the
user means, not how they spelled it.

Request:
{request}"""


def llm_deliverables(user_request, query) -> Dict[str, Any]:
    """Ask the model which products ``user_request`` is asking for.

    This is the primary path. A model reads "estimate the water conent", or the
    same thing in Chinese, or "I want to know how wet the soil is" - none of
    which a phrase list recognises without someone having thought of them first.
    Every workflow here already parses the request with an LLM, so this is one
    more small question rather than new infrastructure.

    Parameters
    ----------
    user_request : str
        The user's own words.
    query : callable
        Takes a prompt string and returns the model's reply, typically an
        agent's ``query_llm``.

    Returns
    -------
    dict
        Keys present only when the model answered them definitely. ``{}`` when
        there is no model, the call fails, or the reply cannot be parsed - the
        caller then falls back to :func:`wants_water_content`'s matching.

    Raises
    ------
    None

    Examples
    --------
    >>> llm_deliverables("estimate water content", lambda p: '{"water_content": true}')
    {'convert_to_water_content': True}
    >>> llm_deliverables("invert this", lambda p: '{"water_content": null}')
    {}
    >>> llm_deliverables("anything", lambda p: 'sorry, I cannot help')
    {}
    """
    if not user_request or query is None:
        return {}
    try:
        reply = query(DELIVERABLES_PROMPT.replace("{request}", str(user_request)))
    except Exception:  # noqa: BLE001 - no key, rate limit, network: fall back
        return {}
    answer = _parse_json_object(reply)
    if not isinstance(answer, dict):
        return {}
    return _config_from(answer)


#: A site "name" that is only numbers, signs, hemisphere letters and degree,
#: minute and second marks: coordinates, not a name.
_COORDINATE_TEXT = re.compile(r"^[\s\d.,;:+\-°º'′\"″NSEWnsew]+$")


def _config_from(answer: Dict[str, Any]) -> Dict[str, Any]:
    """Workflow-configuration keys implied by the model's answer.

    A field the model answered is its decision, recorded as an explicit value
    so the keyword fallbacks (:func:`wants_spatial_map`, the feet pattern of
    ``_figures.length_unit_from_text``) do not read the request again behind it.
    A field it left out entirely leaves those fallbacks in charge.

    Examples
    --------
    >>> _config_from({"spatial_map": None, "length_unit": None})
    {'spatial_maps': False, 'length_unit': 'm'}
    >>> _config_from({"length_unit": "ft"})
    {'length_unit': 'ft'}
    >>> _config_from({})
    {}
    >>> _config_from({"site_location": "41.37 N, 106.24 W"}), _config_from({"site_location": "Site 12"})
    ({}, {'site_location': 'Site 12'})
    """
    out: Dict[str, Any] = {}
    if answer.get("resistivity_only") is True:
        out["convert_to_water_content"] = False
    elif isinstance(answer.get("water_content"), bool):
        out["convert_to_water_content"] = answer["water_content"]
    if "spatial_map" in answer:
        out["spatial_maps"] = answer["spatial_map"] is True
    if "length_unit" in answer:
        # Read, and not feet: metres, the default, as the model's own answer.
        out["length_unit"] = "ft" if str(answer["length_unit"] or "").lower() in (
            "ft", "feet", "foot") else "m"
    place = answer.get("site_location")
    if isinstance(place, str) and place.strip():
        # A name, to be resolved by a gazetteer. Anything that is only numbers,
        # hemispheres and degree marks ("41.37 N, 106.24 W") is the model having
        # supplied coordinates after all, which is exactly what must not be
        # trusted; this catches degree marks and hemispheres as well as a bare
        # number pair.
        cleaned = place.strip()
        looks_numeric = (bool(_COORDINATE_TEXT.match(cleaned))
                         and len(re.findall(r"\d+(?:\.\d+)?", cleaned)) >= 2)
        if not looks_numeric:
            out["site_location"] = cleaned
    return out


#: The extraction stages the request parser can run, and what each is for. A
#: stage costs an LLM call with a prompt of several hundred tokens, so running
#: all of them on every request would spend most of the parsing time answering
#: questions the request has not raised.
ROUTABLE_ASPECTS = {
    "climate": "meteorological data: precipitation, temperature, PET, snow",
    "fusion": "combining two or more geophysical methods in one interpretation",
    "tdem": "time-domain or transient electromagnetic soundings",
    "seismic": "seismic refraction, travel times, velocity models",
    "hydro_model": "outputs of a hydrological model such as MODFLOW or ParFlow",
    "gpr": "ground-penetrating radar lines or radargrams",
}


def _aspects_from(answer: Dict[str, Any]) -> Dict[str, bool]:
    """Which extraction stages the model says this request involves.

    Values are True, False, or None for "the model did not say". The third is
    not the same as True: a stage that also has a keyword gate should fall back
    to that gate when the model is silent, and no signal should be able to
    quietly outvote another. :func:`stage_enabled` does the composing.
    """
    aspects = answer.get("aspects")
    if not isinstance(aspects, dict):
        return {name: None for name in ROUTABLE_ASPECTS}
    return {name: (aspects[name] if isinstance(aspects.get(name), bool) else None)
            for name in ROUTABLE_ASPECTS}


def read_request(user_request, query) -> Tuple[Dict[str, Any], Dict[str, bool]]:
    """One model call: what the request asks for, and which stages to run.

    A call per topic, whether or not the request mentions the topic, would
    mostly return ``null`` or ``false`` for a plain ERT request. Asking once
    which topics are in play, then extracting only those, makes the same
    decision for a fraction of the cost, and it does not get slower as stages
    are added.

    Parameters
    ----------
    user_request : str
        The user's own words.
    query : callable
        Takes a prompt and returns the model's reply.

    Returns
    -------
    tuple
        ``(config_updates, aspects)`` - keys to merge into the workflow
        configuration, and a stage-name -> bool map. On any failure the config
        is empty and every stage is enabled.

    Raises
    ------
    None

    Examples
    --------
    >>> reply = '{"water_content": true, "aspects": {"climate": false, "tdem": false}}'
    >>> config, aspects = read_request("estimate water content", lambda p: reply)
    >>> config, aspects["climate"], aspects["tdem"], aspects["fusion"]
    ({'convert_to_water_content': True}, False, False, None)
    >>> read_request("anything", lambda p: 'not json')[1]["climate"] is None
    True
    """
    if not user_request or query is None:
        return {}, {name: None for name in ROUTABLE_ASPECTS}
    try:
        reply = query(DELIVERABLES_PROMPT.replace("{request}", str(user_request)))
    except Exception:  # noqa: BLE001 - no key, rate limit, network
        return {}, {name: None for name in ROUTABLE_ASPECTS}
    answer = _parse_json_object(reply)
    if not isinstance(answer, dict):
        return {}, {name: None for name in ROUTABLE_ASPECTS}
    return _config_from(answer), _aspects_from(answer)


def stage_enabled(aspects: Dict[str, Any], name: str,
                  keyword_hit: Optional[bool] = None) -> bool:
    """Whether an extraction stage should run, from the router and its keywords.

    The router decides whenever it answered: it reads what the request means,
    in any language and spelling, where a keyword list matches words - "desert"
    contains "ert", and "saturation" named the hydrological-model stage on every
    water-content request. The keyword gate is the fallback for a router that
    said nothing (no model, an unusable reply), which is the behaviour that
    existed before the router. The router is told to answer true when in doubt,
    so a false is a confident no.

    Parameters
    ----------
    aspects : dict
        Stage name -> True, False, or None, as :func:`read_request` returns.
    name : str
        The stage to decide.
    keyword_hit : bool, optional
        Whether this stage's own keyword gate matched. None when it has none.

    Returns
    -------
    bool
        True when the stage should run.

    Raises
    ------
    None

    Examples
    --------
    >>> stage_enabled({"climate": False}, "climate")          # router skips it
    False
    >>> stage_enabled({"tdem": False}, "tdem", keyword_hit=True)   # the model decides
    False
    >>> stage_enabled({"tdem": None}, "tdem", keyword_hit=True)    # model silent
    True
    >>> stage_enabled({}, "fusion")                            # nothing known
    True
    """
    stated = aspects.get(name)
    if stated is not None:
        return bool(stated)
    return True if keyword_hit is None else bool(keyword_hit)


#: At most this many extraction questions are in flight at once. The router
#: leaves at most seven stages running, usually two to four; four asks those in
#: one wait without putting a burst of seven on a provider's concurrency limit.
MAX_CONCURRENT_STAGES = 4


def ask_concurrently(prompts: Sequence[str], query: Callable[[str], Any],
                     max_workers: int = MAX_CONCURRENT_STAGES) -> List[Any]:
    """Put independent questions to the model at once; replies in prompt order.

    The extraction stages after the router do not read one another's answers,
    yet they were asked one after another, so parsing a request cost the sum
    of their latencies instead of the longest one. The router still runs first
    and alone, because it decides which stages there are.

    Parameters
    ----------
    prompts : sequence of str
        The questions, in the order their answers are wanted.
    query : callable
        Takes one prompt and returns the reply - an agent's ``query_llm``. It
        is called on worker threads, each inside a copy of the caller's
        context, so context variables (the reasoning effort, the retrieved
        references) read there as they do on the calling thread.
    max_workers : int
        Questions in flight at once. 1 asks them in turn on the calling thread,
        exactly as before.

    Returns
    -------
    list
        One reply per prompt, in the order of ``prompts`` whatever order the
        replies arrived in.

    Raises
    ------
    Exception
        Whatever ``query`` raised for the earliest failing prompt, as asking in
        turn would have raised it. The later questions have been asked by then.

    Examples
    --------
    >>> ask_concurrently(['stage one', 'stage two'], str.upper)
    ['STAGE ONE', 'STAGE TWO']
    >>> ask_concurrently([], str.upper)
    []
    """
    prompts = list(prompts)
    if len(prompts) <= 1 or max_workers <= 1:
        return [query(prompt) for prompt in prompts]
    with ThreadPoolExecutor(max_workers=min(int(max_workers), len(prompts)),
                            thread_name_prefix="phgx-parse") as pool:
        # One context copy per question: a context can be entered on only one
        # thread at a time.
        futures = [pool.submit(contextvars.copy_context().run, query, prompt)
                   for prompt in prompts]
        return [future.result() for future in futures]
