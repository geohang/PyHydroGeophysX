"""
Context Input Agent for Natural Language Workflow Configuration

Translates user's natural language requests into structured workflow configurations.
Supports multiple LLM providers (OpenAI GPT, Google Gemini, Anthropic Claude).
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from PyHydroGeophysX._internal.utils import parse_json_object

from ._intent import (MAX_CONCURRENT_STAGES, ask_concurrently, infer_instrument, names_gpr,
                      names_gravmag, names_mt, names_tdem, names_unnegated, read_request,
                      stage_enabled)
from ._method import IMPLEMENTED_SCHEME
from .base_agent import AgentResult, BaseAgent
from .local_knowledge import user_words


#: What ends a file name in running text: white space, the ASCII separators the
#: parser always stopped at, and full-width punctuation, which a Chinese request
#: puts straight after a name where English puts a space.
_NAME_BREAKS = r"\s,;:，；：、。！？（）【】《》「」『』〈〉〔〕［］｛｝“”‘’～—–·…｜"
#: A name opened by a quote or a bracket starts after it.
_NAME_OPENERS = "\"'([{<"
#: Chinese, Japanese and Korean script, which a request runs straight into a
#: file name: "反演a.ohm和b.ohm".
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]")


#: Words a Chinese request puts straight in front of a file name: verbs that
#: take it, prepositions and conjunctions, and labels such as 数据 or 文件
#: ("反演a.ohm", "和b.ohm", "ERT数据2021-10-08.ohm"). Only these are taken off
#: a name. Other Chinese text in front of one is part of it ("测线1.ohm",
#: "第1次测量.ohm", "2021年10月8日.ohm").
_GLUE_WORDS = (
    "对", "和", "与", "及", "以及", "跟", "同", "把", "将", "用", "使用", "采用",
    "利用", "基于", "根据", "从", "在", "于", "为", "是", "即", "或", "或者", "还有",
    "并", "然后", "再", "先", "请", "的", "反演", "处理", "分析", "读取", "读入",
    "加载", "导入", "打开", "输入", "计算", "估算", "转换", "运行", "查看", "比较",
    "对比", "绘制", "显示", "包括", "例如", "比如", "数据", "文件", "要", "想", "需要",
    "只要", "只", "做", "看", "给", "一下", "这个", "那个")
#: What names a file a run writes rather than a survey it reads: "save the
#: model as model.bin", "Output: results.bin", "结果保存为model.bin". Not a
#: participle: in "the data saved to 2021-10-08.ohm" the file is the input.
_OUTPUT_BEFORE = re.compile(
    r"(?:\b(?:saves?|saving|writes?|writing|exports?|exporting)\b[^,;:.\n]*?"
    r"\b(?:as|to|into)|\boutputs?\s*[:=]?|保存(?:为|到|成)|输出(?:为|到)?)\s*$",
    re.IGNORECASE)


def _unglued(piece: str) -> str:
    """A file name without the Chinese words run onto the front of it.

    Only the first part of a path can carry them: Chinese inside a path is a
    folder's name ("数据/测线1.ohm", "D:/野外数据2021/line1.ohm"). A reading that
    names an existing file wins, the longest first. Failing that, the words are
    dropped only when they end in one of :data:`_GLUE_WORDS` right before the
    Latin letters or digits of the name; otherwise the text is left whole, as
    a Chinese file name ("测线1.ohm") and one run onto a word ("反演测线1.ohm")
    look the same.

    Examples
    --------
    >>> _unglued("反演2021-10-08_1400.ohm")
    '2021-10-08_1400.ohm'
    >>> _unglued("帮我处理ERT数据2021-10-08_1400.ohm")
    '2021-10-08_1400.ohm'
    >>> _unglued("用data/测量.ohm")
    'data/测量.ohm'
    >>> [_unglued(name) for name in ("测线1.ohm", "第1次测量.ohm", "数据/测线1.ohm")]
    ['测线1.ohm', '第1次测量.ohm', '数据/测线1.ohm']
    """
    head = len(re.split(r"[\\/]", piece, maxsplit=1)[0])

    def starts_name(i: int) -> bool:
        return re.match(r"[A-Za-z0-9_]", piece[i]) is not None

    # Where the name may start: Chinese meeting a Latin letter or digit, or a
    # glue word ending inside Chinese text ("反演|测线1.ohm").
    cuts = [i for i in range(1, head)
            if _CJK.match(piece[i - 1]) and (starts_name(i) or piece[:i].endswith(_GLUE_WORDS))]
    if not cuts:
        return piece
    for i in (0, *cuts):
        try:
            if Path(piece[i:]).exists():
                return piece[i:]
        except (OSError, ValueError):
            continue
    glued = [i for i in cuts if starts_name(i) and piece[:i].endswith(_GLUE_WORDS)]
    return piece[glued[-1]:] if glued else piece


def _file_names(text: str, suffixes: Sequence[str]) -> Iterator[Tuple[str, bool, int]]:
    """The file names in ``text`` that end in one of ``suffixes``, in order.

    Yields ``(name, bulleted, position)``: ``bulleted`` when the name opens a
    list item ("- a.dat"), ``position`` where it starts in ``text``. A Chinese
    request can hold two names in one run of text
    ("对a.ohm和b.ohm做时移反演"); each is cut after its extension and freed of
    the words glued to its front, as is a name after a slash that separates
    two ("a.ohm/b.ohm"). The colon of a Windows drive letter does not end the
    name, so "C:/surveys/a.ohm" is not read as "/surveys/a.ohm", and an
    extension must end the name (".dat" is not the start of ".Data").

    Examples
    --------
    >>> list(_file_names("对a.ohm和b.ohm做时移反演", ["ohm"]))
    [('a.ohm', False, 1), ('b.ohm', False, 7)]
    >>> [name for name, _, _ in _file_names('invert "C:/surveys/a.ohm"', ["ohm"])]
    ['C:/surveys/a.ohm']
    >>> [name for name, _, _ in _file_names("file:///C:/data/a.ohm, a.ohm/b.ohm", ["ohm"])]
    ['C:/data/a.ohm', 'a.ohm', 'b.ohm']
    """
    extension = re.compile(
        r"\.(?:%s)(?![a-z0-9_])" % "|".join(re.escape(s.lstrip(".")) for s in suffixes),
        re.IGNORECASE)
    drive_colon = r"(?<=(?<![A-Za-z])[A-Za-z]):(?=[\\/])"
    for chunk in re.finditer(rf"(?:[^{_NAME_BREAKS}]|{drive_colon})+", text):
        bulleted = re.search(r"[-*•]\s+\Z", text[max(0, chunk.start() - 12):chunk.start()])
        token, start = chunk.group(), 0
        for end in extension.finditer(token):
            piece = token[start:end.end()].lstrip(_NAME_OPENERS)
            # A later name is joined to the one before by a slash or a word
            # ("a.ohm和第2次测量.ohm"), which is not part of it; a file URL's
            # slashes come before its drive letter.
            piece = (re.sub(r"^(?:以及|或者|还有|和|与|及|跟|同|或|到|至)+", "", piece.lstrip("\\/"))
                     if start else re.sub(r"^[\\/]+(?=[A-Za-z]:[\\/])", "", piece))
            name = _unglued(piece)
            start = end.end()
            if name and not extension.fullmatch(name):   # ".ohm" alone names no file
                yield name, bulleted is not None, chunk.start() + end.end() - len(name)
            bulleted = None     # only the first name of the run follows the bullet


def _same_file(a: str, b: str) -> bool:
    """Whether two names from a request are the same file, one maybe with its folder."""
    a, b = str(a).replace("\\", "/"), str(b).replace("\\", "/")
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


#: Where a path written into a request can begin: a drive letter, a UNC share,
#: or a slash opening a word ("LM/HM" is not a path).
_PATH_START = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\[^\\\s]|(?<![\w.:/\\])/(?=\w)")
#: What a TEM survey folder holds at its top level, looked for before the
#: readers' own checks, some of which search the whole tree below a folder.
_TEM_FOLDER_MARKS = ("*.tiw", "*.db", "*.sts", "*.stb", "*_StationData.xyz",
                     "*_RawData.xyz", "*.skb")


def _written_paths(text: str) -> Iterator[str]:
    """Each path a request writes out, read to the longest prefix that exists.

    The suffix readers stop at the first space, and field folders have spaces
    in them ("C:\\...\\field data\\TEM\\Sep06"). A path stops at the first
    candidate end, longest first, that names something on disk; only that is
    yielded, never the folders above it.
    """
    breaks = re.compile(rf"[{_NAME_BREAKS}\"'<>|]|{_CJK.pattern}")
    for start in _PATH_START.finditer(text):
        line = text[start.start():].split("\n", 1)[0]
        for end in sorted({m.start() for m in breaks.finditer(line)} | {len(line)}, reverse=True):
            candidate = line[:end].rstrip(".")
            try:
                if candidate and Path(candidate).exists():
                    yield candidate
                    break
            except OSError:
                continue


def _named_tem_survey(text: str) -> Optional[str]:
    """The TEMcompany/TEM2Go or tTEM survey a request names by its path, if any.

    The suffix readers cannot see one: a TEM2Go survey is a folder or a
    ``project.tiw``, not a ``.csv``. A path the request writes is kept when its
    content is a TEM survey, whatever the request calls the method, as an EDI
    file is MT whatever it is called.

    Examples
    --------
    >>> _named_tem_survey("invert line 3 of project.tiw")
    'project.tiw'
    >>> _named_tem_survey("Invert C:/no/such/folder") is None
    True
    """
    from PyHydroGeophysX.data_processing.em1d import is_temcompany_source, is_ttem_source

    for candidate in _written_paths(text):
        path = Path(candidate)
        # A cheap look first: some of the readers' checks search the whole
        # tree below a folder.
        if path.is_dir() and not any(next(path.glob(mark), None) is not None
                                     for mark in _TEM_FOLDER_MARKS):
            continue
        if is_temcompany_source(candidate) or is_ttem_source(candidate):
            return candidate
    return next((name for name, _, _ in _file_names(text, [".tiw", ".skb"])), None)


#: The keys that name another method's input. A file under one of them is
#: that method's data, not also an ERT survey.
_OTHER_METHOD_KEYS = ("tdem_file", "em_file", "seismic_file", "raw_seismic_file",
                      "mt_files", "mt_file", "gravmag_file", "gpr_file")
#: The keys that name ERT data.
_ERT_FILE_KEYS = ("data_file", "ert_file", "time_lapse_files", "timelapse_files")
#: TEMcompany / TEM2Go project files, which no ERT reader takes.
_TEM_PROJECT_SUFFIXES = (".tiw", ".skb")


def drop_borrowed_ert_files(config: Dict[str, Any],
                            roles: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """``config`` without ERT data that is another method's input.

    The parser's ERT stage is told its data file is required, so a request to
    process TEM2Go data came back with the project the user had selected as
    TDEM data given as ``data_file`` too. The run's route then showed Load ERT
    data, Run ERT inversion and Evaluate inversion quality after the TDEM
    inversion, and its report waited for the ERT loader to be offered a .tiw
    file. A file given to another method - the same file, or one inside the
    survey folder another method names - is that method's data only, and a
    TEMcompany project is TDEM data whatever key it came under.

    Parameters
    ----------
    config : dict
        The workflow configuration.
    roles : dict, optional
        Inputs the caller selected by role and has not merged into ``config``
        yet; they decide which files are taken, and are not added.

    Returns
    -------
    dict
        A new configuration. A TEM project dropped from the ERT keys becomes
        ``tdem_file`` when no TDEM data is named.

    Examples
    --------
    >>> drop_borrowed_ert_files({'data_file': 'p.tiw', 'ert_file': 'p.tiw',
    ...                          'tdem_file': 'p.tiw'})
    {'tdem_file': 'p.tiw'}
    >>> drop_borrowed_ert_files({'data_file': 'Sep06/project.tiw'}, {'tdem_file': 'Sep06'})
    {}
    >>> drop_borrowed_ert_files({'data_file': 'p.tiw'})
    {'tdem_file': 'p.tiw'}
    >>> drop_borrowed_ert_files({'data_file': 'a.ohm', 'tdem_file': 'Sep06'})
    {'data_file': 'a.ohm', 'tdem_file': 'Sep06'}
    """
    known = {**(roles or {}), **config}
    taken: List[str] = []
    for key in _OTHER_METHOD_KEYS:
        value = known.get(key)
        taken.extend(str(v) for v in (value if isinstance(value, (list, tuple)) else [value]) if v)

    def borrowed(name: Any) -> bool:
        path = str(name).replace("\\", "/")
        return (path.lower().endswith(_TEM_PROJECT_SUFFIXES)
                or any(_same_file(path, other)
                       or path.startswith(str(other).replace("\\", "/").rstrip("/") + "/")
                       for other in taken))

    resolved = dict(config)
    tem_project = None
    for key in _ERT_FILE_KEYS:
        value = resolved.get(key)
        if not value:
            continue
        names = list(value) if isinstance(value, (list, tuple)) else [value]
        kept = [name for name in names if not borrowed(name)]
        tem_project = tem_project or next(
            (n for n in names if str(n).lower().endswith(_TEM_PROJECT_SUFFIXES)), None)
        if len(kept) == len(names):
            continue
        if isinstance(value, (list, tuple)) and kept:
            resolved[key] = kept
        else:
            resolved.pop(key)
    if tem_project and not (known.get("tdem_file") or known.get("em_file")):
        resolved["tdem_file"] = tem_project
    return resolved


def _prose(text: str) -> str:
    """The request without the paths and file names written in it.

    What a request asks for is read from its words: a folder called
    ``Gravity_Magnetics`` names both fields, and a file called
    ``britain_aeromagnetic_anomaly.csv`` is not the request saying "magnetic".

    >>> _prose("invert the gravity data in data/Gravity_Magnetics/bushveld.csv")
    'invert the gravity data in  '
    """
    for path in sorted(set(_written_paths(text)), key=len, reverse=True):
        text = text.replace(path, " ")
    return re.sub(r"\S*[\\/]\S*|\S+\.[A-Za-z][A-Za-z0-9]{0,4}\b", " ", text)


#: What a gravity or magnetic station table is written as.
_STATION_SUFFIXES = (".csv", ".txt", ".dat", ".xyz")


def _named_station_file(text: str, exclude: Sequence[Any] = ()) -> Optional[str]:
    """The station table a request naming gravity or magnetics points at, if any."""
    skip = [str(f) for f in exclude if f]
    for candidate in _written_paths(text):
        if (Path(candidate).is_file() and Path(candidate).suffix.lower() in _STATION_SUFFIXES
                and not any(_same_file(candidate, other) for other in skip)):
            return candidate
    for name, _, _ in _file_names(text, list(_STATION_SUFFIXES)):
        if not any(_same_file(name, other) for other in skip):
            return name
    return None


# ---------------------------------------------------------------------------
# Context Input Agent
# ---------------------------------------------------------------------------

#: Petrophysical keys whose values decide whether a water content is the user's.
_PETRO_VALUE_KEYS = ("rho_sat", "porosity", "n", "m", "rho_fluid")


def _stated_numbers(text):
    """Every number written in ``text``, and each as a fraction of a percentage."""
    import re

    numbers = []
    for raw in re.findall(r"\d+(?:\.\d+)?", str(text or "")):
        value = float(raw)
        numbers.extend((value, value / 100.0))
    return numbers


def _plain_value(value):
    """A parsed petrophysical value as a number or a ``[low, high]`` pair.

    The model reading a request sometimes writes a range as
    ``{"min": 400, "max": 700, "units": "ohm-m"}``; read as it stands, the
    stated-value check found no number in it and dropped what the user gave.

    >>> _plain_value({'min': 400, 'max': 700, 'units': 'ohm-m'}), _plain_value({'value': 0.37})
    ([400, 700], 0.37)
    """
    if isinstance(value, dict):
        for low, high in (("min", "max"), ("low", "high"), ("lower", "upper"), ("from", "to")):
            if value.get(low) is not None and value.get(high) is not None:
                return [value[low], value[high]]
        if value.get("value") is not None:
            return value["value"]
    return value


def _is_stated(value, numbers):
    values = value if isinstance(value, (list, tuple)) else [value]
    try:
        values = [float(v) for v in values]
    except (TypeError, ValueError):
        return False
    return bool(values) and all(
        any(abs(v - s) <= 1e-9 + 1e-6 * abs(s) for s in numbers) for v in values)


def drop_unstated_petrophysics(config, request):
    """Remove petrophysical values the request does not contain, and say which.

    Whether a water content is reliable turns on whose petrophysical
    relationship it used, and a value the parser produced itself - from the
    example in its own prompt, or a misread - would be reported as the
    user's. A value counts as stated when the request contains that number,
    or the percentage it is a fraction of.

    Returns
    -------
    list of str
        ``"key value"`` for each value removed.

    Examples
    --------
    >>> config = {'petrophysical_params': {'n': 1.8, 'porosity': 0.3},
    ...           'layer_params': {'regolith': {'rho_sat_range': [50, 250],
    ...                                         'n_range': [1.3, 2.2]}}}
    >>> drop_unstated_petrophysics(config, 'n is 1.8, porosity 30%, rho_sat 50 to 250 ohm-m')
    ['regolith n_range [1.3, 2.2]']
    >>> config['layer_params']
    {'regolith': {'rho_sat_range': [50, 250]}}
    """
    numbers = _stated_numbers(request)
    dropped = []
    params = config.get('petrophysical_params')
    if isinstance(params, dict):
        for key in [k for k in params if k in _PETRO_VALUE_KEYS]:
            params[key] = _plain_value(params[key])
            if params[key] is not None and not _is_stated(params[key], numbers):
                dropped.append(f"{key} {params.pop(key)}")
    layers = config.get('layer_params')
    if isinstance(layers, dict):
        for name in list(layers):
            layer = layers[name]
            if not isinstance(layer, dict):
                continue
            for key in [k for k in layer
                        if k.endswith('_range') or k in _PETRO_VALUE_KEYS]:
                layer[key] = _plain_value(layer[key])
                if layer[key] is not None and not _is_stated(layer[key], numbers):
                    dropped.append(f"{name} {key} {layer.pop(key)}")
            if not layer:
                layers.pop(name)
        if not layers:
            config.pop('layer_params')
    return dropped


#: What the GPR stage may set under ``gpr_params``. Not a velocity: that is
#: ``gpr_velocity``, and only when the request states it.
_GPR_PARAM_KEYS = ("bandpass", "migrate", "gain", "gain_power", "agc_window_ns",
                   "background_window", "trace_spacing", "frequency_mhz")


def gpr_from_reply(reply: Any, request: str) -> Tuple[Dict[str, Any], List[str]]:
    """The GPR configuration in the model's answer, and a note on each value set aside.

    The line (``gpr_file``), the velocity in m/ns or the permittivity it stands
    for, and the processing options. A velocity or permittivity the request
    does not contain is the model's own - a "typical" 0.1 m/ns - and every
    depth would rest on it unsaid, so it is dropped and the run told; a
    velocity converted from cm/ns counts as stated.

    Examples
    --------
    >>> gpr_from_reply({"gpr_file": "a.DZT", "gpr_velocity": 0.1,
    ...                 "gpr_params": {"migrate": True, "velocity": 0.1}}, "migrate a.DZT")
    ({'gpr_file': 'a.DZT', 'gpr_params': {'migrate': True}}, ['The model read a radar velocity of 0.1 m/ns that the request does not state; it was not used.'])
    >>> gpr_from_reply({"gpr_file": "a.DZT", "gpr_velocity": 0.09}, "a.DZT at 9 cm/ns")[0]
    {'gpr_file': 'a.DZT', 'gpr_velocity': 0.09}
    """
    if not isinstance(reply, dict):
        return {}, []
    numbers = _stated_numbers(request)
    config: Dict[str, Any] = {}
    notes: List[str] = []
    if reply.get("gpr_file"):
        config["gpr_file"] = str(reply["gpr_file"])
    for key, what, unit in (("gpr_velocity", "radar velocity", " m/ns"),
                            ("gpr_permittivity", "relative permittivity", "")):
        value = reply.get(key)
        if value in (None, "", False):
            continue
        if _is_stated(value, numbers):
            config[key] = float(value)
        else:
            notes.append(f"The model read a {what} of {value}{unit} that the request does not "
                         "state; it was not used.")
    params = reply.get("gpr_params")
    if isinstance(params, dict):
        kept = {}
        for key, value in params.items():
            if key not in _GPR_PARAM_KEYS or value is None:
                continue
            # A number is the request's only when it says it: a trace spacing
            # or antenna frequency the model supplied would move every trace.
            numeric = not isinstance(value, (bool, str))
            if numeric and not _is_stated(value, numbers):
                what = {"frequency_mhz": "antenna frequency (MHz)",
                        "agc_window_ns": "gain window (ns)",
                        "bandpass": "band-pass band (MHz)"}.get(key, key.replace("_", " "))
                notes.append(f"The model read a GPR {what} of {value} that the request does not "
                             "state; it was not used.")
                continue
            kept[key] = value
        if kept:
            config["gpr_params"] = kept
    return config, notes


class ContextInputAgent(BaseAgent):
    """
    Agent that interprets natural language requests and generates workflow configurations.
    
    This agent uses LLM to understand user intent and create appropriate configuration
    dictionaries for the AgentCoordinator, including parameters for:
    - Data loading (file paths, instruments, CRS)
    - Inversion settings (regularization, iterations, time-lapse mode)
    - Petrophysical parameters
    - Climate data integration
    - Seismic constraints
    - Uncertainty quantification
    """

    #: Extraction questions :meth:`parse_request` keeps in flight at once after
    #: the router has answered. 1 asks them one after another.
    parse_workers = MAX_CONCURRENT_STAGES

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4",
                 llm_provider: str = "openai"):
        """
        Initialize the context input agent.
        
        Args:
            api_key: LLM API key
            model: Model name (e.g., 'gpt-4', 'gemini-pro', 'claude-3-opus')
            llm_provider: Provider ('openai', 'gemini', 'claude')
        """
        super().__init__("ContextInputAgent", api_key, model, llm_provider)
        self.system_message = (
            "You are an expert workflow configuration interpreter for PyHydroGeophysX. "
            "Translate natural-language geophysical workflow requests into structured JSON "
            "configuration dictionaries. Identify data files, instrument types, inversion "
            "parameters, and petrophysical parameters from user descriptions."
        )

    def request_inputs(self, user_request: str, known_files: Sequence[Any] = (),
                       methods: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """What a request states, read by deterministic rules, without defaults.

        The files it names (ERT surveys, an electrode file, seismic, TDEM and
        GPR data), the instrument and petrophysical parameters written into it.
        :meth:`preview_config` completes this with defaults into a runnable
        configuration; a caller that has a configuration of its own takes only
        this, so the parser's defaults cannot replace the caller's.

        Parameters
        ----------
        user_request : str
            Natural-language workflow request.
        known_files : sequence of str, optional
            Files the caller already uses as ERT data. The request naming them
            does not make them seismic or TDEM data.
        methods : dict, optional
            A model's reading of which methods the request is about
            (``request_methods``: ``{"gpr": True, "seismic": False}``). Where
            it says yes or no, it decides what an ambiguous file is - a SEG-Y
            line is GPR or seismic - in place of the words of the request.

        Returns
        -------
        dict
            Only the keys the request gives a value for.

        Raises
        ------
        None

        Examples
        --------
        >>> agent = ContextInputAgent(api_key=None)
        >>> agent.request_inputs("Invert a.ohm, measured with a Syscal")
        {'data_file': 'a.ohm', 'ert_file': 'a.ohm', 'instrument': 'Syscal'}
        >>> agent.request_inputs("Invert survey.dat with the seismic structure from srt.dat",
        ...                      known_files=["survey.dat"])["seismic_file"]
        'srt.dat'
        >>> agent.request_inputs("Process the GPR line line1.sgy at 0.08 m/ns")
        {'gpr_file': 'line1.sgy', 'gpr_velocity': 0.08}
        >>> agent.request_inputs("Process line1.sgy", methods={"gpr": True, "seismic": False})
        {'gpr_file': 'line1.sgy'}
        """
        config: Dict[str, Any] = {}
        # The user's own words: the attached-file list and reference excerpts
        # the chat appends are not the user naming data.
        text = user_words(user_request)
        lower = text.lower()

        extracted_files = self._extract_files_regex(text)
        if extracted_files:
            if len(extracted_files) > 1 or "time-lapse" in lower or "timelapse" in lower:
                config["inversion_mode"] = "time-lapse"
                config["time_lapse_files"] = extracted_files
            else:
                config["data_file"] = extracted_files[0]
                config["ert_file"] = extracted_files[0]

        electrode_file = self._extract_electrode_file_regex(text)
        if electrode_file:
            config["electrode_file"] = electrode_file

        # A file that is the ERT data or the electrode positions is not also
        # the seismic or TDEM data: taking the first .dat named made an ERT
        # survey.dat the travel-time file whenever seismic was mentioned.
        taken = [str(f) for f in (*extracted_files, *known_files, electrode_file) if f]

        # Ground-penetrating radar: a .DZT, .DT1/.HD or .rd3/.rd7/.rad file is a
        # GPR line whatever the request calls it, as an EDI file is MT; a SEG-Y
        # or .npz file only when the request is about GPR and not seismic.
        gpr = self._gpr_inputs(text, taken, methods)
        config.update(gpr)
        taken += [gpr["gpr_file"]] if gpr.get("gpr_file") else []
        raw_seismic_file = self._extract_file_by_extension(text, [".sgy", ".segy"], exclude=taken)
        seismic_file = self._extract_file_by_extension(text, [".dat", ".txt"], exclude=taken)
        # As for TDEM below: "no seismic" rules seismic out, and must not turn
        # the ERT .dat file into a travel-time file.
        seismic_named = names_unnegated(text, "seismic", prefix=True) or names_unnegated(text, "srt")
        # "travel times" and "travel-time picks" count as well as "travel time".
        travel_times = any(names_unnegated(text, term, prefix=True)
                           for term in ("travel time", "travel-time", "traveltime"))
        if raw_seismic_file or seismic_file or seismic_named:
            if raw_seismic_file:
                config["raw_seismic_file"] = raw_seismic_file
            elif seismic_file and (seismic_named or travel_times):
                config["seismic_file"] = seismic_file
            # As words: "desert" and "convert" contain "ert".
            config["seismic_only"] = not re.search(r"\b(?:ert|resistivity)\b", lower)

        # A TEM survey named by its path is TDEM data whatever the request calls it.
        tem_survey = _named_tem_survey(text)
        tdem_file = tem_survey or self._extract_file_by_extension(
            text, [".csv", ".txt", ".dat"], exclude=[*taken, config.get("seismic_file")])
        # "not TDEM" names TDEM only to rule it out; a substring test read it as
        # a request and took the ERT .dat file for a TDEM sounding.
        if tem_survey or (names_tdem(text) and tdem_file):
            config["tdem_file"] = tdem_file

        # A gravity or magnetic survey: a station table, when the request
        # names the field. The file's header decides the field when the
        # request names both.
        field = names_gravmag(_prose(text))
        if field or names_unnegated(_prose(text), "gravmag"):
            station_file = _named_station_file(
                text, exclude=[*taken, config.get("seismic_file"), config.get("tdem_file")])
            if station_file:
                config["gravmag_file"] = station_file
                if field:
                    config["gravmag_kind"] = field

        # Magnetotelluric sites: EDI and EMTF Z-files are MT whatever the
        # request calls them; an XML or J-file only when the request says MT.
        mt_suffixes = [".edi", ".zmm", ".zrr", ".zss"] + ([".xml", ".j"] if names_mt(text) else [])
        mt_files = list(dict.fromkeys(name for name, _, _ in _file_names(text, mt_suffixes)))
        if mt_files:
            config["mt_files"] = mt_files

        instrument = self._infer_instrument_from_text(text)
        if instrument:
            config["instrument"] = instrument

        params = self._extract_params_regex(text)
        if params:
            config["petrophysical_params"] = params
        return config

    def preview_config(
        self,
        user_request: str,
        available_data: Optional[Dict[str, Any]] = None,
    ) -> AgentResult:
        """Build a deterministic preview config without calling an LLM.

        Parameters
        ----------
        user_request : str
            Natural-language workflow request.
        available_data : dict, optional
            Optional file and instrument hints supplied by the caller.

        Returns
        -------
        AgentResult
            Preview configuration with missing-field warnings.

        Raises
        ------
        None

        Examples
        --------
        >>> agent = ContextInputAgent(api_key=None)
        >>> result = agent.preview_config("Run ERT inversion on data.ohm")
        >>> result.get("workflow_config")["data_file"]
        'data.ohm'
        """
        text = user_request or ""
        available_data = dict(available_data or {})
        known = [available_data.get("data_file"), available_data.get("ert_file"),
                 *(available_data.get("time_lapse_files") or [])]
        config: Dict[str, Any] = {"user_request": user_request,
                                  **self.request_inputs(text, known_files=known)}
        for key, value in available_data.items():
            config.setdefault(key, value)

        config = self._validate_and_complete_config(config)
        missing = self._missing_or_ambiguous_fields(config, text)
        status = "needs_review" if missing else "success"
        return AgentResult(
            status=status,
            summary=(
                "Request preview needs user review."
                if missing
                else "Request preview produced a runnable configuration."
            ),
            data={"workflow_config": config, "missing_fields": missing},
            warnings=[
                "This preview used deterministic rules only; no LLM call was made."
            ],
            error_fix_hint=(
                "Provide or confirm: " + ", ".join(missing)
                + ". See: https://geohang.github.io/PyHydroGeophysX/agents/troubleshooting.html#ambiguous-natural-language-request"
                if missing
                else None
            ),
        )
    
    def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Execute the context input agent (parse natural language request).
        
        Args:
            input_data: Dictionary containing:
                - user_request: Natural language workflow description
                - available_data: Optional dict with available files/instruments
                
        Returns:
            Dictionary containing:
                - status: 'success' or 'failed'
                - workflow_config: Generated configuration
                - explanation: Human-readable explanation
        """
        try:
            user_request = input_data.get('user_request', '')
            available_data = input_data.get('available_data')
            
            if not user_request:
                raise ValueError("user_request is required")
            
            # Parse the request
            workflow_config = self.parse_request(user_request, available_data)
            
            missing = self._missing_or_ambiguous_fields(workflow_config, user_request)
            explanation = self.explain_config(workflow_config)

            if missing:
                return AgentResult(
                    status="needs_review",
                    summary="The request was parsed, but some fields need review before execution.",
                    data={
                        "workflow_config": workflow_config,
                        "explanation": explanation,
                        "missing_fields": missing,
                    },
                    next_suggested_action="Confirm or edit the parsed configuration before running.",
                    error_fix_hint=(
                        "Provide or confirm: " + ", ".join(missing)
                        + ". See: https://geohang.github.io/PyHydroGeophysX/agents/troubleshooting.html#ambiguous-natural-language-request"
                    ),
                )

            return AgentResult(
                status="success",
                summary="The request was parsed into a workflow configuration.",
                data={
                    "workflow_config": workflow_config,
                    "explanation": explanation,
                },
                next_suggested_action="Review the parsed configuration before execution.",
            )
        except Exception as e:
            return AgentResult(
                status="failed",
                summary="The request could not be parsed.",
                data={},
                error=str(e),
                error_fix_hint=(
                    "Check that the request names the workflow type, data files, "
                    "instrument, and required parameters. See: "
                    "https://geohang.github.io/PyHydroGeophysX/agents/troubleshooting.html#ambiguous-natural-language-request"
                ),
            )
    
    def parse_request(self, user_request: str, available_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Parse natural language request into workflow configuration.

        Uses TWO focused prompts for better reliability:
        1. Inversion configuration prompt (ERT-specific parameters)
        2. Climate configuration prompt (meteorological parameters)

        Without an API key, or when a model call fails, the request is read by
        the deterministic rules of :meth:`preview_config` instead, with a
        warning saying so, so a caller without a key still gets a
        configuration.

        Args:
            user_request: Natural language description of desired workflow
            available_data: Optional dict with available data files, instruments, etc.

        Returns:
            Dict containing workflow_config ready for AgentCoordinator
        """
        if not self.llm_enabled:
            return self._parse_offline(user_request, available_data,
                                       f"no {self.llm_provider} API key is configured")
        try:
            return self._parse_with_model(user_request, available_data)
        except Exception as exc:  # noqa: BLE001 - the rules still read the request
            return self._parse_offline(user_request, available_data,
                                       f"the model call failed ({type(exc).__name__}: {exc})")

    def _parse_offline(self, user_request: str, available_data: Optional[Dict[str, Any]],
                       why: str) -> Dict[str, Any]:
        """The configuration :meth:`preview_config` reads from the request, said to be one."""
        preview = self.preview_config(user_request, available_data)
        missing = preview.get("missing_fields") or []
        self._log_execution(
            f"The request was read by deterministic rules, not a language model: {why}. "
            "Review the configuration before running"
            + (f"; it needs {', '.join(missing)}." if missing else "."), level="WARNING")
        return preview.get("workflow_config")

    def _parse_with_model(self, user_request: str,
                          available_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """:meth:`parse_request` with a model: the multi-stage extraction."""
        # The model reads the whole request, context included; the keyword
        # gates and regex fallbacks below read only the user's own words.
        words = user_words(user_request)
        user_request_lower = words.lower()
        print("Parsing request with multi-stage extraction:")
        
        # Build context for LLM
        context = self._build_context(available_data)

        # STAGE 0: one cheap call that reads what the request is about, so the
        # stages below run only where they apply. Extracting every topic from
        # every request spent two calls and about fourteen seconds returning
        # "fusion_pattern: null, use_climate: false, use_seismic: false" for a
        # plain ERT request. Unreachable model, unparsable answer: every stage
        # runs, which is what happened before.
        print("  Stage 0: Reading the request...")
        deliverables, aspects = read_request(user_request, self.query_llm)
        enabled = [name for name, on in aspects.items() if on is not False]
        print(f"  -> Topics to extract: {', '.join(enabled) if enabled else 'ERT only'}")
        if deliverables:
            print(f"  -> Deliverables from the request: {deliverables}")

        # STAGES 1-6 decide which questions to ask; none reads another's answer,
        # so they are asked at once below and parsed and merged afterwards in
        # this fixed order - the same configuration as asking them in turn, in
        # the time of the slowest one instead of the sum.
        stages = []

        # STAGE 1: Extract inversion configuration
        stages.append(('inversion', "  Stage 1: Extracting ERT inversion configuration...",
                       self._create_inversion_prompt(user_request, context)))

        # STAGE 2: Extract data fusion configuration
        if stage_enabled(aspects, 'fusion'):
            stages.append(('fusion', "  Stage 2: Extracting data fusion configuration...",
                           self._create_data_fusion_prompt(user_request)))

        # STAGE 3: Extract climate configuration
        if stage_enabled(aspects, 'climate'):
            stages.append(('climate', "  Stage 3: Extracting climate/site configuration...",
                           self._create_climate_prompt(user_request)))

        # STAGE 4: Extract hydrological model output configuration (MODFLOW / ParFlow)
        hydro_keywords = ['modflow', 'parflow', 'par flow', 'watercontent', 'saturation', 'porosity', 'hydrological model']
        if stage_enabled(aspects, 'hydro_model',
                         any(kw in user_request_lower for kw in hydro_keywords)):
            stages.append(('hydro', "  Stage 4: Extracting hydrological model output configuration...",
                           self._create_hydro_model_prompt(user_request)))

        # STAGE 5: Extract TDEM configuration (if electromagnetic mentioned)
        tdem_keywords = ['tdem', 'tem ', 'time-domain electromagnetic', 'electromagnetic sounding',
                        'loop source', 'transient electromagnetic', 'simpeg']
        if stage_enabled(aspects, 'tdem',
                         names_tdem(words)
                         or any(names_unnegated(words, kw.strip()) for kw in tdem_keywords)):
            stages.append(('tdem', "  Stage 5: Extracting TDEM configuration...",
                           self._create_tdem_prompt(user_request)))

        # STAGE 6: Extract seismic configuration (if seismic mentioned without ERT fusion)
        seismic_keywords = ['seismic refraction', 'srt inversion', 'travel time', 'velocity model',
                           'velocity tomography', 'p-wave', 'first arrival', 'seismic tomography']
        # Only extract seismic config if seismic is mentioned but not as part of ERT fusion
        is_seismic_only = (any(kw in user_request_lower for kw in seismic_keywords) and
                          'ert' not in user_request_lower and
                          'resistivity' not in user_request_lower and
                          'fusion' not in user_request_lower)
        if stage_enabled(aspects, 'seismic', is_seismic_only):
            stages.append(('seismic', "  Stage 6: Extracting seismic configuration...",
                           self._create_seismic_prompt(user_request)))

        # STAGE 7: a ground-penetrating radar line, its velocity and processing
        if stage_enabled(aspects, 'gpr', names_gpr(words)):
            stages.append(('gpr', "  Stage 7: Extracting GPR configuration...",
                           self._create_gpr_prompt(user_request)))

        for _, announcement, _ in stages:
            print(announcement)
        replies = ask_concurrently([prompt for _, _, prompt in stages], self.query_llm,
                                   self.parse_workers)
        extracted = {name: self._extract_config_from_response(reply)
                     for (name, _, _), reply in zip(stages, replies)}
        inversion_config = extracted['inversion']
        fusion_config = extracted.get('fusion', {})
        climate_config = extracted.get('climate', {})
        hydro_config = extracted.get('hydro', {})
        tdem_config = extracted.get('tdem', {})
        seismic_config = extracted.get('seismic', {})
        gpr_config, gpr_notes = gpr_from_reply(extracted.get('gpr', {}), words)

        # Merge configurations
        workflow_config = {**inversion_config, **fusion_config, **climate_config, **hydro_config, **tdem_config, **seismic_config}
        if gpr_config.get('gpr_file'):
            # A SEG-Y line the GPR stage took is radar data, not seismic records.
            for key in ('raw_seismic_file', 'seismic_file'):
                if _same_file(str(workflow_config.get(key) or ''), gpr_config['gpr_file']):
                    workflow_config.pop(key)
                    workflow_config.pop('seismic_only', None)
        workflow_config.update(gpr_config)
        if gpr_notes:
            workflow_config.setdefault('input_notes', []).extend(gpr_notes)
        # The ERT stage runs on every request and takes a data file wherever
        # it finds one, the TDEM project the user selected included.
        workflow_config = drop_borrowed_ert_files(workflow_config, available_data)

        # What stage 0 read from the request wins over the per-topic extractions.
        if deliverables:
            deliverables = dict(deliverables)
            unit = deliverables.pop('length_unit', None)
            if unit:
                # The model's reading of the unit, so the feet pattern that
                # reads the request when no model did is not consulted again.
                workflow_config['figure_style'] = {
                    **(workflow_config.get('figure_style') or {}), 'length_unit': unit}
            workflow_config.update(deliverables)
        # Read by a model: the keyword rules that fill gaps afterwards
        # (runtime.entry.adopt_request_inputs) then only add files it missed.
        workflow_config['request_read_by'] = 'model'
        # Its yes / no on each method, so those rules do not add data for a
        # method it ruled out.
        workflow_config['request_methods'] = {
            name: on for name, on in aspects.items() if isinstance(on, bool)}
        # The router's "no meteorology" is the model's decision and is recorded
        # as one. Nothing else writes use_climate=False: a False nobody decided
        # would silence the keyword fallback that runs without a model.
        if aspects.get('climate') is False:
            workflow_config.setdefault('use_climate', False)

        # Detect ERT data processing intent (QC/export without inversion)
        processing_keywords = ['data processing', 'quality control', 'qc', 'preprocess', 'export', 'resipy']
        inversion_keywords = ['invert', 'inversion', 'tomography', 'time-lapse', 'timelapse']
        if any(kw in user_request_lower for kw in processing_keywords) and not any(kw in user_request_lower for kw in inversion_keywords):
            workflow_config['ert_data_processing'] = True
        
        # Fallback: Extract petrophysical parameters using regex if LLM missed them
        if not workflow_config.get('petrophysical_params') or len(workflow_config.get('petrophysical_params', {})) == 0:
            params = self._extract_params_regex(words)
            if params:
                workflow_config['petrophysical_params'] = params
        
        # Fallback: Extract electrode file using regex if LLM missed it
        if not workflow_config.get('electrode_file'):
            electrode_file = self._extract_electrode_file_regex(words)
            if electrode_file:
                workflow_config['electrode_file'] = electrode_file
                print(f"  [WARN] LLM did not extract electrode file. Using regex fallback: {electrode_file}")

        # Fallback: Extract hydrological model config using regex if LLM missed it
        if (aspects.get('hydro_model') is not False
                and any(kw in user_request_lower for kw in ['modflow', 'parflow', 'par flow'])):
            hydro_regex = self._extract_hydro_model_regex(words)
            for key, value in hydro_regex.items():
                if value is not None and key not in workflow_config:
                    workflow_config[key] = value
        
        # Validate and set defaults
        workflow_config = self._validate_and_complete_config(workflow_config)
        
        # Fallback: Extract ERT data files using regex if LLM missed them
        # Also detect time-lapse mode if multiple files are found
        extracted_files = self._extract_files_regex(words)
        if extracted_files and len(extracted_files) > 1:
            # Multiple files suggest time-lapse workflow
            if workflow_config.get('inversion_mode') != 'time-lapse':
                print(
                    f"  [WARN] Detected {len(extracted_files)} data files in request - "
                    "setting inversion_mode to 'time-lapse'"
                )
                workflow_config['inversion_mode'] = 'time-lapse'
            
            if not workflow_config.get('time_lapse_files') or len(workflow_config.get('time_lapse_files', [])) == 0:
                workflow_config['time_lapse_files'] = extracted_files
                print(
                    f"  [WARN] LLM did not extract file list. "
                    f"Using regex fallback: found {len(extracted_files)} files"
                )
        
        # Normalize time-lapse file paths if in time-lapse mode
        if workflow_config.get('inversion_mode') == 'time-lapse':
            workflow_config = self._normalize_timelapse_paths(workflow_config)
        
        # Process and normalize climate configuration if climate data is requested
        if workflow_config.get('use_climate') or workflow_config.get('climate_config'):
            workflow_config = self._normalize_climate_config(workflow_config)
        
        # Process and normalize data fusion configuration if multi-method analysis detected
        if workflow_config.get('fusion_pattern'):
            workflow_config = self._normalize_fusion_config(workflow_config)
        
        # Only petrophysical values the request actually contains are the
        # user's; one the parser supplied itself would be reported as theirs.
        dropped = drop_unstated_petrophysics(workflow_config, words)
        if dropped:
            workflow_config['petrophysics_dropped'] = dropped

        print("[OK] Multi-stage extraction complete")
        return workflow_config
    
    def _extract_params_regex(self, text: str) -> Dict[str, float]:
        """
        Fallback method to extract petrophysical parameters using regex.
        Looks for patterns like: rho_sat = 541, porosity = 0.37, n = 1.24, m = 1.5
        """
        import re
        params = {}
        
        # Pattern to match: parameter_name = number (with optional decimal)
        # Common parameter names: rho_sat, porosity, phi, n, m
        patterns = {
            'rho_sat': r'rho_sat\s*=\s*([\d.]+)',
            'porosity': r'porosity\s*=\s*([\d.]+)',
            'phi': r'phi\s*=\s*([\d.]+)',
            'n': r'\bn\s*=\s*([\d.]+)',  # \b for word boundary
            'm': r'\bm\s*=\s*([\d.]+)',
        }
        
        for param_name, pattern in patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    value = float(match.group(1))
                    # Map phi to porosity
                    if param_name == 'phi':
                        params['porosity'] = value
                    else:
                        params[param_name] = value
                except ValueError:
                    pass
        
        return params
    
    def _extract_electrode_file_regex(self, text: str) -> str:
        """
        Fallback method to extract electrode file path using regex.
        Looks for patterns like:
        - "electrode file in path/to/electrodes.dat"
        - "electrode file: electrodes.dat"
        - "electrodes at path/electrodes.dat"
        """
        import re

        # Pattern 1: "electrode file in/at/: <path>"
        patterns = [
            r'electrode[s]?\s+file\s+(?:in|at|:)\s+([^\s,]+\.dat)',
            r'electrode[s]?\s+(?:in|at|:)\s+([^\s,]+\.dat)',
            r'using\s+electrode[s]?\s+file\s+([^\s,]+\.dat)',
            r'with\s+electrode[s]?\s+file\s+([^\s,]+\.dat)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        
        return None
    
    def _extract_files_regex(self, text: str) -> list:
        """
        Fallback method to extract ERT data file names using regex.
        Looks for common ERT file patterns like:
        - *.ohm (E4D format)
        - *.dat (various formats)
        - *.Data (DAS format)
        - Files with dates in names (e.g., 2021-10-08_1400.ohm)

        ``.ohm``, ``.bin`` and ``.stg`` files count wherever they are named, a
        ``.dat`` file when its name starts with a date, as instrument exports
        do, or opens a list item, and a ``.Data`` file in a list item; a dated
        seismic or TDEM file ("srt_2021-10-08.dat") is not an ERT survey, nor
        is a file the run is to write ("save the model as model.bin") or a
        mesh ("mesh.bin"). Names
        come back in the order the request gives them, which for a time-lapse
        series puts the baseline it names first. In Chinese text the words run
        onto a name are not part of it: "反演2021-10-08_1400.ohm" is one file,
        not two (that name and itself with "反演" in front, which would read as
        a time-lapse series).

        Examples
        --------
        >>> agent = ContextInputAgent(api_key=None)
        >>> agent._extract_files_regex("反演2021-10-08_1400.ohm和2021-11-08_1400.ohm")
        ['2021-10-08_1400.ohm', '2021-11-08_1400.ohm']
        >>> agent._extract_files_regex("- 2021-10-08_1400.Data\\n- 2021-10-08_1400.dat")
        ['2021-10-08_1400.Data', '2021-10-08_1400.dat']
        >>> agent._extract_files_regex("srt_2021-10-08.dat and data/2021-10-08.dat")
        ['data/2021-10-08.dat']
        >>> agent._extract_files_regex("Save the model as model.bin after inverting a.ohm")
        ['a.ohm']
        """
        files: List[str] = []
        for name, bulleted, position in _file_names(text, ["ohm", "bin", "stg", "dat", "data"]):
            suffix = name.rsplit(".", 1)[-1].lower()
            dated = re.match(r"\d{4}-\d{2}-\d{2}", re.split(r"[\\/]", name)[-1]) is not None
            if suffix == "data" and not bulleted or suffix == "dat" and not (bulleted or dated):
                continue
            # A file the run writes, or a mesh ("Use the mesh from mesh.bin").
            if (_OUTPUT_BEFORE.search(text[max(0, position - 60):position])
                    or re.split(r"[\\/]", name)[-1].lower().startswith("mesh")):
                continue
            if not any(_same_file(name, existing) for existing in files):
                files.append(name)
        return files

    def _extract_file_by_extension(self, text: str, extensions: List[str],
                                   exclude: Sequence[Any] = ()) -> Optional[str]:
        """Extract the first file path matching one of the extensions.

        Parameters
        ----------
        text : str
            Text to scan.
        extensions : list of str
            File extensions to match, including the leading dot.
        exclude : sequence of str, optional
            Files already accounted for, which are passed over.

        Returns
        -------
        str or None
            First matched file path.

        Raises
        ------
        None

        Examples
        --------
        >>> agent = ContextInputAgent(api_key=None)
        >>> agent._extract_file_by_extension("Use line.sgy", [".sgy"])
        'line.sgy'
        >>> agent._extract_file_by_extension("Invert a.dat with the seismic srt.dat",
        ...                                  [".dat"], exclude=["a.dat"])
        'srt.dat'
        """
        skip = [str(f) for f in exclude if f]
        for name, _, _ in _file_names(text, extensions):
            if not any(_same_file(name, other) for other in skip):
                return name
        return None

    def _gpr_inputs(self, text: str, taken: Sequence[Any] = (),
                    methods: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """The GPR line a request names, and the velocity or permittivity it states.

        A file with a suffix only radar data has is the line. A SEG-Y or
        ``.npz`` file is when the request is about GPR and not seismic: the
        model's reading (``methods``) where it gave one, the words otherwise.
        A velocity is taken only as written with its unit (m/ns, cm/ns); a
        depth must never rest on one the request does not state.

        Examples
        --------
        >>> agent = ContextInputAgent(api_key=None)
        >>> agent._gpr_inputs("Process LINE01.DZT; the velocity is 9 cm/ns")
        {'gpr_file': 'LINE01.DZT', 'gpr_velocity': 0.09}
        >>> agent._gpr_inputs("Pick the first breaks in shot.sgy")
        {}
        >>> agent._gpr_inputs("Process the georadar line in a.sgy, permittivity of 9")
        {'gpr_file': 'a.sgy', 'gpr_permittivity': 9.0}
        """
        from PyHydroGeophysX.data_processing.gpr import GPR_ONLY_SUFFIXES

        def decided(method: str, words: bool) -> bool:
            stated = (methods or {}).get(method)
            return stated if isinstance(stated, bool) else words

        wanted = decided("gpr", names_gpr(text))
        seismic = decided("seismic", names_unnegated(text, "seismic", prefix=True)
                          or names_unnegated(text, "srt"))
        found: Dict[str, Any] = {}
        line = self._extract_file_by_extension(text, list(GPR_ONLY_SUFFIXES), exclude=taken)
        if not line and wanted and not seismic:
            line = self._extract_file_by_extension(text, [".sgy", ".segy", ".npz"], exclude=taken)
        if line:
            found["gpr_file"] = line
        if not (line or wanted):
            return found
        velocity = re.search(r"(?<![\w.])(\d*\.?\d+)\s*(c?m)\s*/\s*ns\b", text, re.IGNORECASE)
        if velocity:
            value = float(velocity.group(1))
            found["gpr_velocity"] = round(value / 100.0 if velocity.group(2).lower() == "cm"
                                          else value, 6)
        permittivity = re.search(r"(?:permittivity|dielectric constant|介电常数|ε_?r?)\s*"
                                 r"(?:of|is|=|:|为|：)?\s*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
        if permittivity and not velocity:
            found["gpr_permittivity"] = float(permittivity.group(1))
        return found

    def _infer_instrument_from_text(self, text: str) -> Optional[str]:
        """Infer ERT instrument name from text.

        Parameters
        ----------
        text : str
            Natural-language request.

        Returns
        -------
        str or None
            Canonical instrument name if detected.

        Raises
        ------
        None

        Examples
        --------
        >>> agent = ContextInputAgent(api_key=None)
        >>> agent._infer_instrument_from_text("DAS-1 data")
        'DAS-1'
        >>> agent._infer_instrument_from_text("invert the existing survey") is None
        True
        >>> agent._infer_instrument_from_text("用SuperSting测的数据")
        'Sting'
        """
        return infer_instrument(text)

    def _missing_or_ambiguous_fields(
        self,
        workflow_config: Dict[str, Any],
        user_request: str,
    ) -> List[str]:
        """Return fields that should be reviewed before execution.

        Parameters
        ----------
        workflow_config : dict
            Parsed workflow configuration.
        user_request : str
            Original request.

        Returns
        -------
        list of str
            Missing or ambiguous field names.

        Raises
        ------
        None

        Examples
        --------
        >>> agent = ContextInputAgent(api_key=None)
        >>> agent._missing_or_ambiguous_fields({}, "run ERT inversion")
        ['data_file or ert_file', 'instrument']
        """
        lower = (user_request or "").lower()
        missing: List[str] = []

        wants_ert = (
            # As words: "convert" and "desert" contain "ert".
            bool(re.search(r"\b(?:ert|resistivity)\b", lower))
            or bool(workflow_config.get("ert_file") or workflow_config.get("data_file"))
            or bool(workflow_config.get("time_lapse_files") or workflow_config.get("timelapse_files"))
        )
        wants_time_lapse = (
            "time-lapse" in lower
            or "timelapse" in lower
            or workflow_config.get("inversion_mode") == "time-lapse"
        )
        wants_seismic = (
            "seismic" in lower
            or "srt" in lower
            or bool(workflow_config.get("seismic_file") or workflow_config.get("raw_seismic_file"))
        )
        wants_tdem = names_unnegated(lower, "tdem") or bool(workflow_config.get("tdem_file"))
        wants_mt = names_mt(user_request or "") or bool(workflow_config.get("mt_files")
                                                         or workflow_config.get("mt_file"))
        wants_gpr = names_gpr(user_request or "") or bool(workflow_config.get("gpr_file"))
        instrument_is_explicit = any(
            token in lower
            for token in [
                "syscal",
                "e4d",
                "abem",
                "das-1",
                "das1",
                "bert",
                "sting",
                "ares",
                "protocol dc",
            ]
        )
        instrument_needs_review = (
            not workflow_config.get("instrument")
            or (workflow_config.get("instrument") == "Syscal" and not instrument_is_explicit)
        )

        if wants_time_lapse:
            files = workflow_config.get("time_lapse_files") or workflow_config.get("timelapse_files") or []
            if len(files) < 2:
                missing.append("at least two time_lapse_files")
            if instrument_needs_review:
                missing.append("instrument")
        elif wants_ert:
            if not (workflow_config.get("ert_file") or workflow_config.get("data_file")):
                missing.append("data_file or ert_file")
            if instrument_needs_review:
                missing.append("instrument")

        if (
            wants_seismic
            and not workflow_config.get("seismic_file")
            and not workflow_config.get("raw_seismic_file")
            and not wants_ert
        ):
            missing.append("seismic_file or raw_seismic_file")

        if wants_tdem and not workflow_config.get("tdem_file") and not workflow_config.get("data_file"):
            missing.append("tdem_file")

        if wants_mt and not (workflow_config.get("mt_files") or workflow_config.get("mt_file")):
            missing.append("mt_files")

        if wants_gpr and not workflow_config.get("gpr_file"):
            missing.append("gpr_file")

        if not any([wants_ert, wants_time_lapse, wants_seismic, wants_tdem, wants_mt, wants_gpr]):
            missing.append("workflow type")

        # Keep order stable and remove duplicates.
        deduped: List[str] = []
        for item in missing:
            if item not in deduped:
                deduped.append(item)
        return deduped

    def _extract_hydro_model_regex(self, text: str) -> Dict[str, Any]:
        """
        Extract MODFLOW/ParFlow configuration using regex as a fallback.

        Looks for:
        - modflow_dir / parflow_dir / model_directory
        - run_name / model_name
        - idomain file
        - timestep / nlay / plot_layer
        """
        import re

        def _find_path(patterns: list) -> Optional[str]:
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    value = match.group(1).strip().strip('"').strip("'")
                    return value
            return None

        modflow_dir = _find_path([
            r'modflow\s+(?:dir|directory|folder|path)\s*[:=]\s*([^\s,]+)',
            r'modflow\s+workspace\s*[:=]\s*([^\s,]+)',
        ])
        parflow_dir = _find_path([
            r'parflow\s+(?:dir|directory|folder|path)\s*[:=]\s*([^\s,]+)',
            r'par\s*flow\s+(?:dir|directory|folder|path)\s*[:=]\s*([^\s,]+)',
        ])
        model_directory = _find_path([
            r'model\s+(?:dir|directory|folder|path)\s*[:=]\s*([^\s,]+)'
        ])

        run_name = _find_path([r'run[_\s]*name\s*[:=]\s*([^\s,]+)'])
        model_name = _find_path([r'model[_\s]*name\s*[:=]\s*([^\s,]+)'])
        idomain_file = _find_path([
            r'idomain\s*(?:file|path)?\s*[:=]\s*([^\s,]+)',
            r'\b(id\.txt)\b'
        ])

        def _find_int(pattern: str) -> Optional[int]:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    return int(match.group(1))
                except ValueError:
                    return None
            return None

        timestep = _find_int(r'timestep\s*[:=]\s*(\d+)')
        nlay = _find_int(r'nlay\s*[:=]\s*(\d+)')
        plot_layer = _find_int(r'plot\s*layer\s*[:=]\s*(\d+)')

        hydro_model = None
        if "modflow" in text.lower() and "parflow" in text.lower():
            hydro_model = "both"
        elif "modflow" in text.lower():
            hydro_model = "modflow"
        elif "parflow" in text.lower() or "par flow" in text.lower():
            hydro_model = "parflow"

        return {
            "hydro_model": hydro_model,
            "modflow_dir": modflow_dir,
            "parflow_dir": parflow_dir,
            "model_directory": model_directory,
            "run_name": run_name,
            "model_name": model_name,
            "idomain_file": idomain_file,
            "timestep": timestep,
            "nlay": nlay,
            "plot_layer": plot_layer,
        }
    
    def _build_context(self, available_data: Optional[Dict[str, Any]]) -> str:
        """Build context string about available data and options."""
        context_parts = []
        
        if available_data:
            selected = {key: value for key, value in available_data.items()
                        if key.endswith(('_file', '_files', '_dir')) and value}
            if selected:
                context_parts.append('User-selected inputs by role (authoritative paths):\n'
                                     + json.dumps(selected, ensure_ascii=False, default=str))
            if 'data_files' in available_data:
                context_parts.append(f"Available data files: {', '.join(available_data['data_files'])}")
            if 'instruments' in available_data:
                context_parts.append(f"Supported instruments: {', '.join(available_data['instruments'])}")
            if 'site_info' in available_data:
                context_parts.append(f"Site information: {json.dumps(available_data['site_info'], indent=2)}")
        
        return "\n".join(context_parts) if context_parts else "No additional context provided."
    
    def _create_inversion_prompt(self, user_request: str, context: str) -> str:
        """Create focused prompt for ERT inversion configuration only."""
        prompt = f"""You are an expert geophysicist configuring an ERT (Electrical Resistivity Tomography) inversion.

User Request:
{user_request}

Available Context:
{context}

Extract ONLY ERT inversion configuration in JSON format:

1. **Data source**:
   - data_file: Path to the ERT data file, when the request has ERT data (extract
     from text). Leave it out when it has none: a file selected for another
     method (tdem_file, seismic_file, mt_files, gravmag_file, gpr_file) is that
     method's data, never data_file.
   - project_dir: Project directory path (extract folder path, e.g., "data/ERT/E4D")
   - instrument: One of ['DAS-1', 'Syscal', 'ABEM-Lund', 'Protocol DC', 'BERT', 'Sting', 'ARES', 'E4D', 'Subsurface Insights', 'PRIME/RESIMGR', 'Custom']
     * Match EXACT instrument name from request
     * "E4D" → use "E4D", "DAS" → use "DAS-1", "Syscal" → use "Syscal"
     * "Subsurface Insights" / "SubInsights" (results_processed_*.csv exports) → use "Subsurface Insights"
     * "BGS PRIME" / "RESIMGR" (.tab exports) → use "PRIME/RESIMGR"
   - crs: Coordinate system ('local' or 'EPSG:XXXX')

2. **Inversion type**:
   - inversion_mode: 'standard' OR 'time-lapse'
   - If time-lapse (keywords: time-lapse, temporal, monitoring, 4D, repeated surveys):
     * time_lapse_files: List of ALL data files in temporal order (extract all filenames)
     * time_lapse_method: only 'temporal_constraint' is implemented (all
       surveys inverted together under a temporal constraint). Use it
       unless the request explicitly names another scheme, in which case
       report that name so the workflow can say it was not honoured.
     * temporal_regularization: Temporal smoothing weight (extract if mentioned)

3. **Inversion parameters**:
   - lambda: Regularization parameter (extract if mentioned, default: 15-20)
   - max_iterations: Maximum iterations (extract if mentioned, default: 10)
   - method: Linear solver, ONLY if the request names one; otherwise leave it
     out, and the inversion's own default is used
   - use_gpu: Boolean for GPU acceleration
   - Put these solver parameters in inversion_params.
   - At TOP LEVEL: max_attempts (total evaluations including the first), auto_adjust
     (false if no optimization requested), quality_threshold (if specified).
   - Preserve explicit limits. Do not confuse solver iterations with optimization attempts.

4. **Petrophysical parameters** (ONLY if water content conversion mentioned):
   - Extract explicit values: rho_sat, porosity, n, m
   - Example: "rho_sat = 541" → {{"rho_sat": 541}}
   - Return empty dict {{}} if not mentioned

IMPORTANT:
- Focus ONLY on inversion/ERT parameters
- DO NOT extract climate, meteorological, or site information
- Return ONLY valid JSON, no explanatory text
- For time-lapse: extract ALL filenames mentioned in numbered lists or bullet points

Example output:
{{
  "inversion_mode": "time-lapse",
  "time_lapse_files": ["2021-10-08_1400.ohm", "2021-11-08_1230.ohm", "2021-12-08_1230.ohm"],
  "time_lapse_method": "temporal_constraint",
  "temporal_regularization": 15.0,
  "data_file": "2021-10-08_1400.ohm",
  "project_dir": "data/ERT/E4D",
  "instrument": "E4D",
  "inversion_params": {{"lambda": 15.0, "max_iterations": 10}}
}}

Generate JSON now:"""
        return prompt
    
    def _create_data_fusion_prompt(self, user_request: str) -> str:
        """Create focused prompt for data fusion configuration."""
        prompt = f"""You are extracting multi-method geophysical data fusion configuration from a request.

User Request:
{user_request}

Extract ONLY data fusion parameters in JSON format:

1. **Data fusion type** (if multi-method analysis mentioned):
   - fusion_pattern: 'full_integration', 'structure_constraint', 'cross_validation', or null
   - methods: List of methods ['seismic', 'ert', 'petrophysics']
   
2. **Seismic data** (if mentioned):
   - seismic_file: Path to seismic data file
   - velocity_threshold: Velocity threshold for interface extraction (m/s)
   - seismic_params:
     * lam: Regularization (default: 50)
     * zWeight: Vertical smoothing weight (default: 0.2)
     * vTop: Top layer velocity constraint (default: 500)
     * vBottom: Bottom layer velocity constraint (default: 5000)
     
3. **ERT data** (if mentioned):
   - ert_file: Path to ERT data file
   - ert_params:
     * lambda: Regularization parameter (extract if mentioned)
     * max_iterations: Maximum iterations (default: 20)
     * limits: [min_rho, max_rho] resistivity limits
     
4. **Mesh parameters** (if mentioned):
   - mesh_quality: Mesh quality parameter (default: 31)
   - mesh_params:
     * paraDepth: Parameter domain depth
     * paraDX: Parameter spacing
     * paraMaxCellSize: Maximum cell size
     
5. **Petrophysical parameters** (if mentioned):
   - n_realizations: Number of Monte Carlo realizations (default: 100)
   - layer_params: Layer-specific parameters dict
     * Extract for each layer (e.g., "regolith", "fractured_bedrock"):
       - rho_sat_range: [min, max] (Ωm)
       - n_range: [min, max] (cementation exponent)
       - porosity_range: [min, max] (-)
       
6. **Output settings**:
   - output_dir: Output directory path
   - coverage_threshold: Coverage threshold for plotting (default: -1.0)

IMPORTANT:
- Focus ONLY on data fusion parameters
- Return null for fusion_pattern if NOT multi-method
- Return ONLY valid JSON, no explanatory text
- Extract layer names exactly as mentioned (e.g., "regolith", "fractured_bedrock")

Example output (full data fusion):
{{
  "fusion_pattern": "full_integration",
  "methods": ["seismic", "ert", "petrophysics"],
  "seismic_file": "data/Seismic/srtfieldline2.dat",
  "ert_file": "data/ERT/Bert/fielddataline2.dat",
  "velocity_threshold": 1000,
  "seismic_params": {{"lam": 50, "zWeight": 0.2, "vTop": 500, "vBottom": 5000}},
  "ert_params": {{"lambda": 20, "max_iterations": 20, "limits": [1.0, 10000.0]}},
  "mesh_quality": 31,
  "n_realizations": 100,
  "layer_params": {{
    "regolith": {{
      "rho_sat_range": [50, 250],
      "n_range": [1.3, 2.2],
      "porosity_range": [0.25, 0.35]
    }},
    "fractured_bedrock": {{
      "rho_sat_range": [165, 350],
      "n_range": [2.0, 2.2],
      "porosity_range": [0.2, 0.3]
    }}
  }},
  "output_dir": "results/data_fusion_field",
  "coverage_threshold": -1.0
}}

Example output (no fusion):
{{
  "fusion_pattern": null
}}

Generate JSON now:"""
        return prompt
    
    def _create_climate_prompt(self, user_request: str) -> str:
        """Create focused prompt for climate data configuration only."""
        prompt = f"""You are extracting climate/meteorological data requirements from a geophysical monitoring request.

User Request:
{user_request}

Extract ONLY climate data configuration in JSON format:

1. **Climate data required?**
   - use_climate: true if the request asks for meteorological data - climate, weather, precipitation, air temperature, ET, evapotranspiration - to be retrieved or compared with the surveys
   - use_climate: false otherwise. A temperature correction of the resistivity (to a reference temperature, from a ground-temperature logger or model) is NOT a climate request, and "weathered" / "weathering" rock is geology, not weather

2. **If use_climate = true**, extract climate_config:
   - coords: [longitude, latitude] in decimal degrees
     * Extract from text: "38.92584°N, -106.97998°W" → [-106.97998, 38.92584]
     * Longitude first (negative for W), latitude second (positive for N)
   - dates: [start_date, end_date] in "YYYY-MM-DD" format
     * Extract explicit date range if mentioned
     * Format: "September 2021 to March 2022" → ["2021-09-01", "2022-03-31"]
   - variables: List of climate variables mentioned
     * Available: ["prcp", "tmin", "tmax", "pet"] (precipitation, daily minimum and maximum air temperature, reference evapotranspiration)
     * Extract if explicitly requested; name anything else asked for as it was asked, so it can be reported as unavailable
   - pet_method: PET calculation method if mentioned
     * "Penman-Monteith" → "penman_monteith"
     * "Hargreaves" → "hargreaves"
   - time_scale: "daily" or "monthly" (extract if mentioned)
   - antecedent_days: List of antecedent periods if mentioned
     * "7-day and 14-day cumulative" → [7, 14]

3. **Site information** (if provided):
   - name: Site name
   - location: Location description
   - coordinates: Formatted coordinate string (e.g., "38.92584°N, -106.97998°W")
   - elevation: Elevation with units (e.g., "3,150 meters")

IMPORTANT:
- Focus ONLY on climate/meteorological/site parameters
- DO NOT extract inversion or ERT parameters
- If no climate data mentioned, return {{"use_climate": false}}
- Return ONLY valid JSON, no explanatory text

Example output (climate requested):
{{
  "use_climate": true,
  "climate_config": {{
    "coords": [-106.97998, 38.92584],
    "dates": ["2021-09-01", "2022-03-31"],
    "variables": ["prcp", "tmin", "tmax", "pet"],
    "pet_method": "penman_monteith",
    "time_scale": "daily",
    "antecedent_days": [7, 14]
  }},
  "site_info": {{
    "name": "Mt. Snodgrass Monitoring Site",
    "location": "Near Crested Butte, Colorado, USA",
    "coordinates": "38.92584°N, -106.97998°W",
    "elevation": "3,150 meters"
  }}
}}

Example output (no climate):
{{
  "use_climate": false
}}

Generate JSON now:"""
        return prompt

    def _create_hydro_model_prompt(self, user_request: str) -> str:
        """Create focused prompt for hydrological model output configuration (MODFLOW / ParFlow)."""
        prompt = f"""You are extracting hydrological model output loading configuration.

User Request:
{user_request}

Extract ONLY hydrological model output parameters in JSON format:

1. **Model type**:
   - hydro_model: "modflow", "parflow", "both", or null

2. **Directories / paths**:
   - modflow_dir: Path to MODFLOW model directory
   - parflow_dir: Path to ParFlow model directory
   - model_directory: If a shared model directory is given, put it here
   - idomain_file: Path to MODFLOW idomain/id.txt file (if mentioned)

3. **Model identifiers**:
   - model_name: MODFLOW model name (for porosity via flopy)
   - run_name: ParFlow run name (prefix for .out.satur.*.pfb files)

4. **Load options**:
   - timestep: MODFLOW timestep index (integer)
   - parflow_timestep: ParFlow timestep index (integer)
   - nlay: Number of MODFLOW layers (integer)
   - plot_layer: Layer index to visualize (integer)
   - load_water_content: true/false
   - load_porosity: true/false
   - load_saturation: true/false

IMPORTANT:
- Focus ONLY on model output loading (not inversion/ERT/seismic)
- Return ONLY valid JSON, no explanatory text
- If a field is not mentioned, omit it or set to null

Example output (MODFLOW):
{{
  "hydro_model": "modflow",
  "modflow_dir": "examples/data/modflow",
  "idomain_file": "examples/data/modflow/id.txt",
  "model_name": "TLnewtest2sfb2",
  "timestep": 1,
  "nlay": 3,
  "plot_layer": 0,
  "load_water_content": true,
  "load_porosity": true
}}

Example output (ParFlow):
{{
  "hydro_model": "parflow",
  "parflow_dir": "examples/data/parflow/test2",
  "run_name": "test2",
  "parflow_timestep": 0,
  "plot_layer": 19,
  "load_saturation": true,
  "load_porosity": true
}}

Generate JSON now:"""
        return prompt
    
    def _create_tdem_prompt(self, user_request: str) -> str:
        """Create focused prompt for TDEM configuration extraction."""
        prompt = f"""You are extracting Time-Domain Electromagnetic (TDEM) configuration from a request.

User Request:
{user_request}

Extract ONLY TDEM parameters in JSON format:

1. **TDEM Mode**:
   - tdem_mode: 'inversion', 'forward', or 'hydro_to_tdem'
   
2. **Data source** (for inversion mode):
   - tdem_file: Path to the TDEM data, exactly as the request writes it. Either a
     sounding table (.txt/.csv/.dat with columns TIME BZ UNCERTAINTY), or an
     instrument survey: a TEMcompany/TEM2Go project folder or its project.tiw /
     project.db file, a TEM2Go acquisition folder with a raw .stb stream, a
     *_StationData.xyz export, or a tTEM .skb file.
   - tem_moment: 'LM+HM', 'HM' or 'LM', only if the request names the moment(s)

3. **Survey parameters**:
   - source_radius: Loop radius in meters (extract if mentioned, default: 10)
   - times: Time channels array (if specified, e.g., "10µs to 10ms")
   
4. **Inversion parameters** (for inversion mode):
   - n_layers: Number of layers (extract if mentioned, default: 20)
   - min_thickness: Minimum layer thickness in meters (default: 0.5)
   - max_thickness: Maximum layer thickness in meters (default: 10)
   - starting_conductivity: Starting conductivity in S/m (default: 0.001)
   - use_irls: Use sparse regularization (default: true)
   - max_iterations: Maximum iterations (default: 50)

5. **Forward modeling parameters** (for forward mode):
   - thicknesses: Layer thicknesses array (meters)
   - conductivity: Layer conductivities array (S/m)
   - noise_level: Noise level as fraction (default: 0.05 = 5%)

6. **Hydro-to-TDEM parameters** (for hydro_to_tdem mode):
   - water_content: Path to water content data
   - porosity: Path to porosity data
   - layer_thicknesses: Layer thicknesses
   - Petrophysical parameters:
     * sigma_w: Pore water conductivity (S/m, default: 0.05)
     * m: Cementation exponent (default: 1.5)
     * n: Saturation exponent (default: 2.0)

IMPORTANT:
- Only extract TDEM-related parameters
- Return {{"tdem_mode": null}} if no TDEM processing mentioned
- Return ONLY valid JSON, no explanatory text

Example output (inversion):
{{
  "tdem_mode": "inversion",
  "tdem_file": "tdem_synthetic_data.txt",
  "source_radius": 10.0,
  "n_layers": 20,
  "use_irls": true,
  "max_iterations": 50
}}

Example output (no TDEM):
{{
  "tdem_mode": null
}}

Generate JSON now:"""
        return prompt
    
    def _create_seismic_prompt(self, user_request: str) -> str:
        """Create focused prompt for seismic refraction configuration extraction."""
        prompt = f"""You are extracting seismic refraction tomography (SRT) configuration from a request.

User Request:
{user_request}

Extract ONLY seismic parameters in JSON format:

1. **Data source**:
   - seismic_file: Path to seismic travel time data file (.dat format)
   
2. **Inversion parameters**:
   - lam: Lambda/regularization parameter (extract if mentioned, default: 50)
   - z_weight: Vertical smoothing weight (extract if mentioned, default: 0.2)
   - v_top: Top velocity constraint in m/s (extract if mentioned, default: 500)
   - v_bottom: Bottom velocity constraint in m/s (extract if mentioned, default: 5000)
   - para_depth: Parametric depth in meters (extract if mentioned, default: 30)
   - velocity_limits: [min, max] velocity limits in m/s (default: [300, 8000])
   
3. **Interface extraction**:
   - extract_interfaces: Whether to extract velocity interfaces (default: true)
   - velocity_threshold: Main threshold for interface extraction in m/s (extract if mentioned, default: 1200)
   - velocity_thresholds: List of thresholds for multiple interfaces (e.g., [1200, 3000, 5000])
   
4. **Geological interpretation hints**:
   - < 1200 m/s: Regolith/weathered soil
   - 1200-3000 m/s: Fractured rock
   - > 3000 m/s: Competent bedrock

IMPORTANT:
- Only extract seismic-related parameters
- Look for velocity values mentioned in the request
- Return {{"seismic_only": false}} if no seismic processing mentioned
- Set "seismic_only": true for standalone seismic workflows
- Return ONLY valid JSON, no explanatory text

Example output (seismic inversion):
{{
  "seismic_only": true,
  "seismic_file": "synthetic_seismic_data.dat",
  "lam": 50,
  "z_weight": 0.2,
  "v_top": 500,
  "v_bottom": 5000,
  "para_depth": 30,
  "extract_interfaces": true,
  "velocity_thresholds": [1200, 5000]
}}

Example output (no seismic):
{{
  "seismic_only": false
}}

Generate JSON now:"""
        return prompt

    def _create_gpr_prompt(self, user_request: str) -> str:
        """Create focused prompt for ground-penetrating radar configuration extraction."""
        return f"""You are extracting ground-penetrating radar (GPR) configuration from a request.

User Request:
{user_request}

Extract ONLY GPR settings in JSON format:

1. gpr_file: the GPR line, exactly as the request writes it: a GSSI .DZT, a
   pulseEKKO .DT1 or its .HD header, a MALA .rd3/.rd7 or its .rad header, a
   SEG-Y (.sgy/.segy) the request says is radar, or a PyHydroGeophysX .npz. A
   folder holding the MODFLOW example model (Watercontent.npy, Porosity.npy)
   stands for the simulated example line. null when none is named.
2. gpr_velocity: the radar velocity in m/ns, ONLY if the request states one
   (convert cm/ns to m/ns). Never supply a typical value: every depth rests on
   this number, and a missing velocity is reported as missing.
3. gpr_permittivity: the relative permittivity, ONLY if the request states one
   and no velocity.
4. gpr_params, only what the request asks for:
   - bandpass: true, or [low_mhz, high_mhz] when a band is given
   - migrate: true to migrate (collapse hyperbolas)
   - gain: "agc", "tpow" or "none"
   - trace_spacing: metres between traces, if stated
   - frequency_mhz: antenna frequency, if stated

Return ONLY valid JSON, no explanatory text. Example:
{{
  "gpr_file": "LINE001.DZT",
  "gpr_velocity": 0.08,
  "gpr_params": {{"migrate": true}}
}}

Generate JSON now:"""

    def _extract_config_from_response(self, response: str) -> Dict[str, Any]:
        """Extract JSON configuration from LLM response."""
        # Try to find JSON in response
        try:
            # First, try direct parsing
            config = json.loads(response)
            return config
        except json.JSONDecodeError:
            # Try to extract JSON from markdown code blocks
            import re
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
            if json_match:
                try:
                    config = json.loads(json_match.group(1))
                    return config
                except json.JSONDecodeError:
                    pass
            
            # Try to find anything between { and }
            config = parse_json_object(response)
            if config is not None:
                return config
        
        # If all fails, return minimal config and log warning
        print("[WARN] Could not parse JSON from LLM response. Using minimal config.")
        return {}
    
    def _validate_and_complete_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Validate configuration and add missing defaults."""
        from pathlib import Path

        # Some model responses nest workflow controls with solver parameters.
        params = config.get('inversion_params')
        if isinstance(params, dict):
            for key in ('max_attempts', 'auto_adjust', 'quality_threshold'):
                if key in params:
                    config.setdefault(key, params.pop(key))
            if 'max_iter' in params:
                params.setdefault('max_iterations', params.pop('max_iter'))
        if 'max_attempts' in config:
            attempts = config['max_attempts']
            if isinstance(attempts, bool) or int(attempts) != float(attempts) or int(attempts) < 1:
                raise ValueError('max_attempts must be a positive integer including the initial evaluation.')
            config['max_attempts'] = int(attempts)

        # First, flatten nested structures if present
        # Handle 'data_source' nested structure
        if 'data_source' in config and isinstance(config['data_source'], dict):
            data_source = config.pop('data_source')
            # Extract nested fields to top level if not already present
            for key in ['instrument', 'data_file', 'electrode_file', 'project_dir', 'crs']:
                if key in data_source and key not in config:
                    config[key] = data_source[key]
        
        # Handle 'inversion_type' nested structure
        if 'inversion_type' in config and isinstance(config['inversion_type'], dict):
            inversion_type = config.pop('inversion_type')
            if 'inversion_mode' in inversion_type and 'inversion_mode' not in config:
                config['inversion_mode'] = inversion_type['inversion_mode']
        
        # Handle 'uncertainty_quantification' nested structure
        if 'uncertainty_quantification' in config and isinstance(config['uncertainty_quantification'], dict):
            uncertainty = config.pop('uncertainty_quantification')
            if 'run_uncertainty' in uncertainty and 'run_uncertainty' not in config:
                config['run_uncertainty'] = uncertainty['run_uncertainty']
            if 'n_realizations' in uncertainty and 'n_realizations' not in config:
                config['n_realizations'] = uncertainty['n_realizations']

        # Raw SEG-Y/SEGY files are preprocessing inputs, not PyGIMLi travel-time
        # files. Keep them separate so the workflow inserts first-break picking.
        seismic_file = config.get("seismic_file")
        if seismic_file and Path(str(seismic_file)).suffix.lower() in {".sgy", ".segy"}:
            config["raw_seismic_file"] = seismic_file
            config.pop("seismic_file", None)

        seismic_only = bool(config.get("seismic_only")) and not any(
            [
                config.get("ert_file"),
                config.get("data_file"),
                config.get("time_lapse_files"),
                config.get("timelapse_files"),
            ]
        )
        if config.get("raw_seismic_file") and not (config.get("ert_file") or config.get("data_file")):
            seismic_only = True

        if seismic_only:
            seismic_defaults = {
                "crs": "local",
                "seismic_only": True,
                "extract_interfaces": True,
                "velocity_threshold": 1200,
                "inversion_params": {
                    "lam": 50,
                    "zWeight": 0.2,
                    "vTop": 500,
                    "vBottom": 5000,
                    "paraDepth": 30.0,
                    "limits": [300.0, 8000.0],
                },
                "raw_seismic_processing": bool(config.get("raw_seismic_file")),
                "first_break_params": {
                    "threshold": 0.2,
                    "noise_multiplier": 5.0,
                    "max_time": 0.15,
                    "agc_window": 0.05,
                },
            }
            for key, value in seismic_defaults.items():
                if key not in config:
                    config[key] = value
                elif isinstance(value, dict) and isinstance(config[key], dict):
                    for subkey, subvalue in value.items():
                        config[key].setdefault(subkey, subvalue)
            return config
        
        # Set defaults
        # No 'instrument' default either. A guessed one contradicts the file
        # header whenever it is wrong, and the loader then refuses the file;
        # left unset, the run reads the instrument from the header instead.
        defaults = {
            'crs': 'local',
            'inversion_mode': 'standard',  # or 'time-lapse'
            # No linear solver: the inversion's own default applies (spd_cholesky
            # for the time-lapse normal equations) unless the request names one.
            'inversion_params': {
                'lambda': 20.0,
                'max_iterations': 10,
                'use_gpu': False
            },
            # No 'use_climate' default: absent means undecided, and wants_climate
            # then reads the request; an explicit value is final.
            'use_seismic': False,
            'run_uncertainty': True,
            'n_realizations': 100,
            'petrophysical_params': {}
        }
        
        # Merge with defaults
        for key, value in defaults.items():
            if key not in config:
                config[key] = value
            elif isinstance(value, dict) and isinstance(config[key], dict):
                # Merge nested dicts
                for subkey, subvalue in value.items():
                    if subkey not in config[key]:
                        config[key][subkey] = subvalue
        
        # Validate time-lapse specific fields
        if config.get('inversion_mode') == 'time-lapse':
            if 'time_lapse_files' not in config or not config['time_lapse_files']:
                print("[WARN] time-lapse mode requested but no time_lapse_files provided")
                config['inversion_mode'] = 'standard'
            else:
                # Set defaults for time-lapse
                if 'time_lapse_method' not in config:
                    # What the solver actually does. A difference inversion is
                    # not implemented here, and naming one would make every
                    # report describe the run as one.
                    config['time_lapse_method'] = IMPLEMENTED_SCHEME
                if 'temporal_regularization' not in config:
                    config['temporal_regularization'] = 10.0
        
        return config
    
    def explain_config(self, config: Dict[str, Any]) -> str:
        """
        Generate human-readable explanation of workflow configuration.
        
        Args:
            config: Workflow configuration dictionary
            
        Returns:
            Formatted explanation string
        """
        prompt = f"""Explain the following ERT workflow configuration in clear, user-friendly language:

Configuration:
{json.dumps(config, indent=2)}

Provide a concise explanation covering:
1. What type of analysis will be performed (standard or time-lapse)
2. Key inversion parameters and their meaning
3. Any special features enabled (climate data, seismic constraints, uncertainty analysis)
4. Expected outputs

Keep it brief (3-5 sentences) and avoid technical jargon where possible."""

        if self.llm_enabled:
            try:
                return self.query_llm(prompt)
            except Exception as exc:  # noqa: BLE001 - the configuration is still explained
                self._log_execution(f"The model could not explain the configuration "
                                    f"({type(exc).__name__}: {exc}); a plain summary "
                                    f"is given instead.", level="WARNING")
        return self._explain_offline(config)

    @staticmethod
    def _explain_offline(config: Dict[str, Any]) -> str:
        """A plain summary of a configuration, for a run with no model to write one.

        >>> ContextInputAgent._explain_offline({"data_file": "a.ohm", "instrument": "E4D"})
        'Standard ERT inversion of a.ohm (E4D).'
        """
        files = config.get("time_lapse_files") or config.get("timelapse_files") or []
        single = config.get("data_file") or config.get("ert_file")
        parts = []
        if len(files) > 1:
            parts.append(f"Time-lapse ERT inversion of {len(files)} surveys")
        elif single:
            parts.append(f"Standard ERT inversion of {single}")
        for key, label in (("seismic_file", "seismic travel times"),
                           ("raw_seismic_file", "raw seismic records"),
                           ("tdem_file", "a TDEM sounding"),
                           ("gpr_file", "a GPR line")):
            if config.get(key):
                parts.append(f"{label} from {config[key]}")
        sites = config.get("mt_files") or ([config["mt_file"]] if config.get("mt_file") else [])
        if sites:
            parts.append(f"{len(sites)} MT site{'s' if len(sites) > 1 else ''} from {', '.join(map(str, sites))}")
        text = ", with ".join(parts[:1] + [", ".join(parts[1:])]) if len(parts) > 1 else (
            parts[0] if parts else "No input data are named yet")
        if config.get("instrument"):
            text += f" ({config['instrument']})"
        if config.get("convert_to_water_content") or config.get("petrophysical_params"):
            text += "; the resistivity is converted to water content"
        return text + "."
    
    def _normalize_timelapse_paths(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize file paths for time-lapse inversion workflows.
        
        When time-lapse mode is detected, this method ensures all file paths
        are properly formatted with the correct base directory and that filenames
        are extracted from any full paths provided.
        
        Args:
            config: Workflow configuration with time-lapse files
            
        Returns:
            Updated configuration with normalized paths
        """
        from pathlib import Path

        # Extract or set base data directory
        if 'project_dir' in config:
            base_data_dir = Path(config['project_dir'])
        else:
            # Try to infer from data_file or time_lapse_files
            if 'data_file' in config:
                base_data_dir = Path(config['data_file']).parent
            elif 'time_lapse_files' in config and config['time_lapse_files']:
                base_data_dir = Path(config['time_lapse_files'][0]).parent
            else:
                # Default to common E4D location
                base_data_dir = Path('data/ERT/E4D')
        
        # Clean up project_dir (remove leading ./)
        if str(base_data_dir).startswith('./'):
            base_data_dir = Path(str(base_data_dir)[2:])
        
        # Ensure project_dir is set
        config['project_dir'] = str(base_data_dir)
        
        # Normalize baseline_file if present
        if 'baseline_file' in config:
            baseline_name = Path(config['baseline_file']).name
            config['baseline_file'] = str(base_data_dir / baseline_name)
            # Set data_file to match baseline
            config['data_file'] = config['baseline_file']
        elif 'data_file' in config:
            # Use data_file as baseline
            data_file_name = Path(config['data_file']).name
            config['data_file'] = str(base_data_dir / data_file_name)
            config['baseline_file'] = config['data_file']
        
        # Normalize time_lapse_files list
        if 'time_lapse_files' in config and config['time_lapse_files']:
            normalized_files = []
            for file_path in config['time_lapse_files']:
                # Extract just the filename
                filename = Path(file_path).name
                # Construct full path with base directory
                full_path = str(base_data_dir / filename)
                normalized_files.append(full_path)
            
            config['time_lapse_files'] = normalized_files
            
            # If baseline_file not set, use first time-lapse file
            if 'baseline_file' not in config:
                config['baseline_file'] = config['time_lapse_files'][0]
                config['data_file'] = config['baseline_file']
        
        # Normalize electrode_file if present
        if 'electrode_file' in config:
            electrode_name = Path(config['electrode_file']).name
            config['electrode_file'] = str(base_data_dir / electrode_name)
        
        return config
    
    def _normalize_climate_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize and validate climate data configuration.
        
        Ensures climate_config has all required fields with proper formatting.
        If dates are not specified, infers them from ERT survey dates.
        
        Args:
            config: Workflow configuration with climate settings
            
        Returns:
            Updated configuration with normalized climate_config
        """
        from datetime import datetime, timedelta
        from pathlib import Path

        # Ensure use_climate flag is set
        if 'climate_config' in config and not config.get('use_climate'):
            config['use_climate'] = True
        
        # Initialize climate_config if not present
        if 'climate_config' not in config:
            config['climate_config'] = {}
        
        climate_cfg = config['climate_config']
        
        # Set default climate variables if not specified
        if 'variables' not in climate_cfg:
            climate_cfg['variables'] = ["prcp", "tmin", "tmax", "pet"]  # what ClimateDataAgent returns
        
        # Set default PET method
        if 'pet_method' not in climate_cfg:
            climate_cfg['pet_method'] = "penman_monteith"
        
        # Set default time scale
        if 'time_scale' not in climate_cfg:
            climate_cfg['time_scale'] = "daily"
        
        # Set default region
        if 'region' not in climate_cfg:
            climate_cfg['region'] = "na"
        
        # Set default antecedent days
        if 'antecedent_days' not in climate_cfg:
            climate_cfg['antecedent_days'] = [1, 3, 7, 14, 30]
        
        # Set default CRS
        if 'crs' not in climate_cfg:
            climate_cfg['crs'] = 4326  # WGS84
        
        # Infer dates from ERT survey if not provided
        if 'dates' not in climate_cfg or not climate_cfg['dates']:
            dates = self._infer_climate_dates(config)
            if dates:
                climate_cfg['dates'] = dates
        
        # Set default output path if not specified
        if 'output' not in climate_cfg:
            # Use site name if available, otherwise default
            site_name = config.get('site_info', {}).get('name', 'site').lower().replace(' ', '_')
            climate_cfg['output'] = f"data/climate/{site_name}_climate.csv"
        
        # Ensure output directory exists in path
        output_path = Path(climate_cfg['output'])
        climate_cfg['output'] = str(output_path)
        
        return config
    
    def _infer_climate_dates(self, config: Dict[str, Any]) -> Optional[List[str]]:
        """
        Infer climate date range from ERT survey dates.
        
        Args:
            config: Workflow configuration
            
        Returns:
            [start_date, end_date] in "YYYY-MM-DD" format, or None if cannot infer
        """
        import re
        from datetime import datetime, timedelta
        
        dates = []
        
        # Try to extract dates from time-lapse files
        if config.get('inversion_mode') == 'time-lapse' and config.get('time_lapse_files'):
            for filepath in config['time_lapse_files']:
                # Look for date patterns: YYYY-MM-DD, YYYYMMDD, YYYY_MM_DD
                date_match = re.search(r'(\d{4})[_-]?(\d{2})[_-]?(\d{2})', filepath)
                if date_match:
                    try:
                        date_str = f"{date_match.group(1)}-{date_match.group(2)}-{date_match.group(3)}"
                        date_obj = datetime.strptime(date_str, "%Y-%m-%d")
                        dates.append(date_obj)
                    except ValueError:
                        continue
        
        # If we found dates, extend range by buffer period
        if dates:
            min_date = min(dates)
            max_date = max(dates)
            
            # Add 1 month buffer before and after
            start_date = min_date - timedelta(days=30)
            end_date = max_date + timedelta(days=30)
            
            return [start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")]
        
        return None
    
    def _normalize_fusion_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize and validate data fusion configuration.
        
        Ensures all fusion-related parameters are properly formatted and
        have sensible defaults.
        
        Args:
            config: Workflow configuration with fusion settings
            
        Returns:
            Updated configuration with normalized fusion parameters
        """
        from pathlib import Path

        # Set default fusion parameters
        fusion_defaults = {
            'coverage_threshold': -1.0,
            'mesh_quality': 31,
            'n_realizations': 100
        }
        
        for key, value in fusion_defaults.items():
            if key not in config:
                config[key] = value
        
        # Normalize file paths
        if 'seismic_file' in config:
            seismic_path = Path(config['seismic_file'])
            if not seismic_path.is_absolute():
                config['seismic_file'] = str(seismic_path)
        
        if 'ert_file' in config:
            ert_path = Path(config['ert_file'])
            if not ert_path.is_absolute():
                config['ert_file'] = str(ert_path)
        
        # Set default seismic parameters
        if 'seismic_params' not in config:
            config['seismic_params'] = {}
        
        seismic_defaults = {
            'lam': 50,
            'zWeight': 0.2,
            'vTop': 500,
            'vBottom': 5000
        }
        
        for key, value in seismic_defaults.items():
            if key not in config['seismic_params']:
                config['seismic_params'][key] = value
        
        # Set default ERT parameters for fusion
        if 'ert_params' not in config:
            config['ert_params'] = {}
        
        ert_defaults = {
            'lambda': 20,
            'max_iterations': 20,
            'limits': [1.0, 10000.0]
        }
        
        for key, value in ert_defaults.items():
            if key not in config['ert_params']:
                config['ert_params'][key] = value
        
        # Set default mesh parameters
        if 'mesh_params' not in config:
            config['mesh_params'] = {}
        
        mesh_defaults = {
            'paraDepth': 22.0,
            'paraDX': 0.5,
            'paraMaxCellSize': 5
        }
        
        for key, value in mesh_defaults.items():
            if key not in config['mesh_params']:
                config['mesh_params'][key] = value
        
        # Set default output directory
        if 'output_dir' not in config:
            config['output_dir'] = 'results/data_fusion'
        
        # Ensure methods list exists
        if 'methods' not in config:
            # Infer from available data
            methods = []
            if config.get('seismic_file'):
                methods.append('seismic')
            if config.get('ert_file') or config.get('data_file'):
                methods.append('ert')
            if config.get('layer_params') or config.get('n_realizations'):
                methods.append('petrophysics')
            config['methods'] = methods
        
        return config
    
    def suggest_improvements(self, config: Dict[str, Any], 
                           site_conditions: Optional[str] = None) -> str:
        """
        Suggest improvements to configuration based on best practices.
        
        Args:
            config: Current workflow configuration
            site_conditions: Optional description of site conditions
            
        Returns:
            Suggestions for improving the configuration
        """
        context = f"\nSite conditions: {site_conditions}" if site_conditions else ""
        
        prompt = f"""As an expert in geophysical inversion, review this ERT workflow configuration and suggest improvements:

Configuration:
{json.dumps(config, indent=2)}
{context}

Provide specific, actionable suggestions for:
1. Inversion parameters (lambda, iterations)
2. Petrophysical parameters (if applicable)
3. Quality control steps
4. Potential issues or missing considerations

Format as a numbered list of 3-5 key suggestions."""
        
        suggestions = self.query_llm(prompt)
        return suggestions
