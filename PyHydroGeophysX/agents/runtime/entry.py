"""The workflow entry point, as a controller run.

``BaseAgent.run_unified_agent_workflow`` returns four values and is called by
the desktop app, the Streamlit app and the one-click runner. Behind that
signature it builds a run context and lets the controller choose each step from
the tools whose inputs exist, rather than classifying the request into one of
eight workflow types and running that type's fixed sequence.

The fixed-sequence implementation is available as
``BaseAgent.run_legacy_agent_workflow``. It covers workflow types whose tools
cannot be exercised on every machine (ParFlow output, SEG-Y files, a GPU), and
a controller run can be compared against it. Set ``PHGX_LEGACY_WORKFLOW=1`` to
use it.
"""

import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import catalog  # noqa: F401 - importing registers every tool
from .catalog import summarise_run
from .context import RunContext, option_label
from .controller import (BROKE, DEFAULT_FINISH, DEFAULT_MAX_STEPS, FLEXIBLE_MAX_STEPS, PROCEED, SKIP,
                         STEP_LIMIT, STOP, STOPPED, route_ahead, run_controller)
from .modes import announcement, auto, completion

#: Set to 1 to run the fixed-sequence implementation instead.
LEGACY_ENV = "PHGX_LEGACY_WORKFLOW"

#: The keys that name a run's ERT data.
_ERT_KEYS = ("time_lapse_files", "timelapse_files", "data_file", "ert_file")

#: What else a request can state that a run takes, when the caller did not.
_STATED_KEYS = ("electrode_file", "seismic_file", "raw_seismic_file", "tdem_file",
                "mt_files", "gravmag_file", "gravmag_kind", "gpr_file", "gpr_velocity",
                "gpr_permittivity", "instrument", "petrophysical_params")

#: Of those, the ones that are a reading of the request's meaning rather than a
#: file it names. Once a model has read the request (``request_read_by``), its
#: reading stands: the word rules took "not a Syscal" for a Syscal, and the file
#: header names the instrument better than either. A radar velocity the model
#: did not keep is one the request does not give for this line.
_MEANING_KEYS = ("gravmag_kind", "instrument", "petrophysical_params", "gpr_velocity",
                 "gpr_permittivity")

#: The method a stated file is data for, as the model's reading of the request
#: names it (``request_methods``). A file for a method the model ruled out is
#: not taken: the request is about something else.
_FILE_METHOD = {"tdem_file": "tdem", "seismic_file": "seismic",
                "raw_seismic_file": "seismic", "gpr_file": "gpr"}


def adopt_request_inputs(config: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """The configuration with what its request states and it leaves out, and a note on each.

    A configuration of a request alone - ``{"user_request": "invert a.ohm and
    estimate water content"}`` - still gets its files read, although the model
    parser has not run. The rules are those of
    ``AgentCoordinator._resolve_config``: only what the request itself states
    is taken (:meth:`ContextInputAgent.request_inputs`, never the parser's
    defaults), the ERT files only when the configuration names no ERT data,
    and nothing the caller set is replaced - except that a file another method
    takes is not also ERT data (:func:`~..context_input_agent.drop_borrowed_ert_files`).

    Parameters
    ----------
    config : dict
        The workflow configuration, with ``user_request``.

    Returns
    -------
    tuple
        ``(config, notes)`` - a new dictionary, and one sentence per value taken
        from the request or named there and not used.

    Raises
    ------
    None

    Examples
    --------
    >>> config, notes = adopt_request_inputs({'user_request': 'invert a.ohm with a Syscal'})
    >>> config['data_file'], config['instrument']
    ('a.ohm', 'Syscal')
    >>> print(notes[0])
    The configuration names no ERT data, so the run uses the file the request names: a.ohm.
    >>> adopt_request_inputs({'data_file': 'b.ohm', 'user_request': 'invert b.ohm'})[1]
    []
    >>> adopt_request_inputs({'data_file': 'p.tiw', 'tdem_file': 'p.tiw'})[0]
    {'tdem_file': 'p.tiw'}

    Only the user's words count, and not data for a method the model ruled out:

    >>> request = ('Invert a.ohm and estimate water content.\\n\\nAttached local files (use '
    ...            'only for their listed roles):\\nchat_reference: notes.txt\\n\\nTDEM '
    ...            'soundings are read from sounding.csv.')
    >>> 'tdem_file' in adopt_request_inputs({'user_request': request})[0]
    False
    >>> read = {'user_request': 'Invert a.ohm; the TDEM file s.csv is from another site.',
    ...         'request_read_by': 'model', 'request_methods': {'tdem': False}}
    >>> 'tdem_file' in adopt_request_inputs(read)[0]
    False
    """
    from ..context_input_agent import ContextInputAgent, _same_file, drop_borrowed_ert_files

    config = drop_borrowed_ert_files(config)
    request = str(config.get("user_request") or config.get("request") or "")
    resolved = dict(config)
    if not request.strip():
        return resolved, []

    listed = config.get("time_lapse_files") or config.get("timelapse_files") or []
    given = [str(f) for f in (config.get("data_file"), config.get("ert_file"), *listed) if f]
    model_read = config.get("request_read_by") == "model"
    # The model's reading of the methods decides what an ambiguous file is (a
    # SEG-Y line: GPR or seismic); the words decide only without one.
    stated = ContextInputAgent(api_key="").request_inputs(
        request, known_files=given,
        methods=config.get("request_methods") if model_read else None)
    notes: List[str] = []
    named = stated.get("time_lapse_files") or (
        [stated["data_file"]] if stated.get("data_file") else [])
    if not any(config.get(key) for key in _ERT_KEYS):
        if named:
            for key in ("time_lapse_files", "data_file", "ert_file"):
                if stated.get(key):
                    resolved[key] = stated[key]
            if stated.get("time_lapse_files") and config.get("inversion_mode") is None:
                resolved["inversion_mode"] = "time-lapse"
            notes.append("The configuration names no ERT data, so the run uses the "
                         f"file{'s' if len(named) > 1 else ''} the request names: "
                         f"{', '.join(map(str, named))}.")
    else:
        unused = [f for f in named if not any(_same_file(f, g) for g in given)]
        if unused:
            notes.append(f"The request names {', '.join(map(str, unused))}, but the run uses "
                         f"the configuration's ERT data ({', '.join(given)}).")
    ruled_out = {name for name, on in (config.get("request_methods") or {}).items()
                 if on is False} if model_read else set()
    used = [str(v) for key, value in config.items() if key.endswith(("_file", "_files"))
            for v in (value if isinstance(value, (list, tuple)) else [value]) if v]
    for key in _STATED_KEYS:
        if not stated.get(key):
            continue
        if model_read and key in _MEANING_KEYS:
            continue
        if _FILE_METHOD.get(key) in ruled_out:
            notes.append(f"The request mentions {stated[key]}, but the model read it as not "
                         f"asking for {_FILE_METHOD[key].upper()}, so the run leaves it out.")
            continue
        if model_read and key.endswith("_file") and any(
                _same_file(str(stated[key]), u) for u in used):
            # The model already gave this file a role; a word rule giving it
            # another would take it away from that one.
            continue
        if not resolved.get(key):
            resolved[key] = stated[key]
            if key.endswith("_file"):
                notes.append(f"The run uses the {key.replace('_', ' ')} the request "
                             f"names: {stated[key]}.")
        elif resolved[key] != stated[key]:
            notes.append(f"The request gives {key} {stated[key]!r}, but the run uses "
                         f"the configuration's {resolved[key]!r}.")
    return drop_borrowed_ert_files(resolved), notes


def _make_ask(api_key: Optional[str], model: Optional[str], provider: str
              ) -> Optional[Callable[[str], str]]:
    """A one-shot question to the model, or None when there is no key.

    Returning None is what makes the controller fall back to its deterministic
    policy, so an unconfigured run still executes rather than failing.
    """
    if not api_key and provider not in ("codex_cli", "claude_code"):
        return None

    from ..base_agent import BaseAgent

    class _Controller(BaseAgent):
        """Exists only to reach ``query_llm``; it runs no workflow itself."""

        def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
            return {}

    agent = _Controller("workflow_controller", api_key=api_key, model=model,
                        llm_provider=provider)

    def ask(prompt: str, on_text: Optional[Callable[[str], None]] = None,
            max_tokens: Optional[int] = None) -> str:
        # Low temperature: this is a dispatch decision, not a piece of writing,
        # and a creative answer here means a tool name that does not exist.
        # ``on_text`` streams the reply as it is written (see `drive`). No cap
        # on the reply by default: a decision carries its reasoning and plan, a
        # proposal its code, and a reply cut short is an unusable one.
        return agent.query_llm(prompt, temperature=0.0, max_tokens=max_tokens,
                               on_text=on_text)

    return ask


def _plan_of(reply: Any) -> List[str]:
    """The "plan" list of a controller reply, or [] when it has none.

    >>> _plan_of('{"why": "w", "plan": ["evaluate", "convert"], "tool": "x"}')
    ['evaluate', 'convert']
    >>> _plan_of('not json')
    []
    """
    from ..._internal.utils import parse_json_object

    answer = parse_json_object(str(reply or ""))
    plan = answer.get("plan") if isinstance(answer, dict) else None
    return [str(p)[:80] for p in plan[:6] if str(p).strip()] if isinstance(plan, list) else []


def _partial_field(text: str, key: str) -> str:
    r"""The value of string field ``key`` in a JSON reply still being written.

    The controller answers ``{"why": "...", "tool": "..."}`` with its reasoning
    first, so the reasoning can be shown as the model writes it - the reply is
    not valid JSON until it is complete, hence this rather than a parser.

    >>> _partial_field('{"why": "The model fits; next is the conv', 'why')
    'The model fits; next is the conv'
    >>> _partial_field('{"why": "Say \\"done\\".", "tool": "x"}', 'why')
    'Say "done".'
    >>> _partial_field('{"tool": "x"', 'why')
    ''
    """
    import re

    found = re.search(r'"%s"\s*:\s*"' % re.escape(key), text or "")
    if not found:
        return ""
    out, i, raw = [], found.end(), text
    escapes = {"n": "\n", "t": "\t", '"': '"', "\\": "\\", "/": "/"}
    while i < len(raw):
        char = raw[i]
        if char == '"':
            break
        if char == "\\":
            if i + 1 >= len(raw):
                break                       # an escape cut in half by the stream
            out.append(escapes.get(raw[i + 1], raw[i + 1]))
            i += 2
            continue
        out.append(char)
        i += 1
    return "".join(out)


def _streams(ask: Callable[..., str]) -> bool:
    """Whether ``ask`` takes ``on_text`` - an older or a test one may not."""
    import inspect

    try:
        parameters = inspect.signature(ask).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "on_text" or p.kind is p.VAR_KEYWORD for p in parameters)


#: Public name for assistants building their own workflow on :func:`drive`.
make_ask = _make_ask


def announced(on_step: Callable[..., Optional[str]],
              announce: Callable[[Dict[str, Any]], None]) -> Callable[..., Optional[str]]:
    """``on_step``, followed by auto mode's "now running" event once it approves.

    Step-by-step answered the approval and then said nothing until the step
    had finished, so the desktop showed "Continuing · proceed" for the whole of
    an inversion and the choice of the next step after it. Auto mode announces
    each step as it starts; this sends the same announcement once the user has
    approved one, and nothing for a step that was skipped or that ended the run.

    Parameters
    ----------
    on_step : callable
        The pause hook, as :func:`run_controller` takes it.
    announce : callable
        Receives the step's :func:`~.modes.announcement`.

    Returns
    -------
    callable
        A hook returning exactly what ``on_step`` returned. An ``announce``
        that raises is ignored, as auto mode ignores it: a display must not
        stop a run.

    Raises
    ------
    None
        What ``on_step`` raises propagates, for the controller to handle as it
        always has.

    Examples
    --------
    >>> from .tools import Tool
    >>> seen = []
    >>> hook = announced(lambda ctx, tool, why: 'proceed', seen.append)
    >>> tool = Tool('invert_ert', 'Invert.', lambda c: ('', {}), label='Run ERT inversion')
    >>> hook(RunContext('goal'), tool, 'the data are loaded')
    'proceed'
    >>> seen[0]['label']
    'Run ERT inversion'
    >>> announced(lambda ctx, tool, why: 'skip', seen.append)(RunContext('g'), tool, '')
    'skip'
    >>> len(seen)
    1
    """
    def hook(ctx: RunContext, tool: Any, reason: str) -> Optional[str]:
        verdict = on_step(ctx, tool, reason)
        # The controller reads a missing answer as "proceed", and so does this.
        if (verdict or PROCEED) not in (STOP, SKIP):
            try:
                announce(announcement(ctx, tool, reason))
            except Exception:  # noqa: BLE001 - a display must not stop a run
                pass
        return verdict

    return hook


def drive(ctx: RunContext, *, tools: Optional[Dict[str, Any]] = None,
          ask: Optional[Callable[[str], str]] = None,
          progress_callback: Optional[Callable[..., None]] = None,
          on_step: Optional[Callable[..., Optional[str]]] = None,
          on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
          prompt: Optional[str] = None, finish: str = DEFAULT_FINISH,
          recovery: bool = True, max_steps: int = DEFAULT_MAX_STEPS,
          flexible: bool = False) -> RunContext:
    """Run the controller over ``tools``, telling the caller about every step.

    This is the agent loop any assistant runs on (see
    :mod:`PyHydroGeophysX.agents.assistants`): the controller picks each step
    from the tools whose inputs exist, and every step is announced before it
    runs and reported after it ends - through ``progress_callback`` for a
    progress line, and through ``on_event`` as structured events, which is what
    the studio's live timeline, approvals and chat narration are built on. An
    assistant that drives its tools through this gets all of that for nothing.

    Parameters
    ----------
    ctx : RunContext
        The run: goal, configuration, output folder and settings. Mutated in
        place and returned.
    tools : dict, optional
        The assistant's tool registry, name to :class:`~.tools.Tool`. Defaults
        to the global registry, which holds AQUAH's tools.
    ask : callable, optional
        Takes a prompt, returns the model's reply. Without it the tools run in
        dependency order.
    progress_callback : callable, optional
        ``(step, fraction, detail, module)``; the fourth argument is optional.
    on_step : callable, optional
        The pause policy, as for :func:`run_workflow`.
    on_event : callable, optional
        Receives ``phase="start"`` and ``phase="done"`` events for every step,
        and a ``phase="route"`` event - ``ahead``, the steps still between the
        run and ``finish`` as things stand (:func:`~.controller.route_ahead`) -
        before the first step and after each one. While the model decides,
        ``phase="thought"`` events carry its reasoning as it writes it, when
        ``ask`` takes ``on_text`` (as :func:`make_ask`'s does).
    prompt, finish, recovery, max_steps, flexible
        Passed to :func:`~.controller.run_controller`: the decision prompt, the
        artifact that has to exist before the run may finish, whether a failed
        step may be retried with changed settings, the step limit, and whether
        the model may step off the standard route with the user's agreement.

    Returns
    -------
    RunContext
        ``ctx``, with the steps taken and what they produced.

    Raises
    ------
    None
        Tool failures are recorded as steps; display callbacks that raise are
        ignored; an error in the controller's own code becomes a note and the
        run resumes (:data:`MAX_LOOP_ERRORS`).

    Examples
    --------
    >>> from .tools import Tool
    >>> tools = {'load': Tool('load', 'Load.', lambda c: ('Loaded.', {'data': 1}),
    ...                       produces=('data',)),
    ...          'summarise': Tool('summarise', 'Summarise.',
    ...                            lambda c: ('Done.', {'summary': 1}),
    ...                            requires=('data',), produces=('summary',))}
    >>> seen = []
    >>> ctx = drive(RunContext('goal'), tools=tools, finish='summary',
    ...             on_event=seen.append)
    >>> [s.tool for s in ctx.steps]
    ['load', 'summarise']
    >>> [(e['phase'], e.get('tool', '')) for e in seen[:4]]
    [('route', ''), ('start', 'load'), ('done', 'load'), ('route', '')]
    >>> [step['tool'] for step in seen[0]['ahead']], seen[3]['ahead'][0]['tool']
    (['load', 'summarise'], 'summarise')
    """
    def emit(event):
        """Hand a step event to ``on_event``; a display must not stop a run."""
        if on_event is None:
            return
        try:
            on_event(event)
        except Exception:  # noqa: BLE001 - a display must not stop a run
            pass

    def announce(event):
        """Tell the caller where the run is working, before it starts working.

        The progress callback is how the desktop learns which studio module to
        bring forward, so this fires before the step rather than after it - by
        the time a step reports its result the user has missed it happening.
        Callbacks that predate the fourth argument still work: it is optional.
        """
        emit(dict(event, phase="start"))
        if progress_callback is None:
            return
        # How far along the run is. The honest answer is that nothing knows:
        # the loop decides each step from what the previous one produced, so
        # the total is not available until the run is over. Two attempts at a
        # denominator both failed - DEFAULT_MAX_STEPS crawled to 31% across a
        # complete six-step run and then jumped to 100, and counting currently
        # runnable tools made the bar go *backwards* (95%, 95%, 73%) because
        # only one tool can run before anything is loaded.
        #
        # So this is a monotone curve that approaches but never reaches the
        # end, which is what an indeterminate run actually looks like. It
        # claims no precision it does not have.
        fraction = min(0.95, 0.1 + 0.85 * (1.0 - 0.7 ** event["step"]))
        try:
            progress_callback(event["label"], fraction, event["reason"],
                              event["module"])
        except TypeError:
            progress_callback(event["label"], fraction, event["reason"])

    def thinking(question):
        """``ask``, with the model's reasoning sent on as it writes it.

        Each ``phase="thought"`` event carries the reasoning so far, not the
        newest fragment, so a listener that misses one loses nothing. Sent at
        most every 50 ms: a display has no use for every token.
        """
        sent = {"text": "", "at": 0.0}

        def on_text(reply):
            why = _partial_field(reply, "why")
            now = time.monotonic()
            if why and why != sent["text"] and now - sent["at"] >= 0.05:
                sent.update(text=why, at=now)
                emit({"phase": "thought", "text": why})

        reply = ask(question, on_text=on_text)
        why = _partial_field(reply or "", "why")
        # The plan the model has in mind follows its reasoning, once the reply
        # is whole: the steps it means to take next, so the user sees where
        # the run is heading and not only the step it is on.
        plan = _plan_of(reply)
        if plan:
            why = (why + "\n" if why else "") + "Next: " + " → ".join(plan)
        if why and why != sent["text"]:
            emit({"phase": "thought", "text": why})
        return reply

    def show_route(_ctx):
        """Tell the caller which steps still stand between the run and its end.

        Recomputed from the run as it is now, so it follows the controller
        rather than predicting it: a step the model chose out of order, or one
        that failed, changes the route the next time it is drawn.
        """
        if on_event is None:
            return
        try:
            ahead = route_ahead(_ctx, tools, finish)
        except Exception:  # noqa: BLE001 - a projection must not stop a run
            return
        emit({"phase": "route", "ahead": ahead, "step": len(_ctx.steps)})

    def report_result(_ctx, step):
        """Say what the step concluded, as soon as it has concluded it.

        The announcement above can only say what is about to be attempted. The
        studio's module panels hold their own state and the workflow runs
        headless in another process, so without this the user watching a panel
        the run had navigated to saw an empty tool and no evidence anything had
        happened.
        """
        event = completion(_ctx, step, tools)
        emit(dict(event, phase="done"))
        show_route(_ctx)
        if progress_callback is None:
            return
        if not event["summary"]:
            return
        fraction = min(0.95, 0.1 + 0.85 * (1.0 - 0.7 ** event["step"]))
        try:
            progress_callback(event["label"], fraction, event["summary"],
                              event["module"])
        except TypeError:
            progress_callback(event["label"], fraction, event["summary"])

    # One loop, two policies: without a pause hook this runs to the end, with
    # one it stops before each step and asks. Both announce the same events, so
    # the app follows along either way.
    show_route(ctx)
    streamed = thinking if (ask is not None and on_event is not None and _streams(ask)) else ask
    hook = announced(on_step, announce) if on_step else auto(announce)
    # A tool that raises is a failed step (``invoke``), which the model
    # diagnoses. An error in the loop's own code - a proposal, a look, a
    # recovery, a studio page - does not end the whole run with a traceback:
    # the step it interrupted is recorded as failed, the error becomes a
    # note the model reads at its next decision, and the loop picks the run up
    # where it stood: the run's state is all in ``ctx``. The second time it
    # resumes on the standard route, where less of that code runs; a third
    # error ends the loop with what the run has, and says so. A step the error
    # cut off was not the step's own failure, so it is offered once more.
    offered_again = set()
    for crashes in range(MAX_LOOP_ERRORS + 1):
        taken = len(ctx.steps)
        try:
            run_controller(ctx, ask=streamed, max_steps=max_steps, tools=tools,
                           on_step=hook, on_result=report_result, recovery=recovery,
                           prompt=prompt, finish=finish, flexible=flexible and crashes < 2,
                           approves_steps=on_step is not None)
            break
        except Exception as exc:  # noqa: BLE001 - see above
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
            interrupted = getattr(ctx, "_open", None)
            again = ""
            if interrupted is not None:
                ctx.finish(status="failed", error=error)
                try:
                    report_result(ctx, interrupted)
                except Exception:  # noqa: BLE001 - a display must not stop a run
                    pass
                if interrupted.tool not in offered_again:
                    offered_again.add(interrupted.tool)
                    ctx.reopen([interrupted.tool])
                    again = " It is offered again."
            max_steps = max(1, max_steps - max(1, len(ctx.steps) - taken))
            if crashes >= MAX_LOOP_ERRORS:
                ctx.note(f"The run stopped choosing steps after its controller failed "
                         f"{crashes + 1} times (last in {_where(exc)}: {error}); what it had "
                         "done by then is kept.")
                ctx.ended = BROKE
                break
            ctx.note(f"The run's controller failed in {_where(exc)} ({error})"
                     + (f" while running {interrupted.description or interrupted.tool}"
                        if interrupted is not None else "")
                     + "; the run carries on from where it stood"
                     + (", along its standard route." if crashes >= 1 else ".") + again)
    return ctx


#: How many times :func:`drive` picks a run up after an error in the loop's own
#: code before it stops choosing steps.
MAX_LOOP_ERRORS = 2


def _where(exc: BaseException) -> str:
    """The function an exception came from, as ``module.function``.

    >>> def propose():
    ...     return {}['x']
    >>> try:
    ...     propose()
    ... except KeyError as exc:
    ...     _where(exc).rsplit('.', 1)[-1]
    'propose'
    """
    import traceback

    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return "the run's controller"
    return f"{Path(frames[-1].filename).stem}.{frames[-1].name}"


def _assistant_skills(key: str) -> List[Any]:
    """The written procedures of assistant ``key`` (:mod:`..skills`); [] if none load."""
    try:
        from ..assistants import get_assistant

        return get_assistant(key).load_skills()
    except Exception:  # noqa: BLE001 - procedures help a run; they never stop one
        return []


def run_workflow(workflow_config: Dict[str, Any], api_key: Optional[str],
                 llm_model: Optional[str], llm_provider: str, output_dir: Any,
                 progress_callback: Optional[Callable[[str, float, str], None]] = None,
                 on_step: Optional[Callable[..., Optional[str]]] = None,
                 ask_user: Optional[Callable[[Dict[str, Any]], str]] = None,
                 on_event: Optional[Callable[[Dict[str, Any]], None]] = None
                 ) -> Tuple[Dict[str, Any], list, str, Dict[str, str]]:
    """Run one workflow and return what its callers expect.

    Parameters
    ----------
    workflow_config : dict
        The parsed configuration, as ``ContextInputAgent`` produces it.
    api_key, llm_model, llm_provider : str
        Model access. Without a key the run still executes, deterministically.
    output_dir : str or Path
        Where results are written.
    progress_callback : callable, optional
        ``(step, fraction, detail, module)`` for the desktop progress bar; the
        fourth argument is optional and older callbacks still work.
    on_step : callable, optional
        The pause policy. Omit for "auto to report"; pass
        :func:`~PyHydroGeophysX.agents.runtime.modes.step_by_step` to walk the
        run one approved step at a time.
    ask_user : callable, optional
        Answers a question a tool could not decide for itself, given
        ``{"question", "options", "default"}`` and returning an option id.
        Without it a run takes the stated default and records that nobody was
        asked, so a headless run never hangs waiting for an answer.
    on_event : callable, optional
        Receives each step as a structured event: the
        :func:`~PyHydroGeophysX.agents.runtime.modes.announcement` with
        ``phase="start"`` before it runs, and its
        :func:`~PyHydroGeophysX.agents.runtime.modes.completion` with
        ``phase="done"`` after. The progress callback flattens both into one
        line of text; this keeps the controller's reason, the step's status and
        what it produced apart, which is what the studio's live timeline shows.

    Returns
    -------
    tuple
        ``(results, execution_plan, interpretation, report_files)`` - the same
        four values the fixed pipeline returns. ``execution_plan`` is derived
        from the steps that ran, so it cannot describe a step that did not
        happen. ``results["status"]`` is ``"incomplete"`` when the run
        cannot be called complete (:func:`_incomplete_because`), with the
        reasons among ``results["warnings"]`` and heading the interpretation.

    Raises
    ------
    None
        Tool failures are recorded and reported rather than raised, so a run
        that got most of the way still delivers what it has; one where no step
        succeeded comes back ``"incomplete"`` with every failure in its warnings.

    Examples
    --------
    >>> results, plan, text, files = run_workflow(
    ...     {'user_request': 'nothing to do'}, None, None, 'openai', '.')
    >>> plan, results['status']
    ([], 'incomplete')
    >>> text.splitlines()[1]
    '- No step could run with the inputs given, so the run produced nothing.'
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # The files a request names are run even when no parser read it first. If
    # reading them fails, the run starts from the configuration as given and
    # the controller is told.
    try:
        config, adopted = adopt_request_inputs(workflow_config)
    except Exception as exc:  # noqa: BLE001 - a note, not a run that never starts
        config = dict(workflow_config)
        adopted = [f"Reading the files the request names failed ({type(exc).__name__}: "
                   f"{str(exc)[:300]}); the run goes on with the inputs it was given."]
    ctx = RunContext(
        goal=str(config.get("user_request") or ""),
        config=config,
        output_dir=str(output),
        settings={"api_key": api_key, "model": llm_model,
                  "llm_provider": llm_provider,
                  "progress_callback": progress_callback,
                  "ask_user": ask_user, "assistant_name": "AQUAH",
                  # Written procedures the controller may read (agents.skills).
                  "skills": _assistant_skills("aquah")},
    )
    # What the caller settled about the inputs before the run (a file used in
    # another role, one set aside) is in the record the controller reads, so it
    # can act on it - carry on, ask, or propose a script.
    for note in [*adopted, *list(config.pop("input_notes", None) or [])]:
        ctx.note(note)
    try:
        ask = _make_ask(api_key, llm_model, llm_provider)
    except Exception as exc:  # noqa: BLE001 - the standard route needs no model
        ask = None
        ctx.note(f"The model could not be set up ({type(exc).__name__}: {str(exc)[:300]}); "
                 "the run follows its standard route without it.")

    # Flexible: the standard route by default, and with a model the latitude
    # to look, re-run, add a step or write a script - each change of course
    # put to the user first (runtime.toolbox).
    drive(ctx, ask=ask,
          progress_callback=progress_callback, on_step=on_step, on_event=on_event,
          flexible=True, max_steps=FLEXIBLE_MAX_STEPS)

    failed = [s for s in ctx.steps if s.status == "failed"]
    # A step that failed is reported, not hidden: the request may have named the
    # product it would have made, and an absence nobody states reads as a
    # product nobody wanted.
    for step in failed:
        ctx.note(f"{step.description or step.tool} did not complete: {step.error}")
    # A result that rests on a choice somebody made is not the same as one the
    # data forced, and the report has to be able to say which it is.
    for asked in ctx.questions:
        ctx.note(f"A choice was put to the user: {asked['question']} "
                 f"Answered: {option_label(asked.get('options'), asked['answer'])}.")

    # Nothing is raised, even when no step succeeded: the run comes back
    # "incomplete" with each failure and what the model made of it among the
    # warnings, and the processing audit is still written. A ValueError here
    # ("The workflow produced no result") handed the caller only the first
    # failure, and the assistant nothing to work from.
    results = ctx.results()
    # The callers read the inversion's own keys off the top level, as they did
    # when the pipeline returned that dictionary directly.
    inversion = ctx.get("inversion_results")
    if isinstance(inversion, dict):
        results = {**inversion, **results}
    # The status was "success" whatever the run did, so a run the model ended
    # before its first step came back a success with no report and a text
    # saying it had completed. A caller acts on this field, and a person reads
    # the text's first line: both have to say when the run fell short.
    unfinished = _incomplete_because(ctx, results)
    for reason in unfinished:
        ctx.note(reason)
    results["warnings"] = list(ctx.warnings)
    if unfinished:
        results["status"] = "incomplete"
    else:
        results["status"] = "success" if ctx.steps and not failed else results.get(
            "status", "success")
    return (results, ctx.plan(), summarise_run(ctx, unfinished),
            ctx.get("report_files") or {})


def _incomplete_because(ctx: RunContext, results: Dict[str, Any]) -> List[str]:
    """Why the run cannot be called complete; empty when it can.

    Complete means the run did what it could and was asked to do. It is not
    when nothing ran; when the user or the step limit cut it off before its
    report; when a step failed and was not recovered, whether or not a report
    was written after it (the report lists it under "Not delivered"); or when
    the request named a product the results do not hold, which is said with
    the reason it is missing. A run with a broken TDEM file beside good ERT
    data is therefore incomplete, not a success with the failure only among
    its warnings. A run that ends without a report because none of its tools writes one - a
    seismic line on its own - is complete: it ran out of work, not of steps.

    Parameters
    ----------
    ctx : RunContext
        The run, after the controller has finished with it.
    results : dict
        What the run returns, for the check of the requested products.

    Returns
    -------
    list of str
        One sentence per shortfall, to record as a warning.

    Raises
    ------
    None

    Examples
    --------
    >>> _incomplete_because(RunContext('invert the line'), {})
    ['No step could run with the inputs given, so the run produced nothing.']
    >>> ctx = RunContext('invert the line')
    >>> _ = ctx.begin('invert_seismic'); ctx.finish('Inverted.')
    >>> ctx.ended = 'exhausted'
    >>> _incomplete_because(ctx, {})
    []
    >>> ctx = RunContext('invert a.ohm and the sounding')
    >>> _ = ctx.begin('invert_tdem', description='Run TDEM inversion')
    >>> ctx.finish(status='failed', error='ValueError: no time column')
    >>> ctx.put('report_files', {'report_markdown': 'workflow_report.md'})
    >>> _incomplete_because(ctx, {})
    ['Run TDEM inversion did not complete: ValueError: no time column']
    """
    from .._intent import unmet_requests
    from .catalog import shortfall_reasons

    reasons: List[str] = []
    reported = ctx.has("report_files")
    if not ctx.steps:
        reasons.append("No step could run with the inputs given, so the run "
                       "produced nothing.")
    elif not reported and ctx.ended == STOPPED:
        reasons.append("The run was stopped at the user's request before its "
                       "report was written.")
    elif not reported and ctx.ended == STEP_LIMIT:
        reasons.append("The run used all of its steps before its report was written.")
    elif not reported and ctx.ended == BROKE:
        reasons.append("The run's controller failed repeatedly before the report was written.")
    # The latest failure of each tool no later attempt recovered.
    broken: Dict[str, Any] = {}
    for step in ctx.steps:
        if step.status == "failed" and not ctx.ran(step.tool):
            broken[step.tool] = step
    names = [step.description or step.tool for step in broken.values()]
    if broken and not reported:
        reasons.append("The run ended without a report, and "
                       f"{', '.join(dict.fromkeys(names))} did not complete.")
    else:
        # Worded as the run's own note on the failure, so the two are one warning.
        reasons += [f"{step.description or step.tool} did not complete: {step.error}"
                    for step in broken.values()]
    reasons.extend(unmet_requests(ctx.config, results, shortfall_reasons(ctx, results)))
    return reasons


def use_legacy() -> bool:
    """Whether this process should run the fixed-sequence implementation."""
    return str(os.environ.get(LEGACY_ENV, "")).strip().lower() in {"1", "true", "yes"}
