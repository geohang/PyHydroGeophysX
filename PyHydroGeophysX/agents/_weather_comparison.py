"""The weather lined up with the surveys, and the water content compared with it.

A request that asks to relate the geophysics to the weather is answered here,
from products the run already holds: the daily series the climate step
retrieved, the survey times read from the file names, and the section means of
the recovered models and of the water content converted from them. Nothing is
inverted or converted again.

Each survey is given the weather of the interval that led up to it: from the
day of the previous survey to the day before this one (for the first survey,
the :data:`LEAD_DAYS` days before it). The interval totals of precipitation and
reference evapotranspiration, the days that stayed below freezing, and the mean
air temperature of the :data:`TEMPERATURE_DAYS` days before the survey are what
the water content is set against. A survey with a day of mean air temperature
below 0 deg C among those days is flagged as following frost: the ground may
still have been frozen. The daily series cannot place weather within
the survey day, so the survey day itself belongs to the interval after it.

The comparison is descriptive. A series of a few surveys cannot establish
what caused a change, and the rank correlations computed here are reported
with the number of intervals behind them and the value they would need to
differ from no relationship at all.
"""

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

#: Days before the first survey summarised for it; it has no previous survey.
LEAD_DAYS = 30
#: Days over which the air temperature before a survey is averaged.
TEMPERATURE_DAYS = 7
#: Resistivity falls by about this fraction per degree C of warming (the
#: temperature correction's own coefficient), which is why a series spanning
#: seasons is read against the air temperature.
RESISTIVITY_PER_DEGREE = 0.02

#: Two-sided 5 % critical values of Spearman's rank correlation for n pairs
#: (exact, from the permutation distribution); larger n uses the t approximation.
_SPEARMAN_CRITICAL = {5: 1.000, 6: 0.886, 7: 0.786, 8: 0.738, 9: 0.700, 10: 0.648}


def spearman_critical(n: int) -> Optional[float]:
    """The |rho| a rank correlation of ``n`` pairs needs to reach p < 0.05, two-sided.

    >>> spearman_critical(6)
    0.886
    >>> spearman_critical(3) is None
    True
    >>> round(spearman_critical(30), 3)
    0.361
    """
    if n < 5:
        return None
    if n in _SPEARMAN_CRITICAL:
        return _SPEARMAN_CRITICAL[n]
    from scipy.stats import t

    q = float(t.ppf(0.975, n - 2))
    return q / float(np.sqrt(n - 2 + q * q))


def _daily_frame(climate: Any) -> Optional[pd.DataFrame]:
    """The daily table out of the climate step's result, or None."""
    frame = climate.get("climate_data") if isinstance(climate, Mapping) else climate
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    frame = frame.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        column = next((c for c in ("time", "date", "Date") if c in frame.columns), None)
        if column is None:
            return None
        frame.index = pd.to_datetime(frame.pop(column))
    frame.index = frame.index.normalize()
    return frame.sort_index()


def survey_weather(daily: pd.DataFrame, survey_times: Sequence[Any]) -> pd.DataFrame:
    """The weather of the interval that led up to each survey, one row per survey.

    Parameters
    ----------
    daily : DataFrame
        Daily ``prcp`` and ``pet`` (mm/day), ``tmin`` and ``tmax`` (deg C),
        indexed by date.
    survey_times : sequence
        Survey times, in survey order; anything ``pandas.Timestamp`` reads.

    Returns
    -------
    DataFrame
        ``date``, ``days`` in the interval, ``prcp_mm``, ``pet_mm``,
        ``p_minus_pet_mm``, ``frost_days`` (maximum below 0 deg C),
        ``tmean_7d_c``, ``freezing_days_7d`` (days of the 7 before the survey
        with a mean below 0 deg C), ``after_frost`` (at least one such day) and
        ``missing_days`` (interval days the series lacks). Totals over an
        interval the series does not cover are NaN.

    Examples
    --------
    >>> days = pd.date_range('2018-01-01', periods=10)
    >>> daily = pd.DataFrame({'prcp': 1.0, 'pet': 0.5, 'tmin': -4.0, 'tmax': -1.0}, index=days)
    >>> w = survey_weather(daily, ['2018-01-05 08:17', '2018-01-08 08:17'])
    >>> w[['days', 'prcp_mm', 'frost_days', 'tmean_7d_c']].values.tolist()
    [[30.0, nan, nan, nan], [3.0, 3.0, 3.0, -2.5]]
    >>> w['after_frost'].tolist()
    [True, True]

    The series starts four days before the first survey, short of its 30-day
    lead-in, so that row is left blank rather than summed over four days.
    """
    dates = [pd.Timestamp(t).normalize() for t in survey_times]
    rows = []
    for index, day in enumerate(dates):
        start = dates[index - 1] if index else day - pd.Timedelta(days=LEAD_DAYS)
        span = pd.date_range(start, day - pd.Timedelta(days=1)) if day > start else pd.DatetimeIndex([])
        window = daily.reindex(span)
        week = daily.reindex(pd.date_range(day - pd.Timedelta(days=TEMPERATURE_DAYS),
                                           day - pd.Timedelta(days=1)))
        week_mean = (week["tmin"] + week["tmax"]) / 2
        missing = int(window[["prcp", "pet"]].isna().any(axis=1).sum()) if len(span) else 0
        covered = len(span) > 0 and missing == 0
        prcp = float(window["prcp"].sum()) if covered else np.nan
        pet = float(window["pet"].sum()) if covered else np.nan
        rows.append({
            "date": day.date().isoformat(),
            "days": float(len(span)),
            "prcp_mm": prcp,
            "pet_mm": pet,
            "p_minus_pet_mm": prcp - pet,
            "frost_days": float((window["tmax"] < 0).sum()) if covered else np.nan,
            "tmean_7d_c": (float(week_mean.mean())
                           if week[["tmin", "tmax"]].notna().all(axis=None) else np.nan),
            "freezing_days_7d": float((week_mean < 0).sum()),
            "after_frost": bool((week_mean < 0).any()),
            "missing_days": float(missing),
        })
    return pd.DataFrame(rows)


def _section_means(models: Any) -> Optional[np.ndarray]:
    """The unweighted mean over the cells of each survey's model, as the report uses."""
    if models is None:
        return None
    if isinstance(models, np.ndarray) and models.ndim == 2:
        return np.nanmean(models, axis=0)
    values = [np.nanmean(np.asarray(m, dtype=float).ravel()) for m in models if m is not None]
    return np.asarray(values, dtype=float) if values else None


def compare_weather(climate: Any, survey_times: Sequence[Any],
                    water_content: Optional[Sequence[Any]] = None,
                    water_content_sd: Optional[Sequence[Any]] = None,
                    water_content_draws: Optional[Sequence[Any]] = None,
                    resistivity: Any = None,
                    temperature_corrected: bool = False,
                    sd_source: str = "petrophysical parameters only") -> Dict[str, Any]:
    """Line the weather up with the surveys and set the water content against it.

    Parameters
    ----------
    climate : dict or DataFrame
        The climate step's result (its ``climate_data`` table and
        ``metadata``), or the daily table itself.
    survey_times : sequence
        Survey times in survey order.
    water_content, water_content_sd : sequence of arrays, optional
        Per survey, the water content and its Monte Carlo standard deviation
        in each cell.
    water_content_draws : sequence of arrays, optional
        Per survey, the section mean of each Monte Carlo draw, the draws
        paired across surveys (one seed). The standard deviation of the
        draw-by-draw difference is the uncertainty given with each change.
    resistivity : array or sequence of arrays, optional
        Per survey, the recovered resistivity in each cell (cells x surveys).
    temperature_corrected : bool
        Whether the models were corrected to a reference temperature; if not,
        and the air temperature differs widely between surveys, the report is
        told so.
    sd_source : str
        What the standard deviation of the water content draws, for the figure.

    Returns
    -------
    dict
        ``table`` (DataFrame, one row per survey), ``correlations`` (list of
        dicts), ``statements`` (what the comparison shows) and ``caveats``
        (what limits it), as plain sentences, ``source``, ``grid_cell`` and
        ``n_surveys``.

    Raises
    ------
    ValueError
        When there is no daily series or fewer than one survey time.
    """
    daily = _daily_frame(climate)
    if daily is None:
        raise ValueError("The climate step returned no daily series to compare.")
    if not survey_times:
        raise ValueError("No survey times to line the weather up with.")
    table = survey_weather(daily, survey_times)
    n = len(table)

    theta = _section_means(water_content)
    if theta is not None and theta.size == n:
        table["water_content"] = theta
        table["water_content_change"] = theta - theta[0]
        table["water_content_step"] = np.r_[np.nan, np.diff(theta)]
        sd = _section_means(water_content_sd)
        if sd is not None and sd.size == n:
            table["water_content_cell_sd"] = sd
        draws = _paired_draws(water_content_draws, n)
        if draws is not None:
            table["water_content_change_sd"] = np.std(draws - draws[:, :1], axis=0)
            table["water_content_step_sd"] = np.r_[np.nan, np.std(np.diff(draws, axis=1), axis=0)]
    rho = _section_means(resistivity)
    if rho is not None and rho.size == n:
        table["resistivity_change_ohm_m"] = rho - rho[0]

    correlations: List[Dict[str, Any]] = []
    statements: List[str] = []
    caveats: List[str] = []
    steps = (table["water_content_step"].to_numpy()[1:] if "water_content_step" in table
             else np.array([]))
    if np.isfinite(steps).sum() >= 3:
        from scipy.stats import spearmanr

        warming = np.diff(table["tmean_7d_c"].to_numpy())
        for label, other in (("precipitation minus reference evapotranspiration over the interval",
                              table["p_minus_pet_mm"].to_numpy()[1:]),
                             ("change in the 7-day mean air temperature", warming)):
            ok = np.isfinite(steps) & np.isfinite(other)
            if ok.sum() >= 3 and np.ptp(other[ok]) > 0 and np.ptp(steps[ok]) > 0:
                value = float(spearmanr(steps[ok], other[ok]).statistic)
                correlations.append({"against": label, "rho": value, "n": int(ok.sum()),
                                     "critical": spearman_critical(int(ok.sum()))})
    if np.isfinite(steps).any():
        k = int(np.nanargmax(np.abs(steps))) + 1
        row, before = table.iloc[k], table.iloc[k - 1]
        weather = (f"{row['prcp_mm']:.0f} mm of precipitation and {row['pet_mm']:.0f} mm of "
                   f"reference evapotranspiration" if np.isfinite(row["prcp_mm"])
                   else "weather the daily series does not cover")
        step_sd = float(row.get("water_content_step_sd", np.nan))
        paired = (f" (paired-draw sd {step_sd:.4f}, petrophysical parameters only)"
                  if np.isfinite(step_sd) else "")
        statements.append(
            f"The largest change between consecutive surveys, {row['water_content_step']:+.4f} "
            f"m³/m³{paired} from {before['date']} to {row['date']}, came over "
            f"{int(row['days'])} days with {weather}; the 7-day mean air temperature went from "
            f"{before['tmean_7d_c']:.1f} to {row['tmean_7d_c']:.1f} °C.")
    temperatures = table["tmean_7d_c"].to_numpy()
    spread = (float(np.nanmax(temperatures) - np.nanmin(temperatures))
              if np.isfinite(temperatures).sum() >= 2 else None)
    temperature_range = ([float(np.nanmin(temperatures)), float(np.nanmax(temperatures))]
                         if spread is not None else None)
    after_frost = table.loc[table["after_frost"], "date"].tolist()
    if not temperature_corrected and spread is not None and spread >= 5.0:
        caveats.append(
            f"The 7-day mean air temperature before the surveys spans {spread:.0f} °C "
            f"({temperature_range[0]:.1f} to {temperature_range[1]:.1f} °C) and "
            f"the models are not corrected for temperature. Ground temperature varies less "
            f"than air temperature, but at about {RESISTIVITY_PER_DEGREE:.0%} per degree a "
            f"5 °C change in the ground moves resistivity by about "
            f"{5 * RESISTIVITY_PER_DEGREE:.0%}, and the water content converted from it with "
            f"it; frozen ground raises resistivity further. A colder survey can read as "
            f"drier without having lost water.")
    if not temperature_corrected and after_frost:
        caveats.append(
            f"{len(after_frost)} of {n} surveys ({', '.join(after_frost)}) followed at least "
            f"one day with a mean air temperature below 0 °C in the {TEMPERATURE_DAYS} days "
            f"before; where the ground was still frozen it reads as drier.")
    gaps = table.loc[table["missing_days"] > 0, "date"].tolist()
    if gaps:
        caveats.append("The daily series does not cover the interval before "
                          + ", ".join(gaps) + "; those totals are left blank.")
    metadata = climate.get("metadata", {}) if isinstance(climate, Mapping) else {}
    return {"table": table, "correlations": correlations, "statements": statements,
            "caveats": caveats,
            "source": metadata.get("source"), "grid_cell": metadata.get("grid_cell"),
            "site": metadata.get("site"), "pet_method": metadata.get("pet_method"),
            "n_surveys": n, "lead_days": LEAD_DAYS, "temperature_days": TEMPERATURE_DAYS,
            "temperature_spread_c": spread, "temperature_range_c": temperature_range,
            "after_frost": after_frost, "temperature_corrected": temperature_corrected,
            "sd_source": sd_source}


def _paired_draws(draws: Optional[Sequence[Any]], n: int) -> Optional[np.ndarray]:
    """Per-draw section means as (draws, surveys), or None when they do not pair up."""
    if not draws or len(draws) != n or any(d is None for d in draws):
        return None
    arrays = [np.asarray(d, dtype=float).ravel() for d in draws]
    if len({a.size for a in arrays}) != 1 or not arrays[0].size:
        return None
    return np.stack(arrays, axis=1)


def draw_weather_comparison(comparison: Mapping[str, Any], climate: Any, path: str,
                            style: Any = None) -> Optional[str]:
    """Daily weather above, the water content of each survey below, on one time axis.

    Returns the file written, or None when there is nothing to draw.
    """
    from matplotlib.figure import Figure

    daily = _daily_frame(climate)
    table = comparison.get("table")
    if daily is None or table is None or table.empty:
        return None
    dates = pd.to_datetime(table["date"])
    start = dates.min() - pd.Timedelta(days=int(comparison.get("lead_days") or LEAD_DAYS))
    daily = daily.loc[(daily.index >= start) & (daily.index <= dates.max())]
    has_theta = "water_content" in table
    fig = Figure(figsize=(8.0, 5.2 if has_theta else 3.0))
    axes = fig.subplots(2 if has_theta else 1, 1, sharex=True,
                        gridspec_kw={"height_ratios": [1.0, 1.1]} if has_theta else None)
    axes = np.atleast_1d(axes)
    top = axes[0]
    top.bar(daily.index, daily["prcp"], width=1.0, color="#4C78A8", label="Precipitation")
    top.set_ylabel("Precipitation (mm/day)")
    twin = top.twinx()
    twin.plot(daily.index, (daily["tmin"] + daily["tmax"]) / 2, color="#B0472D", lw=0.9,
              label="Mean air temperature")
    twin.axhline(0, color="#B0472D", lw=0.5, ls=":")
    twin.set_ylabel("Air temperature (°C)")
    for ax in axes:
        for day in dates:
            ax.axvline(day, color="0.55", lw=0.6, ls="--", zorder=0)
    handles = top.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    top.legend(handles, ["Precipitation", "Mean air temperature"], loc="upper left",
               fontsize=8, frameon=False)
    source = comparison.get("source") or "the climate step"
    top.set_title(f"Daily weather ({source}); dashed lines: surveys", fontsize=9)
    if has_theta:
        ax = axes[1]
        if "water_content_change_sd" in table:
            # Changes are drawn with the uncertainty of a change: the spread of
            # the paired draws' differences, not that of either level.
            ax.errorbar(dates, table["water_content_change"],
                        yerr=table["water_content_change_sd"], fmt="o-", color="#2B5F8A",
                        ms=4, lw=1.0, capsize=2)
            ax.axhline(0, color="0.55", lw=0.6)
            ax.set_ylabel("Change in section-mean\nwater content (m³/m³)")
            ax.set_title("Change from the first survey; error bars: standard deviation of "
                         "the paired-draw differences (" + str(comparison.get("sd_source")
                                                           or "Monte Carlo") + ")", fontsize=9)
        else:
            sd = table["water_content_cell_sd"] if "water_content_cell_sd" in table else None
            ax.errorbar(dates, table["water_content"], yerr=sd, fmt="o-", color="#2B5F8A",
                        ms=4, lw=1.0, capsize=2)
            ax.set_ylabel("Water content, section mean (m³/m³)")
            ax.set_title("Error bars: average per-cell standard deviation ("
                         + str(comparison.get("sd_source") or "Monte Carlo") + ")", fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    dpi = int(getattr(style, "dpi", 200) or 200)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def comparison_rows(comparison: Mapping[str, Any]) -> List[List[Any]]:
    """The comparison table as report rows, one per survey, formatted."""
    table = comparison.get("table")
    rows = []
    if table is None:
        return rows

    def fmt(value: Any, spec: str) -> Optional[str]:
        return None if value is None or not np.isfinite(value) else format(value, spec)

    def change(row: Any) -> Optional[str]:
        value = fmt(row.get("water_content_change", np.nan), "+.4f")
        sd = fmt(row.get("water_content_change_sd", np.nan), ".4f")
        return f"{value} ± {sd}" if value and sd else value

    for index, row in table.iterrows():
        rows.append([
            index + 1, row["date"],
            fmt(row["days"], ".0f"),
            fmt(row["prcp_mm"], ".0f"),
            fmt(row["pet_mm"], ".0f"),
            fmt(row["p_minus_pet_mm"], "+.0f"),
            fmt(row["frost_days"], ".0f"),
            fmt(row["tmean_7d_c"], ".1f") + (" *" if row.get("after_frost") else "")
            if np.isfinite(row["tmean_7d_c"]) else None,
            fmt(row.get("water_content", np.nan), ".3f"),
            change(row) if index else "baseline",
            fmt(row.get("resistivity_change_ohm_m", np.nan), "+.1f") if index else "baseline",
        ])
    return rows
