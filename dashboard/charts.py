"""The chart forms every panel shares: drawn in the browser, with values on hover."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import altair as alt
import pandas as pd
import streamlit as st

from dashboard import theming

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SOLID: Final = [1, 0]
DASHED: Final = [6, 4]
YEARS: Final = tuple(range(2019, 2027))
CHATGPT_YEAR: Final = 2022.5
SEQUENTIAL: Final = ('#16243b', '#9cc6f5')
# Share of the scale above which a heatmap cell needs dark text.
CELL_INK_FLIP: Final = 0.55
ONE_DECIMAL_BELOW: Final = 0.1
# Plot width in pixels under which category labels wrap onto several lines.
NARROW: Final = 400


def show(chart: alt.Chart | alt.LayerChart) -> None:
    """Render a chart at the width of the page.

    Args:
        chart (alt.Chart | alt.LayerChart): The chart to draw.

    """
    # Without this, Vega nudges the first and last labels off their own tick.
    chart = chart.configure_axis(labelBound=False, labelFlush=False)
    st.altair_chart(chart, width='stretch')


def _names_axis() -> alt.Axis:
    """Return a category axis that wraps its labels on a phone and never drops one."""
    return alt.Axis(
        labelAngle=0,
        labelOverlap=False,
        labelExpr=f"width < {NARROW} ? split(datum.label, ' ') : datum.label",
    )


def _legend() -> alt.Legend:
    """Return the shared legend: above the plot, wrapping on a narrow screen."""
    return alt.Legend(
        orient='top', title=None, columns=2, symbolType='stroke', symbolStrokeWidth=3
    )


def _years_axis(first_year: int) -> alt.X:
    """Return the shared calendar-year axis.

    Args:
        first_year (int): The year the axis starts at.

    Returns:
        alt.X: The encoding.

    """
    last_year = YEARS[-1]
    return alt.X(
        'x:Q',
        title=None,
        scale=alt.Scale(domain=[first_year - 0.3, last_year + 0.3], nice=False),
        axis=alt.Axis(
            values=list(range(first_year, last_year + 1)), format='d', grid=False
        ),
    )


def _hover(wide: pd.DataFrame, x: alt.X, first: alt.Tooltip, fmt: str) -> alt.Chart:
    """Return a hairline that follows the pointer and lists every series.

    Args:
        wide (pd.DataFrame): One row per x position, one column per series.
        x (alt.X): The chart's x encoding.
        first (alt.Tooltip): The tooltip row naming the x position.
        fmt (str): Number format for the values.

    Returns:
        alt.Chart: The hover layer.

    """
    nearest = alt.selection_point(
        on='pointerover', nearest=True, encodings=['x'], empty=False, clear='pointerout'
    )
    values = [
        alt.Tooltip(field=name, type='quantitative', title=name, format=fmt)
        for name in wide.columns
        if name != 'x'
    ]
    return (
        alt.Chart(wide)
        .mark_rule(color=theming.ink()['muted'], strokeWidth=1)
        .encode(
            x=x,
            opacity=alt.condition(nearest, alt.value(0.7), alt.value(0)),
            tooltip=[first, *values],
        )
        .add_params(nearest)
    )


def lines(  # noqa: PLR0913  (each option is one visible feature of the chart)
    frame: pd.DataFrame,
    colours: Mapping[str, str],
    *,
    y_title: str,
    fmt: str,
    axis_fmt: str | None = None,
    dashed: Sequence[str] = (),
    limits: Sequence[float] = (),
    mark_chatgpt: bool = True,
    first_year: int = YEARS[0],
    height: int = 340,
) -> None:
    """Draw one line per series over time.

    Args:
        frame (pd.DataFrame): Columns ``x``, ``y`` and ``series``. ``x`` is a calendar
            year, or a timestamp for a finer series.
        colours (Mapping[str, str]): Series label to hex colour, in legend order.
        y_title (str): Y-axis title.
        fmt (str): d3 number format for the hover values.
        axis_fmt (str | None): d3 number format for the axis, if it differs.
        dashed (Sequence[str]): Series drawn dashed, a second cue beside colour.
        limits (Sequence[float]): Values to mark with a horizontal dashed line.
        mark_chatgpt (bool): Whether to mark the ChatGPT release.
        first_year (int): Where a calendar-year axis starts.
        height (int): Chart height in pixels.

    """
    shade = theming.ink()
    names = [name for name in colours if name in set(frame['series'])]
    dated = pd.api.types.is_datetime64_any_dtype(frame['x'])
    if dated:
        x = alt.X(
            'x:T',
            title=None,
            axis=alt.Axis(
                grid=False,
                format='%Y',
                tickCount=alt.TimeIntervalStep(interval='year', step=1),
            ),
        )
        first = alt.Tooltip('x:T', title='Quarter from', format='%b %Y')
        release = pd.DataFrame({'x': [pd.Timestamp(theming.CHATGPT_RELEASE)]})
    else:
        x = _years_axis(first_year)
        first = alt.Tooltip('x:Q', title='Year', format='d')
        release = pd.DataFrame({'x': [CHATGPT_YEAR]})

    layers = []
    if mark_chatgpt:
        marker = alt.Chart(release.assign(label='ChatGPT released'))
        layers += [
            marker.mark_rule(
                color=shade['muted'], strokeWidth=1.5, strokeDash=DASHED
            ).encode(x=x),
            marker.mark_text(
                align='center', dy=-9, color=shade['muted'], fontSize=12
            ).encode(x=x, y=alt.value(0), text='label:N'),
        ]
    if limits:
        layers.append(
            alt.Chart(pd.DataFrame({'y': list(limits)}))
            .mark_rule(color=shade['muted'], strokeWidth=1.5, strokeDash=DASHED)
            .encode(y='y:Q')
        )
    scale = alt.Scale(domain=names, range=[colours[name] for name in names])
    dashes = alt.Scale(
        domain=names, range=[DASHED if name in dashed else SOLID for name in names]
    )
    point = False if dated else alt.OverlayMarkDef(size=55, filled=True, opacity=1)
    layers.append(
        alt.Chart(frame)
        .mark_line(strokeWidth=2, point=point)
        .encode(
            x=x,
            y=alt.Y(
                'y:Q', title=y_title, axis=alt.Axis(format=axis_fmt or fmt, tickCount=6)
            ),
            color=alt.Color('series:N', scale=scale, legend=_legend()),
            strokeDash=alt.StrokeDash('series:N', scale=dashes, legend=_legend()),
        )
    )
    wide = frame.pivot_table(index='x', columns='series', values='y')
    layers.append(_hover(wide[names].reset_index(), x, first, fmt))
    show(alt.layer(*layers).properties(height=height))


def bars(
    frame: pd.DataFrame,
    colours: Mapping[str, str],
    *,
    x_title: str,
    grouped: bool = True,
) -> None:
    """Draw horizontal bars of a share, with the value at the end of each.

    Args:
        frame (pd.DataFrame): Columns ``row``, ``series`` and ``value`` (0 to 1), and
            optionally ``low`` and ``high`` for an interval. Row order is kept.
        colours (Mapping[str, str]): Series label to hex colour, in legend order.
        x_title (str): X-axis title.
        grouped (bool): Whether each row holds one bar per series, side by side.

    """
    shade = theming.ink()
    names = [name for name in colours if name in set(frame['series'])]
    rows = list(dict.fromkeys(frame['row']))
    encodings = {
        'y': alt.Y('row:N', sort=rows, title=None, axis=alt.Axis(labelLimit=170)),
        'tooltip': [
            alt.Tooltip('row:N', title='Model'),
            alt.Tooltip('series:N', title=' '),
            alt.Tooltip('value:Q', title=x_title, format='.1%'),
        ],
    }
    if grouped:
        encodings['yOffset'] = alt.YOffset('series:N', sort=names)
    # One decimal place under 10%, where rounding would hide the difference.
    labelled = frame.assign(
        label=[
            f'{value:.1%}' if value < ONE_DECIMAL_BELOW else f'{value:.0%}'
            for value in frame['value']
        ]
    )
    base = alt.Chart(labelled).encode(**encodings)
    axis = alt.Axis(format='.0%', values=[0, 0.25, 0.5, 0.75, 1])
    x = alt.X('value:Q', title=x_title, scale=alt.Scale(domain=[0, 1.12]), axis=axis)
    fill = alt.Color(
        'series:N',
        scale=alt.Scale(domain=names, range=[colours[name] for name in names]),
        legend=alt.Legend(orient='top', title=None, columns=1, symbolType='square')
        if len(names) > 1
        else None,
    )
    size = 13 if grouped else 18
    layers = [base.mark_bar(size=size, cornerRadiusEnd=4).encode(x=x, color=fill)]
    tip = 'value'
    if {'low', 'high'}.issubset(frame.columns) and frame['low'].notna().any():
        tip = 'high'
        layers.append(
            base.mark_rule(color=shade['text'], strokeWidth=1.5).encode(
                x='low:Q', x2='high:Q'
            )
        )
    layers.append(
        base.mark_text(align='left', dx=6, color=shade['text'], fontSize=12).encode(
            x=f'{tip}:Q', text='label:N'
        )
    )
    step = 42 if grouped else 34
    show(
        alt.layer(*layers).properties(height=step * len(rows) + (100 if grouped else 70))
    )


def columns(
    frame: pd.DataFrame,
    colours: Mapping[str, str],
    *,
    x_title: str,
    y_title: str,
    limits: Sequence[float] = (),
) -> None:
    """Draw grouped columns around zero.

    Args:
        frame (pd.DataFrame): Columns ``column``, ``series`` and ``value``. Column order
            is kept.
        colours (Mapping[str, str]): Series label to hex colour, in legend order.
        x_title (str): X-axis title.
        y_title (str): Y-axis title.
        limits (Sequence[float]): Values to mark with a horizontal dashed line.

    """
    shade = theming.ink()
    names = [name for name in colours if name in set(frame['series'])]
    order = list(dict.fromkeys(frame['column']))
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X('column:N', sort=order, title=x_title, axis=_names_axis()),
            xOffset=alt.XOffset('series:N', sort=names),
            y=alt.Y('value:Q', title=y_title, axis=alt.Axis(format='+.2f')),
            color=alt.Color(
                'series:N',
                scale=alt.Scale(domain=names, range=[colours[name] for name in names]),
                legend=alt.Legend(
                    orient='top', title=None, columns=1, symbolType='square'
                ),
            ),
            tooltip=[
                alt.Tooltip('column:N', title=x_title),
                alt.Tooltip('series:N', title='Detector'),
                alt.Tooltip('value:Q', title=y_title, format='+.3f'),
            ],
        )
    )
    rules = (
        alt.Chart(pd.DataFrame({'y': list(limits)}))
        .mark_rule(color=shade['muted'], strokeWidth=1.5, strokeDash=DASHED)
        .encode(y='y:Q')
    )
    show(alt.layer(chart, rules).properties(height=340))


def intervals(frame: pd.DataFrame, *, x_title: str, limits: Sequence[float]) -> None:
    """Draw one estimate per row, with its confidence interval where there is one.

    Args:
        frame (pd.DataFrame): Columns ``row``, ``value``, ``low`` and ``high``.
        x_title (str): X-axis title.
        limits (Sequence[float]): Values to mark with a vertical dashed line.

    """
    shade = theming.ink()
    rows = list(frame['row'])
    base = alt.Chart(frame).encode(
        y=alt.Y('row:N', sort=rows, title=None, axis=alt.Axis(labelLimit=220)),
        tooltip=[
            alt.Tooltip('row:N', title='Comparison'),
            alt.Tooltip('value:Q', title=x_title, format='+.3f'),
            alt.Tooltip('low:Q', title='95% from', format='+.3f'),
            alt.Tooltip('high:Q', title='95% to', format='+.3f'),
        ],
    )
    guides = alt.Chart(pd.DataFrame({'x': list(limits)})).mark_rule(
        color=shade['muted'], strokeWidth=1.5, strokeDash=DASHED
    )
    zero = alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color=shade['text'])
    show(
        alt.layer(
            guides.encode(x='x:Q'),
            zero.encode(x='x:Q'),
            base.mark_rule(color=shade['accent'], strokeWidth=2).encode(
                x='low:Q', x2='high:Q'
            ),
            base.mark_point(
                color=shade['accent'], filled=True, size=80, opacity=1
            ).encode(
                x=alt.X(
                    'value:Q', title=x_title, axis=alt.Axis(format='+.2f', tickCount=5)
                )
            ),
        ).properties(height=32 * len(rows) + 60)
    )


def boxes(
    frame: pd.DataFrame, column: str, *, y_title: str, fmt: str, axis_fmt: str
) -> None:
    """Draw box plots of one column by outlet, before and after ChatGPT.

    The quartiles are worked out here, so the browser gets eight rows and not the
    whole corpus.

    Args:
        frame (pd.DataFrame): The filtered corpus.
        column (str): Column to summarise.
        y_title (str): Y-axis title.
        fmt (str): d3 number format for the hover values.
        axis_fmt (str): d3 number format for the axis.

    """
    shade = theming.ink()
    records = []
    for outlet in theming.OUTLETS:
        for period, label in theming.PERIOD_LABEL.items():
            cell = frame[(frame['outlet'] == outlet) & (frame['period'] == period)]
            values = cell[column].dropna()
            if values.empty:
                continue
            low, middle, high = values.quantile([0.25, 0.5, 0.75])
            reach = 1.5 * (high - low)
            records.append(
                {
                    'outlet': theming.OUTLET_LABEL[outlet],
                    'period': label,
                    'articles': len(values),
                    'bottom': values[values >= low - reach].min(),
                    'q1': low,
                    'median': middle,
                    'q3': high,
                    'top': values[values <= high + reach].max(),
                }
            )
    if not records:
        st.info(
            'No articles match the current filters.', icon=':material/filter_alt_off:'
        )
        return
    summary = pd.DataFrame(records)
    names = [n for n in theming.PERIOD_LABEL.values() if n in set(summary['period'])]
    outlets = list(dict.fromkeys(summary['outlet']))
    base = alt.Chart(summary).encode(
        x=alt.X('outlet:N', sort=outlets, title=None, axis=_names_axis()),
        xOffset=alt.XOffset('period:N', sort=names),
        tooltip=[
            alt.Tooltip('outlet:N', title='Outlet'),
            alt.Tooltip('period:N', title='Period'),
            alt.Tooltip('median:Q', title='Median', format=fmt),
            alt.Tooltip('q1:Q', title='Lower quartile', format=fmt),
            alt.Tooltip('q3:Q', title='Upper quartile', format=fmt),
            alt.Tooltip('articles:Q', title='Articles', format=','),
        ],
    )
    fills = {'Before ChatGPT': shade['neutral'], 'After ChatGPT': shade['accent']}
    show(
        alt.layer(
            base.mark_rule(color=shade['muted']).encode(
                y=alt.Y(
                    'bottom:Q',
                    title=y_title,
                    axis=alt.Axis(format=axis_fmt, tickCount=6),
                ),
                y2='top:Q',
            ),
            base.mark_bar(size=26).encode(
                y='q1:Q',
                y2='q3:Q',
                color=alt.Color(
                    'period:N',
                    scale=alt.Scale(domain=names, range=[fills[n] for n in names]),
                    legend=alt.Legend(orient='top', title=None, symbolType='square'),
                ),
            ),
            base.mark_tick(color=shade['text'], thickness=2, size=26).encode(
                y='median:Q'
            ),
        ).properties(height=360)
    )
    st.caption(
        'The line in each box is the median and the box holds the middle half of the '
        'articles. Outliers are not drawn.'
    )


def heatmap(grid: pd.DataFrame, *, x_title: str, value_title: str) -> None:
    """Draw a table of shares, shaded by value.

    Args:
        grid (pd.DataFrame): Rows and columns already labelled and ordered, values 0
            to 1.
        x_title (str): X-axis title.
        value_title (str): What a cell holds, for the hover.

    """
    cells = (
        grid.rename_axis('row')
        .reset_index()
        .melt('row', var_name='column', value_name='value')
    )
    base = alt.Chart(cells).encode(
        x=alt.X(
            'column:N',
            sort=list(grid.columns),
            title=x_title,
            axis=_names_axis(),
        ),
        y=alt.Y('row:N', sort=list(grid.index), title=None),
        tooltip=[
            alt.Tooltip('row:N', title='Detector'),
            alt.Tooltip('column:N', title=x_title),
            alt.Tooltip('value:Q', title=value_title, format='.1%'),
        ],
    )
    fill = alt.Color(
        'value:Q', scale=alt.Scale(domain=[0, 1], range=list(SEQUENTIAL)), legend=None
    )
    text = alt.condition(
        alt.datum.value > CELL_INK_FLIP, alt.value('#0e1117'), alt.value('#e6edf3')
    )
    show(
        alt.layer(
            base.mark_rect(stroke='#0e1117', strokeWidth=2).encode(color=fill),
            base.mark_text(fontSize=13).encode(
                text=alt.Text('value:Q', format='.0%'), color=text
            ),
        ).properties(height=46 * len(grid) + 60)
    )
