"""Plotly-Charts im dunklen Design."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

BG = "#0E1117"
GRID = "#262A33"
TEXT = "#E6E6E6"

# Level-Stil: Schlüssel -> (Label, Farbe, Linienstil, Breite)
LEVEL_STYLE = {
    "ivb_high": ("IVB HIGH", "#F2B705", "solid", 2),
    "ivb_mid": ("IVB MID", "#B8A06A", "solid", 1),
    "ivb_low": ("IVB LOW", "#F2B705", "solid", 2),
    "prot_up": ("PROT UP", "#FF3D8B", "dash", 1.5),
    "prot_dn": ("PROT DN", "#FF3D8B", "dash", 1.5),
    "ext_avg_up": ("EXT AVG UP", "#FF6FA8", "dash", 1.5),
    "ext_avg_dn": ("EXT AVG DN", "#FF6FA8", "dash", 1.5),
    "std1_up": ("STD-1 UP", "#E58FB4", "dash", 1),
    "std1_dn": ("STD-1 DN", "#E58FB4", "dash", 1),
    "std2_up": ("STD-2 UP", "#C79AB2", "dash", 1),
    "std2_dn": ("STD-2 DN", "#C79AB2", "dash", 1),
    "std3_up": ("STD-3 UP", "#A895A6", "dash", 1),
    "std3_dn": ("STD-3 DN", "#A895A6", "dash", 1),
    "pd_ivb_high": ("PD IVB HIGH", "#C9971A", "dot", 1.2),
    "pd_ivb_mid": ("PD IVB MID", "#9C8858", "dot", 1.2),
    "pd_ivb_low": ("PD IVB LOW", "#C9971A", "dot", 1.2),
}


def resample(df1m: pd.DataFrame, minutes: int) -> pd.DataFrame:
    if minutes == 1:
        return df1m
    r = df1m.set_index("ts").resample(f"{minutes}min", label="left", closed="left")
    out = pd.DataFrame({"open": r["open"].first(), "high": r["high"].max(),
                        "low": r["low"].min(), "close": r["close"].last(),
                        "volume": r["volume"].sum()}).dropna(subset=["open"])
    return out.reset_index()


def base_layout(fig: go.Figure, height: int = 640, tz: str = "UTC") -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=height,
        margin=dict(l=10, r=210, t=40, b=10), font=dict(color=TEXT, size=13),
        xaxis_rangeslider_visible=False, showlegend=False, dragmode="pan", hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=GRID, showspikes=True, spikemode="across", spikethickness=1)
    fig.update_yaxes(gridcolor=GRID, side="left", tickformat=",.0f", showspikes=True, spikethickness=1)
    return fig


def session_chart(df1m: pd.DataFrame, row: pd.Series, tz: str, session_minutes: int,
                  tf: int = 5, before_min: int = 90, after_min: int = 0,
                  levels: list[str] | None = None, height: int = 640,
                  markers: list[dict] | None = None, title: str | None = None,
                  upto_m: int | None = None, label_extra: dict[str, str] | None = None,
                  ghost_rest: bool = False) -> go.Figure:
    """Kerzen einer Session (Zeitachse in ``tz``) mit Levels als Linien ab Session-Open.

    ``upto_m``: nur Kerzen bis zu dieser Session-Minute (Rückblick „wie damals“);
    ``ghost_rest``: den Rest der Session blass dahinter zeigen.
    ``label_extra``: Zusatztext je Level-Schlüssel (z. B. Wahrscheinlichkeit).
    """
    start = row["open_utc"] - pd.Timedelta(minutes=before_min)
    end = row["open_utc"] + pd.Timedelta(minutes=session_minutes + after_min)
    d = df1m[(df1m["ts"] >= start) & (df1m["ts"] < end)]
    rest = None
    if upto_m is not None:
        cut = row["open_utc"] + pd.Timedelta(minutes=upto_m)
        rest = d[d["ts"] >= cut]
        d = d[d["ts"] < cut]
    c = resample(d, tf)
    x = c["ts"].dt.tz_convert(tz).dt.tz_localize(None)
    fig = go.Figure(go.Candlestick(
        x=x, open=c["open"], high=c["high"], low=c["low"], close=c["close"],
        increasing=dict(line=dict(color="#D9D9D9"), fillcolor="#D9D9D9"),
        decreasing=dict(line=dict(color="#7A7F8A"), fillcolor="#3A3F4A"), name="BTCUSDT"))
    if rest is not None and ghost_rest and len(rest):
        cr = resample(rest, tf)
        xr = cr["ts"].dt.tz_convert(tz).dt.tz_localize(None)
        fig.add_trace(go.Candlestick(
            x=xr, open=cr["open"], high=cr["high"], low=cr["low"], close=cr["close"], opacity=0.35,
            increasing=dict(line=dict(color="#8A8F99"), fillcolor="#8A8F99"),
            decreasing=dict(line=dict(color="#555B66"), fillcolor="#2A2F38"), name="danach"))
        c = pd.concat([c, cr])
    x0 = row["open_utc"].tz_convert(tz).tz_localize(None)
    x1 = (row["open_utc"] + pd.Timedelta(minutes=session_minutes)).tz_convert(tz).tz_localize(None)
    xi = (row["open_utc"] + pd.Timedelta(minutes=15)).tz_convert(tz).tz_localize(None)
    # IVB-Box
    if pd.notna(row.get("ivb_high")):
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=row["ivb_low"], y1=row["ivb_high"],
                      fillcolor="rgba(242,183,5,0.06)", line_width=0, layer="below")
    for xx in (x0, x1):
        fig.add_vline(x=xx, line=dict(color="#4A5568", dash="dash", width=1))
    fig.add_vline(x=xi, line=dict(color="#3A4150", dash="dot", width=1))
    keys = levels or list(LEVEL_STYLE)
    items = [(float(row.get(k)), k) for k in keys if row.get(k) is not None and pd.notna(row.get(k))]
    vals = [v for v, _ in items] + list(c["high"]) + list(c["low"])
    gap = (max(vals) - min(vals)) * 0.022 if vals else 0  # Mindestabstand der Beschriftungen
    last_y = None
    for v, k in sorted(items):
        label, color, dash, width = LEVEL_STYLE[k]
        fig.add_shape(type="line", x0=x0, x1=x1, y0=v, y1=v, line=dict(color=color, dash=dash, width=width))
        y_lab = v if last_y is None or v - last_y >= gap else last_y + gap
        last_y = y_lab
        extra = (label_extra or {}).get(k, "")
        fig.add_annotation(x=x1, y=y_lab, xref="x", yref="y", text=f"{label} {v:,.1f}{extra}", showarrow=False,
                           xanchor="left", font=dict(color=color, size=11), xshift=4)
    for m in markers or []:
        fig.add_trace(go.Scatter(x=[m["x"]], y=[m["y"]], mode="markers+text", text=[m.get("text", "")],
                                 textposition=m.get("pos", "top center"),
                                 marker=dict(symbol=m.get("symbol", "circle"), size=m.get("size", 11),
                                             color=m.get("color", "#4FC3F7")),
                                 textfont=dict(color=m.get("color", "#4FC3F7"))))
    base_layout(fig, height)
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=15)))
    fig.update_xaxes(range=[x.min() if len(x) else x0, x1 + pd.Timedelta(minutes=5)])
    return fig


def add_fan(fig: go.Figure, fan: pd.DataFrame, open_utc: pd.Timestamp, tz: str, base: float, width: float,
            tf: int = 5) -> None:
    """Prognose-Fächer aus Vergleichs-Sessions: 10–90 % („meist hier“), 25–75 % („Hälfte hier“), Median."""
    f = fan.iloc[::tf] if tf > 1 else fan
    if fan.index[-1] not in f.index:
        f = pd.concat([f, fan.iloc[[-1]]])
    x = [(open_utc + pd.Timedelta(minutes=int(m) + 1)).tz_convert(tz).tz_localize(None) for m in f.index]
    y = {c: base + f[c].to_numpy() * width for c in f.columns}
    for lo, hi, col, name in [("q10", "q90", "rgba(120,160,255,0.10)", "meist hier (10–90 %)"),
                              ("q25", "q75", "rgba(120,160,255,0.20)", "Hälfte hier (25–75 %)")]:
        fig.add_trace(go.Scatter(x=x, y=y[hi], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=y[lo], mode="lines", line=dict(width=0), fill="tonexty", fillcolor=col,
                                 name=name, hovertemplate=f"{name}: %{{y:,.0f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=y["q50"], mode="lines", line=dict(color="#7FA7FF", width=1.6, dash="dot"),
                             name="Median", hovertemplate="Median: %{y:,.0f}<extra></extra>"))
