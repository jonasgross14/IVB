"""Laden der config.yaml und Parameter-Objekte (hashbar, damit sie als Cache-Schlüssel taugen)."""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_dir(cfg: dict) -> Path:
    p = Path(cfg["data"]["dir"])
    return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class SessionParams:
    mode: str = "new_york"          # new_york | fixed_utc
    tz: str = "America/New_York"
    open: str = "09:30"
    close: str = "16:00"
    fixed_utc_open: str = "14:30"
    fixed_utc_close: str = "21:00"
    weekdays_only: bool = False
    ivb_minutes: int = 15

    @classmethod
    def from_cfg(cls, cfg: dict) -> "SessionParams":
        s = cfg["session"]
        return cls(
            mode=s["mode"], tz=s["tz"], open=s["open"], close=s["close"],
            fixed_utc_open=s["fixed_utc_open"], fixed_utc_close=s["fixed_utc_close"],
            weekdays_only=bool(s["weekdays_only"]), ivb_minutes=int(cfg["ivb"]["minutes"]),
        )


@dataclass(frozen=True)
class LevelParams:
    lookback: int = 10
    prot_factor: float = 0.5
    ext_unit: str = "width"         # width | dollar
    ext_pool: str = "separate"      # separate | pooled
    ext_include_zero: bool = True
    ext_ddof: int = 1

    @classmethod
    def from_cfg(cls, cfg: dict) -> "LevelParams":
        l = cfg["levels"]
        return cls(
            lookback=int(l["lookback"]), prot_factor=float(l["prot_factor"]),
            ext_unit=l["ext_unit"], ext_pool=l["ext_pool"], ext_include_zero=bool(l["ext_include_zero"]),
            ext_ddof=int(l["ext_ddof"]),
        )


@dataclass(frozen=True)
class ScenarioParams:
    accept_bars: int = 2
    accept_tf_minutes: int = 15
    reentry: str = "close_1m"       # close_1m | touch | close_15m

    @classmethod
    def from_cfg(cls, cfg: dict) -> "ScenarioParams":
        s = cfg["scenario"]
        return cls(accept_bars=int(s["accept_bars"]), accept_tf_minutes=int(s["accept_tf_minutes"]),
                   reentry=s["reentry"])


__all__ = ["load_config", "data_dir", "SessionParams", "LevelParams", "ScenarioParams", "asdict", "replace"]
