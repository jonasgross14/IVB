"""Holt die auf der Website gespeicherten MMT-Werte (Cloudflare-Speicher, /api/mmt) und trägt sie
in reference/mmt_reference.yaml ein. Bestehende Tage werden ergänzt bzw. mit den neuen Werten überschrieben.

    python scripts/pull_mmt.py https://<seite>/api/mmt      (oder Umgebungsvariable MMT_API)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import requests
import yaml

REF = Path(__file__).resolve().parents[1] / "reference" / "mmt_reference.yaml"
ORDER = ["ivb_high", "ivb_mid", "ivb_low", "prot_up", "prot_dn", "ext_avg_up", "ext_avg_dn", "std1_up", "std1_dn",
         "std2_up", "std2_dn", "std3_up", "std3_dn", "pd_ivb_high", "pd_ivb_mid", "pd_ivb_low"]


def fmt(v: float) -> str:
    v = round(float(v), 2)
    return str(int(v)) if v == int(v) else repr(v)


def merge(ref: dict, remote: dict) -> tuple[dict, list[str]]:
    out = {str(k): dict(v) for k, v in ref.items()}
    changed = []
    for day, vals in remote.items():
        new = dict(out.get(day, {}))
        new.update({k: float(v) for k, v in vals.items() if k in ORDER})
        if any(round(float(new[k]), 2) != round(float(out.get(day, {}).get(k, -1)), 2) for k in new):
            out[day] = new
            changed.append(day)
    return out, changed


def dump(ref: dict, header: str) -> str:
    lines = [header.rstrip("\n")] if header else []
    for day in sorted(ref):
        lines.append(f"'{day}':")
        vals = ref[day]
        for k in ORDER + sorted(set(vals) - set(ORDER)):
            if k in vals and vals[k] is not None:
                lines.append(f"  {k}: {fmt(vals[k])}")
    return "\n".join(lines) + "\n"


def main() -> int:
    url = (sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MMT_API", "")).strip()
    if not url:
        print("keine Adresse für /api/mmt angegeben – übersprungen")
        return 0
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        remote = r.json()
    except Exception as e:  # Website nicht erreichbar: Nachtlauf trotzdem fortsetzen
        print(f"MMT-Werte nicht abrufbar ({e}) – übersprungen")
        return 0
    text = REF.read_text(encoding="utf-8")
    header = "".join(l for l in text.splitlines(keepends=True) if l.startswith("#")) if text.startswith("#") else ""
    ref = yaml.safe_load(text) or {}
    out, changed = merge(ref, remote)
    if not changed:
        print(f"{len(remote)} gespeicherte Tage, nichts Neues")
        return 0
    REF.write_text(dump(out, header), encoding="utf-8")
    print("übernommen:", ", ".join(changed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
