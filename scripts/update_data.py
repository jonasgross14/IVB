"""Kommandozeile: Historie laden/aktualisieren (gleich wie Button in der App)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ivb.config import load_config, data_dir
from ivb.data import update_history, load_history, quality_report

cfg = load_config()
root = data_dir(cfg)
rep = update_history(root, cfg["data"]["symbol"], cfg["data"]["start_month"],
                     cfg["data"]["verify_checksum"], progress=lambda m: print(m, flush=True))
print(f"Zeilen: {rep.rows}  {rep.first} .. {rep.last}")
print(f"neu geladen: {len(rep.downloaded)}  nicht veröffentlicht: {rep.skipped_missing}  Fehler: {rep.errors}")
q = quality_report(load_history(root))
print(f"Duplikate: {q['duplicates']}  Lücken: {len(q['gaps'])}  fehlende Minuten gesamt: {q.get('missing_total')}")
print(q["gaps"].sort_values("fehlende_minuten", ascending=False).head(20).to_string())
