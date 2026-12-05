# IVB-Dashboard · BTCUSDT-Perps

## Website (immer erreichbar, mit Live-Kerzen)

Die Website liegt fertig gebaut in `site/` und wird von **Cloudflare** (Worker `ivb`, siehe `wrangler.jsonc`)
bei jedem Push auf `main` automatisch veröffentlicht. Kosten: keine (Free-Tarife von Cloudflare und GitHub).

* **Live:** Der Browser holt die 1m-Kerzen der laufenden Session direkt von Binance (`fapi.binance.com`, ohne Schlüssel;
  falls gesperrt, Spot-Kurse von `data-api.binance.vision` – dann steht das oben in der Kopfzeile) und rechnet IVB,
  Vortags-IVB, PROT/EXT (Annäherung oder MMT-Werte), Status, Quoten und Fächer selbst – alle 20 Sekunden neu.
  Die Rechnung ist dieselbe wie in `ivb/levels.py` und `ivb/scenarios.py`.
* **MMT-Werte:** für die laufende Session im Chart unter „MMT-Werte … eintragen“ (bleibt im Browser).
  Dauerhaft: „Als YAML kopieren“ und in `reference/mmt_reference.yaml` einfügen (geht direkt auf github.com).
* **Nachts** (GitHub Action `.github/workflows/update.yml`): neue Binance-Tagesdateien laden, alles neu rechnen,
  `site/` committen → Cloudflare veröffentlicht. Läuft auch nach jeder Änderung an Code, Config oder MMT-Werten.
  Abgeschlossene Jahre liegen in einer Datei, das laufende Jahr je Monat – so bleibt das Repo klein.
* Lokal bauen: `python scripts/export_html.py --site site`, ansehen mit `python -m http.server -d site`.


Interaktives Streamlit-Dashboard für das IVB-Setup (Initial Value Balance) auf BTCUSDT
(Binance USDⓈ-M Futures, 1m-Klines ab 2020).

> **Datenbasis:** Standardmäßig werten Statistik, Backtest, Sessions und die Vergleichsfälle auf *Heute*
> **nur Sessions mit eingetragenen MMT-Werten** aus (Schalter unter ⚙️ Definitionen). Die übrige Historie
> hat nur angenäherte Levels und lässt sich bei Bedarf zuschalten.

---

## Start

```bash
cd ivb_dashboard
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# einmalig die Historie laden (ca. 90 Dateien, einige Minuten) – oder in der App per Button
python scripts/update_data.py

streamlit run app.py
```

Die App läuft auf `http://localhost:8501`. Adresse und Port stehen in `.streamlit/config.toml`
(`address = "0.0.0.0"`, `port = 8501`).

### Statische Version (ohne Server)

`python scripts/export_html.py export/index.html` erzeugt eine einzelne HTML-Datei (ca. 1,3 MB, ohne Server).
Der Reiter **Chart** rechnet im Browser: Tag und Uhrzeit wählen (Regler, ▶ spielt die Session ab), dann werden
Status, Vergleichs-Sessions (nur frühere Tage), die Quote je Level und der Fächer „Hälfte / die meisten Vergleichsfälle
waren hier“ neu bestimmt. Basis wahlweise die MMT-Sessions oder die ganze Historie (Levels angenähert, die K Sessions
mit der ähnlichsten Lage). Quote je Level = Anteil der Vergleichs-Sessions, die das Level bis zur gewählten Uhrzeit
noch nicht berührt hatten und es danach bis Session-Ende erreichten. Die Datei ist ein Schnappschuss der Daten und
muss nach neuen Daten oder MMT-Werten neu erzeugt werden.

### Zugriff vom iPad (gleiches WLAN)

1. IP des Rechners herausfinden:
   macOS `ipconfig getifaddr en0` · Linux `hostname -I` · Windows `ipconfig` (IPv4-Adresse).
2. Auf dem iPad in Safari/Chrome `http://<IP>:8501` öffnen, z. B. `http://192.168.1.23:8501`.
3. Klappt es nicht: Firewall des Rechners muss eingehende Verbindungen für Python/Streamlit auf
   Port 8501 erlauben (macOS fragt beim ersten Start nach).
4. Tipp: In Safari „Zum Home-Bildschirm“ – dann öffnet sich die App wie eine eigene App.

---

## Daten

| Quelle | Verwendung |
|---|---|
| `data.binance.vision` – `futures/um/monthly/klines/BTCUSDT/1m` | abgeschlossene Monate |
| `data.binance.vision` – `futures/um/daily/klines/BTCUSDT/1m` | laufender Monat (bis gestern) und Monate, deren Monatsdatei noch nicht veröffentlicht ist |
| `fapi.binance.com/fapi/v1/klines` | heutige Kerzen (live, jede Minute neu, nur abgeschlossene 1m-Kerzen) |

* Button **„Daten aktualisieren“** (Sidebar → Daten) oder `python scripts/update_data.py`.
* Bereits geladene ZIP-Dateien werden nicht erneut geladen, bereits eingelesene nicht erneut geparst.
  Prüfsumme (`.CHECKSUM`) wird geprüft.
* Alles landet in `data/klines_1m.parquet` (UTC). Doppelte Zeitstempel werden entfernt,
  Lücken (fehlende Minuten) werden in der Sidebar angezeigt.
* Die Live-API ist aus manchen Ländern gesperrt (HTTP 451, z. B. USA). Dann zeigt die App den Stand
  der Historie (bis gestern) und einen Hinweis.

---

## Definitionen

Alle Parameter stehen in **`config.yaml`** und sind zusätzlich in der App links unter
**⚙️ Definitionen** änderbar (gilt für die laufende Browser-Sitzung, seitenübergreifend).

| Begriff | Definition | Parameter |
|---|---|---|
| **Session** | 09:30–16:00 New York (Zeitzone `America/New_York`, Sommer-/Winterzeit automatisch). Kerzen mit Open 09:30 … 15:59. Alternativ feste UTC-Zeit (wie der MMT-Indikator: 14:30–21:00 UTC). | `session.mode`, `session.open/close`, `fixed_utc_open/close` |
| **Session-Tage** | Alle 7 Tage (BTC handelt durchgehend). Optional nur Mo–Fr. | `session.weekdays_only` |
| **IVB** | High/Low der ersten 15 Minuten ab Session-Open (1m-Kerzen 09:30 … 09:44). Mitte = (High+Low)/2, Breite = High − Low. | `ivb.minutes` |
| **PROT UP / DN** | IVB-High + Faktor × Breite / IVB-Low − Faktor × Breite. | `levels.prot_factor` (0,5) |
| **Extension** | Maximale Ausdehnung (Dochte) über IVB-High bzw. unter IVB-Low ab IVB-Ende bis Session-Ende, in $ und in IVB-Breiten. 0, wenn die Seite nicht verlassen wurde. | – |
| **EXT AVG / STD-k** | Mittelwert *m* und Standardabweichung *s* der Extensions der letzten N **abgeschlossenen** Sessions vor der aktuellen Session. EXT AVG UP = IVB-High + m × Breite, STD-k UP = EXT AVG UP + k × s × Breite (DN gespiegelt). | `levels.lookback` (10), `ext_unit`, `ext_pool`, `ext_include_zero`, `ext_ddof` |
| **Vortags-IVB (PD IVB)** | IVB High/Mid/Low der vorherigen Session. | – |
| **Lage zur Vortags-IVB** | *darüber*: IVB-Low > PD-IVB-High · *darunter*: IVB-High < PD-IVB-Low · sonst *überlappend*. | – |
| **Breiten-Perzentil** | Rang der heutigen IVB-Breite **in % vom Preis** unter allen früheren Sessions (nur Vergangenheit). Quintil 1 = schmal … 5 = breit. | – |

Varianten der EXT-Statistik:

* `ext_unit`: `width` (Extensions in IVB-Breiten, Level skaliert mit heutiger Breite) oder `dollar`.
* `ext_pool`: `separate` (UP aus Up-Extensions, DN aus Down-Extensions) oder `pooled` (beide Seiten gemeinsam → symmetrische Levels).
* `ext_include_zero`: Sessions ohne Ausbruch auf einer Seite zählen mit 0 (true) oder werden ausgelassen (false).
* `ext_ddof`: 1 = Stichproben-Standardabweichung, 0 = Populations-Standardabweichung.

### Look-ahead-Schutz

* EXT-Statistik und Breiten-Perzentil nutzen nur Sessions mit Datum **strikt vor** der betrachteten
  Session und nur **abgeschlossene** Sessions (vollständige 390 Minuten, vollständige IVB).
* Die laufende Session fließt nie in ihre eigenen Levels ein. Durch Tests abgesichert
  (`tests/test_sessions_levels.py::test_levels_have_no_lookahead`).

---

## Seiten

| Seite | Inhalt |
|---|---|
| 📈 Heute | Schlagzeile (Lage + Wahrscheinlichkeit für das nächste Ziel), Kennzahlen (Breite, Perzentil, PD-Lage, Status, Level-Quelle), Level-Liste mit Berührungs-Wahrscheinlichkeit bis Session-Ende, 5m-Chart mit Prognose-Fächer aus Vergleichs-Sessions, Szenario-Quoten A–G, Quoten für EXT AVG/STD-1/STD-2 mit Median-Zeit, Rücklauf in die IVB. Vergangene Tage mit Uhrzeit-Regler (ohne Blick in die Zukunft), optional „Rest der Session zeigen“. |
| 📊 Statistik | Filter (Zeitraum, Quintil, Wochentag, PD-Lage, Konfluenz), Szenario-Häufigkeit, Verhalten an jedem Level (berührt / weiter / zurück in IVB), Fade-Quote an EXT AVG, Zeit vom PROT-Stich bis zum Ziel, Stabilität je Jahr. |
| 🔍 Muster | Abpraller an einem Level mit Toleranz und Bestätigung (keine/1m/5m/15m-Close zurück): Trefferquote 1R/2R vor SL, Ø R, MFE – immer gegen Zufallslevels (Level ± 0,25/0,5 IVB-Breiten) in denselben Sessions, mit 95-%-Bereich und z-Wert. Muster-Suche über alle Kombinationen mit In-/Out-of-Sample. |
| 🧪 Backtest | Regeln B/C/D, 1m-Ausführung, Kosten in R, In-/Out-of-Sample, Equity in R, Trade-Liste mit Mini-Chart. |
| 🗂️ Sessions | Alle Sessions mit Levels und Szenario, filter- und sortierbar, CSV, Chart per Klick. |
| ✅ Validierung | Levels der letzten Sessions, Abgleich mit MMT, **MMT-Werte eintragen**. |

### Szenarien

Priorität von oben nach unten: **E** beide Seiten PROT berührt · **A** keine Seite · **D** STD-2 erreicht ·
**B** Akzeptanz ohne Rücklauf · **F** Akzeptanz, danach Rücklauf · **C** PROT gestochen ohne Akzeptanz,
15m-Close zurück in der IVB · **G** sonst. Akzeptanz = K aufeinanderfolgende 15m-Closes jenseits PROT
(15m-Kerzen ab IVB-Ende). Rücklauf = 1m-Close in der IVB (umschaltbar).

### Vergleichsfälle („Heute“)

Abgeschlossene Sessions **vor** dem betrachteten Tag, optional mit gleichem Breiten-Quintil, gleicher
Lage zur Vortags-IVB und gleichem Status zur selben Uhrzeit (gebrochene Seite × Akzeptanz × höchstes
erreichtes EXT-Level, nur Ereignisse vor dem Snapshot). Unter 30 Fällen wird gewarnt.

### Backtest-Regeln

* **B:** nach Akzeptanz Limit beim ersten Retest von PROT, SL IVB-Rand (oder Mitte), TP EXT AVG.
* **C:** nach PROT-Stich ohne Akzeptanz Entry zum Close der ersten 15m-Kerze zurück in der IVB, gegen den
  Ausbruch; SL jenseits des Ausbruch-Extrems, TP IVB-Mitte oder Gegenseite.
* **D:** Limit-Fade bei Berührung von EXT AVG, SL STD-1, TP PROT oder IVB-Rand.
* In der Entry-Minute zählt nur der SL; SL und TP in derselben Minute = SL; Glattstellung zum Session-Ende;
  eine Position zur Zeit; Kosten je Seite in % (Standard 0,015 % + 0,01 % Slippage), in R umgerechnet.

### MMT-Abgleich

Referenzwerte stehen in `reference/mmt_reference.yaml` (Format: Datum → Level → Preis).
Die Seite *Validierung* zeigt Differenzen in $ und % und welche EXT-Variante den MMT-Werten
am nächsten kommt.

**Täglich eintragen:** Seite *Validierung* → „MMT-Werte eintragen“: Session wählen, Seite (UP/DN),
PROT, EXT AVG, STD-1 (optional STD-2) aus dem MMT-Indikator eintippen, speichern. Eine Seite genügt,
MMT zeichnet PROT und EXT symmetrisch. Ist unter ⚙️ Definitionen „MMT-Werte verwenden“ an (Standard),
nutzen Chart und Levels an diesen Tagen die MMT-Werte, sonst die eigene Berechnung.
Über „Referenzdatei“ lässt sich die Datei herunterladen und weitergeben.

**Tage ohne Eintrag:** Die Seite schreibt die MMT-Faktoren (in IVB-Breiten) der letzten 3 Tage fort
(`ivb/validation.py: carry_mmt`, im Browser `sessionFrom`). Das war auf den bisherigen MMT-Tagen
genauer als die eigene Formel (EXT AVG Ø 0,12 statt 0,26 Breiten). Solche Tage heißen
„fortgeschrieben“ und zählen nicht als MMT-Sessions. Die Validierung zeigt den Vergleich jede Nacht neu.

**Nachbau des MMT-Algorithmus (Stand 21 Tage):** Gesucht wurde unter anderem mit Quantilen über
1–20 Sessions, Fehlausbrüchen, Gegenbewegung, Close- statt Docht-Extensions (1m bis 1h) und Fenstern
bis 24 h. Eine exakte Formel ist noch nicht gefunden (bester Treffer ≈ 0,04 Breiten bei PROT). Gesichert ist:
Die Werte rechnen in IVB-Breiten, und das EXT-Fenster umfasst etwa 11 Sessions (der Sprung am 01.12.
fällt mit dem Herausfallen des Ausreißers vom 19.11. zusammen).

**Abgleich Browser ↔ Python:** `node scripts/parity.mjs site 20` rechnet die letzten Sessions mit dem
Live-Rechenkern der Website nach und vergleicht Levels, Ereignis-Minuten, Szenario und Pfad mit den
Python-Werten. Der Abgleich läuft nach jedem nächtlichen Build. Bei Abweichungen wird die Action rot.

---

## Projektstruktur

```
ivb_dashboard/
  app.py                 Start/Navigation
  views/                 Seiten (heute.py, validierung.py, …)
  config.yaml            alle Parameter
  ivb/
    config.py            Laden der Config, Parameter-Objekte
    data.py              Download, Parquet, Live-API, Lücken/Duplikate
    sessions.py          Session-Schnitt (Zeitzone), IVB, Extensions
    levels.py            PROT, EXT AVG/STD, PD IVB, Perzentile (ohne Look-ahead)
    validation.py        Abgleich mit Referenzwerten
    charts.py            Plotly-Charts (dunkel)
    app_state.py         Streamlit-Caching, Sidebar
  reference/             MMT-Referenzwerte
  scripts/update_data.py Daten-Update per Kommandozeile
  tests/                 pytest
```

Tests: `python -m pytest -q tests`

## MMT-Werte eintragen (dauerhaft)

Im Chart links unten „MMT-Werte für … eintragen" öffnen, die Levels aus dem MMT-Indikator eintragen, „Speichern".
Die Werte landen im Cloudflare-Speicher (`/api/mmt`, Worker in `worker/index.js`), gelten sofort auf jedem Gerät und
werden vom nächtlichen Lauf (`scripts/pull_mmt.py`) in `reference/mmt_reference.yaml` übernommen.
Schreiben ist mit einer PIN geschützt: in Cloudflare unter *Workers & Pages → ivb → Settings → Variables and Secrets*
ein Secret namens `PIN` anlegen und mit „Deploy" aktivieren (bei „Save version": unter *Deployments → Version History → … → Deploy version*). Secrets bleiben bei jedem neuen Build erhalten.
