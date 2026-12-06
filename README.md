# IVB-Dashboard · BTCUSDT-Perps

Website für das IVB-Setup (Initial Value Balance) auf BTCUSDT (Binance USDⓈ-M Futures, 1m-Kerzen ab 2020):
Live-Chart mit allen Levels, Quoten für die nächsten Levels, Wahrscheinlichkeiten rund um die IVB, Statistik und Selbstkontrolle.

**Adresse:** `https://ivb.jonas-gross97.workers.dev` (Cloudflare Worker `ivb`, kostenlos).

---

## So läuft es

| Wann | Was | Wo |
|---|---|---|
| laufend | Der Browser holt die 1m-Kerzen der laufenden Session von Binance (`fapi.binance.com`, WebSocket; falls gesperrt: Spot von `data-api.binance.vision`) und rechnet IVB, Levels, Status und Quoten selbst. | `scripts/export_html.py` (JS-Teil, Block `//<parity>`) |
| beim Eintragen | MMT-Werte werden im Cloudflare-Speicher abgelegt und gelten sofort auf jedem Gerät. | `worker/index.js` (`/api/mmt`, PIN-geschützt) |
| 02:23, 08:47, 22:17 UTC und nach jedem Push | GitHub Action: MMT-Werte übernehmen → Binance-Tagesdateien laden → alles neu rechnen → `site/` committen → Cloudflare veröffentlicht → Abgleich Browser ↔ Python. | `.github/workflows/update.yml` |

Lokal bauen: `python scripts/update_data.py` (Daten laden), `python scripts/export_html.py --site site`,
ansehen mit `python -m http.server -d site`. Tests: `pip install -r requirements.txt && python -m pytest -q tests`.

---

## Reiter

| Reiter | Inhalt |
|---|---|
| **Chart** | Live-Kerzen (1m/5m/15m/1h) mit allen Levels jeder Session, IVB-Zone und grauem Korridor (wohin sich die 100 Sessions mit ähnlichster IVB-Breite ab dieser Uhrzeit bewegt haben). An jeder ersten Berührung ein Zeichen: ✓ gehalten, ✗ gebrochen, grau = noch offen. Nach Session-Ende läuft die IVB als PD IVB bis zur nächsten Session weiter. Rechts die zwei nächsten Levels mit Quote bis Session-Ende und „Was passiert jetzt?“ (Quoten zur aktuellen Lage: Rückkehr in die IVB, Gegenseite, Close-Lage). Nach Session-Ende die Session-Bilanz und die Nacht bis zur nächsten Session: grauer Korridor bis zur Eröffnung, erwartete Breite der nächsten IVB, Quote für die Berührung der Vortags-IVB. IVB-Zone antippen → Rückblick mit Regler, ohne Blick in die Zukunft. Unten: MMT-Werte eintragen. |
| **Wahrscheinlichkeiten** | Ganze Historie (IVB ist exakt wie MMT): Was passiert, wenn der Preis die IVB verlässt (Rückkehr, Gegenseite, Close-Lage – je nach Tiefe des Ausbruchs, filterbar nach Zeitraum und Ausbruchszeit)? Wie weit läuft er (Kurve und „nach x Breiten auch y“)? Wo dreht er (Umkehrquote am Level gegen daneben)? `ivb/probability.py` |
| **Statistik** | Nur MMT-Sessions: „Was ist schon belastbar?“, Szenarien A–G, Verhalten an jedem Level, „Halten die Levels?“ (✓/✗ gegen die Stellen daneben). |
| **Sessions** | Alle Sessions im Chart, Filter nach Szenario. |
| **Validierung** | Eigene Levels gegen MMT, Selbstkontrolle von Korridor und Quoten (jede Nacht ohne Blick in die Zukunft nachgerechnet). |

---

## Datenbasis

* **Statistik:** nur Sessions mit eingetragenen MMT-Werten.
* **Wahrscheinlichkeiten:** ganze Historie, weil sie nur auf IVB und Kursverlauf beruhen (IVB stimmt mit MMT
  exakt überein). Der Abschnitt „Wo dreht der Preis?“ nutzt für PROT/EXT/STD die eigene Formel.
* **Vergleichssessions:** aus den letzten 300 Sessions die 100 mit der ähnlichsten relativen IVB-Breite (Breite /
  Median der 20 Sessions davor). Schmale IVB laufen in Breiten gerechnet viel weiter als breite (Gegenseite 76 % statt
  53 %, 2 Breiten 58 % statt 28 %). Geprüft auf dem letzten Jahr: Quoten Brier 0,0797 statt 0,0813, Korridor
  Pinball 0,402 statt 0,413 bei unveränderter Trefferquote (Reiter Validierung).
* **Quoten in „Nächste Levels“:** aus diesen Vergleichssessions (Levels der Vergleichssessions: MMT, fortgeschrieben
  oder eigene Formel – für die Erreichbarkeit zählt der Abstand in Breiten). Standard wird jede Nacht
  automatisch die Quelle, die in der Selbstkontrolle besser trifft – „nur MMT“ frühestens ab 30 MMT-Sessions.
  Umschaltbar im Chart unter „Einstellungen“.
* **Grauer Korridor:** aus denselben Vergleichssessions; nachts aus den letzten 100 Nächten vor einem Tag derselben Art
  (Werktag bzw. Wochenende) in Prozent vom Preis (an die Schwankung der letzten 20 Nächte angepasst, wenn das in
  der Prüfung besser trifft).
* **✓ / ✗ an den Levels:** erste Berührung nach IVB-Ende; gehalten, wenn der Preis danach 0,5 IVB-Breiten vom Level
  zurückläuft, bevor er 0,5 Breiten jenseits war, sonst gebrochen. Ausgewertet gegen dieselbe Messung an Level
  ± 0,25 / 0,5 Breiten – an den MMT-Tagen unter „Statistik“, über die ganze Historie (eigene Formel) unter
  „Wahrscheinlichkeiten“. Bisher hält kein Level der eigenen Formel häufiger als die Stellen daneben; für die
  MMT-Levels entscheidet das erst eine größere Zahl eingetragener Tage.
* **„Was passiert jetzt?“:** ganze Historie (IVB exakt wie MMT), je Lage, Tiefe und Tageszeit.
* **Levels:** an MMT-Tagen die MMT-Werte; in den 3 Tagen danach die fortgeschriebenen MMT-Faktoren × eigene
  IVB-Breite (genauer als die eigene Formel, zählen nicht als MMT-Sessions); sonst die eigene Formel.

---

## MMT-Werte eintragen

Im Chart unten „MMT-Werte für … eintragen“ öffnen, Levels aus dem MMT-Indikator eintragen, „Speichern“.
Eine Seite genügt, MMT zeichnet PROT und EXT symmetrisch. Der nächtliche Lauf (`scripts/pull_mmt.py`)
übernimmt die Werte nach `reference/mmt_reference.yaml`.

Schreiben ist mit einer PIN geschützt: in Cloudflare unter *Workers & Pages → ivb → Settings → Variables and
Secrets* ein Secret `PIN` anlegen und mit „Deploy“ aktivieren (bei „Save version“: *Deployments → Version
History → … → Deploy version*). Secrets bleiben bei jedem Build erhalten.

---

## Definitionen

Alle Parameter stehen in **`config.yaml`**.

| Begriff | Definition |
|---|---|
| **Session** | 9:30–16:00 New York mit US-Sommerzeit, alle 7 Tage, 390 Minuten: im Winter 14:30–21:00 UTC, im Sommer (2. Sonntag im März bis 1. Sonntag im November) 13:30–20:00 UTC. Im MMT-Indikator muss „RTH Open/Close Hour (UTC)“ bei jeder Umstellung mitgestellt werden – die Seite erinnert daran. |
| **IVB** | High/Low der ersten 15 Minuten. Mitte = (High+Low)/2, Breite = High − Low. |
| **PROT UP / DN** | IVB-High + Faktor × Breite / IVB-Low − Faktor × Breite (`levels.prot_factor`). |
| **Extension** | Maximale Ausdehnung (Dochte) über IVB-High bzw. unter IVB-Low ab IVB-Ende bis Session-Ende, in IVB-Breiten. |
| **EXT AVG / STD-k** | Mittelwert *m* und Standardabweichung *s* der Extensions der letzten 11 abgeschlossenen Sessions (beide Seiten gemeinsam, ohne Nullen). EXT AVG UP = IVB-High + m × Breite, STD-k UP = EXT AVG UP + k × s × Breite, DN gespiegelt. |
| **Vortags-IVB (PD IVB)** | IVB High/Mid/Low der vorherigen Session. |
| **Akzeptanz** | 2 aufeinanderfolgende 15m-Closes jenseits PROT. |
| **Rücklauf** | 1m-Close zurück in der IVB. |

**Szenarien** (Priorität von oben): **E** beide PROT-Seiten · **A** keine Seite · **D** STD-2 erreicht ·
**B** Akzeptanz ohne Rücklauf · **F** Akzeptanz, danach Rücklauf · **C** PROT gestochen ohne Akzeptanz,
15m-Close zurück in der IVB · **G** sonst.

**Look-ahead-Schutz:** Levels einer Session nutzen nur abgeschlossene Sessions davor; Quoten, Korridor und
Selbstkontrolle nur Sessions vor dem betrachteten Tag (Test: `tests/test_sessions_levels.py`).

---

## Prüfungen

* **Abgleich Browser ↔ Python:** `node scripts/parity.mjs site 20` rechnet die letzten Sessions mit dem
  Rechenkern der Website nach und vergleicht Levels, Ereignis-Minuten, Szenario und Verlauf mit den
  Python-Werten. Läuft nach jedem Build; bei Abweichungen wird die Action rot.
* **Selbstkontrolle** (Reiter Validierung): Trefferquote des Korridors (Soll 50 / 80 %), Kalibrierung und
  Brier-Score der Quoten, eigene Levels gegen MMT, Quoten zur aktuellen Lage und Nacht-Vorschau (jeweils auf dem
  letzten Jahr geprüft, gegen eine pauschale Quote).
* **Nachbau des MMT-Algorithmus (Stand 21 Tage):** Gesucht wurde mit Quantilen über 1–20 Sessions,
  Fehlausbrüchen, Gegenbewegung, Close- statt Docht-Extensions (1m bis 1h) und Fenstern bis 24 h. Eine exakte
  Formel ist noch nicht gefunden (bester Treffer ≈ 0,04 Breiten bei PROT). Gesichert: MMT rechnet in
  IVB-Breiten, das EXT-Fenster umfasst etwa 11 Sessions.

---

## Projektstruktur

```
config.yaml              alle Parameter
ivb/
  config.py              Config laden, Parameter-Objekte
  data.py                Binance-Download, Parquet, Lücken/Duplikate
  sessions.py            Session-Schnitt, IVB, Extensions
  levels.py              PROT, EXT AVG/STD, PD IVB (ohne Look-ahead)
  scenarios.py           Minuten-Matrizen, Ereignisse, Szenarien
  stats.py, patterns.py  Statistik, Muster gegen Zufall
  probability.py         Ausbruch, Rückkehr, Reichweite, Wendepunkte (Wahrscheinlichkeiten), Quoten zur aktuellen Lage
  reaction.py            ✓ gehalten / ✗ gebrochen an jedem Level, Vergleich mit den Stellen daneben
  overnight.py           Nacht bis zur nächsten Session: Korridor, nächste IVB, Vortags-IVB
  validation.py          MMT-Werte laden, einsetzen, fortschreiben
  selfcheck.py           Selbstkontrolle von Korridor und Quoten
  style.py               Farben und Labels der Levels
scripts/
  update_data.py         Binance-Daten laden
  pull_mmt.py            MMT-Werte aus Cloudflare in die YAML übernehmen
  export_html.py         Website bauen (Python + HTML/JS)
  parity.mjs             Abgleich Browser ↔ Python
worker/index.js          Cloudflare Worker: Website + /api/mmt
reference/               MMT-Werte (YAML)
site/                    gebaute Website (von der Action erzeugt)
tests/                   pytest
```
