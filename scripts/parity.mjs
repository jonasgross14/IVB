// Abgleich Browser ↔ Python: rechnet die letzten abgeschlossenen Sessions mit dem Live-Rechenkern der
// Website (Block //<parity> in site/index.html) nach und vergleicht Levels, Ereignis-Minuten, Szenario
// und Pfad mit den Werten, die Python für dieselben Tage exportiert hat.
//   node scripts/parity.mjs [site-Ordner] [Anzahl Tage]
// Exit-Code 1 bei Abweichungen.
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

const SITE = process.argv[2] || 'site';
const NDAYS = +(process.argv[3] || 15);
const html = fs.readFileSync(path.join(SITE, 'index.html'), 'utf8');

const a = html.indexOf('const META='), b = html.indexOf(',INLINE=', a);
if (a < 0 || b < 0) throw new Error('META nicht gefunden');
const META = JSON.parse(html.slice(a + 11, b));
const core = html.slice(html.indexOf('//<parity>'), html.indexOf('//</parity>'));
if (!core) throw new Error('Block //<parity> fehlt');

const LV = META.live;
const prelude = `
const LV=__LV,TL=['ivb_mid','prot_up','prot_dn','ext_avg_up','ext_avg_dn','std1_up','std1_dn','std2_up','std2_dn','std3_up','std3_dn','pd_ivb_high','pd_ivb_mid','pd_ivb_low'];
const LAD=['ext_avg','std1','std2','std3'];
const LK=['std3_up','std2_up','std1_up','ext_avg_up','prot_up','ivb_high','ivb_mid','ivb_low','prot_dn','ext_avg_dn','std1_dn','std2_dn','std3_dn','pd_ivb_high','pd_ivb_mid','pd_ivb_low'];
const ymd=ms=>new Date(ms).toISOString().slice(0,10);
function store(){return null}
let bars1={},REM={};`;
const ctx = vm.createContext({ __LV: LV, Math, Object, JSON, Date, NaN, isNaN, isFinite });
vm.runInContext(prelude + core + ';globalThis.__run=(bars,rem,mf,d,prev,ext)=>{bars1=bars;REM=rem;MF=mf;return sessionFrom(d,prev,ext)}', ctx);
const run = ctx.__run;
const sessOpen = vm.runInContext('sessOpen', ctx);

// Prüf-Konstanten im Block müssen zu den Konstanten der Seite passen
for (const name of ['TL', 'LAD', 'LK']) {
  const m = html.match(new RegExp(`(?:const |,)${name}=(\\[[^\\]]*\\])`));
  if (!m) throw new Error(name + ' nicht gefunden');
  const want = vm.runInContext(name, ctx);
  if (JSON.stringify(eval(m[1])) !== JSON.stringify(want)) throw new Error(name + ' im Prüfskript veraltet');
}

const months = {};
const monthOf = d => {
  for (const k of [d.slice(0, 7), d.slice(0, 4)]) {
    const f = path.join(SITE, 'data', k + '.json');
    if (!months[k] && fs.existsSync(f)) months[k] = JSON.parse(fs.readFileSync(f, 'utf8'));
    if (months[k] && months[k].days.includes(d)) return months[k];
  }
  return null;
};
const charts = META.charts;
const extDays = LV.ext.map(e => e[0]);
// nur Tage, vor denen genug EXT-Historie im Export steckt
const days = Object.keys(charts).sort()
  .filter(d => extDays.filter(x => x < d).length >= LV.lookback && fs.existsSync(path.join(SITE, 'c1', d + '.json')))
  .slice(-NDAYS);

let bad = 0, checked = 0;
const rows = [];
for (const day of days) {
  const ch = charts[day], m1 = JSON.parse(fs.readFileSync(path.join(SITE, 'c1', day + '.json'), 'utf8'));
  const d = Date.parse(day + 'T00:00:00Z'), o = sessOpen(d), bars = {};
  m1.forEach((x, m) => { if (x) bars[o + m * 6e4] = x });
  const ext = LV.ext.filter(e => e[0] < day);
  const lv = ch.lv, prev = lv.pd_ivb_high == null ? null : [lv.pd_ivb_high, lv.pd_ivb_low];
  const rem = {};
  const refh = LV.refh || {};
  if (refh[day]) rem[day] = refh[day];
  // MMT-Faktoren der Vortage so, wie der Browser sie für die Fortschreibung kennt
  const mf = {};
  for (const p of Object.keys(refh)) if (p < day && charts[p])
    mf[p] = vm.runInContext('mmtFactors', ctx)(refh[p], charts[p].lv.ivb_high, charts[p].lv.ivb_low);
  const s = run(bars, rem, mf, d, prev, ext);
  const md = monthOf(day), i = md ? md.days.indexOf(day) : -1;
  const diffs = [];
  if (s.src.split(' ')[0] !== ch.src.split(' ')[0]) diffs.push(`Quelle ${s.src} ≠ ${ch.src}`);
  const w = lv.ivb_high - lv.ivb_low;
  for (const k of Object.keys(lv)) {
    if (lv[k] == null || s.lv[k] == null) { if ((lv[k] == null) !== (s.lv[k] == null)) diffs.push(`${k} fehlt`); continue }
    if (Math.abs(s.lv[k] - lv[k]) > 0.15 + 2e-4 * w) diffs.push(`${k} ${s.lv[k].toFixed(1)} ≠ ${lv[k]}`);
  }
  if (s.scen !== ch.scen) diffs.push(`Szenario ${s.scen} ≠ ${ch.scen}`);
  if (i >= 0) {
    for (const k of Object.keys(md.T)) if ((s.T[k] ?? -1) !== md.T[k][i]) diffs.push(`Minute ${k} ${s.T[k]} ≠ ${md.T[k][i]}`);
    const dp = s.P.findIndex((x, j) => x !== md.P[i][j] && !(x != null && md.P[i][j] != null && Math.abs(x - md.P[i][j]) <= 1));
    if (dp >= 0) diffs.push(`Pfad ab 5-min-Schritt ${dp}: ${s.P[dp]} ≠ ${md.P[i][dp]}`);
    for (const k of Object.keys(md.R)) if (md.R[k][i] != null && Math.abs((s.R[k] ?? 1e9) - md.R[k][i]) > 1) diffs.push(`R ${k}`);
  } else diffs.push('Monatsdaten fehlen');
  // Reaktion an den Levels (✓/✗) wie ivb.reaction
  for (const k of new Set([...Object.keys(ch.rx || {}), ...Object.keys(s.rx || {})]))
    if (JSON.stringify((ch.rx || {})[k]) !== JSON.stringify((s.rx || {})[k])) diffs.push(`Reaktion ${k} ${JSON.stringify(s.rx[k])} ≠ ${JSON.stringify((ch.rx || {})[k])}`);
  checked++;
  if (diffs.length) bad++;
  rows.push(`${day}  ${ch.src.padEnd(28)} ${diffs.length ? '✗ ' + diffs.slice(0, 6).join(' · ') : '✓'}`);
}
console.log(rows.join('\n'));
console.log(`\n${checked} Sessions geprüft, ${bad} mit Abweichungen.`);
if (!checked) { console.log('Keine prüfbaren Sessions.'); process.exit(1) }
process.exit(bad ? 1 : 0);
