// Cloudflare Worker: liefert die Website (site/) aus und speichert MMT-Werte dauerhaft im KV-Speicher.
//   GET    /api/mmt            -> alle gespeicherten Tage {"2026-12-05": {...}, ...}
//   PUT    /api/mmt            -> {"day": "2026-12-05", "values": {...}}  (Header X-Pin = Secret PIN)
//   DELETE /api/mmt?day=...    -> Tag löschen (Header X-Pin)
const KEYS = ["ivb_high", "ivb_mid", "ivb_low", "prot_up", "prot_dn", "ext_avg_up", "ext_avg_dn",
  "std1_up", "std1_dn", "std2_up", "std2_dn", "std3_up", "std3_dn", "pd_ivb_high", "pd_ivb_mid", "pd_ivb_low"];
const DAY = /^\d{4}-\d{2}-\d{2}$/;
const json = (x, status = 200) => new Response(JSON.stringify(x), {
  status, headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" } });

async function api(req, env, url) {
  if (!env.MMT) return json({ error: "Speicher (KV) ist nicht eingerichtet" }, 503);
  if (req.method === "GET") {
    const out = {};
    let cursor;
    do {
      const page = await env.MMT.list({ prefix: "d:", cursor });
      for (const k of page.keys) {
        const v = await env.MMT.get(k.name, "json");
        if (v) out[k.name.slice(2)] = v;
      }
      cursor = page.list_complete ? undefined : page.cursor;
    } while (cursor);
    return json(out);
  }
  if (!env.PIN) return json({ error: "PIN ist in Cloudflare noch nicht hinterlegt" }, 503);
  if ((req.headers.get("x-pin") || "") !== env.PIN) return json({ error: "PIN falsch" }, 401);
  if (req.method === "PUT" || req.method === "POST") {
    let body;
    try { body = await req.json(); } catch { return json({ error: "ungültiges JSON" }, 400); }
    const day = String(body.day || "");
    if (!DAY.test(day)) return json({ error: "Tag fehlt oder ungültig" }, 400);
    const vals = {};
    for (const k of KEYS) {
      const x = body.values?.[k];
      if (x === undefined || x === null || x === "") continue;
      const n = Number(x);
      if (!Number.isFinite(n) || n <= 0) return json({ error: `ungültiger Wert für ${k}` }, 400);
      vals[k] = n;
    }
    if (!Object.keys(vals).length) return json({ error: "keine Werte" }, 400);
    await env.MMT.put("d:" + day, JSON.stringify(vals));
    return json({ ok: true, day, values: vals });
  }
  if (req.method === "DELETE") {
    const day = url.searchParams.get("day") || "";
    if (!DAY.test(day)) return json({ error: "Tag fehlt oder ungültig" }, 400);
    await env.MMT.delete("d:" + day);
    return json({ ok: true, day });
  }
  return json({ error: "Methode nicht erlaubt" }, 405);
}

export default {
  async fetch(req, env) {
    const url = new URL(req.url);
    if (url.pathname === "/api/mmt") return api(req, env, url);
    return env.ASSETS.fetch(req);
  },
};
