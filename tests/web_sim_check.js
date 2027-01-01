// The report in headless Chromium, served as pages.yml assembles the site from results/ (report.html as index.html,
// results/*.json and results/exports/* under data/): no page errors; the simulator's WebAssembly (run_cpu) and WebGPU
// (SwiftShader) fill the same histograms word for word, and its button fills the table; the tabs are the two games and
// About; both games have the same sections, each showing its play, record, trial and every pool's tables as the results have them.
// Exits 1 if a check fails.
//
//   node tests/web_sim_check.js
const http = require("http"), fs = require("fs"), path = require("path");
const { chromium } = require("playwright");

const RES = path.join(__dirname, "..", "results");
const TYPES = { ".html": "text/html", ".json": "application/json", ".wasm": "application/wasm", ".csv": "text/csv", ".txt": "text/plain" };
function served(url) {
  const u = decodeURIComponent(new URL(url, "http://site").pathname), m = /^\/data\/([\w.-]+)$/.exec(u);
  const places = u === "/" || u === "/index.html" ? [path.join(RES, "report.html")] : m ? [path.join(RES, m[1]), path.join(RES, "exports", m[1])] : [];
  return places.find((f) => fs.existsSync(f) && fs.statSync(f).isFile());
}
const server = http.createServer((req, res) => {
  const f = served(req.url);
  if (!f) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { "content-type": TYPES[path.extname(f)] || "application/octet-stream" });
  fs.createReadStream(f).pipe(res);
});

let failed = 0;
const check = (ok, what) => { if (!ok) { failed++; console.log("FAILED: " + what); } };

server.listen(0, "127.0.0.1", async () => {
  const b = await chromium.launch({ args: ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"] });
  try {
    const p = await b.newPage(), errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    await p.goto(`http://127.0.0.1:${server.address().port}/index.html?sim=webgpu#lotto`);
    const runs = await p.evaluate(async () => {
      const { k, device } = await window.lottoSim.load();
      const n = D.assimilation.real.next.lines.length, out = [];  // load() staged the wheel's lines and the model's weights
      for (const weighted of [0, 1]) {
        const seed = 12345 + weighted, paths = 2000;
        const pc = k.run_cpu(n, weighted, paths, seed, 30), cpu = Array.from(new Float32Array(k.memory.buffer, pc, 21));
        const hc = new Uint32Array(k.memory.buffer, k.hist_ptr(), k.hist_words()).slice();
        let gpu = null, differing = null;
        if (device) {
          await window.lottoSim.gpu(k.gpu_prepare(n, weighted, paths, seed));
          const pg = k.gpu_finish(30); gpu = Array.from(new Float32Array(k.memory.buffer, pg, 21));
          const hg = new Uint32Array(k.memory.buffer, k.hist_ptr(), k.hist_words());
          differing = 0; for (let i = 0; i < hc.length; i++) differing += hc[i] !== hg[i];
        }
        out.push({ weighted, cpu, gpu, differing, paths: hc.slice(0, 7).reduce((a, x) => a + x, 0) });
      }
      return out;
    });
    for (const r of runs) {
      const q = r.cpu;
      check(r.paths === 2000, `weighted ${r.weighted}: ${r.paths} paths in the histogram, not 2000`);
      check(0 <= q[0] && q[0] <= q[1] && q[1] <= q[2] && q[3] <= q[4] && q[4] <= q[5], `weighted ${r.weighted}: quantiles out of order ${q.slice(0, 6)}`);
      if (r.gpu) check(r.differing === 0 && r.gpu.every((x, i) => x === q[i]), `weighted ${r.weighted}: WebGPU differs from WebAssembly (${r.differing} words)`);
    }
    await p.click("#sim-run");
    await p.waitForFunction(() => !$("#sim-wrap").hidden || /Couldn't/.test($("#sim-status").textContent), null, { timeout: 120000 });
    const table = await p.$$eval("#sim-table tbody tr", (rows) => rows.length);
    check(table === 6, `the simulator's table has ${table} rows, not 6 (${await p.textContent("#sim-status")})`);

    check((await p.$$eval("#tabs a", (a) => a.map((x) => x.textContent))).join() === "UK Lotto,EuroMillions,About", "the tabs are not the two games and About");
    const games = {};
    for (const id of ["lotto", "euromillions"]) {  // both games in the same shape, each table as its results have it
      await p.click(`#tabs a[href="#${id}"]`);
      await p.locator(`main[data-tab="${id}"]`).waitFor({ state: "visible", timeout: 10000 }).catch(() => {});  // the tab switches on hashchange
      games[id] = await p.evaluate((id) => {
        const g = GAMES[id], root = document.querySelector(`main[data-tab="${id}"]`), q = (s) => root.querySelector(s), rows = (s) => root.querySelectorAll(s + " tbody tr").length;
        const nums = (s) => [...root.querySelectorAll(s)].map((b) => +b.textContent).join(), flat = (ls) => ls.flatMap((l) => [...l.numbers, ...(l.stars || [])]).join();
        const years = Object.values(g.years), total = (k) => years.reduce((s, y) => s + y[k], 0), out = {};
        out.alone = [...document.querySelectorAll("main")].filter((m) => m.offsetParent).length === 1 && q("h1").textContent.includes(g.name);
        out.play = nums(".nums .ball") === flat([g.next]) && nums(".lines .ball") === flat(g.next.lines);
        out.record = rows(".recent") === g.recent.length && rows(".years") === years.length + 1;
        out.totals = ["rounds", "caught", "hits4", "line3", "paid", "prizes", "cost"].every((k) => Math.abs(total(k) - g.wheel[k]) < 0.01);
        for (const [name, { results }] of Object.entries(g.pools)) {
          q(".pool").value = name; q(".pool").onchange(); const R = results.real, first = q(".cells").textContent, pick = q(".pick");
          let ok = rows(".forecasts") === Object.keys(R.models).length + 1 && rows(".rules") === Object.keys(R.conditional.rules).length && rows(".cells") > 0 && rows(".reverse") > 0 && rows(".planted") === results.validation.length;
          pick.value = [...pick.options].find((o) => o.value !== pick.value).value; pick.onchange(); ok &&= q(".cells").textContent !== first;
          pick.value = "pair together"; pick.onchange(); out[name] = ok && q(".cells thead").textContent.includes("Pairs × draws");
        }
        const T = g.trial;  // the next draw's two sets first, then three rows a round: drawn and both sets
        out.trial = rows(".trials") === 3 * T.rounds.length + 2 && nums(".trials tbody tr:nth-child(-n+2) .ball") === [...T.next.played, ...T.next.trial].join() && T.next.played.join() === (g.next.stars || g.next.numbers).join();
        if (D[id]?.crowd) {  // the play's text names the five numbers and two stars other players hold most
          const top = (c, k) => c.map((x, i) => [x, i + 1]).sort((a, b) => b[0] - a[0]).slice(0, k).map((x) => x[1]);
          out.crowd = root.querySelector('[data-x="lede"]').textContent.split("hold most")[1]?.match(/\d+/g).join() === [...top(D[id].crowd.numbers, 5), ...top(D[id].crowd.stars, 2)].join();
        }
        out.sections = [...root.querySelectorAll("h2, h3")].map((h) => h.textContent).join("|");
        return out;
      }, id);
      for (const [what, ok] of Object.entries(games[id])) check(ok, `${id}: ${what} is not as the results have it`);
    }
    check(games.lotto.sections === games.euromillions.sections, "the two games' tabs do not have the same sections");
    await p.click('#tabs a[href="#about"]'); await p.waitForTimeout(200);
    check(await p.evaluate(() => $('main[data-tab="about"]').offsetParent !== null && document.querySelectorAll("#about-rules tbody tr").length > 0 && $("#about-data").textContent.includes("EuroMillions")), "About is not complete");
    check(errors.length === 0, "page errors: " + errors.join("; "));
    console.log(JSON.stringify({ runs: runs.map((r) => ({ weighted: r.weighted, gpu: r.gpu !== null, differing: r.differing })), table, games }));
  } catch (e) {
    check(false, e.stack || String(e));
  } finally {
    await b.close(); server.close();
  }
  console.log(failed ? `${failed} failed` : "all passed");
  process.exit(failed ? 1 : 0);
});
