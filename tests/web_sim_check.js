// The report in headless Chromium, served as pages.yml assembles the site from results/ (report.html as index.html,
// results/*.json and results/exports/* under data/): no page errors; the simulator's WebAssembly (run_cpu) and WebGPU
// (SwiftShader) fill the same histograms word for word, and its button fills the table; the Conditional tab shows
// every rule, a rule's cells when one is picked (a rule of ties too), and the families; the EuroMillions tab shows its
// play, its last six months and years as the results have them, and both pools. Exits 1 if a check fails.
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
    await p.goto(`http://127.0.0.1:${server.address().port}/index.html?sim=webgpu#next`);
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

    await p.click('#tabs a[href="#conditional"]');
    await p.locator("#cond-section").waitFor({ state: "visible", timeout: 10000 }).catch(() => {});  // the tab switches on hashchange
    const C = await p.evaluate(() => {
      const rows = (s) => document.querySelectorAll(s + " tbody tr").length, pick = $("#cond-pick"), first = $("#cond-cells tbody").textContent;
      pick.value = [...pick.options].find((o) => o.value !== pick.value).value; pick.dispatchEvent(new Event("change"));
      return { visible: $("#cond-section").offsetParent !== null, rules: rows("#cond-rules"), expected: Object.keys(D.assimilation.real.conditional.rules).length,
               cells: rows("#cond-cells"), changed: $("#cond-cells tbody").textContent !== first, families: rows("#cond-family"),
               model: $("#cond-model").textContent.length,
               tie: (pick.value = "triplet together", pick.dispatchEvent(new Event("change")), [rows("#cond-cells"), $("#cond-cells thead").textContent]) };
    });
    check(C.visible, "the Conditional tab does not show");
    check(C.rules === C.expected, `${C.rules} rules in the table, not ${C.expected}`);
    check(C.cells > 0 && C.changed, "picking a rule does not show its cells");
    check(C.tie[0] > 0 && C.tie[1].includes("Triplets × rounds"), "picking a rule of ties does not show its cells");
    check(C.families === 2, `${C.families} families, not 2`);
    check(C.model > 0, "no text on the conditional part in the model");

    await p.click('#tabs a[href="#euromillions"]');
    await p.locator("#em-play").waitFor({ state: "visible", timeout: 10000 }).catch(() => {});
    const E = await p.evaluate(() => {
      const rows = (s) => document.querySelectorAll(s + " tbody tr").length, D2 = D.euromillions, pool = $("#em-pool");
      const nums = (s) => [...document.querySelectorAll(s)].map((b) => +b.textContent), flat = (ls) => ls.flatMap((l) => [...l.numbers, ...l.stars]);
      const same = (a, b) => a.join() === b.join(), pools = {};
      for (const name of ["main", "lucky_stars"]) {
        pool.value = name; pool.dispatchEvent(new Event("change")); const R = D2[name].real;
        pools[name] = rows("#em-forecasts") === Object.keys(R.models).length + 1 && rows("#em-rules") === Object.keys(R.conditional.rules).length && rows("#em-cells") > 0 && rows("#em-reverse") > 0 && rows("#em-planted") === D2[name].validation.length;
      }
      return { visible: $("#em-play").offsetParent !== null, hidden: $("#wheel").offsetParent === null, title: [...document.querySelectorAll("h1")].filter((h) => h.offsetParent).map((h) => h.textContent),
               play: same(nums("#em-nums .ball"), flat([D2.next])) && same(nums("#em-lines .ball"), flat(D2.next.lines)),
               months: rows("#em-recent") === D2.recent.rounds.length, years: rows("#em-years") === Object.keys(D2.years).length + 1, pools };
    });
    check(E.visible && E.hidden && E.title.length === 1 && E.title[0].includes("EuroMillions"), "the EuroMillions tab does not show on its own");
    check(E.play, "the EuroMillions play is not the results'");
    check(E.months && E.years, "the EuroMillions record is not the results'");
    check(E.pools.main && E.pools.lucky_stars, "a EuroMillions pool's tables are not complete");
    check(errors.length === 0, "page errors: " + errors.join("; "));
    console.log(JSON.stringify({ runs: runs.map((r) => ({ weighted: r.weighted, gpu: r.gpu !== null, differing: r.differing })), table, conditional: C, euromillions: E }));
  } catch (e) {
    check(false, e.stack || String(e));
  } finally {
    await b.close(); server.close();
  }
  console.log(failed ? `${failed} failed` : "all passed");
  process.exit(failed ? 1 : 0);
});
