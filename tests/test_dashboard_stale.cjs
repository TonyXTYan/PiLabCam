const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");

const html = fs.readFileSync(path.join(__dirname, "../labcam/page.html"), "utf8");
function between(start, end) {
  const a = html.indexOf(start), b = html.indexOf(end, a);
  assert.ok(a >= 0 && b > a);
  return html.slice(a, b);
}
const elements = new Map();
function element(id) {
  if (!elements.has(id)) {
    elements.set(id, {hidden: false, textContent: "", innerHTML: "", className: "",
      classList: {toggle(name, value) { this[name] = value; }}});
  }
  return elements.get(id);
}
let ms = 1000;
let mode = "fresh";
const fresh = {
  now: 100, source: {connected:true, last_frame_age:0, last_analysis_age:0, stale:false},
  locks: {L:{state:"locked", confidence:0.9, signs:[], why:"all signs hold"}},
  instruments: {top:{label:"Top", kind:"trace", corners:[[0,0]], reading:{status:"ok", text:"line", values:{shape:"line"}, confidence:0.9, at:100}}},
  alignment: {ok:true, inliers:1, shift:[0,0],note:"",paused:""}, timings_ms:{}
};
const context = vm.createContext({
  document:{getElementById:element,activeElement:null}, performance:{now:()=>ms},
  AbortController, setTimeout, clearTimeout,
  fetch:async () => {
    if (mode === "failure") throw new Error("offline");
    if (mode === "http-error") return {ok:false};
    if (mode === "disconnected") return {ok:true,json:async()=>({
      ...fresh,
      source:{connected:false, stale:true, stale_reason:"camera disconnected", error:"synthetic timeout"},
      locks:{L:{...fresh.locks.L, state:"unknown", confidence:0, last_observed:{state:"locked",age:6}}},
      instruments:{}
    })};
    return {ok:true,json:async()=>fresh};
  }
});
vm.runInContext(
  between("const $ = id", "let editing =") +
  "\nlet lastState=null,lastStateAt=0,refreshing=false;\n" +
  between("// Present stale data", "let logSeq") +
  between("const sure10", "// History plots"),
  context
);
const refresh = () => vm.runInContext("refresh()", context);
(async () => {
  await refresh();
  assert.equal(element("stale-notice").hidden, true);
  assert.ok(element("locks").innerHTML.includes('class="lock locked"'));
  assert.ok(element("rows").innerHTML.includes('class="ok">ok'));
  for (const failure of ["failure", "http-error"]) {
    ms+=6000;
    mode=failure;
    await refresh();
    assert.equal(element("stale-notice").hidden, false);
    assert.equal(element("view").classList.stale, true);
    assert.equal(element("src").className, "off");
    assert.ok(element("locks").innerHTML.includes('class="lock unknown"'));
    assert.ok(!element("locks").innerHTML.includes('class="lock locked"'));
    assert.ok(element("locks").innerHTML.includes("last observed locked"));
    assert.ok(element("rows").innerHTML.includes('class="unknown">unknown'));
    assert.ok(element("rows").innerHTML.includes("Last observed"));
    assert.ok(element("rows").innerHTML.includes("shape=line"));
  }
  mode="disconnected";
  await refresh();
  assert.ok(element("src").textContent.includes("camera disconnected: synthetic timeout"));
  assert.equal(element("src").className, "off");
  mode="fresh";
  ms+=1000;
  await refresh();
  assert.equal(element("stale-notice").hidden, true);
  assert.equal(element("view").classList.stale, false);
  assert.ok(element("locks").innerHTML.includes('class="lock locked"'));
  assert.ok(element("rows").innerHTML.includes('class="ok">ok'));
  console.log("Dashboard stale/failure/recovery fixture passed.");
})().catch(error=>{ console.error(error); process.exitCode=1; });
