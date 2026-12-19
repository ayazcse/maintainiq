"""Built-in lightweight browser dashboard for the MaintainIQ API."""
from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()

PAGE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MaintainIQ | Industrial Intelligence</title>
<style>
:root{color-scheme:dark;--bg:#0b1110;--panel:#121c19;--line:#24352e;--text:#edf5ef;--muted:#92a69a;--accent:#b6ef69;--red:#ff827c;--amber:#f5c56c}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 80% -10%,#21372a 0,transparent 35%),var(--bg);color:var(--text);font:15px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif}
.wrap{max-width:1180px;margin:auto;padding:34px 22px 60px}.top{display:flex;align-items:center;justify-content:space-between;gap:16px;margin-bottom:28px}
.brand{display:flex;align-items:center;gap:13px}.logo{width:46px;height:46px;border-radius:14px;background:var(--accent);color:#14200f;display:grid;place-items:center;font-size:24px;font-weight:900}
h1{font-size:25px;letter-spacing:-.7px;margin:0}.sub{color:var(--muted);font-size:13px;margin-top:3px}.status{border:1px solid var(--line);padding:7px 12px;border-radius:999px;color:var(--muted);font-size:12px}
.status b{color:var(--accent)}.hero{margin:26px 0 24px}.eyebrow{color:var(--accent);text-transform:uppercase;letter-spacing:1.5px;font-size:11px;font-weight:800}
.hero h2{font-size:clamp(28px,5vw,42px);line-height:1.06;letter-spacing:-1.6px;margin:8px 0 10px;max-width:760px}.hero p{color:var(--muted);max-width:700px;margin:0}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:13px;margin:24px 0}.card,.panel{background:linear-gradient(145deg,#15211c,#101815);border:1px solid var(--line);border-radius:16px;padding:18px}
.card label{display:block;color:var(--muted);font-size:12px}.metric{font-size:29px;font-weight:750;letter-spacing:-1px;margin-top:10px}.unit{font-size:12px;color:var(--muted);font-weight:500}
.cols{display:grid;grid-template-columns:1.2fr .8fr;gap:13px}.panel h3{font-size:15px;margin:0 0 14px}.muted{color:var(--muted)}table{width:100%;border-collapse:collapse;font-size:13px}th{text-align:left;color:var(--muted);font-weight:600;padding:9px 7px;border-bottom:1px solid var(--line)}td{padding:11px 7px;border-bottom:1px solid #1d2b25}tr:last-child td{border:0}.pill{display:inline-block;padding:3px 8px;border-radius:50px;background:#26372c;color:var(--accent);font-size:11px}.barrow{display:flex;align-items:center;gap:10px;margin:13px 0;font-size:12px}.barrow span:first-child{width:70px;color:var(--muted)}.track{height:9px;flex:1;background:#26332d;border-radius:99px;overflow:hidden}.fill{height:100%;background:var(--accent);border-radius:99px}.barrow strong{width:26px;text-align:right}
.actions{display:flex;gap:10px;flex-wrap:wrap;margin-top:22px}.link{border:1px solid var(--line);color:var(--text);text-decoration:none;padding:9px 13px;border-radius:10px;font-size:13px}.link.primary{background:var(--accent);color:#14200f;border-color:var(--accent);font-weight:750}
footer{margin-top:28px;color:var(--muted);font-size:12px}
@media(max-width:800px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.cols{grid-template-columns:1fr}}@media(max-width:460px){.top{align-items:flex-start}.grid{gap:9px}.card{padding:13px}.metric{font-size:24px}}
</style></head>
<body><main class="wrap">
<header class="top"><div class="brand"><div class="logo">M</div><div><h1>MaintainIQ</h1><div class="sub">Predictive Maintenance · Industrial Operations Intelligence</div></div></div><div class="status" id="status">System <b>checking…</b></div></header>
<section class="hero"><div class="eyebrow">Operations command center</div><h2>See machine risk before it becomes downtime.</h2><p>Live analytics from a reproducible synthetic manufacturing fleet. Monitor machine health, failure risk, maintenance priorities and illustrative cost exposure.</p><div class="actions"><a class="link primary" href="/docs">Explore API endpoints ↗</a><a class="link" href="/health">System health JSON ↗</a><a class="link" href="https://github.com/ayazcse/maintainiq">Source code ↗</a></div></section>
<section class="grid">
<div class="card"><label>Fleet machines</label><div class="metric" id="machines">—</div></div>
<div class="card"><label>Average health score</label><div class="metric" id="health">— <span class="unit">/ 100</span></div></div>
<div class="card"><label>High-risk machines</label><div class="metric" id="risk">—</div></div>
<div class="card"><label>Failures in simulation</label><div class="metric" id="failures">—</div></div>
</section>
<section class="cols">
<div class="panel"><h3>Highest-priority maintenance actions</h3><div id="risk-table" class="muted">Loading maintenance recommendations…</div></div>
<div class="panel"><h3>Operational exposure</h3><div class="barrow"><span>Downtime</span><div class="track"><div id="downtime-bar" class="fill" style="width:0%"></div></div><strong id="downtime">—</strong></div><div class="barrow"><span>Maintenance</span><div class="track"><div id="cost-bar" class="fill" style="width:0%"></div></div><strong id="cost">—</strong></div><p class="muted" style="font-size:12px;margin-top:18px">Financial exposure and costs are illustrative model outputs, not measured client savings.</p><div id="exposure" class="metric">—</div><div class="unit">Expected failure impact · INR</div></div>
</section><footer>MaintainIQ · Built with Python, FastAPI, pandas, XGBoost and explainable ML. Data is synthetic; deployment uses a reduced free-tier demo profile.</footer>
</main>
<script>
const fmt=n=>Number(n||0).toLocaleString('en-IN',{maximumFractionDigits:0});
async function load(){try{
 const [h,k,r]=await Promise.all([fetch('/health').then(x=>x.json()),fetch('/kpis').then(x=>{if(!x.ok)throw Error('KPI data unavailable');return x.json()}),fetch('/machines/high-risk?limit=8').then(x=>{if(!x.ok)throw Error('Risk list unavailable');return x.json()})]);
 document.getElementById('status').innerHTML='System <b>'+((h.status||'unknown').toUpperCase())+'</b>';
 document.getElementById('machines').textContent=fmt(k.total_machines);
 document.getElementById('health').innerHTML=Number(k.avg_health_score||0).toFixed(1)+' <span class="unit">/ 100</span>';
 document.getElementById('risk').textContent=fmt(k.machines_at_risk);
 document.getElementById('failures').textContent=fmt(k.total_failures_ytd);
 document.getElementById('downtime').textContent=fmt(k.total_downtime_hours)+'h';
 document.getElementById('cost').textContent='₹'+fmt(k.total_maintenance_cost_inr);
 document.getElementById('exposure').textContent='₹'+fmt(k.total_expected_financial_exposure_inr);
 const mx=Math.max(1,k.total_downtime_hours,k.total_maintenance_cost_inr/1000);
 document.getElementById('downtime-bar').style.width=Math.min(100,k.total_downtime_hours/mx*100)+'%';
 document.getElementById('cost-bar').style.width=Math.min(100,(k.total_maintenance_cost_inr/1000)/mx*100)+'%';
 const rows=Array.isArray(r)?r:(r.recommendations||r.data||[]);
 document.getElementById('risk-table').innerHTML=rows.length?'<table><thead><tr><th>Machine</th><th>Priority</th><th>Health</th><th>Failure risk</th></tr></thead><tbody>'+rows.map(x=>'<tr><td>'+String(x.machine_id||'—')+'</td><td><span class="pill">'+String(x.priority||'—')+'</span></td><td>'+Number(x.health_score||0).toFixed(1)+'</td><td>'+((100*Number(x.failure_probability||0)).toFixed(1))+'%</td></tr>').join('')+'</tbody></table>':'No recommendations returned.';
 }catch(e){document.getElementById('status').innerHTML='System <b>starting</b>';document.getElementById('risk-table').textContent='Analytics are preparing or the free instance is waking up. Refresh this page in a moment.';}}
load();
</script></body></html>
"""

@router.get("/", response_class=HTMLResponse)
@router.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    return HTMLResponse(PAGE)
