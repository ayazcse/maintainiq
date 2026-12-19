"""Built-in responsive MaintainIQ operations dashboard."""
from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MaintainIQ | Operations Intelligence</title>
<style>
:root{color-scheme:dark;--bg:#0b1110;--surface:#111b18;--surface2:#16231e;--line:#263831;--text:#edf4ef;--muted:#91a49a;--lime:#b9f36b;--red:#ff817c;--amber:#f5c66b;--blue:#82b7ff}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif}
a{color:inherit;text-decoration:none}.shell{max-width:1440px;margin:auto;padding:0 30px}.nav{height:76px;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;gap:20px;position:sticky;top:0;background:#0b1110ed;backdrop-filter:blur(14px);z-index:5;padding:0 max(30px,calc((100vw - 1380px)/2))}
.brand{display:flex;align-items:center;gap:12px;min-width:230px}.logo{height:40px;width:40px;border-radius:12px;background:var(--lime);color:#14200f;display:grid;place-items:center;font-size:22px;font-weight:900}.brand strong{font-size:18px;letter-spacing:-.5px}.brand small{display:block;color:var(--muted);font-size:11px}
.navlinks{display:flex;gap:25px;color:#aabbb1;font-size:12px}.navlinks a:hover{color:var(--lime)}.navright{display:flex;align-items:center;gap:12px}.status{border:1px solid var(--line);padding:7px 11px;border-radius:30px;color:var(--muted);font-size:11px}.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--amber);margin-right:7px}.button{border:1px solid var(--line);border-radius:9px;padding:9px 13px;font-size:12px;font-weight:650}.button.primary{background:var(--lime);color:#13200f;border-color:var(--lime)}
main{padding:34px 0 65px}.crumb{font-size:11px;color:var(--muted);margin-bottom:18px}.hero{display:flex;justify-content:space-between;align-items:flex-end;gap:25px;margin-bottom:25px}.eyebrow{font-size:10px;letter-spacing:1.7px;color:var(--lime);font-weight:800;text-transform:uppercase}.hero h1{font-size:clamp(30px,4vw,43px);line-height:1.08;letter-spacing:-1.8px;margin:9px 0 10px}.hero p{color:var(--muted);max-width:670px;margin:0}.hero-actions{display:flex;gap:9px;flex-wrap:wrap}
.section-head{display:flex;align-items:center;justify-content:space-between;margin:28px 0 12px}.section-head h2{font-size:15px;margin:0;letter-spacing:-.2px}.section-head span{font-size:11px;color:var(--muted)}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.card,.panel{background:linear-gradient(145deg,var(--surface2),var(--surface));border:1px solid var(--line);border-radius:13px}.card{padding:17px 18px;min-height:115px}.klabel{font-size:11px;color:var(--muted);display:flex;justify-content:space-between}.kvalue{font-size:29px;font-weight:750;letter-spacing:-1px;margin:12px 0 2px}.kmeta{font-size:10px;color:var(--muted)}.accent{color:var(--lime)}.danger{color:var(--red)}
.layout{display:grid;grid-template-columns:1.35fr .85fr;gap:13px}.panel{padding:18px}.panel h3{font-size:13px;margin:0 0 4px}.panel .desc{font-size:11px;color:var(--muted);margin-bottom:15px}.chart{height:190px;display:flex;align-items:end;gap:9px;padding:12px 5px 0;border-bottom:1px solid var(--line)}.barcol{height:100%;flex:1;display:flex;flex-direction:column;justify-content:end;align-items:center;gap:7px}.bar{width:min(28px,65%);border-radius:5px 5px 0 0;background:linear-gradient(180deg,var(--lime),#527b3b);min-height:4px}.barcol small{font-size:9px;color:var(--muted)}.legend{display:flex;gap:15px;margin-top:12px;color:var(--muted);font-size:10px}.legend i{display:inline-block;width:7px;height:7px;border-radius:2px;background:var(--lime);margin-right:5px}
.health-list{display:grid;gap:13px;margin-top:16px}.health-row{display:grid;grid-template-columns:75px 1fr 30px;align-items:center;gap:9px;font-size:11px}.health-row span:first-child{color:var(--muted)}.track{height:7px;background:#26352e;border-radius:10px;overflow:hidden}.fill{height:100%;border-radius:10px;background:var(--lime)}.health-row b{text-align:right;font-size:10px}
.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:11px}th{text-align:left;color:var(--muted);font-weight:600;padding:10px 9px;border-bottom:1px solid var(--line)}td{padding:12px 9px;border-bottom:1px solid #203029}tr:last-child td{border:0}.pill{font-size:9px;padding:3px 7px;border-radius:20px;background:#26382d;color:var(--lime)}.pill.critical{background:#472a29;color:#ffaaa4}.pill.medium{background:#423822;color:#f5d28d}
.two{display:grid;grid-template-columns:1fr 1fr;gap:13px}.exposure{display:grid;grid-template-columns:1fr 1fr;gap:10px}.exposure div{background:#0e1713;border:1px solid var(--line);border-radius:9px;padding:13px}.exposure small{display:block;color:var(--muted);font-size:10px}.exposure strong{display:block;font-size:19px;margin-top:5px}.callout{margin-top:14px;padding:12px;border:1px solid #3d4930;background:#1b2719;border-radius:9px;color:#c8d9c0;font-size:11px}
footer{border-top:1px solid var(--line);padding:22px 0 30px;color:var(--muted);font-size:10px;display:flex;justify-content:space-between;gap:20px}.footlinks{display:flex;gap:16px}
@media(max-width:900px){.navlinks{display:none}.layout,.two{grid-template-columns:1fr}.hero{align-items:flex-start;flex-direction:column}.kpis{grid-template-columns:repeat(2,1fr)}}
@media(max-width:520px){.shell{padding:0 15px}.nav{padding:0 15px;height:65px}.brand{min-width:0}.brand small{display:none}.navright .button{display:none}.kpis{gap:8px}.card{padding:13px;min-height:105px}.kvalue{font-size:24px}.panel{padding:14px}footer{flex-direction:column}}
</style></head>
<body>
<header class="nav"><a class="brand" href="/"><span class="logo">M</span><span><strong>MaintainIQ</strong><small>Industrial operations intelligence</small></span></a>
<nav class="navlinks"><a href="#overview">Overview</a><a href="#fleet">Fleet health</a><a href="#priorities">Maintenance</a><a href="#exposure">Cost insights</a></nav>
<div class="navright"><span class="status"><i class="dot" id="dot"></i><span id="status">Connecting</span></span><a class="button primary" href="/docs">API explorer ↗</a></div></header>
<main class="shell" id="overview"><div class="crumb">WORKSPACE / OPERATIONS / <span class="accent">EXECUTIVE OVERVIEW</span></div>
<section class="hero"><div><div class="eyebrow">Predictive maintenance command center</div><h1>Know what needs attention.<br><span class="accent">Before downtime happens.</span></h1><p>Monitor asset health, identify emerging failure risk and prioritize maintenance across your manufacturing fleet—all from one operational view.</p></div><div class="hero-actions"><a class="button primary" href="#priorities">View priority actions ↓</a><a class="button" href="https://github.com/ayazcse/maintainiq">View source ↗</a></div></section>
<div class="section-head"><h2>Fleet performance</h2><span id="updated">Loading live analytics…</span></div>
<section class="kpis"><div class="card"><div class="klabel">Monitored machines <span>◉</span></div><div class="kvalue" id="machines">—</div><div class="kmeta">Assets in demo fleet</div></div><div class="card"><div class="klabel">Average health score <span>⌁</span></div><div class="kvalue accent" id="health">—</div><div class="kmeta">Out of 100 health points</div></div><div class="card"><div class="klabel">High-risk assets <span>△</span></div><div class="kvalue danger" id="risk">—</div><div class="kmeta">Require maintenance review</div></div><div class="card"><div class="klabel">Recorded failures <span>↗</span></div><div class="kvalue" id="failures">—</div><div class="kmeta">Within the simulation period</div></div></section>
<div class="section-head" id="fleet"><h2>Asset health & operational signals</h2><span>MODEL-DRIVEN MONITORING</span></div>
<section class="layout"><div class="panel"><h3>Maintenance priority queue</h3><div class="desc">Assets ranked by composite intervention urgency</div><div class="table-wrap" id="risk-table">Loading recommendations…</div></div>
<div class="panel"><h3>Fleet health distribution</h3><div class="desc">Risk segmentation from model health bands</div><div class="health-list" id="health-dist"><div class="muted">Preparing fleet profile…</div></div><div class="callout">Use health scores with operating context and maintenance history—not as a standalone safety decision.</div></div></section>
<div class="section-head" id="priorities"><h2>Maintenance intelligence</h2><span>DECISION SUPPORT</span></div>
<section class="two"><div class="panel"><h3>Recommended interventions</h3><div class="desc">Highest urgency actions from the predictive maintenance engine</div><div id="actions" class="muted">Loading actions…</div></div>
<div class="panel" id="exposure"><h3>Operational cost exposure</h3><div class="desc">Illustrative financial indicators from the synthetic scenario</div><div class="exposure"><div><small>Downtime recorded</small><strong id="downtime">—</strong></div><div><small>Maintenance spend</small><strong id="cost">—</strong></div><div><small>Expected failure impact</small><strong id="impact">—</strong></div><div><small>Risk assets</small><strong id="risk2">—</strong></div></div><div class="callout">These are simulated model outputs, not measured client savings or financial forecasts.</div></div></section>
</main><footer class="shell"><span>© MaintainIQ · Predictive maintenance & industrial analytics</span><span class="footlinks"><a href="/docs">API documentation</a><a href="/health">System health</a><a href="https://github.com/ayazcse/maintainiq">GitHub</a></span></footer>
<script>
const fmt=n=>Number(n||0).toLocaleString('en-IN',{maximumFractionDigits:0});
const safe=s=>String(s??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function load(){
try{
const [h,k,r]=await Promise.all([fetch('/health').then(x=>x.json()),fetch('/kpis').then(x=>{if(!x.ok)throw Error('KPIs unavailable');return x.json()}),fetch('/machines/high-risk?limit=8').then(x=>{if(!x.ok)throw Error('Risk data unavailable');return x.json()})]);
document.getElementById('status').textContent=h.status==='ok'?'SYSTEM ONLINE':'SYSTEM DEGRADED';document.getElementById('dot').style.background=h.status==='ok'?'var(--lime)':'var(--amber)';
document.getElementById('updated').textContent='Live API data · refreshed '+new Date().toLocaleTimeString();
document.getElementById('machines').textContent=fmt(k.total_machines);document.getElementById('health').textContent=Number(k.avg_health_score||0).toFixed(1);document.getElementById('risk').textContent=fmt(k.machines_at_risk);document.getElementById('failures').textContent=fmt(k.total_failures_ytd);
document.getElementById('downtime').textContent=fmt(k.total_downtime_hours)+' hrs';document.getElementById('cost').textContent='₹'+fmt(k.total_maintenance_cost_inr);document.getElementById('impact').textContent='₹'+fmt(k.total_expected_financial_exposure_inr);document.getElementById('risk2').textContent=fmt(k.machines_at_risk);
const rows=Array.isArray(r)?r:(r.recommendations||r.data||[]);
const pill=x=>String(x||'').toUpperCase()==='CRITICAL'?'pill critical':String(x||'').toUpperCase()==='HIGH'?'pill medium':'pill';
document.getElementById('risk-table').innerHTML=rows.length?'<table><thead><tr><th>ASSET ID</th><th>PRIORITY</th><th>HEALTH</th><th>FAILURE RISK</th></tr></thead><tbody>'+rows.map(x=>'<tr><td><b>'+safe(x.machine_id)+'</b></td><td><span class="'+pill(x.priority)+'">'+safe(x.priority)+'</span></td><td>'+Number(x.health_score||0).toFixed(1)+'</td><td>'+((100*Number(x.failure_probability||0)).toFixed(1))+'%</td></tr>').join('')+'</tbody></table>':'No priority records available.';
document.getElementById('actions').innerHTML=rows.slice(0,5).map((x,i)=>'<div style="display:flex;justify-content:space-between;gap:12px;padding:10px 0;border-bottom:1px solid var(--line)"><span><b>'+safe(x.machine_id)+'</b><small style="display:block;color:var(--muted)">'+safe(x.action||'Review asset condition')+'</small></span><span class="'+pill(x.priority)+'">'+safe(x.priority)+'</span></div>').join('')||'No actions returned.';
const bands=[['Healthy',Math.max(0,k.total_machines-k.machines_at_risk), 'var(--lime)'],['At risk',k.machines_at_risk,'var(--red)']];
document.getElementById('health-dist').innerHTML=bands.map(b=>'<div class="health-row"><span>'+b[0]+'</span><div class="track"><div class="fill" style="width:'+(k.total_machines?Math.min(100,b[1]/k.total_machines*100):0)+'%;background:'+b[2]+'"></div></div><b>'+fmt(b[1])+'</b></div>').join('');
}catch(e){document.getElementById('status').textContent='DATA UNAVAILABLE';document.getElementById('dot').style.background='var(--red)';document.getElementById('updated').textContent='API is waking up or analytics are unavailable. Refresh shortly.';document.getElementById('risk-table').textContent='Unable to load live recommendations. Check system health or retry.';document.getElementById('actions').textContent='Waiting for analytics API.';}
}
load();setInterval(load,60000);
</script></body></html>"""

@router.get("/", response_class=HTMLResponse)
@router.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    return HTMLResponse(PAGE)
