const API_URL = "https://crowdsafe-api.onrender.com/api/live-state";
const HISTORY_LIMIT = 90;
let cachedData = null;
let chartState = { crowd: [], risk: [] };

const qs = (id) => document.getElementById(id);
const fmt = (v, d=2) => v === null || v === undefined ? "—" : typeof v === "number" ? v.toFixed(d) : String(v);
const riskKey = (r) => String(r || "").toLowerCase();
const riskChip = (el, risk) => { if (!el) return; const k = riskKey(risk); el.className = `risk-chip ${["low","medium","high","critical"].includes(k)?k:"neutral"}`; el.textContent = el.id === "overallRisk" ? `RISK ${String(risk||"—").toUpperCase()}` : String(risk||"—").toUpperCase(); };
const riskBorder = (risk) => ({low:"#16a34a",medium:"#d97706",high:"#dc2626",critical:"#991b1b"}[riskKey(risk)] || "#d1d5db");

function setConnection(ok, age){
  if(qs("systemDot")) qs("systemDot").className = `dot ${ok?"online":"offline"}`;
  if(qs("systemStatus")) qs("systemStatus").textContent = ok ? "ONLINE" : "OFFLINE";
  if(qs("lastUpdate")) qs("lastUpdate").textContent = ok ? `Updated ${age ?? "now"}` : "Backend connection lost";
}

function worstZone(data){
  const z = data?.zones || {};
  const rank = {LOW:1,MEDIUM:2,HIGH:3,CRITICAL:4};
  return Object.entries(z).sort((a,b)=>(rank[String(b[1]?.risk||"").toUpperCase()]||0)-(rank[String(a[1]?.risk||"").toUpperCase()]||0))[0] || null;
}

function updateZone(letter, z){
  if(!z) return;
  const risk = String(z.risk || "").toUpperCase();
  const card = qs(`zone${letter}`); const chip = qs(`zoneRisk${letter}`);
  if(card){ card.style.borderTopColor = riskBorder(risk); }
  if(chip) riskChip(chip, risk);
  if(qs(`zonePeople${letter}`)) qs(`zonePeople${letter}`).textContent = z.people_count ?? z.cctv_people ?? "—";
  if(qs(`zoneDensity${letter}`)) qs(`zoneDensity${letter}`).textContent = fmt(z.density);
  if(qs(`zoneTrend${letter}`)) qs(`zoneTrend${letter}`).textContent = z.trend || "—";
  if(qs(`riskAnalysis${letter}`)){ riskChip(qs(`riskAnalysis${letter}`), risk); }
}

function updateInterventions(items, targetId){
  const el = qs(targetId); if(!el) return;
  if(!Array.isArray(items) || !items.length){ el.innerHTML = `<span class="muted">No active recommendations.</span>`; return; }
  el.innerHTML = items.map((x,i)=>{const p=String(x?.priority||"MEDIUM").toLowerCase(); return `<div class="recommendation"><strong>${i+1}. ${x?.action || "Monitor situation"}</strong><div class="muted" style="margin-top:4px">Priority: ${String(x?.priority||"MEDIUM").toUpperCase()}</div></div>`}).join("");
}

function drawSimpleChart(canvas, crowd, risk){
  if(!canvas) return;
  const ctx = canvas.getContext("2d"); const dpr = window.devicePixelRatio||1; const w=canvas.clientWidth||600; const h=canvas.clientHeight||280;
  canvas.width=w*dpr; canvas.height=h*dpr; ctx.setTransform(dpr,0,0,dpr,0,0); ctx.clearRect(0,0,w,h);
  ctx.strokeStyle="#eef0f2"; ctx.lineWidth=1; for(let i=1;i<5;i++){const y=i*h/5;ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(w,y);ctx.stroke();}
  const draw=(vals,color,scaleMax)=>{ if(vals.length<2) return; ctx.strokeStyle=color;ctx.lineWidth=2.5;ctx.beginPath(); vals.forEach((v,i)=>{const x=i*(w-20)/Math.max(1,vals.length-1)+10;const y=h-10-(Math.max(0,Math.min(scaleMax,Number(v)||0))/scaleMax)*(h-20); i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke(); };
  const max=Math.max(10,...crowd.map(Number)); draw(crowd,"#4f46e5",max); draw(risk,"#dc2626",4);
}

function updateLive(data){
  cachedData=data; const risk=String(data?.overall?.risk||"—").toUpperCase();
  if(qs("overallRisk")) riskChip(qs("overallRisk"), risk);
  if(qs("bigRisk")){ qs("bigRisk").textContent=risk; qs("bigRisk").className=`big-risk ${riskKey(risk)==="low"?"":riskKey(risk)}`; }
  if(qs("overallPeople")) qs("overallPeople").textContent=data?.overall?.total_people ?? "—";
  if(qs("overallSpeed")) qs("overallSpeed").textContent=fmt(data?.overall?.average_speed);
  if(qs("overallTrend")) qs("overallTrend").textContent=`Trend ${data?.overall?.trend||"—"}`;
  const wz=worstZone(data); if(qs("worstZone")) qs("worstZone").textContent=wz?String(wz[0]).replace("_"," ").toUpperCase():"—";
  ["A","B","C"].forEach(l=>updateZone(l,data?.zones?.[`zone_${l.toLowerCase()}`]));
  const a=data?.alert||{}; const active=Boolean(a.active); if(qs("alertBadge")) riskChip(qs("alertBadge"),active?(a.level||"HIGH"):"NORMAL"); if(qs("alertText")) qs("alertText").textContent=active?(a.message||"Unusual crowd condition detected"):"No active incident. Monitoring continues."; if(qs("alertMeta")) qs("alertMeta").textContent=active?`${String(a.level||"HIGH").toUpperCase()} • ${a.zone||"Unknown zone"}${a.remaining_seconds!=null?` • ${Number(a.remaining_seconds).toFixed(1)}s`:""}`:"Monitoring normally."; if(qs("alertShort")) qs("alertShort").textContent=active?String(a.level||"HIGH").toUpperCase():"None";
  const all=Array.isArray(a.interventions)&&a.interventions.length?a.interventions:data?.interventions; updateInterventions(all,"liveRecommendations"); updateInterventions(all,"responseActions");
  if(qs("warningLevel")){ riskChip(qs("warningLevel"), data?.prediction?.warning_level||"—"); } if(qs("predictionTrend")) qs("predictionTrend").textContent=data?.prediction?.trend||"—"; if(qs("predictionText")) qs("predictionText").textContent=data?.prediction?.prediction||"—"; if(qs("timeToCritical")) qs("timeToCritical").textContent=data?.prediction?.time_to_critical_minutes==null?"—":`${Number(data.prediction.time_to_critical_minutes).toFixed(1)} min`;
  const wzData=wz?.[1]; if(wzData){ if(qs("analysisZoneRisk")) riskChip(qs("analysisZoneRisk"),wzData.risk); if(qs("analysisDensity"))qs("analysisDensity").textContent=fmt(wzData.density); if(qs("analysisSpeed"))qs("analysisSpeed").textContent=fmt(wzData.average_speed); if(qs("analysisSpeedChange"))qs("analysisSpeedChange").textContent=wzData.speed_change==null?"—":`${fmt(wzData.speed_change)}%`; if(qs("analysisFlow"))qs("analysisFlow").textContent=wzData.flow?.flow_intensity||"—"; if(qs("analysisOpposing"))qs("analysisOpposing").textContent=wzData.flow?.opposing_flow?"DETECTED":"NO"; if(qs("analysisBottleneck"))qs("analysisBottleneck").textContent=wzData.flow?.bottleneck?"DETECTED":"NO"; if(qs("reasons"))qs("reasons").innerHTML=Array.isArray(wzData.reasons)&&wzData.reasons.length?wzData.reasons.map(r=>`<div class="reason">${r}</div>`).join(""):"<p class=\"muted\">No specific risk reasons reported.</p>"; }
  const f=data?.fusion||{}; if(qs("fusionCCTV"))qs("fusionCCTV").textContent=fmt(f.cctv);if(qs("fusionCellular"))qs("fusionCellular").textContent=fmt(f.cellular);if(qs("fusionWifi"))qs("fusionWifi").textContent=fmt(f.wifi_ble);if(qs("fusionFused"))qs("fusionFused").textContent=fmt(f.fused_people);if(qs("fusionConfidence"))qs("fusionConfidence").textContent=f.confidence==null?"—":`${f.confidence}%`;
  const hist=data?.analytics||{}; chartState.crowd=Array.isArray(hist.crowd_history)?hist.crowd_history.slice(-HISTORY_LIMIT):[]; chartState.risk=Array.isArray(hist.risk_history)?hist.risk_history.slice(-HISTORY_LIMIT):[]; if(qs("trendCanvas"))drawSimpleChart(qs("trendCanvas"),chartState.crowd,chartState.risk); if(qs("chartCount"))qs("chartCount").textContent=`${chartState.crowd.length} points`;
  if(qs("analysisAlert"))qs("analysisAlert").textContent=active?(a.message||"Unusual crowd condition detected"):"No active alert"; if(qs("analysisAlertMeta"))qs("analysisAlertMeta").textContent=active?`${String(a.level||"HIGH").toUpperCase()} • ${a.zone||"Unknown zone"}`:"Monitoring normally."; if(qs("responseAlert"))qs("responseAlert").textContent=active?(a.message||"Unusual crowd condition detected"):"No active alert"; if(qs("responseAlertMeta"))qs("responseAlertMeta").textContent=active?`${String(a.level||"HIGH").toUpperCase()} • ${a.zone||"Unknown zone"}`:"Monitoring normally."; if(qs("responseBadge"))riskChip(qs("responseBadge"),active?(a.level||"HIGH"):"NORMAL");
}

async function poll(){try{const r=await fetch(API_URL,{cache:"no-store"});if(!r.ok)throw new Error(`HTTP ${r.status}`);const data=await r.json();updateLive(data);setConnection(true,data?.system?.last_update||data?.timestamp||"live");}catch(e){console.error("CrowdSafe API",e);setConnection(false);}}

document.addEventListener("DOMContentLoaded",()=>{poll();setInterval(poll,2000);window.addEventListener("resize",()=>{if(qs("trendCanvas"))drawSimpleChart(qs("trendCanvas"),chartState.crowd,chartState.risk);});});
