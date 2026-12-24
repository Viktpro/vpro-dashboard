from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response
import uvicorn
from sklearn.ensemble import IsolationForest
import numpy as np
from datetime import datetime
import threading
import os
import csv
import io

app = FastAPI(title="V-PRO")

telemetry_data = {
    "x": 0.0, "y": 0.0, "z": 9.8, "sound": 0, "temp": 0,
    "vibr_mag": 0.0, "ai_status": "ОЖИДАНИЕ ПРИБОРА...",
    "is_anomaly": False, "logs": [], "last_update": None,
    "anomaly_streak": 0, "normal_streak": 0,
    "baseline_vec": [0.0, 0.0, 9.8],
    "baseline_sound": 0,
    "event_count": 0
}
calibration_buffer = []
clf = None
is_calibrated = False
lock = threading.Lock()

ANOMALY_TRIGGER = 3
NORMAL_HOLD = 8
VIBR_DEVIATION_LIMIT = 1.1
SOUND_LIMIT = 140
CALIBRATION_SAMPLES = 10

@app.post("/api/recalibrate")
async def recalibrate():
    global calibration_buffer, clf, is_calibrated
    with lock:
        calibration_buffer.clear()
        clf = None
        is_calibrated = False
        telemetry_data.update({
            "ai_status": "ОЖИДАНИЕ КАЛИБРОВКИ",
            "is_anomaly": False,
            "anomaly_streak": 0,
            "normal_streak": 0,
            "logs": [],
            "baseline_vec": [0.0, 0.0, 9.8],
            "baseline_sound": 0,
            "event_count": 0
        })
    return {"status": "recalibrating"}

@app.post("/api/demo")
async def demo_alarm():
    with lock:
        telemetry_data["is_anomaly"] = True
        telemetry_data["ai_status"] = "ДЕМО: ОТКЛОНЕНИЕ"
        now_str = datetime.now().strftime("%H:%M:%S")
        telemetry_data["logs"].insert(0, {
            "time": now_str,
            "message": "Демонстрационная тревога",
            "vibration": telemetry_data.get("vibr_mag", 0),
            "sound": telemetry_data.get("sound", 0),
            "temp": telemetry_data.get("temp", 0)
        })
        telemetry_data["logs"] = telemetry_data["logs"][:40]
        telemetry_data["event_count"] = telemetry_data.get("event_count", 0) + 1
    return {"status": "demo"}

@app.post("/api/data")
async def receive_data(request: Request):
    global telemetry_data, calibration_buffer, clf, is_calibrated
    payload = await request.json()
    x = float(payload.get("x", 0))
    y = float(payload.get("y", 0))
    z = float(payload.get("z", 0))
    sound = int(payload.get("sound", 0))
    temp = int(payload.get("temp", 0))
    sample = [x, y, z, sound, temp]

    with lock:
        if not is_calibrated:
            calibration_buffer.append(sample)
            n = len(calibration_buffer)
            status_text = f"КАЛИБРОВКА ({n}/{CALIBRATION_SAMPLES})"
            if n >= CALIBRATION_SAMPLES:
                X = np.array(calibration_buffer)
                clf = IsolationForest(contamination=0.03, random_state=42, n_estimators=60)
                clf.fit(X)
                base = np.mean(calibration_buffer, axis=0)
                telemetry_data["baseline_vec"] = base[:3].tolist()
                telemetry_data["baseline_sound"] = float(base[3])
                is_calibrated = True
                status_text = "СИСТЕМА В НОРМЕ"
                telemetry_data["anomaly_streak"] = 0
                telemetry_data["normal_streak"] = 0
        else:
            base_vec = np.array(telemetry_data["baseline_vec"])
            current_vec = np.array([x, y, z])
            vibr_deviation = float(np.linalg.norm(current_vec - base_vec))
            sound_diff = abs(sound - telemetry_data["baseline_sound"])

            is_point_anomaly = (
                vibr_deviation > VIBR_DEVIATION_LIMIT or
                sound_diff > SOUND_LIMIT
            )

            if is_point_anomaly:
                telemetry_data["anomaly_streak"] += 1
                telemetry_data["normal_streak"] = 0
            else:
                telemetry_data["anomaly_streak"] = 0
                telemetry_data["normal_streak"] += 1

            was = telemetry_data["is_anomaly"]
            if not was and telemetry_data["anomaly_streak"] >= ANOMALY_TRIGGER:
                telemetry_data["is_anomaly"] = True
                telemetry_data["event_count"] = telemetry_data.get("event_count", 0) + 1

            if was and telemetry_data["normal_streak"] >= NORMAL_HOLD:
                telemetry_data["is_anomaly"] = False

            is_anom = telemetry_data["is_anomaly"]
            status_text = "ОБНАРУЖЕНО ОТКЛОНЕНИЕ" if is_anom else "СИСТЕМА В НОРМЕ"

            if is_anom:
                now_str = datetime.now().strftime("%H:%M:%S")
                if not telemetry_data["logs"] or telemetry_data["logs"][0]["time"] != now_str:
                    reasons = []
                    if vibr_deviation > VIBR_DEVIATION_LIMIT:
                        reasons.append("вибрация")
                    if sound_diff > SOUND_LIMIT:
                        reasons.append("шум")
                    msg = "Отклонение: " + " + ".join(reasons) if reasons else "Отклонение"
                    telemetry_data["logs"].insert(0, {
                        "time": now_str, "message": msg,
                        "vibration": round(vibr_deviation, 2),
                        "sound": sound, "temp": temp
                    })
                    telemetry_data["logs"] = telemetry_data["logs"][:40]

            telemetry_data["vibr_mag"] = round(vibr_deviation, 2)

        telemetry_data.update({
            "x": round(x, 2), "y": round(y, 2), "z": round(z, 2),
            "sound": sound, "temp": temp,
            "ai_status": status_text,
            "last_update": datetime.now().strftime("%H:%M:%S")
        })
    return {"status": "ok"}

@app.get("/api/current")
async def get_current():
    with lock:
        return dict(telemetry_data)

@app.get("/api/export")
async def export_logs():
    with lock:
        logs = list(telemetry_data["logs"])
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Время", "Событие", "Вибрация (g)", "Шум", "Температура"])
    for item in reversed(logs):
        writer.writerow([item.get("time",""), item.get("message",""), item.get("vibration",""), item.get("sound",""), item.get("temp","")])
    filename = f"VPRO_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(content=output.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={filename}"})

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse("""<!DOCTYPE html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V-PRO</title>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;800&family=JetBrains+Mono:wght@500&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
body{margin:0;background:#070b10;color:#e8f0f7;font-family:Outfit,system-ui,sans-serif}
.shell{max-width:1400px;margin:0 auto;padding:24px}
header{display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;flex-wrap:wrap;gap:10px}
h1{margin:0;font-size:24px;font-weight:800}
button{background:#152530;color:#e8f0f7;border:1px solid #2a4555;padding:10px 14px;border-radius:10px;cursor:pointer;font-weight:600;margin-left:6px}
.status{background:#0f1a24;border:1px solid #1c2a38;border-radius:16px;padding:22px 26px;display:flex;justify-content:space-between;align-items:center;margin-bottom:16px}
.status-title{font-size:24px;font-weight:800}
.badge{padding:10px 16px;border-radius:12px;background:#0a1218;border:1px solid #2a3a48;font-weight:700}
.badge.ok{color:#00e676}.badge.danger{color:#ff5252}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:16px}
.card{background:#101820;border:1px solid #1c2a38;border-radius:14px;padding:16px}
.card .val{font-family:'JetBrains Mono',monospace;font-size:30px;font-weight:700;margin-top:4px}
.grid{display:grid;grid-template-columns:1.6fr 1fr;gap:14px}
.panel{background:#101820;border:1px solid #1c2a38;border-radius:14px;padding:16px}
.chart{height:230px}
.info{font-size:13px;color:#7d8fa3;margin-bottom:12px}
@media(max-width:900px){.metrics{grid-template-columns:1fr 1fr}.grid{grid-template-columns:1fr}}
</style></head><body>
<div class="shell">
<header>
  <h1>V-PRO</h1>
  <div>
    <span id="conn" style="margin-right:12px;color:#7d8fa3">—</span>
    <button onclick="recalibrate()">Перекалибровать</button>
    <button onclick="toggleSound()" id="soundBtn">Звук: ВЫКЛ</button>
    <button onclick="demoAlarm()">Демо</button>
    <button onclick="downloadReport()">Отчёт</button>
  </div>
</header>
<div class="info" id="info">Пороги: вибрация > 1.1 g · шум > 140 · Событий: 0</div>
<div class="status">
  <div><div class="status-title" id="statusTitle">Ожидание данных</div>
  <div style="color:#7d8fa3;margin-top:4px" id="statusDesc">Положи плату и откалибруй</div></div>
  <div class="badge" id="badge">INIT</div>
</div>
<div class="metrics">
  <div class="card">Вибрация<div class="val" id="vibr">0.00</div></div>
  <div class="card">Шум<div class="val" id="sound">0</div></div>
  <div class="card">Темп.<div class="val" id="temp">0</div></div>
  <div class="card">Обновл.<div class="val" id="upd" style="font-size:20px">—</div></div>
</div>
<div class="grid">
  <div class="panel"><div style="margin-bottom:8px;font-weight:600">Отклонение</div><div class="chart"><canvas id="chart"></canvas></div></div>
  <div class="panel"><div style="margin-bottom:8px;font-weight:600">События</div><div id="logs" style="color:#7d8fa3">Пока пусто</div></div>
</div>
</div>
<script>
const hist=Array(60).fill(0);
let soundEnabled=false, wasAnomaly=false, audioCtx=null;
const chart=new Chart(document.getElementById("chart"),{
  type:"line",
  data:{labels:Array(60).fill(""),datasets:[{data:hist,borderColor:"#00e5ff",backgroundColor:"rgba(0,229,255,0.08)",fill:true,borderWidth:2.5,pointRadius:0,tension:0.3}]},
  options:{responsive:true,maintainAspectRatio:false,animation:false,plugins:{legend:{display:false}},scales:{x:{display:false},y:{grid:{color:"#1c2a38"},ticks:{color:"#7d8fa3"}}}}
});
function playBeep(){
  if(!audioCtx||!soundEnabled)return;
  const n=audioCtx.currentTime,o=audioCtx.createOscillator(),g=audioCtx.createGain();
  o.type="square";o.frequency.setValueAtTime(800,n);o.frequency.setValueAtTime(500,n+0.08);
  g.gain.setValueAtTime(0.15,n);g.gain.exponentialRampToValueAtTime(0.01,n+0.22);
  o.connect(g);g.connect(audioCtx.destination);o.start(n);o.stop(n+0.22);
}
function toggleSound(){
  if(!audioCtx)audioCtx=new(window.AudioContext||window.webkitAudioContext)();
  if(audioCtx.state==="suspended")audioCtx.resume();
  soundEnabled=!soundEnabled;
  document.getElementById("soundBtn").textContent=soundEnabled?"Звук: ВКЛ":"Звук: ВЫКЛ";
  if(soundEnabled)playBeep();
}
function downloadReport(){window.location.href="/api/export";}
async function demoAlarm(){await fetch("/api/demo",{method:"POST"});if(soundEnabled)playBeep();}
async function recalibrate(){await fetch("/api/recalibrate",{method:"POST"});hist.fill(0);chart.update("none");wasAnomaly=false;}
async function update(){
  try{
    const d=await(await fetch("/api/current")).json();
    document.getElementById("conn").textContent="ONLINE";
    document.getElementById("vibr").textContent=Number(d.vibr_mag||0).toFixed(2);
    document.getElementById("sound").textContent=d.sound||0;
    document.getElementById("temp").textContent=d.temp||0;
    document.getElementById("upd").textContent=d.last_update||"—";
    document.getElementById("statusTitle").textContent=d.ai_status||"";
    document.getElementById("info").textContent=`Пороги: вибрация > 1.1 g · шум > 140 · Событий: ${d.event_count||0}`;
    const badge=document.getElementById("badge");
    const isAnom=!!d.is_anomaly;
    if(isAnom&&!wasAnomaly)playBeep();
    wasAnomaly=isAnom;
    if(isAnom){badge.className="badge danger";badge.textContent="ОТКЛОНЕНИЕ";document.getElementById("statusDesc").textContent="Зафиксировано отклонение";}
    else if((d.ai_status||"").includes("КАЛИБРОВКА")){badge.className="badge";badge.textContent="КАЛИБРОВКА";document.getElementById("statusDesc").textContent="Сбор базы";}
    else{badge.className="badge ok";badge.textContent="НОРМА";document.getElementById("statusDesc").textContent="В пределах профиля";}
    hist.push(Number(d.vibr_mag||0));hist.shift();chart.update("none");
    const logs=d.logs||[];
    document.getElementById("logs").innerHTML=logs.length?logs.map(l=>`<div style="padding:6px 0;border-bottom:1px solid #1c2a38">${l.time} · ${l.message}<br><span style="font-size:12px">VIB ${l.vibration}</span></div>`).join(""):"Пока пусто";
  }catch(e){document.getElementById("conn").textContent="OFFLINE";}
}
setInterval(update,300);update();
</script></body></html>""")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
