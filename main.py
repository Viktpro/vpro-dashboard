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
    "is_anomaly": False, "level": "normal", "logs": [], "last_update": None,
    "anomaly_streak": 0, "normal_streak": 0,
    "baseline_vec": [0.0, 0.0, 9.8],
    "baseline_vibr": 0.0,
    "baseline_sound": 0,
    "event_count": 0,
    "anomaly_start": None,
    "anomaly_start_ts": None,
    "max_vibr": 0.0,
    "max_sound": 0,
    "trend": "—",
    "health": 100,
    "forecast": "—",
    "acknowledged": False
}
detailed_log = []
vibr_history = []
health_smooth = 100.0
calibration_buffer = []
clf = None
is_calibrated = False
lock = threading.Lock()

WARN_VIBR = 0.8
CRIT_VIBR = 1.8
WARN_SOUND = 90
CRIT_SOUND = 200
ANOMALY_TRIGGER = 3
NORMAL_HOLD = 7
CALIBRATION_SAMPLES = 10

def calc_health_raw(vibr, sound_diff, trend):
    score = 100.0
    if vibr > 0.35:
        score -= min(42, (vibr - 0.35) * 20)
    if sound_diff > 50:
        score -= min(22, (sound_diff - 50) * 0.12)
    if trend == "Вибрация растёт":
        score -= 10
    elif trend == "Вибрация снижается":
        score += 3
    return max(0.0, min(100.0, score))

def calc_forecast(history, current):
    if len(history) < 20:
        return "Недостаточно данных"
    recent = np.mean(history[-8:])
    mid = np.mean(history[-16:-8])
    if not (recent > mid + 0.15):
        return "Рост не наблюдается"
    rate = (recent - mid) / 8.0
    if rate < 0.015:
        return "Рост не наблюдается"
    remaining = CRIT_VIBR - current
    if remaining <= 0.05:
        return "Критический уровень близок"
    samples = remaining / rate
    minutes = samples * 0.28 / 60.0
    if minutes > 45:
        return "Более 45 мин"
    if minutes < 0.8:
        return "Менее 1 мин"
    return f"~{int(round(minutes))} мин"

@app.post("/api/recalibrate")
async def recalibrate():
    global calibration_buffer, clf, is_calibrated, detailed_log, vibr_history, health_smooth
    with lock:
        calibration_buffer.clear()
        detailed_log.clear()
        vibr_history.clear()
        health_smooth = 100.0
        clf = None
        is_calibrated = False
        telemetry_data.update({
            "ai_status": "ОЖИДАНИЕ КАЛИБРОВКИ",
            "is_anomaly": False,
            "level": "normal",
            "anomaly_streak": 0,
            "normal_streak": 0,
            "logs": [],
            "baseline_vec": [0.0, 0.0, 9.8],
            "baseline_vibr": 0.0,
            "baseline_sound": 0,
            "event_count": 0,
            "anomaly_start": None,
            "anomaly_start_ts": None,
            "max_vibr": 0.0,
            "max_sound": 0,
            "trend": "—",
            "health": 100,
            "forecast": "—",
            "acknowledged": False
        })
    return {"status": "recalibrating"}

@app.post("/api/acknowledge")
async def acknowledge(request: Request):
    data = await request.json()
    employee = str(data.get("employee", "")).strip()
    if not employee:
        return {"status": "error", "message": "Введите номер сотрудника"}
    with lock:
        if telemetry_data["is_anomaly"]:
            now_str = datetime.now().strftime("%H:%M:%S")
            start_time = telemetry_data.get("anomaly_start") or "—"
            telemetry_data["logs"].insert(0, {
                "time": now_str,
                "message": f"Подтверждено сотрудником {employee} ({start_time} — {now_str})",
                "vibration": telemetry_data.get("vibr_mag", 0),
                "sound": telemetry_data.get("sound", 0),
                "temp": telemetry_data.get("temp", 0),
                "employee": employee
            })
            telemetry_data["logs"] = telemetry_data["logs"][:30]
            telemetry_data["is_anomaly"] = False
            telemetry_data["acknowledged"] = True
            telemetry_data["anomaly_start"] = None
            telemetry_data["anomaly_start_ts"] = None
            telemetry_data["level"] = "normal"
            telemetry_data["ai_status"] = "СИСТЕМА В НОРМЕ"
    return {"status": "acknowledged"}

@app.post("/api/data")
async def receive_data(request: Request):
    global telemetry_data, calibration_buffer, clf, is_calibrated, detailed_log, vibr_history, health_smooth
    payload = await request.json()
    x = float(payload.get("x", 0))
    y = float(payload.get("y", 0))
    z = float(payload.get("z", 0))
    sound = int(payload.get("sound", 0))
    temp = int(payload.get("temp", 0))
    sample = [x, y, z, sound, temp]
    now = datetime.now()
    now_str = now.strftime("%H:%M:%S")

    with lock:
        if not is_calibrated:
            calibration_buffer.append(sample)
            n = len(calibration_buffer)
            status_text = f"КАЛИБРОВКА ({n}/{CALIBRATION_SAMPLES})"
            if n >= CALIBRATION_SAMPLES:
                X = np.array(calibration_buffer)
                clf = IsolationForest(contamination=0.03, random_state=42, n_estimators=50)
                clf.fit(X)
                base = np.mean(calibration_buffer, axis=0)
                telemetry_data["baseline_vec"] = base[:3].tolist()
                telemetry_data["baseline_vibr"] = float(np.linalg.norm(base[:3]))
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

            telemetry_data["max_vibr"] = max(telemetry_data["max_vibr"], vibr_deviation)
            telemetry_data["max_sound"] = max(telemetry_data["max_sound"], sound)

            vibr_history.append(vibr_deviation)
            if len(vibr_history) > 60:
                vibr_history = vibr_history[-60:]

            if len(vibr_history) >= 14:
                recent = np.mean(vibr_history[-7:])
                older = np.mean(vibr_history[-14:-7])
                if recent > older + 0.2:
                    telemetry_data["trend"] = "Вибрация растёт"
                elif recent < older - 0.2:
                    telemetry_data["trend"] = "Вибрация снижается"
                else:
                    telemetry_data["trend"] = "Вибрация стабильна"
            else:
                telemetry_data["trend"] = "Сбор данных"

            raw_health = calc_health_raw(vibr_deviation, sound_diff, telemetry_data["trend"])
            health_smooth = health_smooth * 0.82 + raw_health * 0.18
            telemetry_data["health"] = int(round(health_smooth))
            telemetry_data["forecast"] = calc_forecast(vibr_history, vibr_deviation)

            if vibr_deviation > CRIT_VIBR or sound_diff > CRIT_SOUND:
                point_level = "critical"
            elif vibr_deviation > WARN_VIBR or sound_diff > WARN_SOUND:
                point_level = "warning"
            else:
                point_level = "normal"

            if point_level != "normal":
                telemetry_data["anomaly_streak"] += 1
                telemetry_data["normal_streak"] = 0
                if telemetry_data["acknowledged"] and telemetry_data["anomaly_streak"] >= 2:
                    telemetry_data["acknowledged"] = False
            else:
                telemetry_data["anomaly_streak"] = 0
                telemetry_data["normal_streak"] += 1
                if telemetry_data["normal_streak"] >= 3:
                    telemetry_data["acknowledged"] = False

            was_anomaly = telemetry_data["is_anomaly"]

            if not was_anomaly and not telemetry_data["acknowledged"] and telemetry_data["anomaly_streak"] >= ANOMALY_TRIGGER:
                telemetry_data["is_anomaly"] = True
                telemetry_data["anomaly_start"] = now_str
                telemetry_data["anomaly_start_ts"] = now.timestamp()
                telemetry_data["event_count"] = telemetry_data.get("event_count", 0) + 1
                level_name = "Критическое" if point_level == "critical" else "Отклонение"
                telemetry_data["logs"].insert(0, {
                    "time": now_str,
                    "message": f"Начало: {level_name}",
                    "vibration": round(vibr_deviation, 2),
                    "sound": sound,
                    "temp": temp
                })
                telemetry_data["logs"] = telemetry_data["logs"][:30]

            if was_anomaly and telemetry_data["normal_streak"] >= NORMAL_HOLD:
                start_time = telemetry_data.get("anomaly_start") or "—"
                telemetry_data["logs"].insert(0, {
                    "time": now_str,
                    "message": f"Завершено ({start_time} — {now_str})",
                    "vibration": round(vibr_deviation, 2),
                    "sound": sound,
                    "temp": temp
                })
                telemetry_data["logs"] = telemetry_data["logs"][:30]
                telemetry_data["is_anomaly"] = False
                telemetry_data["anomaly_start"] = None
                telemetry_data["anomaly_start_ts"] = None

            if telemetry_data["is_anomaly"]:
                if point_level == "critical":
                    telemetry_data["level"] = "critical"
                    status_text = "КРИТИЧЕСКОЕ ОТКЛОНЕНИЕ"
                else:
                    telemetry_data["level"] = "warning"
                    status_text = "ОТКЛОНЕНИЕ"
                detailed_log.append({
                    "time": now_str,
                    "level": telemetry_data["level"],
                    "vibration": round(vibr_deviation, 2),
                    "sound": sound,
                    "temp": temp,
                    "x": round(x, 2),
                    "y": round(y, 2),
                    "z": round(z, 2)
                })
                if len(detailed_log) > 2000:
                    detailed_log = detailed_log[-2000:]
            else:
                telemetry_data["level"] = "normal"
                status_text = "СИСТЕМА В НОРМЕ"

            telemetry_data["vibr_mag"] = round(vibr_deviation, 2)

        duration = 0
        if telemetry_data.get("anomaly_start_ts"):
            duration = int(now.timestamp() - telemetry_data["anomaly_start_ts"])

        telemetry_data.update({
            "x": round(x, 2), "y": round(y, 2), "z": round(z, 2),
            "sound": sound, "temp": temp,
            "ai_status": status_text,
            "last_update": now_str,
            "duration": duration
        })
    return {"status": "ok"}

@app.get("/api/current")
async def get_current():
    with lock:
        return dict(telemetry_data)

@app.get("/api/export")
async def export_logs():
    with lock:
        summary = list(telemetry_data["logs"])
        detailed = list(detailed_log)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["=== СВОДКА ==="])
    writer.writerow(["Время", "Событие", "Вибрация (g)", "Шум", "Температура", "Сотрудник"])
    for item in reversed(summary):
        writer.writerow([
            item.get("time",""), item.get("message",""),
            item.get("vibration",""), item.get("sound",""),
            item.get("temp",""), item.get("employee","")
        ])
    writer.writerow([])
    writer.writerow(["=== ПОСЕКУНДНЫЕ ДАННЫЕ ==="])
    writer.writerow(["Время", "Уровень", "Вибрация (g)", "Шум", "Температура", "X", "Y", "Z"])
    for item in detailed:
        writer.writerow([
            item.get("time",""), item.get("level",""), item.get("vibration",""),
            item.get("sound",""), item.get("temp",""), item.get("x",""),
            item.get("y",""), item.get("z","")
        ])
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
.ack-box{display:none;align-items:center;gap:8px}
.ack-box.show{display:flex}
input{background:#0d151d;border:1px solid #2a4555;color:#e8f0f7;padding:10px 12px;border-radius:10px;font-family:inherit}
.status{background:#0f1a24;border:1px solid #1c2a38;border-radius:16px;padding:22px 26px;display:flex;justify-content:space-between;align-items:center;margin-bottom:16px}
.status-title{font-size:24px;font-weight:800}
.badge{padding:10px 16px;border-radius:12px;background:#0a1218;border:1px solid #2a3a48;font-weight:700}
.badge.ok{color:#00e676}.badge.warn{color:#ffc107}.badge.danger{color:#ff5252}
.metrics{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin-bottom:16px}
.card{background:#101820;border:1px solid #1c2a38;border-radius:14px;padding:16px}
.card .val{font-family:'JetBrains Mono',monospace;font-size:26px;font-weight:700;margin-top:4px}
.card .sub{font-size:12px;color:#7d8fa3;margin-top:4px}
.health-good{color:#00e676}.health-mid{color:#ffc107}.health-bad{color:#ff5252}
.grid{display:grid;grid-template-columns:1.6fr 1fr;gap:14px}
.panel{background:#101820;border:1px solid #1c2a38;border-radius:14px;padding:16px}
.chart{height:220px}
.info{font-size:13px;color:#7d8fa3;margin-bottom:12px;display:flex;gap:18px;flex-wrap:wrap}
.forecast{font-size:14px;margin-top:8px;color:#a0b4c8}
@media(max-width:1000px){.metrics{grid-template-columns:1fr 1fr}.grid{grid-template-columns:1fr}}
</style></head><body>
<div class="shell">
<header>
  <h1>V-PRO</h1>
  <div style="display:flex;align-items:center;flex-wrap:wrap;gap:8px">
    <span id="conn" style="margin-right:8px;color:#7d8fa3">—</span>
    <button onclick="recalibrate()">Перекалибровать</button>
    <button onclick="toggleSound()" id="soundBtn">Звук: ВЫКЛ</button>
    <div class="ack-box" id="ackBox">
      <input id="empInput" placeholder="№ сотрудника" maxlength="12" style="width:130px">
      <button onclick="acknowledge()">Подтвердить</button>
    </div>
    <input id="phoneInput" placeholder="Номер для звонка" style="width:150px">
    <button onclick="callNumber()">Позвонить</button>
    <button onclick="downloadReport()">Отчёт</button>
  </div>
</header>
<div class="info">
  <span id="trend">Тренд: —</span>
  <span id="duration">Длительность: —</span>
  <span id="events">Событий: 0</span>
  <span id="link">Связь: —</span>
</div>
<div class="status">
  <div>
    <div class="status-title" id="statusTitle">Ожидание данных</div>
    <div style="color:#7d8fa3;margin-top:4px" id="statusDesc">Положи плату и откалибруй</div>
    <div class="forecast" id="forecast">Прогноз: —</div>
  </div>
  <div class="badge" id="badge">INIT</div>
</div>
<div class="metrics">
  <div class="card">Индекс состояния<div class="val" id="health">100</div><div class="sub">0–100</div></div>
  <div class="card">Отклонение<div class="val" id="vibr">0.00</div><div class="sub" id="base">база —</div></div>
  <div class="card">Шум<div class="val" id="sound">0</div></div>
  <div class="card">Макс. вибр.<div class="val" id="maxv">0.00</div></div>
  <div class="card">Обновл.<div class="val" id="upd" style="font-size:20px">—</div></div>
</div>
<div class="info">Пороги: отклонение > 0.8 g · критическое > 1.8 g</div>
<div class="grid">
  <div class="panel"><div style="margin-bottom:8px;font-weight:600">Отклонение вибрации</div><div class="chart"><canvas id="chart"></canvas></div></div>
  <div class="panel"><div style="margin-bottom:8px;font-weight:600">События</div><div id="logs" style="color:#7d8fa3">Пока пусто</div></div>
</div>
</div>
<script>
const hist=Array(60).fill(0);
let soundEnabled=false, wasAnomaly=false, audioCtx=null, lastPacket=null;
const chart=new Chart(document.getElementById("chart"),{
  type:"line",
  data:{labels:Array(60).fill(""),datasets:[{data:hist,borderColor:"#00e5ff",backgroundColor:"rgba(0,229,255,0.08)",fill:true,borderWidth:2.5,pointRadius:0,tension:0.3}]},
  options:{responsive:true,maintainAspectRatio:false,animation:false,plugins:{legend:{display:false}},scales:{x:{display:false},y:{grid:{color:"#1c2a38"},ticks:{color:"#7d8fa3"}}}}
});
function playBeep(){
  if(!audioCtx||!soundEnabled)return;
  const n=audioCtx.currentTime,o=audioCtx.createOscillator(),g=audioCtx.createGain();
  o.type="square";o.frequency.setValueAtTime(700,n);o.frequency.setValueAtTime(400,n+0.06);
  g.gain.setValueAtTime(0.1,n);g.gain.exponentialRampToValueAtTime(0.01,n+0.14);
  o.connect(g);g.connect(audioCtx.destination);o.start(n);o.stop(n+0.14);
}
function toggleSound(){
  if(!audioCtx)audioCtx=new(window.AudioContext||window.webkitAudioContext)();
  if(audioCtx.state==="suspended")audioCtx.resume();
  soundEnabled=!soundEnabled;
  document.getElementById("soundBtn").textContent=soundEnabled?"Звук: ВКЛ":"Звук: ВЫКЛ";
  if(soundEnabled)playBeep();
}
function downloadReport(){window.location.href="/api/export";}
function callNumber(){
  const phone=document.getElementById("phoneInput").value.trim().replace(/[^0-9+]/g,"");
  if(!phone||phone.length<5){alert("Введите корректный номер");return;}
  window.location.href="tel:"+phone;
}
async function acknowledge(){
  const emp=document.getElementById("empInput").value.trim();
  if(!emp){alert("Введите номер сотрудника");return;}
  await fetch("/api/acknowledge",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({employee:emp})});
  document.getElementById("empInput").value="";
  wasAnomaly=false;
}
async function recalibrate(){await fetch("/api/recalibrate",{method:"POST"});hist.fill(0);chart.update("none");wasAnomaly=false;}
function updateLink(){
  if(!lastPacket)return;
  const sec=((Date.now()-lastPacket)/1000).toFixed(1);
  const el=document.getElementById("link");
  el.textContent=`Связь: ${sec} с`;
  el.style.color=sec<1.5?"#00e676":sec<4?"#ffc107":"#ff5252";
}
async function update(){
  try{
    const d=await(await fetch("/api/current")).json();
    document.getElementById("conn").textContent="ONLINE";
    const h=d.health??100;
    const healthEl=document.getElementById("health");
    healthEl.textContent=h;
    healthEl.className="val "+(h>=75?"health-good":h>=45?"health-mid":"health-bad");
    document.getElementById("vibr").textContent=Number(d.vibr_mag||0).toFixed(2);
    document.getElementById("base").textContent=`база ${Number(d.baseline_vibr||0).toFixed(2)} g`;
    document.getElementById("sound").textContent=d.sound||0;
    document.getElementById("maxv").textContent=Number(d.max_vibr||0).toFixed(2);
    document.getElementById("upd").textContent=d.last_update||"—";
    document.getElementById("statusTitle").textContent=d.ai_status||"";
    document.getElementById("trend").textContent="Тренд: "+(d.trend||"—");
    document.getElementById("forecast").textContent="Прогноз: "+(d.forecast||"—");
    document.getElementById("events").textContent="Событий: "+(d.event_count||0);
    const dur=d.duration||0;
    document.getElementById("duration").textContent=d.is_anomaly?`Длительность: ${dur} сек`:"Длительность: —";
    if(d.last_update) lastPacket=Date.now();
    const ackBox=document.getElementById("ackBox");
    if(d.is_anomaly) ackBox.classList.add("show"); else ackBox.classList.remove("show");
    const badge=document.getElementById("badge");
    const level=d.level||"normal";
    const isAnom=!!d.is_anomaly;
    if(isAnom&&!wasAnomaly)playBeep();
    wasAnomaly=isAnom;
    if(level==="critical"){badge.className="badge danger";badge.textContent="КРИТИЧЕСКОЕ";document.getElementById("statusDesc").textContent="Превышение критического порога";}
    else if(level==="warning"){badge.className="badge warn";badge.textContent="ОТКЛОНЕНИЕ";document.getElementById("statusDesc").textContent="Зафиксировано отклонение";}
    else if((d.ai_status||"").includes("КАЛИБРОВКА")){badge.className="badge";badge.textContent="КАЛИБРОВКА";document.getElementById("statusDesc").textContent="Сбор базового профиля";}
    else{badge.className="badge ok";badge.textContent="НОРМА";document.getElementById("statusDesc").textContent="Параметры в пределах профиля";}
    hist.push(Number(d.vibr_mag||0));hist.shift();chart.update("none");
    const logs=d.logs||[];
    document.getElementById("logs").innerHTML=logs.length?logs.map(l=>`<div style="padding:6px 0;border-bottom:1px solid #1c2a38">${l.time} · ${l.message}</div>`).join(""):"Пока пусто";
  }catch(e){document.getElementById("conn").textContent="OFFLINE";}
}
setInterval(update,300);
setInterval(updateLink,200);
update();
</script></body></html>""")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
