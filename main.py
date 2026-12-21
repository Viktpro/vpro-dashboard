from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
import uvicorn
from sklearn.ensemble import IsolationForest
import numpy as np
from datetime import datetime
import threading
import os

app = FastAPI(title="V-PRO")

telemetry_data = {
    "x": 0.0, "y": 0.0, "z": 9.8, "sound": 0, "temp": 0,
    "vibr_mag": 0.0, "ai_status": "ОЖИДАНИЕ ПРИБОРА...",
    "is_anomaly": False, "logs": [], "last_update": None,
    "anomaly_streak": 0
}
calibration_buffer = []
clf = None
is_calibrated = False
lock = threading.Lock()

ANOMALY_THRESHOLD = 6
CALIBRATION_SAMPLES = 15

@app.post("/api/recalibrate")
async def recalibrate():
    global calibration_buffer, clf, is_calibrated
    with lock:
        calibration_buffer = []
        clf = None
        is_calibrated = False
        telemetry_data["ai_status"] = "ОЖИДАНИЕ КАЛИБРОВКИ"
        telemetry_data["is_anomaly"] = False
        telemetry_data["anomaly_streak"] = 0
        telemetry_data["logs"] = []
    return {"status": "recalibrating"}

@app.post("/api/data")
async def receive_data(request: Request):
    global telemetry_data, calibration_buffer, clf, is_calibrated
    payload = await request.json()
    x, y, z = float(payload["x"]), float(payload["y"]), float(payload["z"])
    sound = int(payload.get("sound", 0))
    temp = int(payload.get("temp", 0))
    sample = [x, y, z, sound, temp]

    with lock:
        if not is_calibrated:
            calibration_buffer.append(sample)
            status_text = f"КАЛИБРОВКА ({len(calibration_buffer)}/{CALIBRATION_SAMPLES})"
            if len(calibration_buffer) >= CALIBRATION_SAMPLES:
                X = np.array(calibration_buffer)
                clf = IsolationForest(
                    contamination=0.02,
                    random_state=42,
                    n_estimators=120,
                    max_samples=0.9
                )
                clf.fit(X)
                is_calibrated = True
                status_text = "СИСТЕМА В НОРМЕ"
                telemetry_data["anomaly_streak"] = 0
        else:
            prediction = clf.predict([sample])[0]
            base = np.mean(calibration_buffer, axis=0)
            vibr_mag = float(np.linalg.norm(np.array([x, y, z]) - base[:3]))

            if prediction == -1:
                telemetry_data["anomaly_streak"] += 1
            else:
                telemetry_data["anomaly_streak"] = max(0, telemetry_data["anomaly_streak"] - 3)

            is_anom = telemetry_data["anomaly_streak"] >= ANOMALY_THRESHOLD

            if is_anom:
                status_text = "ОБНАРУЖЕНО ОТКЛОНЕНИЕ"
                now_str = datetime.now().strftime("%H:%M:%S")
                if not telemetry_data["logs"] or telemetry_data["logs"][0]["time"] != now_str:
                    telemetry_data["logs"].insert(0, {
                        "time": now_str,
                        "message": "Устойчивое отклонение",
                        "vibration": round(vibr_mag, 2),
                        "sound": sound,
                        "temp": temp
                    })
                    telemetry_data["logs"] = telemetry_data["logs"][:30]
            else:
                status_text = "СИСТЕМА В НОРМЕ"

            telemetry_data["vibr_mag"] = round(vibr_mag, 2)
            telemetry_data["is_anomaly"] = is_anom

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

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse("""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V-PRO — Industrial Edge AI</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root {
  --bg: #070b10;
  --panel: #101820;
  --panel-border: #1c2a38;
  --text: #e8f0f7;
  --muted: #7d8fa3;
  --cyan: #00e5ff;
  --cyan-dim: #00b8d4;
  --green: #00e676;
  --amber: #ffc107;
  --red: #ff5252;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  background: var(--bg);
  color: var(--text);
  font-family: 'Outfit', system-ui, sans-serif;
  min-height: 100vh;
  background-image:
    radial-gradient(ellipse 80% 50% at 50% -20%, #0a2a3a55, transparent),
    radial-gradient(ellipse 60% 40% at 100% 100%, #0a1a2a44, transparent);
}
.grid-bg {
  position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background-image:
    linear-gradient(rgba(0,229,255,0.03) 1px, transparent 1px),
    linear-gradient(90deg, rgba(0,229,255,0.03) 1px, transparent 1px);
  background-size: 40px 40px;
  mask-image: radial-gradient(ellipse at center, black 30%, transparent 70%);
}
.shell { position: relative; z-index: 1; max-width: 1600px; margin: 0 auto; padding: 24px 28px 40px; }

header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px; flex-wrap: wrap; gap: 16px; }
.brand { display: flex; align-items: center; gap: 16px; }
.logo {
  width: 52px; height: 52px; border-radius: 16px;
  background: linear-gradient(135deg, #0a2a35, #0d1a22);
  border: 1px solid #1a4a5a; display: grid; place-items: center;
  font-size: 26px; color: var(--cyan);
  box-shadow: 0 0 30px #00e5ff22, inset 0 0 20px #00e5ff11;
}
.brand h1 { font-size: 22px; font-weight: 800; letter-spacing: 1.2px; }
.brand .sub { font-size: 11px; color: var(--muted); letter-spacing: 1.5px; margin-top: 2px; text-transform: uppercase; }

.head-actions { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.pill {
  background: #0d151d; border: 1px solid var(--panel-border);
  padding: 8px 14px; border-radius: 999px; font-size: 12px;
  display: flex; align-items: center; gap: 8px; font-weight: 500;
}
.dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 10px var(--green); }
.dot.warn { background: var(--amber); box-shadow: 0 0 10px var(--amber); }
.dot.danger { background: var(--red); box-shadow: 0 0 10px var(--red); }
button {
  background: linear-gradient(180deg, #152530, #0f1c25);
  border: 1px solid #2a4555; color: var(--text);
  padding: 10px 16px; border-radius: 12px; cursor: pointer;
  font-family: inherit; font-weight: 600; font-size: 13px; transition: all .2s;
}
button:hover { border-color: var(--cyan); background: #1a3040; transform: translateY(-1px); }

.status-banner {
  background: linear-gradient(135deg, #0f1a24, #0c141c);
  border: 1px solid var(--panel-border); border-radius: 20px;
  padding: 28px 32px; display: flex; justify-content: space-between;
  align-items: center; margin-bottom: 20px; position: relative; overflow: hidden;
}
.status-banner::before {
  content: ''; position: absolute; right: -80px; top: -80px;
  width: 240px; height: 240px; border-radius: 50%;
  background: radial-gradient(circle, #00e5ff15, transparent 70%);
}
.status-info { position: relative; z-index: 1; }
.eyebrow { font-size: 11px; color: var(--muted); letter-spacing: 2px; text-transform: uppercase; font-weight: 600; }
.status-title { font-size: 28px; font-weight: 800; margin: 8px 0 6px; letter-spacing: -0.3px; }
.status-desc { color: var(--muted); font-size: 14px; }
.status-badge {
  display: flex; align-items: center; gap: 12px;
  background: #0a1218; border: 1px solid #2a3a48;
  padding: 16px 22px; border-radius: 16px; min-width: 200px; position: relative; z-index: 1;
}
.status-badge .light { width: 14px; height: 14px; border-radius: 50%; background: var(--amber); box-shadow: 0 0 20px currentColor; }
.status-badge.ok .light { background: var(--green); color: var(--green); }
.status-badge.warn .light { background: var(--amber); color: var(--amber); }
.status-badge.danger .light { background: var(--red); color: var(--red); }
.status-badge strong { font-size: 13px; letter-spacing: 1px; font-weight: 700; }

.metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 20px; }
.metric-card {
  background: var(--panel); border: 1px solid var(--panel-border);
  border-radius: 18px; padding: 20px 22px; position: relative; overflow: hidden;
}
.metric-card::before { content: ''; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: var(--cyan); }
.metric-label { font-size: 12px; color: var(--muted); letter-spacing: 1px; text-transform: uppercase; font-weight: 600; }
.metric-value { font-size: 36px; font-weight: 800; margin: 12px 0 4px; font-family: 'JetBrains Mono', monospace; }
.metric-value span { font-size: 16px; color: var(--cyan); font-weight: 500; margin-left: 4px; }
.metric-foot { font-size: 11px; color: var(--muted); }

.main-grid { display: grid; grid-template-columns: 1.7fr 1fr; gap: 18px; }
.panel { background: var(--panel); border: 1px solid var(--panel-border); border-radius: 18px; padding: 22px; }
.section-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }
.section-title { font-size: 13px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; }
.section-meta { font-size: 11px; color: var(--muted); }

.chart-container { height: 260px; position: relative; }
.axes-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 16px; }
.axis-box { background: #0a1218; border: 1px solid var(--panel-border); border-radius: 12px; padding: 12px 14px; text-align: center; }
.axis-label { font-size: 10px; color: var(--muted); letter-spacing: 1px; }
.axis-val { font-family: 'JetBrains Mono'; font-size: 20px; font-weight: 600; margin-top: 4px; color: var(--cyan); }

.side { display: flex; flex-direction: column; gap: 18px; }
.ai-card { text-align: center; }
.ai-orb {
  width: 80px; height: 80px; margin: 10px auto 16px; border-radius: 50%;
  background: radial-gradient(circle, #00e5ff33, #0a1520 70%);
  border: 1px solid #1a5a6a; display: grid; place-items: center;
  font-size: 32px; color: var(--cyan); box-shadow: 0 0 40px #00e5ff22;
  animation: pulse 2.5s ease-in-out infinite;
}
@keyframes pulse { 0%, 100% { box-shadow: 0 0 40px #00e5ff22; } 50% { box-shadow: 0 0 60px #00e5ff44; } }
.ai-text { font-size: 13px; color: var(--muted); line-height: 1.6; margin-bottom: 12px; }
.progress-bar { height: 6px; background: #1a2835; border-radius: 10px; overflow: hidden; margin: 8px 0; }
.progress-bar div { height: 100%; background: linear-gradient(90deg, var(--cyan-dim), var(--cyan)); width: 0%; transition: width .4s ease; border-radius: 10px; }
.calib-text { font-size: 11px; color: var(--muted); }

.log-list { max-height: 320px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; }
.log-item { display: flex; gap: 12px; padding: 12px 14px; background: #120e14; border: 1px solid #3a2430; border-radius: 12px; }
.log-dot { width: 8px; height: 8px; background: var(--red); border-radius: 50%; margin-top: 5px; flex-shrink: 0; }
.log-time { font-family: 'JetBrains Mono'; font-size: 11px; color: var(--muted); }
.log-msg { font-size: 13px; margin-top: 2px; }
.log-details { font-size: 11px; color: var(--muted); margin-top: 6px; }
.empty-log { text-align: center; padding: 30px 20px; color: var(--muted); font-size: 13px; border: 1px dashed var(--panel-border); border-radius: 12px; }

.footer { margin-top: 28px; display: flex; justify-content: space-between; color: var(--muted); font-size: 11px; letter-spacing: 0.5px; flex-wrap: wrap; gap: 8px; }

@media (max-width: 1100px) { .metrics { grid-template-columns: repeat(2, 1fr); } .main-grid { grid-template-columns: 1fr; } }
@media (max-width: 600px) { .shell { padding: 16px; } .metrics { grid-template-columns: 1fr; } .status-banner { flex-direction: column; align-items: flex-start; gap: 16px; } .metric-value { font-size: 28px; } }
</style>
</head>
<body>
<div class="grid-bg"></div>
<div class="shell">
  <header>
    <div class="brand">
      <div class="logo">⌁</div>
      <div>
        <h1>V-PRO</h1>
        <div class="sub">Industrial Edge Intelligence</div>
      </div>
    </div>
    <div class="head-actions">
      <div class="pill"><span class="dot" id="connDot"></span><span id="connText">Ожидание связи</span></div>
      <div class="pill">ESP32 · Live Telemetry</div>
      <button onclick="recalibrate()">↻ Перекалибровать</button>
    </div>
  </header>

  <section class="status-banner">
    <div class="status-info">
      <div class="eyebrow">Machine Health · AI Analysis</div>
      <div class="status-title" id="statusTitle">Ожидание данных</div>
      <div class="status-desc" id="statusDesc">Система ожидает телеметрию от контроллера</div>
    </div>
    <div class="status-badge warn" id="statusBadge">
      <span class="light"></span>
      <strong id="statusBadgeText">INITIALIZING</strong>
    </div>
  </section>

  <section class="metrics">
    <div class="metric-card">
      <div class="metric-label">Вибрация</div>
      <div class="metric-value" id="vibrVal">0.00 <span>g</span></div>
      <div class="metric-foot">Отклонение от базового профиля</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Акустический фон</div>
      <div class="metric-value" id="soundVal">0 <span>ед.</span></div>
      <div class="metric-foot">Микрофон · аналоговый вход</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Температура</div>
      <div class="metric-value" id="tempVal">0 <span>°C</span></div>
      <div class="metric-foot">Термоконтроль узла</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Последнее обновление</div>
      <div class="metric-value" id="updateVal" style="font-size:28px">—</div>
      <div class="metric-foot">Пакет телеметрии</div>
    </div>
  </section>

  <div class="main-grid">
    <section class="panel">
      <div class="section-head">
        <div class="section-title">Вибрационный профиль</div>
        <div class="section-meta">LIVE · 60 точек</div>
      </div>
      <div class="chart-container"><canvas id="vibrChart"></canvas></div>
      <div class="axes-row">
        <div class="axis-box"><div class="axis-label">AXIS X</div><div class="axis-val" id="axX">0.00</div></div>
        <div class="axis-box"><div class="axis-label">AXIS Y</div><div class="axis-val" id="axY">0.00</div></div>
        <div class="axis-box"><div class="axis-label">AXIS Z</div><div class="axis-val" id="axZ">0.00</div></div>
      </div>
    </section>

    <div class="side">
      <section class="panel ai-card">
        <div class="section-head"><div class="section-title">AI Core</div><div class="section-meta">Isolation Forest</div></div>
        <div class="ai-orb">✳</div>
        <div class="ai-text" id="aiText">Модель ожидает данные для калибровки базового профиля.</div>
        <div class="progress-bar"><div id="calibBar"></div></div>
        <div class="calib-text" id="calibText">Калибровка: 0 / 15</div>
      </section>

      <section class="panel">
        <div class="section-head"><div class="section-title">События</div><div class="section-meta">Event Log</div></div>
        <div class="log-list" id="logList">
          <div class="empty-log">События пока не зарегистрированы</div>
        </div>
      </section>
    </div>
  </div>

  <div class="footer">
    <span>V-PRO / Condition Monitoring</span>
    <span>Edge AI · ESP32 · Real-time Telemetry</span>
    <span id="clock"></span>
  </div>
</div>

<script>
const history = Array(60).fill(0);

const chart = new Chart(document.getElementById("vibrChart"), {
  type: "line",
  data: {
    labels: Array(60).fill(""),
    datasets: [{
      label: "Vibration",
      data: history,
      borderColor: "#00e5ff",
      backgroundColor: "rgba(0, 229, 255, 0.08)",
      fill: true,
      borderWidth: 2.5,
      pointRadius: 0,
      tension: 0.4
    }]
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 0 },
    plugins: { legend: { display: false }, tooltip: { enabled: false } },
    scales: {
      x: { display: false },
      y: { grid: { color: "#1c2a38" }, ticks: { color: "#7d8fa3", font: { size: 10 } }, border: { display: false } }
    }
  }
});

async function recalibrate() {
  const btns = document.querySelectorAll("button");
  btns.forEach(b => b.disabled = true);
  try {
    await fetch("/api/recalibrate", { method: "POST" });
    history.fill(0);
    chart.update("none");
  } catch (e) { console.warn(e); }
  finally { btns.forEach(b => b.disabled = false); }
}

function renderLogs(logs) {
  const el = document.getElementById("logList");
  if (!logs || logs.length === 0) {
    el.innerHTML = '<div class="empty-log">События пока не зарегистрированы</div>';
    return;
  }
  el.innerHTML = logs.map(item => `
    <div class="log-item">
      <span class="log-dot"></span>
      <div>
        <div class="log-time">${item.time || ""}</div>
        <div class="log-msg">${item.message || ""}</div>
        ${item.vibration !== undefined ? `<div class="log-details">VIB ${item.vibration} g · SOUND ${item.sound} · TEMP ${item.temp}°</div>` : ""}
      </div>
    </div>
  `).join("");
}

async function update() {
  try {
    const res = await fetch("/api/current", { cache: "no-store" });
    if (!res.ok) throw new Error();
    const d = await res.json();

    document.getElementById("connText").textContent = "ONLINE";
    document.getElementById("connDot").className = "dot";

    document.getElementById("vibrVal").innerHTML = `${Number(d.vibr_mag || 0).toFixed(2)} <span>g</span>`;
    document.getElementById("soundVal").innerHTML = `${d.sound || 0} <span>ед.</span>`;
    document.getElementById("tempVal").innerHTML = `${d.temp || 0} <span>°C</span>`;
    document.getElementById("updateVal").textContent = d.last_update || "—";

    document.getElementById("axX").textContent = Number(d.x || 0).toFixed(2);
    document.getElementById("axY").textContent = Number(d.y || 0).toFixed(2);
    document.getElementById("axZ").textContent = Number(d.z || 0).toFixed(2);

    const title = document.getElementById("statusTitle");
    const desc = document.getElementById("statusDesc");
    const badge = document.getElementById("statusBadge");
    const badgeText = document.getElementById("statusBadgeText");
    const status = d.ai_status || "";

    title.textContent = status;

    if (status.includes("КАЛИБРОВКА") || status.includes("ОЖИДАНИЕ")) {
      badge.className = "status-badge warn";
      badgeText.textContent = "CALIBRATING";
      desc.textContent = "Сбор базового профиля оборудования";
    } else if (d.is_anomaly) {
      badge.className = "status-badge danger";
      badgeText.textContent = "ANOMALY";
      desc.textContent = "Зафиксировано устойчивое отклонение (~5 с)";
    } else {
      badge.className = "status-badge ok";
      badgeText.textContent = "NORMAL";
      desc.textContent = "Данные в пределах распознанного профиля";
    }

    document.getElementById("aiText").textContent = d.is_anomaly
      ? "Устойчивое отклонение от базового профиля. Рекомендуется проверка узла."
      : (status.includes("КАЛИБРОВКА") ? "Модель формирует базовый профиль." : "Модель активна. Анализ в реальном времени.");

    const match = status.match(/\\((\\d+)\\/15\\)/);
    const n = match ? Number(match[1]) : (status.includes("СИСТЕМА В НОРМЕ") || status.includes("ОТКЛОНЕНИЕ") ? 15 : 0);
    document.getElementById("calibBar").style.width = Math.min(100, (n / 15) * 100) + "%";
    document.getElementById("calibText").textContent = n >= 15 ? "Модель готова" : `Калибровка: ${n} / 15`;

    history.push(Number(d.vibr_mag || 0));
    history.shift();
    chart.update("none");
    renderLogs(d.logs);
  } catch (e) {
    document.getElementById("connText").textContent = "CONNECTION LOST";
    document.getElementById("connDot").className = "dot danger";
    document.getElementById("statusTitle").textContent = "Нет связи";
    document.getElementById("statusBadge").className = "status-badge danger";
    document.getElementById("statusBadgeText").textContent = "OFFLINE";
    document.getElementById("statusDesc").textContent = "Сервер не отвечает";
  }
}

function tickClock() {
  document.getElementById("clock").textContent = new Date().toLocaleString("ru-RU");
}

setInterval(update, 500);
setInterval(tickClock, 1000);
update();
tickClock();
</script>
</body>
</html>""")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"V-PRO запущен на порту {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)