"""
====================================================================
  XEBIA — INSIDER THREAT DETECTION SYSTEM
  Backend : Flask + SQLite
  Features:
    - User login with authentication
    - Real-time ML threat scoring on login
    - SQLite database for users + login events
    - REST API for live dashboard updates
====================================================================
"""

from flask import Flask, request, jsonify, session, redirect, render_template_string
import sqlite3, hashlib, json, os, joblib
import numpy as np
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)
app.secret_key = "xebia_insider_threat_2026"

DB_PATH    = "database/threat_system.db"
MODEL_PATH = "saved_model/model_bundle.joblib"
DATA_PATH  = "data/final_best_dataset.csv"

os.makedirs("database", exist_ok=True)
os.makedirs("saved_model", exist_ok=True)

# ─────────────────────────────────────────────
#  LOAD ML MODEL
# ─────────────────────────────────────────────

model_bundle = None

def load_model():
    global model_bundle
    try:
        model_bundle = joblib.load(MODEL_PATH)
        print("[Model] Loaded successfully")
    except:
        print("[Model] Not found — will train on startup")
        train_and_save_model()

def train_and_save_model():
    global model_bundle
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.cluster import DBSCAN

    print("[Model] Training on CERT dataset...")
    df = pd.read_csv(DATA_PATH).dropna()

    df['date']       = pd.to_datetime(df['day'], format='%d-%m-%Y', dayfirst=True)
    df['dayofweek']  = df['date'].dt.dayofweek
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    slot_map = {'morning':0,'afternoon':1,'evening':2,'night':3}
    df['time_slot_num']    = df['time_slot'].map(slot_map).fillna(0)
    df['off_hours_flag']   = ((df['time_slot']=='night')|(df['is_weekend']==1)).astype(int)
    df['usb_file_ratio']   = df['usb_usage']   / (df['file_count']+1)
    df['dl_file_ratio']    = df['downloads']   / (df['file_count']+1)
    df['email_logon_ratio']= df['email_count'] / (df['logon_count']+1)
    df['http_logon_ratio'] = df['http_count']  / (df['logon_count']+1)
    df['total_activity']   = df['file_count']+df['downloads']+df['email_count']+df['http_count']+df['usb_usage']
    df['risk_composite']   = (
        df['off_hours_flag']*3
        +(df['usb_usage']>0).astype(int)*4
        +(df['usb_usage']>10).astype(int)*6
        +(df['downloads']>10).astype(int)*3
        +(df['http_count']>5).astype(int)*2
        +(df['time_slot']=='night').astype(int)*5
        +df['is_weekend']*2
    )

    agg = df.groupby('user').agg(
        logon_count_sum=('logon_count','sum'), logon_count_max=('logon_count','max'),
        logon_count_mean=('logon_count','mean'), file_count_sum=('file_count','sum'),
        file_count_max=('file_count','max'), email_count_sum=('email_count','sum'),
        email_count_max=('email_count','max'), http_count_sum=('http_count','sum'),
        http_count_max=('http_count','max'), usb_usage_sum=('usb_usage','sum'),
        usb_usage_max=('usb_usage','max'), downloads_sum=('downloads','sum'),
        downloads_max=('downloads','max'),
        night_sessions=('time_slot', lambda x:(x=='night').sum()),
        evening_sessions=('time_slot', lambda x:(x=='evening').sum()),
        weekend_sessions=('is_weekend','sum'), off_hours_pct=('off_hours_flag','mean'),
        usb_file_ratio_max=('usb_file_ratio','max'), dl_file_ratio_max=('dl_file_ratio','max'),
        email_logon_ratio=('email_logon_ratio','mean'), http_logon_ratio=('http_logon_ratio','mean'),
        total_activity_sum=('total_activity','sum'), total_activity_max=('total_activity','max'),
        risk_composite_sum=('risk_composite','sum'), risk_composite_max=('risk_composite','max'),
        record_count=('logon_count','count'), active_days=('day','nunique'),
    ).reset_index()

    FEAT = ['logon_count_sum','logon_count_max','logon_count_mean',
            'file_count_sum','file_count_max','email_count_sum','email_count_max',
            'http_count_sum','http_count_max','usb_usage_sum','usb_usage_max',
            'downloads_sum','downloads_max','night_sessions','evening_sessions',
            'weekend_sessions','off_hours_pct','usb_file_ratio_max','dl_file_ratio_max',
            'email_logon_ratio','http_logon_ratio','total_activity_sum','total_activity_max',
            'risk_composite_sum','risk_composite_max','record_count','active_days']

    scaler = StandardScaler()
    pca    = PCA(n_components=0.95, random_state=42)
    iso    = IsolationForest(n_estimators=300, contamination=0.07, random_state=42, n_jobs=-1)
    dbscan = DBSCAN(eps=2.0, min_samples=5)

    X = scaler.fit_transform(agg[FEAT].values)
    X_pca = pca.fit_transform(X)
    iso.fit(X_pca)
    dbscan.fit(X_pca)

    model_bundle = {'scaler':scaler,'pca':pca,'iso':iso,'dbscan':dbscan,
                    'features':FEAT,'user_profiles':agg}
    joblib.dump(model_bundle, MODEL_PATH)
    print(f"[Model] Trained on {len(agg)} users and saved.")


# ─────────────────────────────────────────────
#  SCORE A USER
# ─────────────────────────────────────────────

def score_user(username: str) -> dict:
    """Look up user in CERT data and score them."""
    if model_bundle is None:
        return {"anomaly_score": 0, "risk_tier": "LOW", "is_threat": 0, "recommendations": []}

    profiles = model_bundle.get('user_profiles')
    if profiles is None:
        return {"anomaly_score": 0, "risk_tier": "LOW", "is_threat": 0, "recommendations": []}

    FEAT = model_bundle['features']

    # Find this user's profile
    user_row = profiles[profiles['user'] == username]

    if user_row.empty:
        # User not in dataset — treat as new/unknown (low risk)
        return {
            "anomaly_score": 0.05,
            "risk_tier": "LOW",
            "is_threat": 0,
            "recommendations": ["✅ New user — not in historical dataset. Monitor initial activity."]
        }

    X       = model_bundle['scaler'].transform(user_row[FEAT].values)
    X_pca   = model_bundle['pca'].transform(X)
    iso_raw = -model_bundle['iso'].score_samples(X_pca)

    # Normalize relative to training distribution
    iso_norm = min(float(iso_raw[0]) / 0.8, 1.0)

    db_label     = model_bundle['dbscan'].fit_predict(X_pca)
    dbscan_score = 1.0 if db_label[0] == -1 else 0.0

    rc      = float(user_row['risk_composite_sum'].values[0])
    rc_norm = min(rc / 500.0, 1.0)

    score = round(0.50 * iso_norm + 0.30 * dbscan_score + 0.20 * rc_norm, 4)

    if score >= 0.75:   tier = "CRITICAL"
    elif score >= 0.55: tier = "HIGH"
    elif score >= 0.30: tier = "MEDIUM"
    else:               tier = "LOW"

    is_threat = 1 if tier in ["HIGH", "CRITICAL"] else 0

    # Recommendations
    recs = []
    row = user_row.iloc[0]
    if row['night_sessions'] > 10:
        recs.append("🌙 High night-time sessions detected.")
    if row['usb_usage_sum'] > 100:
        recs.append("💾 Excessive USB usage — possible exfiltration.")
    if row['downloads_sum'] > 100:
        recs.append("📥 High download volume — data staging risk.")
    if row['off_hours_pct'] > 0.3:
        recs.append("⏰ Frequent off-hours access detected.")
    if row['risk_composite_sum'] > 200:
        recs.append("⚠️ Multiple risk signals active.")
    if not recs:
        recs.append("✅ Behaviour within normal baseline.")

    return {
        "anomaly_score":   score,
        "risk_tier":       tier,
        "is_threat":       is_threat,
        "recommendations": recs,
        "usb_sum":         float(row['usb_usage_sum']),
        "downloads_sum":   float(row['downloads_sum']),
        "night_sessions":  int(row['night_sessions']),
        "off_hours_pct":   round(float(row['off_hours_pct']), 3),
    }


# ─────────────────────────────────────────────
#  DATABASE SETUP
# ─────────────────────────────────────────────

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c    = conn.cursor()

    # Users table
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        role TEXT DEFAULT 'employee',
        created_at TEXT
    )""")

    # Login events table
    c.execute("""CREATE TABLE IF NOT EXISTS login_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        ip_address TEXT,
        anomaly_score REAL,
        risk_tier TEXT,
        is_threat INTEGER,
        recommendations TEXT,
        status TEXT
    )""")

    # Insert demo users (mix of threats and normal)
    demo_users = [
        # Normal users
        ("RAS0432", "pass123",  "employee"),
        ("JCR0289", "pass123",  "employee"),
        ("RAG0275", "pass123",  "employee"),
        # High risk users
        ("AJR0319", "pass123",  "employee"),
        ("BQS0525", "pass123",  "employee"),
        ("ILH0958", "pass123",  "employee"),
        # Critical users
        ("LAP0338", "pass123",  "employee"),
        ("HDD0806", "pass123",  "employee"),
        # Admin
        ("admin",   "admin123", "admin"),
    ]

    for username, password, role in demo_users:
        hashed = hashlib.sha256(password.encode()).hexdigest()
        try:
            c.execute("INSERT INTO users (username,password,role,created_at) VALUES (?,?,?,?)",
                      (username, hashed, role, datetime.now().isoformat()))
        except sqlite3.IntegrityError:
            pass

    conn.commit()
    conn.close()
    print(f"[DB] Initialized at {DB_PATH}")

def log_event(username, ip, score_result, status):
    conn = sqlite3.connect(DB_PATH)
    c    = conn.cursor()
    c.execute("""INSERT INTO login_events
        (username,timestamp,ip_address,anomaly_score,risk_tier,is_threat,recommendations,status)
        VALUES (?,?,?,?,?,?,?,?)""", (
        username,
        datetime.now().isoformat(),
        ip,
        score_result.get('anomaly_score', 0),
        score_result.get('risk_tier', 'LOW'),
        score_result.get('is_threat', 0),
        json.dumps(score_result.get('recommendations', [])),
        status
    ))
    conn.commit()
    conn.close()


# ─────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────

@app.route('/')
def index():
    return redirect('/login')


@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'GET':
        return render_template_string(LOGIN_HTML)

    data     = request.get_json()
    username = data.get('username','').strip()
    password = data.get('password','').strip()
    ip       = request.remote_addr

    if not username or not password:
        return jsonify({"success": False, "message": "Username and password required."})

    # Check credentials
    conn = sqlite3.connect(DB_PATH)
    c    = conn.cursor()
    hashed = hashlib.sha256(password.encode()).hexdigest()
    c.execute("SELECT username, role FROM users WHERE username=? AND password=?", (username, hashed))
    user = c.fetchone()
    conn.close()

    if not user:
        return jsonify({"success": False, "message": "Invalid username or password."})

    # Run ML model on this user
    score_result = score_user(username)
    is_threat    = score_result.get('is_threat', 0)
    risk_tier    = score_result.get('risk_tier', 'LOW')
    score        = score_result.get('anomaly_score', 0)

    # Log the event
    status = "THREAT_DETECTED" if is_threat else "NORMAL"
    log_event(username, ip, score_result, status)

    session['user'] = username
    session['role'] = user[1]

    return jsonify({
        "success":       True,
        "username":      username,
        "role":          user[1],
        "anomaly_score": score,
        "risk_tier":     risk_tier,
        "is_threat":     is_threat,
        "recommendations": score_result.get('recommendations', []),
        "redirect":      "/dashboard" if user[1] == 'admin' else "/home"
    })


@app.route('/home')
def home():
    if 'user' not in session:
        return redirect('/login')
    return render_template_string(HOME_HTML, username=session['user'])


@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect('/login')
    return render_template_string(DASHBOARD_HTML)


@app.route('/api/events')
def get_events():
    """Return recent login events for live dashboard."""
    conn = sqlite3.connect(DB_PATH)
    c    = conn.cursor()
    c.execute("""SELECT username,timestamp,ip_address,anomaly_score,
                        risk_tier,is_threat,recommendations,status
                 FROM login_events ORDER BY id DESC LIMIT 50""")
    rows = c.fetchall()
    conn.close()

    events = []
    for r in rows:
        events.append({
            "username":      r[0],
            "timestamp":     r[1],
            "ip":            r[2],
            "anomaly_score": r[3],
            "risk_tier":     r[4],
            "is_threat":     r[5],
            "recommendations": json.loads(r[6]) if r[6] else [],
            "status":        r[7]
        })
    return jsonify(events)


@app.route('/api/stats')
def get_stats():
    """Return summary stats for dashboard KPIs."""
    conn = sqlite3.connect(DB_PATH)
    c    = conn.cursor()
    c.execute("SELECT COUNT(*) FROM login_events")
    total = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM login_events WHERE is_threat=1")
    threats = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM login_events WHERE risk_tier='CRITICAL'")
    critical = c.fetchone()[0]
    c.execute("SELECT AVG(anomaly_score) FROM login_events")
    avg_score = c.fetchone()[0] or 0
    conn.close()
    return jsonify({
        "total_logins": total,
        "threats": threats,
        "critical": critical,
        "avg_score": round(avg_score, 4)
    })


@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')


# ─────────────────────────────────────────────
#  HTML TEMPLATES
# ─────────────────────────────────────────────

LOGIN_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Xebia — Insider Threat Detection · Login</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#070d1a;color:#e2e8f0;font-family:'Segoe UI',system-ui,sans-serif;min-height:100vh;display:flex;align-items:center;justify-content:center}
.container{width:100%;max-width:420px;padding:20px}
.card{background:#0c1527;border:1px solid rgba(255,255,255,.08);border-radius:16px;padding:40px 36px}
.logo{font-family:'Courier New',monospace;font-size:22px;font-weight:700;color:#3b82f6;letter-spacing:3px;text-align:center;margin-bottom:6px}
.subtitle{text-align:center;font-size:12px;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:32px}
.field{margin-bottom:18px}
label{display:block;font-size:12px;color:#94a3b8;margin-bottom:6px;letter-spacing:.5px}
input{width:100%;padding:12px 14px;background:#111e38;border:1px solid rgba(255,255,255,.1);border-radius:8px;color:#e2e8f0;font-size:14px;outline:none;transition:border-color .2s}
input:focus{border-color:#3b82f6}
.btn{width:100%;padding:13px;background:#3b82f6;border:none;border-radius:8px;color:#fff;font-size:14px;font-weight:600;cursor:pointer;transition:background .2s;margin-top:8px}
.btn:hover{background:#2563eb}
.btn:disabled{background:#1e3a5f;cursor:not-allowed}
.error{background:rgba(239,68,68,.1);border:1px solid rgba(239,68,68,.3);border-radius:8px;padding:10px 14px;font-size:13px;color:#ef4444;margin-top:14px;display:none}
.info{font-size:11px;color:#475569;text-align:center;margin-top:20px;line-height:1.6}
.demo-accounts{background:#111e38;border-radius:8px;padding:12px 14px;margin-top:16px;font-size:11px;color:#64748b}
.demo-accounts b{color:#94a3b8;display:block;margin-bottom:6px}
.demo-row{display:flex;justify-content:space-between;padding:3px 0;border-bottom:1px solid rgba(255,255,255,.04)}
.demo-row:last-child{border-bottom:none}
.threat-tag{color:#ef4444;font-size:10px}
.safe-tag{color:#22c55e;font-size:10px}

/* Warning overlay */
.warning-overlay{position:fixed;inset:0;background:rgba(0,0,0,.8);z-index:999;display:none;align-items:center;justify-content:center}
.warning-overlay.show{display:flex}
.warning-card{background:#0c1527;border:2px solid #ef4444;border-radius:16px;padding:36px;max-width:460px;width:90%;text-align:center}
.warning-icon{font-size:48px;margin-bottom:16px}
.warning-title{font-size:20px;font-weight:700;color:#ef4444;margin-bottom:8px}
.warning-score{font-family:'Courier New',monospace;font-size:28px;font-weight:700;margin:12px 0}
.warning-tier{display:inline-block;padding:4px 14px;border-radius:20px;font-size:12px;font-weight:700;letter-spacing:1px;margin-bottom:16px}
.tier-critical{background:rgba(168,85,247,.2);color:#a855f7;border:1px solid rgba(168,85,247,.4)}
.tier-high{background:rgba(239,68,68,.15);color:#ef4444;border:1px solid rgba(239,68,68,.3)}
.tier-medium{background:rgba(245,158,11,.12);color:#f59e0b;border:1px solid rgba(245,158,11,.3)}
.recs{text-align:left;background:#111e38;border-radius:8px;padding:14px;margin:12px 0;font-size:12px;line-height:1.8;color:#94a3b8}
.warning-btn{padding:10px 28px;border-radius:8px;border:none;font-size:13px;font-weight:600;cursor:pointer;margin:6px}
.btn-proceed{background:#1e3a5f;color:#94a3b8}
.btn-proceed:hover{background:#1e40af;color:#fff}
.btn-exit{background:#7f1d1d;color:#fca5a5}
.btn-exit:hover{background:#991b1b}
</style>
</head>
<body>
<div class="container">
  <div class="card">
    <div class="logo">XEBIA</div>
    <div class="subtitle">Insider Threat Detection · Secure Login</div>

    <div class="field">
      <label>USERNAME</label>
      <input type="text" id="username" placeholder="Enter your username" autocomplete="off"/>
    </div>
    <div class="field">
      <label>PASSWORD</label>
      <input type="password" id="password" placeholder="Enter your password"/>
    </div>
    <button class="btn" id="loginBtn" onclick="doLogin()">LOGIN</button>
    <div class="error" id="error"></div>

    <div class="demo-accounts">
      <b>Demo Accounts (password: pass123)</b>
      <div class="demo-row"><span>RAS0432</span><span class="safe-tag">NORMAL USER</span></div>
      <div class="demo-row"><span>JCR0289</span><span class="safe-tag">NORMAL USER</span></div>
      <div class="demo-row"><span>AJR0319</span><span class="threat-tag">HIGH RISK</span></div>
      <div class="demo-row"><span>BQS0525</span><span class="threat-tag">HIGH RISK</span></div>
      <div class="demo-row"><span>LAP0338</span><span class="threat-tag">CRITICAL</span></div>
      <div class="demo-row"><span>admin</span><span style="color:#3b82f6;font-size:10px">ADMIN (admin123)</span></div>
    </div>
  </div>
</div>

<!-- Threat Warning Overlay -->
<div class="warning-overlay" id="warningOverlay">
  <div class="warning-card">
    <div class="warning-icon">⚠️</div>
    <div class="warning-title">SECURITY ALERT DETECTED</div>
    <div style="font-size:13px;color:#94a3b8;margin-bottom:8px">Anomalous behaviour detected for this account</div>
    <div class="warning-score" id="wScore" style="color:#ef4444">0.00</div>
    <div class="warning-tier" id="wTier">HIGH</div>
    <div class="recs" id="wRecs"></div>
    <div style="font-size:11px;color:#475569;margin-bottom:16px">This login attempt has been logged and flagged to the security team.</div>
    <div>
      <button class="warning-btn btn-proceed" onclick="proceedLogin()">Proceed Anyway</button>
      <button class="warning-btn btn-exit" onclick="exitLogin()">Exit</button>
    </div>
  </div>
</div>

<script>
let pendingRedirect = '/home';

async function doLogin() {
  const username = document.getElementById('username').value.trim();
  const password = document.getElementById('password').value.trim();
  const btn      = document.getElementById('loginBtn');
  const errEl    = document.getElementById('error');

  if (!username || !password) {
    showError('Please enter both username and password.');
    return;
  }

  btn.disabled = true;
  btn.textContent = 'Authenticating...';
  errEl.style.display = 'none';

  try {
    const res  = await fetch('/login', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({username, password})
    });
    const data = await res.json();

    if (!data.success) {
      showError(data.message);
      btn.disabled = false;
      btn.textContent = 'LOGIN';
      return;
    }

    pendingRedirect = data.redirect || '/home';

    if (data.is_threat) {
      // Show threat warning
      document.getElementById('wScore').textContent = data.anomaly_score.toFixed(4);
      const tierEl = document.getElementById('wTier');
      tierEl.textContent = data.risk_tier;
      tierEl.className = 'warning-tier tier-' + data.risk_tier.toLowerCase();
      document.getElementById('wRecs').innerHTML = data.recommendations.map(r => `<div>${r}</div>`).join('');
      document.getElementById('warningOverlay').classList.add('show');
    } else {
      window.location.href = pendingRedirect;
    }

  } catch(e) {
    showError('Connection error. Please try again.');
    btn.disabled = false;
    btn.textContent = 'LOGIN';
  }
}

function proceedLogin() {
  window.location.href = pendingRedirect;
}

function exitLogin() {
  document.getElementById('warningOverlay').classList.remove('show');
  document.getElementById('loginBtn').disabled = false;
  document.getElementById('loginBtn').textContent = 'LOGIN';
  document.getElementById('username').value = '';
  document.getElementById('password').value = '';
}

function showError(msg) {
  const el = document.getElementById('error');
  el.textContent = msg;
  el.style.display = 'block';
}

document.addEventListener('keydown', e => {
  if (e.key === 'Enter') doLogin();
});
</script>
</body>
</html>
"""


HOME_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8"/>
<title>Xebia — Home</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#070d1a;color:#e2e8f0;font-family:'Segoe UI',system-ui,sans-serif;min-height:100vh;display:flex;align-items:center;justify-content:center}
.card{background:#0c1527;border:1px solid rgba(255,255,255,.08);border-radius:16px;padding:40px;text-align:center;max-width:400px}
.logo{font-family:'Courier New',monospace;font-size:20px;color:#3b82f6;letter-spacing:3px;margin-bottom:20px}
h2{font-size:18px;margin-bottom:8px}
p{color:#64748b;font-size:14px;margin-bottom:24px}
.user-badge{background:#111e38;border-radius:8px;padding:10px 16px;font-family:'Courier New',monospace;font-size:13px;color:#06b6d4;margin-bottom:24px}
.btn{padding:10px 24px;background:#3b82f6;border:none;border-radius:8px;color:#fff;font-size:13px;cursor:pointer;text-decoration:none;display:inline-block}
.logout{background:transparent;border:1px solid rgba(255,255,255,.1);color:#64748b;margin-left:10px}
</style>
</head>
<body>
<div class="card">
  <div class="logo">XEBIA</div>
  <h2>Welcome, {{ username }}</h2>
  <p>You are logged into the Xebia Insider Threat Detection System.</p>
  <div class="user-badge">USER: {{ username }}</div>
  <div>
    <a href="/dashboard" class="btn">View Dashboard</a>
    <a href="/logout" class="btn logout">Logout</a>
  </div>
</div>
</body>
</html>
"""


DASHBOARD_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8"/>
<title>Xebia — Live Threat Dashboard</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#070d1a;color:#e2e8f0;font-family:'Segoe UI',system-ui,sans-serif}
.topbar{display:flex;align-items:center;justify-content:space-between;padding:13px 28px;background:#0c1527;border-bottom:1px solid rgba(255,255,255,.07);position:sticky;top:0;z-index:100}
.logo{font-family:'Courier New',monospace;font-size:18px;font-weight:700;color:#3b82f6;letter-spacing:3px}
.live{display:flex;align-items:center;gap:6px;padding:4px 12px;border-radius:20px;background:rgba(34,197,94,.1);border:1px solid rgba(34,197,94,.3);font-size:11px;color:#22c55e}
.dot{width:7px;height:7px;border-radius:50%;background:#22c55e;animation:blink 1.2s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}
.main{padding:24px 28px;max-width:1400px;margin:0 auto}
.kpi-row{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:24px}
.kpi{background:#111e38;border-radius:10px;border:1px solid rgba(255,255,255,.07);padding:18px 20px;position:relative;overflow:hidden}
.kpi::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:var(--kc,#3b82f6)}
.kpi-label{font-size:10px;color:#64748b;text-transform:uppercase;letter-spacing:1.2px;margin-bottom:8px}
.kpi-value{font-size:28px;font-weight:700;font-family:'Courier New',monospace;color:var(--kc,#e2e8f0)}
.panel{background:#111e38;border-radius:10px;border:1px solid rgba(255,255,255,.07);overflow:hidden;margin-bottom:20px}
.ph{display:flex;align-items:center;justify-content:space-between;padding:14px 18px;border-bottom:1px solid rgba(255,255,255,.07)}
.pt{font-size:12px;font-weight:600}
.pb{padding:18px}
table{width:100%;border-collapse:collapse;font-size:12px}
th{font-size:9px;text-transform:uppercase;letter-spacing:1px;color:#64748b;padding:8px 12px;text-align:left;border-bottom:1px solid rgba(255,255,255,.07)}
td{padding:10px 12px;border-bottom:1px solid rgba(255,255,255,.04);font-family:'Courier New',monospace}
tr:last-child td{border-bottom:none}
.badge{padding:2px 7px;border-radius:3px;font-size:9px;font-weight:700}
.LOW{background:rgba(34,197,94,.1);color:#22c55e;border:1px solid rgba(34,197,94,.2)}
.MEDIUM{background:rgba(245,158,11,.1);color:#f59e0b;border:1px solid rgba(245,158,11,.2)}
.HIGH{background:rgba(239,68,68,.1);color:#ef4444;border:1px solid rgba(239,68,68,.2)}
.CRITICAL{background:rgba(168,85,247,.15);color:#a855f7;border:1px solid rgba(168,85,247,.3)}
.new-row{animation:highlight .8s ease}
@keyframes highlight{0%{background:rgba(59,130,246,.2)}100%{background:transparent}}
a.logout-btn{color:#64748b;font-size:12px;text-decoration:none;border:1px solid rgba(255,255,255,.1);padding:5px 12px;border-radius:6px}
a.logout-btn:hover{color:#e2e8f0}
</style>
</head>
<body>
<div class="topbar">
  <div style="display:flex;align-items:center;gap:14px">
    <span class="logo">XEBIA</span>
    <div style="font-size:12px;color:#64748b">Insider Threat Detection · Live Dashboard</div>
  </div>
  <div style="display:flex;align-items:center;gap:14px">
    <div class="live"><div class="dot"></div>LIVE</div>
    <div style="font-family:'Courier New',monospace;font-size:12px;color:#64748b" id="clock"></div>
    <a href="/logout" class="logout-btn">Logout</a>
  </div>
</div>

<div class="main">
  <div class="kpi-row">
    <div class="kpi" style="--kc:#3b82f6">
      <div class="kpi-label">Total Logins</div>
      <div class="kpi-value" id="kpi-total">0</div>
    </div>
    <div class="kpi" style="--kc:#ef4444">
      <div class="kpi-label">Threats Detected</div>
      <div class="kpi-value" id="kpi-threats" style="color:#ef4444">0</div>
    </div>
    <div class="kpi" style="--kc:#a855f7">
      <div class="kpi-label">Critical Alerts</div>
      <div class="kpi-value" id="kpi-critical" style="color:#a855f7">0</div>
    </div>
    <div class="kpi" style="--kc:#f59e0b">
      <div class="kpi-label">Avg Risk Score</div>
      <div class="kpi-value" id="kpi-avg" style="color:#f59e0b">0.00</div>
    </div>
  </div>

  <div class="panel">
    <div class="ph">
      <span class="pt">🔴 Live Login Events · Real-time Threat Feed</span>
      <span style="font-size:10px;color:#64748b;font-family:'Courier New',monospace">AUTO-REFRESH: 3s</span>
    </div>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>TIMESTAMP</th>
            <th>USERNAME</th>
            <th>ANOMALY SCORE</th>
            <th>RISK TIER</th>
            <th>STATUS</th>
            <th>REASON</th>
          </tr>
        </thead>
        <tbody id="events-body">
          <tr><td colspan="6" style="text-align:center;color:#64748b;padding:30px">Waiting for login events...</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</div>

<script>
let lastCount = 0;

function sc(s){
  if(s>=.75)return'#a855f7';
  if(s>=.55)return'#ef4444';
  if(s>=.3)return'#f59e0b';
  return'#22c55e';
}

async function refresh(){
  try{
    // Stats
    const stats = await fetch('/api/stats').then(r=>r.json());
    document.getElementById('kpi-total').textContent    = stats.total_logins;
    document.getElementById('kpi-threats').textContent  = stats.threats;
    document.getElementById('kpi-critical').textContent = stats.critical;
    document.getElementById('kpi-avg').textContent      = (stats.avg_score||0).toFixed(4);

    // Events
    const events = await fetch('/api/events').then(r=>r.json());
    if(events.length === 0) return;

    const isNew = events.length !== lastCount;
    lastCount   = events.length;

    const tbody = document.getElementById('events-body');
    tbody.innerHTML = events.map((e,i)=>{
      const time = e.timestamp.split('T')[1].split('.')[0];
      const recs = e.recommendations && e.recommendations.length
        ? e.recommendations[0] : '—';
      return `<tr class="${isNew && i===0 ? 'new-row' : ''}">
        <td style="color:#64748b">${time}</td>
        <td style="color:#06b6d4">${e.username}</td>
        <td style="color:${sc(e.anomaly_score)}">${(e.anomaly_score||0).toFixed(4)}</td>
        <td><span class="badge ${e.risk_tier}">${e.risk_tier}</span></td>
        <td style="color:${e.is_threat?'#ef4444':'#22c55e'}">${e.is_threat?'⚠ THREAT':'✓ NORMAL'}</td>
        <td style="color:#64748b;font-family:'Segoe UI',sans-serif;font-size:11px">${recs}</td>
      </tr>`;
    }).join('');
  } catch(e){ console.error(e); }
}

setInterval(()=>{
  document.getElementById('clock').textContent = new Date().toLocaleTimeString('en-US',{hour12:false});
},1000);

refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "="*50)
    print("  XEBIA — Insider Threat Detection System")
    print("="*50)
    init_db()
    load_model()
    print("\n  Login Page  → http://localhost:5000/login")
    print("  Dashboard   → http://localhost:5000/dashboard")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)
