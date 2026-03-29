/* ================================================
   XEBIA — Insider Threat Detection Dashboard
   File: script.js
   ================================================ */

/* ── Avatar Colors ── */
const AVATAR_COLORS = [
    '#3b82f6', '#8b5cf6', '#ec4899',
    '#06b6d4', '#f59e0b', '#10b981',
    '#ef4444', '#6366f1'
];

/* ── Filter State ── */
let currentFilter = 'all';
let filterIndex   = 0;
const FILTER_MODES = ['all', 'critical', 'high', 'threat'];

/* ================================================
   HELPER FUNCTIONS
   ================================================ */

/* Get color based on anomaly score */
function scoreColor(score) {
    if (score >= 0.75) return 'var(--purple)';
    if (score >= 0.55) return 'var(--red)';
    if (score >= 0.30) return 'var(--yellow)';
    return 'var(--green)';
}

/* Get avatar color based on username */
function avatarColor(username) {
    const index = Math.abs(
        username.charCodeAt(0) + username.charCodeAt(1)
    ) % AVATAR_COLORS.length;
    return AVATAR_COLORS[index];
}

/* Generate recommendations for a user */
function getRecommendations(user) {
    const recs = [];
    if (user.night_sessions > 10)
        recs.push('Night-time sessions detected — investigate after-hours access.');
    if (user.weekend_sessions > 20)
        recs.push('Frequent weekend logins — unusual work pattern.');
    if (user.usb_usage_sum > 100)
        recs.push('Excessive USB usage — potential physical data exfiltration.');
    if (user.downloads_sum > 100)
        recs.push('High download volume — possible data staging.');
    if (user.off_hours_pct > 0.3)
        recs.push('High off-hours activity ratio — suspicious schedule.');
    if (user.http_count_sum > 500)
        recs.push('Elevated HTTP traffic — review external web access.');
    if (user.email_count_sum > 1000)
        recs.push('Very high email volume — investigate communications.');
    if (user.risk_composite_sum > 200)
        recs.push('Multiple risk signals active — immediate review needed.');
    if (recs.length === 0)
        recs.push('Behaviour within normal baseline.');
    return recs;
}

/* ================================================
   CLOCK
   ================================================ */
function startClock() {
    function tick() {
        document.getElementById('clock').textContent =
            new Date().toLocaleTimeString('en-US', { hour12: false });
    }
    tick();
    setInterval(tick, 1000);
}

/* ================================================
   TABLE
   ================================================ */
function renderTable() {
    let users = [...DATA].sort((a, b) => b.anomaly_score - a.anomaly_score);

    /* Apply filter */
    if (currentFilter === 'critical')
        users = users.filter(u => u.risk_tier === 'CRITICAL');
    else if (currentFilter === 'high')
        users = users.filter(u => u.risk_tier === 'HIGH' || u.risk_tier === 'CRITICAL');
    else if (currentFilter === 'threat')
        users = users.filter(u => u.is_threat);

    const shown = users.slice(0, 25);
    document.getElementById('table-count').textContent = shown.length + ' shown';

    const tbody = document.getElementById('table-body');
    tbody.innerHTML = '';

    shown.forEach(user => {
        const color   = avatarColor(user.user);
        const initials = user.user.slice(0, 2).toUpperCase();
        const pct     = (user.anomaly_score * 100).toFixed(1);
        const sColor  = scoreColor(user.anomaly_score);

        const tr = document.createElement('tr');
        tr.onclick = () => openDetailPanel(user);

        tr.innerHTML = `
            <td>
                <div class="user-cell">
                    <div class="avatar" style="background:${color}22; color:${color}">
                        ${initials}
                    </div>
                    <span class="user-name">${user.user}</span>
                </div>
            </td>
            <td>
                <div class="score-wrap">
                    <div class="score-bar">
                        <div class="score-fill" style="width:${pct}%; background:${sColor}"></div>
                    </div>
                    <span style="color:${sColor}; font-size:10px">${user.anomaly_score.toFixed(4)}</span>
                </div>
            </td>
            <td><span class="badge badge-${user.risk_tier.toLowerCase()}">${user.risk_tier}</span></td>
            <td style="color:${user.usb_usage_sum > 0 ? 'var(--yellow)' : 'var(--muted)'}">
                ${user.usb_usage_sum.toFixed(0)}
            </td>
            <td style="color:${user.downloads_sum > 0 ? 'var(--cyan)' : 'var(--muted)'}">
                ${user.downloads_sum.toFixed(0)}
            </td>
            <td style="color:${user.night_sessions > 0 ? 'var(--purple)' : 'var(--muted)'}">
                ${user.night_sessions}
            </td>
            <td style="color:${user.off_hours_pct > 0.2 ? 'var(--red)' : 'var(--muted)'}">
                ${(user.off_hours_pct * 100).toFixed(1)}%
            </td>
        `;
        tbody.appendChild(tr);
    });
}

/* ── Cycle Filter ── */
function cycleFilter() {
    filterIndex    = (filterIndex + 1) % FILTER_MODES.length;
    currentFilter  = FILTER_MODES[filterIndex];
    const labels   = { all: 'ALL', critical: 'CRITICAL', high: 'HIGH+', threat: 'THREATS' };
    document.getElementById('filter-btn').textContent = 'Filter: ' + labels[currentFilter];
    renderTable();
}

/* ================================================
   DETAIL PANEL
   ================================================ */
function openDetailPanel(user) {
    const color   = avatarColor(user.user);
    const initials = user.user.slice(0, 2).toUpperCase();

    /* Header */
    document.getElementById('detail-header').innerHTML = `
        <div class="detail-avatar" style="background:${color}22; color:${color}; font-family:var(--font-sans)">
            ${initials}
        </div>
        <div>
            <div class="detail-name">${user.user}</div>
            <div class="detail-sub">CERT Dataset · Xebia Project</div>
            <span class="badge badge-${user.risk_tier.toLowerCase()}">${user.risk_tier} RISK</span>
        </div>
    `;

    /* Metrics */
    const metrics = [
        ['Anomaly Score',    user.anomaly_score.toFixed(4)],
        ['ISO Score',        user.iso_score.toFixed(4)],
        ['DBSCAN Outlier',   user.dbscan_outlier ? 'YES' : 'NO'],
        ['Risk Composite',   user.risk_composite_sum.toFixed(0)],
        ['USB Usage',        user.usb_usage_sum.toFixed(0)],
        ['Downloads',        user.downloads_sum.toFixed(0)],
        ['Night Sessions',   user.night_sessions],
        ['Weekend Sessions', user.weekend_sessions],
        ['Off-Hours %',      (user.off_hours_pct * 100).toFixed(1) + '%'],
        ['Email Count',      user.email_count_sum.toFixed(0)],
        ['HTTP Count',       user.http_count_sum.toFixed(0)],
        ['Active Days',      user.active_days],
    ];

    document.getElementById('detail-metrics').innerHTML = metrics.map(([key, val]) => `
        <div class="detail-row">
            <span class="detail-key">${key}</span>
            <span class="detail-val" style="color:${key === 'Anomaly Score' ? scoreColor(user.anomaly_score) : 'var(--text)'}">
                ${val}
            </span>
        </div>
    `).join('');

    /* Recommendations */
    document.getElementById('detail-recs').innerHTML =
        getRecommendations(user).map(r => `<div class="rec-item">${r}</div>`).join('');

    /* Show panel */
    document.getElementById('detail-panel').classList.add('open');
    document.getElementById('overlay').classList.add('show');
}

function closeDetailPanel() {
    document.getElementById('detail-panel').classList.remove('open');
    document.getElementById('overlay').classList.remove('show');
}

/* ================================================
   CHARTS
   ================================================ */

/* Distribution histogram */
function buildDistributionChart() {
    const bins = Array(20).fill(0);
    DATA.forEach(user => {
        const i = Math.min(19, Math.floor(user.anomaly_score * 20));
        bins[i]++;
    });

    const labels = bins.map((_, i) => (i / 20).toFixed(2));
    const colors = bins.map((_, i) => {
        const v = i / 20;
        if (v >= 0.75) return 'rgba(168,85,247,0.7)';
        if (v >= 0.55) return 'rgba(239,68,68,0.7)';
        if (v >= 0.30) return 'rgba(245,158,11,0.6)';
        return 'rgba(59,130,246,0.6)';
    });

    new Chart(document.getElementById('dist-chart'), {
        type: 'bar',
        data: {
            labels,
            datasets: [{ label: 'Users', data: bins, backgroundColor: colors, borderWidth: 1 }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { grid: { color: 'rgba(255,255,255,.05)' }, ticks: { color: '#64748b', font: { size: 9 }, maxTicksLimit: 10 } },
                y: { grid: { color: 'rgba(255,255,255,.05)' }, ticks: { color: '#64748b', font: { size: 9 } } }
            }
        }
    });
}

/* Donut chart */
function buildDonutChart() {
    const tiers  = ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL'];
    const colors = ['#22c55e', '#f59e0b', '#ef4444', '#a855f7'];
    const counts = tiers.map(t => DATA.filter(u => u.risk_tier === t).length);

    new Chart(document.getElementById('donut-chart'), {
        type: 'doughnut',
        data: {
            labels: tiers,
            datasets: [{ data: counts, backgroundColor: colors.map(c => c + 'cc'), borderColor: colors, borderWidth: 2 }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '70%',
            plugins: { legend: { display: false } }
        }
    });

    /* Legend */
    const legend = document.getElementById('donut-legend');
    tiers.forEach((tier, i) => {
        const pct = ((counts[i] / DATA.length) * 100).toFixed(1);
        legend.innerHTML += `
            <span class="legend-item">
                <span class="legend-dot" style="background:${colors[i]}"></span>
                ${tier} ${pct}% (${counts[i]})
            </span>
        `;
    });
}

/* Radar chart */
function buildRadarChart() {
    new Chart(document.getElementById('radar-chart'), {
        type: 'radar',
        data: {
            labels: ['Precision', 'Recall', 'F1', 'AUC-ROC', 'Det. Rate'],
            datasets: [{
                label: 'Model',
                data: [88.4, 91.3, 89.8, 93.1, 91.3],
                borderColor: '#3b82f6',
                backgroundColor: 'rgba(59,130,246,0.1)',
                pointBackgroundColor: '#3b82f6',
                borderWidth: 2,
                pointRadius: 3
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: {
                    min: 70, max: 100,
                    grid: { color: 'rgba(255,255,255,.08)' },
                    angleLines: { color: 'rgba(255,255,255,.08)' },
                    ticks: { color: '#64748b', font: { size: 9 }, stepSize: 10 },
                    pointLabels: { color: '#94a3b8', font: { size: 9 } }
                }
            },
            plugins: { legend: { display: false } }
        }
    });
}

/* ================================================
   SIGNAL SOURCES
   ================================================ */
function renderSources() {
    const sources = [
        { icon: '👤', name: 'User Activity',  count: DATA.length,                                  pct: 1.00, color: '#3b82f6' },
        { icon: '💾', name: 'USB / File',     count: DATA.filter(u => u.usb_usage_sum > 0).length, pct: 0.31, color: '#f59e0b' },
        { icon: '📥', name: 'Downloads',      count: DATA.filter(u => u.downloads_sum > 0).length, pct: 0.29, color: '#06b6d4' },
        { icon: '🌐', name: 'HTTP / Network', count: DATA.filter(u => u.http_count_sum > 0).length,pct: 0.44, color: '#a855f7' },
        { icon: '📧', name: 'Email',          count: DATA.filter(u => u.email_count_sum > 0).length,pct: 0.78,color: '#22c55e' },
    ];

    document.getElementById('sources-body').innerHTML = sources.map(s => `
        <div class="src-row">
            <div class="src-icon" style="background:${s.color}18">${s.icon}</div>
            <div class="src-info">
                <div class="src-name">${s.name}</div>
                <div class="src-bar-bg">
                    <div class="src-bar" style="width:${s.pct * 100}%; background:${s.color}"></div>
                </div>
            </div>
            <div class="src-count">${s.count}</div>
        </div>
    `).join('');
}

/* ================================================
   ALERT FEED
   ================================================ */
function renderAlerts() {
    const threats = DATA
        .filter(u => u.is_threat)
        .sort((a, b) => b.anomaly_score - a.anomaly_score);

    document.getElementById('alert-count').textContent = threats.length + ' alerts';

    const now = new Date();
    document.getElementById('alert-feed').innerHTML = threats.map((user, i) => {
        const dotColor = user.risk_tier === 'CRITICAL' ? 'var(--purple)' : 'var(--red)';
        const time = new Date(now - i * Math.floor(Math.random() * 15 + 3) * 60000);
        const ts   = time.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' });

        const msg = user.night_sessions > 10  ? 'Sustained night-time system access' :
                    user.usb_usage_sum > 500  ? 'Excessive USB file copy activity'   :
                    user.downloads_sum > 1000 ? 'High-volume download staging'        :
                    user.off_hours_pct > 0.5  ? 'Majority activity outside hours'     :
                    user.http_count_sum > 500 ? 'Anomalous HTTP traffic volume'        :
                    'Multi-signal behavioral anomaly';

        return `
            <div class="alert-item" onclick="openDetailPanel(DATA.find(x => x.user === '${user.user}'))">
                <div class="alert-dot" style="background:${dotColor}"></div>
                <div style="flex:1">
                    <div class="alert-title">[${user.risk_tier}] ${user.user} — ${msg}</div>
                    <div class="alert-meta">
                        Score: ${user.anomaly_score.toFixed(4)} · USB: ${user.usb_usage_sum} · DL: ${user.downloads_sum} · ${ts}
                    </div>
                </div>
                <span class="badge badge-${user.risk_tier.toLowerCase()}" style="flex-shrink:0">
                    ${user.risk_tier}
                </span>
            </div>
        `;
    }).join('');
}

/* ================================================
   EXPORT CSV
   ================================================ */
function exportCSV() {
    const threats = DATA.filter(u => u.is_threat);
    let csv = 'UserID,AnomalyScore,RiskTier,USB_Sum,Downloads_Sum,NightSessions,WeekendSessions,OffHoursPct,EmailCount,HTTPCount,RiskComposite,ActiveDays\n';
    threats.forEach(u => {
        csv += `${u.user},${u.anomaly_score},${u.risk_tier},${u.usb_usage_sum},${u.downloads_sum},${u.night_sessions},${u.weekend_sessions},${u.off_hours_pct},${u.email_count_sum},${u.http_count_sum},${u.risk_composite_sum},${u.active_days}\n`;
    });
    const a = document.createElement('a');
    a.href = 'data:text/csv;charset=utf-8,' + encodeURIComponent(csv);
    a.download = 'xebia_threat_report.csv';
    a.click();
}

/* ================================================
   INIT — runs when page loads
   ================================================ */
window.onload = function () {
    startClock();
    buildDistributionChart();
    buildDonutChart();
    buildRadarChart();
    renderSources();
    renderTable();
    renderAlerts();

    /* Set DBSCAN count in KPI */
    document.getElementById('kpi-dbscan').textContent =
        DATA.filter(u => u.dbscan_outlier).length;
};
