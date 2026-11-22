// Application Controller
const API_BASE = '';

let activeCapture = null;
let currentDwellTimes = [];
let currentFlightTimes = [];
let cachedUsers = [];

// Initialize on DOM load
document.addEventListener('DOMContentLoaded', () => {
  initTabs();
  initCollectors();
  loadSystemStatus();
  loadModelMetrics();
  loadSiameseShadowStats();
  loadUsers();
  loadAuditLogs();
});

// Tab Switcher
function switchTab(targetId) {
  const tabs = document.querySelectorAll('.nav-tab');
  tabs.forEach(t => {
    if (t.getAttribute('data-target') === targetId) {
      t.classList.add('active');
    } else {
      t.classList.remove('active');
    }
  });
  document.querySelectorAll('.tab-content').forEach(tc => {
    if (tc.id === targetId) {
      tc.classList.add('active');
    } else {
      tc.classList.remove('active');
    }
  });

  // Always sync latest state across tabs
  loadUsers();
  loadSystemStatus();
  if (targetId === 'tab-model') {
    loadModelMetrics();
    loadSiameseShadowStats();
  } else if (targetId === 'tab-logs') {
    loadAuditLogs();
  }
}

function initTabs() {
  const tabs = document.querySelectorAll('.nav-tab');
  tabs.forEach(tab => {
    tab.addEventListener('click', (e) => {
      e.preventDefault();
      const targetId = tab.getAttribute('data-target');
      switchTab(targetId);
    });
  });
}

// Biometric Collectors Setup
function initCollectors() {
  // 1. Sandbox Collector (Phase 1 & 2 Tab)
  const sandboxInput = document.getElementById('sandbox-input');
  const visualizerStrip = document.getElementById('sandbox-visualizer');

  const sandboxCapture = new BiometricCapture({
    onKeyCallback: (evt) => {
      if (evt.type === 'up' && evt.dwellTime !== null) {
        currentDwellTimes.push(evt.dwellTime);
        document.getElementById('hud-dwell').innerText = Math.round(evt.dwellTime);
        addKeyPill(visualizerStrip, evt.key, Math.round(evt.dwellTime));
      }
      if (evt.flightUD !== null) {
        currentFlightTimes.push(evt.flightUD);
        document.getElementById('hud-flight').innerText = Math.round(evt.flightUD);
      }
      updateCadenceHUD();
    }
  });

  sandboxCapture.start(sandboxInput);

  // 2. Enrollment Collector
  const enrollInput = document.getElementById('enroll-input');
  window.enrollCapture = new BiometricCapture({
    onKeyCallback: (evt) => {
      const count = window.enrollCapture.keystrokeEvents.length / 2;
      document.getElementById('enroll-key-count').innerText = Math.floor(count);
    }
  });
  window.enrollCapture.start(enrollInput);

  // 3. Auth Login Collector
  const authPwd = document.getElementById('auth-password');
  const authUser = document.getElementById('auth-username');
  window.authCapture = new BiometricCapture({
    onKeyCallback: (data) => {
      const countEl = document.getElementById('auth-key-count');
      const dwellEl = document.getElementById('auth-live-dwell');
      const flightEl = document.getElementById('auth-live-flight');
      if (countEl) countEl.innerText = window.authCapture.keystrokeEvents.filter(e => e.type === 'keydown').length;
      if (dwellEl && data.dwellTime) dwellEl.innerText = Math.round(data.dwellTime);
      if (flightEl && data.flightUD) flightEl.innerText = Math.round(data.flightUD);
    }
  });
  window.authCapture.start(authPwd);

  // Automatically purge captured events if the user clears the password field
  if (authPwd) {
    authPwd.addEventListener('input', () => {
      if (authPwd.value.length === 0) {
        window.authCapture.reset();
        const countEl = document.getElementById('auth-key-count');
        const dwellEl = document.getElementById('auth-live-dwell');
        const flightEl = document.getElementById('auth-live-flight');
        if (countEl) countEl.innerText = '0';
        if (dwellEl) dwellEl.innerText = '--';
        if (flightEl) flightEl.innerText = '--';
      }
    });
  }

  // 4. Continuous Monitor Collector
  const monitorInput = document.getElementById('monitor-text-area');
  window.monitorCapture = new BiometricCapture();
  window.monitorCapture.start(monitorInput);
}

function addKeyPill(container, key, dwell) {
  if (!container) return;
  const pill = document.createElement('div');
  pill.className = 'key-pill';
  pill.style.width = Math.min(80, Math.max(34, dwell * 0.4)) + 'px';
  pill.innerHTML = `<span>${key === ' ' ? '␣' : key}</span><span class="dwell">${dwell}ms</span>`;
  container.appendChild(pill);
  container.scrollLeft = container.scrollWidth;

  // Keep max 25 pills visible
  if (container.children.length > 25) {
    container.removeChild(container.firstChild);
  }
}

function updateCadenceHUD() {
  if (currentDwellTimes.length > 0) {
    const avgDwell = currentDwellTimes.reduce((a, b) => a + b, 0) / currentDwellTimes.length;
    document.getElementById('hud-avg-dwell').innerText = Math.round(avgDwell);
    const variance = currentDwellTimes.reduce((acc, val) => acc + Math.pow(val - avgDwell, 2), 0) / currentDwellTimes.length;
    const std = Math.sqrt(variance);
    const consistency = Math.max(10, Math.min(99, Math.round(100 - (std / (avgDwell || 1)) * 100)));
    const consEl = document.getElementById('hud-dwell-consistency');
    if (consEl) consEl.innerText = consistency;
  }
  if (currentFlightTimes.length > 0) {
    const avgFlight = currentFlightTimes.reduce((a, b) => a + b, 0) / currentFlightTimes.length;
    document.getElementById('hud-avg-flight').innerText = Math.round(avgFlight);
    const totalTimeSec = (currentFlightTimes.reduce((a, b) => a + b, 0) + currentDwellTimes.reduce((a, b) => a + b, 0)) / 1000;
    const cps = (currentDwellTimes.length / Math.max(0.5, totalTimeSec)).toFixed(1);
    const cpsEl = document.getElementById('hud-cadence-cps');
    if (cpsEl) cpsEl.innerText = cps;
  }
}

function resetSandbox() {
  document.getElementById('sandbox-input').value = '';
  document.getElementById('sandbox-visualizer').innerHTML = '';
  currentDwellTimes = [];
  currentFlightTimes = [];
  document.getElementById('hud-dwell').innerText = '--';
  document.getElementById('hud-flight').innerText = '--';
  document.getElementById('hud-avg-dwell').innerText = '--';
  document.getElementById('hud-avg-flight').innerText = '--';
  const c1 = document.getElementById('hud-dwell-consistency');
  if (c1) c1.innerText = '--';
  const c2 = document.getElementById('hud-cadence-cps');
  if (c2) c2.innerText = '--';
}

// Click arena: 5 randomly placed dots the user must click (measures mouse trajectory & click dwell)
function initClickArena() {
  const arena = document.getElementById('enroll-click-arena');
  if (!arena) return;
  arena.innerHTML = '';
  window.enrollClickCount = 0;
  document.getElementById('enroll-click-count').innerText = '0';

  const positions = [
    { left: '10%', top: '20%' }, { left: '30%', top: '65%' },
    { left: '52%', top: '25%' }, { left: '72%', top: '60%' },
    { left: '88%', top: '20%' }
  ];

  positions.forEach((pos, i) => {
    const dot = document.createElement('div');
    dot.id = `click-target-${i}`;
    dot.style.cssText = `
      position: absolute; left: ${pos.left}; top: ${pos.top};
      width: 22px; height: 22px; border-radius: 50%;
      background: rgba(56,189,248,0.25);
      border: 2px solid var(--accent-cyan);
      cursor: crosshair; display: flex; align-items: center; justify-content: center;
      font-size: 0.65rem; color: var(--accent-cyan); font-weight: 700;
      transition: all 0.2s; transform: translate(-50%, -50%);
      animation: pulseDot 2s infinite;
    `;
    dot.innerText = i + 1;
    dot.addEventListener('mousedown', () => {
      const ts = performance.now();
      dot._downTs = ts;
      window.enrollCapture.mouseEvents.push({ type: 'mousedown', x: parseInt(pos.left), y: parseInt(pos.top), timestamp: ts, button: 0 });
    });
    dot.addEventListener('mouseup', () => {
      const ts = performance.now();
      window.enrollCapture.mouseEvents.push({ type: 'mouseup', x: parseInt(pos.left), y: parseInt(pos.top), timestamp: ts, button: 0 });
      // Mark as clicked
      dot.style.background = 'rgba(16,185,129,0.4)';
      dot.style.borderColor = '#10b981';
      dot.style.color = '#10b981';
      dot.style.animation = 'none';
      dot.innerText = '✓';
      window.enrollClickCount = (window.enrollClickCount || 0) + 1;
      document.getElementById('enroll-click-count').innerText = window.enrollClickCount;
    });
    arena.appendChild(dot);
  });

  // Inject pulse animation if not present
  if (!document.getElementById('pulse-dot-style')) {
    const st = document.createElement('style');
    st.id = 'pulse-dot-style';
    st.textContent = `@keyframes pulseDot {
      0% { box-shadow: 0 0 0 0 rgba(56,189,248,0.5); }
      70% { box-shadow: 0 0 0 8px rgba(56,189,248,0); }
      100% { box-shadow: 0 0 0 0 rgba(56,189,248,0); }
    }`;
    document.head.appendChild(st);
  }
}

// API Calls
async function loadSystemStatus() {
  try {
    const res = await fetch(`${API_BASE}/api/status`);
    const data = await res.json();
    document.getElementById('status-model-type').innerText = data.model_type || 'XGBoost';
    const dlEl = document.getElementById('status-dl-type');
    if (dlEl) dlEl.innerText = data.siamese_model_loaded ? 'Siamese MLP' : 'Offline';
    document.getElementById('status-accuracy').innerText = data.model_accuracy ? `${(data.model_accuracy * 100).toFixed(1)}%` : '--';
    document.getElementById('status-users-count').innerText = data.total_registered_users;
    document.getElementById('status-enrolled-count').innerText = data.enrolled_users;
  } catch (err) {
    console.error('Failed to load status:', err);
  }
}


async function loadModelMetrics() {
  try {
    const res = await fetch(`${API_BASE}/api/model/metrics`);
    const metrics = await res.json();
    if (!metrics || !metrics.accuracy) return;

    document.getElementById('metric-acc').innerText = `${(metrics.accuracy * 100).toFixed(1)}%`;
    document.getElementById('metric-prec').innerText = `${(metrics.precision * 100).toFixed(1)}%`;
    document.getElementById('metric-rec').innerText = `${(metrics.recall * 100).toFixed(1)}%`;
    document.getElementById('metric-f1').innerText = `${(metrics.f1_score * 100).toFixed(1)}%`;
    document.getElementById('metric-classes').innerText = metrics.num_classes || 0;
    const totalSamplesEl = document.getElementById('metric-total-samples');
    if (totalSamplesEl) totalSamplesEl.innerText = metrics.total_samples || (metrics.train_samples + metrics.test_samples) || '--';
    const lastTrainedEl = document.getElementById('metric-last-trained');
    if (lastTrainedEl) lastTrainedEl.innerText = metrics.last_trained_at || 'Just now';

    const fiContainer = document.getElementById('feature-importance-list');
    if (fiContainer && metrics.feature_importance) {
      BiometricVisualizer.renderFeatureImportance(fiContainer, metrics.feature_importance);
    }
  } catch (err) {
    console.error('Failed to load model metrics:', err);
  }
}

async function triggerModelRetrain() {
  const btn = document.getElementById('btn-retrain');
  btn.disabled = true;
  btn.innerText = 'Training Model...';
  try {
    const res = await fetch(`${API_BASE}/api/model/retrain`, { method: 'POST' });
    const data = await res.json();
    await loadModelMetrics();
    await loadSystemStatus();
    alert(`XGBoost Model successfully retrained!\n• Classes: ${data.metrics?.num_classes || '--'}\n• Accuracy: ${(data.metrics?.accuracy * 100).toFixed(1)}%\n• Total Samples: ${data.metrics?.total_samples || '--'}\n• Retrained At: ${data.metrics?.last_trained_at || 'Just now'}`);
  } catch (err) {
    alert('Retrain failed: ' + err);
  } finally {
    btn.disabled = false;
    btn.innerText = 'Retrain XGBoost Model';
  }
}

async function loadUsers(preferredUsername = null) {
  try {
    const res = await fetch(`${API_BASE}/api/users?include_demo=true`);
    const allUsers = await res.json();
    cachedUsers = allUsers || [];

    const container = document.getElementById('enrolled-users-list');
    if (container) {
      container.innerHTML = '';

      if (cachedUsers.length === 0) {
        container.innerHTML = `
          <div style="color: #64748b; font-size: 0.85rem; padding: 1.5rem; text-align: center; border: 1px dashed rgba(255,255,255,0.1); border-radius: 8px;">
            No user profiles registered yet.<br>
            <span style="font-size: 0.78rem; color: #94a3b8;">Create a user in <strong>Step 1</strong> or click <strong>Seed Demo Profiles</strong> above.</span>
          </div>`;
      } else {
        cachedUsers.forEach(u => {
          const div = document.createElement('div');
          div.className = 'card';
          div.style.padding = '0.9rem';
          div.style.marginBottom = '8px';
          const isDemo = ['alice_admin', 'bob_engineer'].includes(u.username.toLowerCase());
          div.innerHTML = `
            <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px;">
              <div style="flex: 1; min-width: 0;">
                <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
                  <span style="font-weight: 600; font-size: 0.95rem; color: #f8fafc;">${u.username}</span>
                  ${isDemo ? '<span class="badge" style="font-size: 0.65rem; padding: 1px 5px; background: rgba(56,189,248,0.15); color: #38bdf8; border-color: rgba(56,189,248,0.3);">DEMO</span>' : ''}
                </div>
                <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 2px;">${u.full_name || 'Enrolled Subject'}</div>
              </div>
              <div style="display: flex; align-items: center; gap: 8px;">
                <span class="badge ${u.is_enrolled ? 'badge-live' : ''}" style="${u.is_enrolled ? '' : 'color: #f59e0b; border-color: #f59e0b;'}">
                  ${u.is_enrolled ? '✓ ENROLLED' : `PENDING (${u.enrollment_count}/3)`}
                </span>
                <button class="btn btn-secondary" onclick="deleteUserProfile('${u.username}')" title="Delete Profile '${u.username}'" style="padding: 4px 8px; font-size: 0.75rem; color: #f43f5e; border-color: rgba(244,63,94,0.35); display: flex; align-items: center; gap: 4px;">
                  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>
                  Delete
                </button>
              </div>
            </div>
          `;
          container.appendChild(div);
        });
      }
    }

    // Populate all username dropdown selects (Step 2 Enrollment, Phase 4 Login, Phase 4 Continuous Guard)
    const selects = [
      document.getElementById('enroll-username-select'),
      document.getElementById('auth-username'),
      document.getElementById('monitor-username-select')
    ];

    selects.forEach(sel => {
      if (!sel) return;
      const cur = sel.value;
      sel.innerHTML = '';

      if (cachedUsers.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.innerText = '-- No users registered --';
        sel.appendChild(opt);
        return;
      }

      cachedUsers.forEach(u => {
        const opt = document.createElement('option');
        opt.value = u.username;
        const statusLabel = u.is_enrolled ? '✓ Enrolled' : `⚠️ Pending (${u.enrollment_count}/3)`;
        opt.innerText = `${u.username} (${u.full_name || 'User'}) — ${statusLabel}`;
        sel.appendChild(opt);
      });

      // Priority selection: preferredUsername -> previous selection -> first user
      if (preferredUsername && cachedUsers.some(u => u.username === preferredUsername)) {
        sel.value = preferredUsername;
      } else if (cur && cachedUsers.some(u => u.username === cur)) {
        sel.value = cur;
      } else if (cachedUsers.length > 0) {
        sel.value = cachedUsers[0].username;
      }
    });

    updateAuthUserStatusHint();
    updateMonitorUserStatusHint();

  } catch (err) {
    console.error('Failed to load users:', err);
  }
}

function updateAuthUserStatusHint() {
  const hintEl = document.getElementById('auth-user-status-hint');
  const sel = document.getElementById('auth-username');
  if (!hintEl || !sel) return;

  const username = sel.value;
  if (!username) {
    hintEl.innerHTML = '<span style="color: #64748b; font-size: 0.75rem;">No user selected.</span>';
    return;
  }

  const user = cachedUsers.find(u => u.username === username);
  if (!user) {
    hintEl.innerHTML = '';
    return;
  }

  if (user.is_enrolled) {
    hintEl.innerHTML = `
      <div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); padding: 6px 10px; border-radius: 6px; font-size: 0.75rem; color: #34d399; display: flex; align-items: center; gap: 6px;">
        <span>✓ <strong>${user.username}</strong> is fully enrolled (${user.enrollment_count} samples recorded) & ready for Biometric AI verification.</span>
      </div>
    `;
  } else {
    hintEl.innerHTML = `
      <div style="background: rgba(245, 158, 11, 0.1); border: 1px solid rgba(245, 158, 11, 0.35); padding: 8px 10px; border-radius: 6px; font-size: 0.76rem; color: #fbbf24; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;">
        <span>⚠️ <strong>${user.username}</strong> has only completed ${user.enrollment_count}/3 enrollment samples.</span>
        <button type="button" class="btn btn-secondary" onclick="switchTab('tab-enrollment'); const s = document.getElementById('enroll-username-select'); if (s) s.value='${user.username}';" style="padding: 3px 8px; font-size: 0.72rem; color: #fbbf24; border-color: rgba(245,158,11,0.4); white-space: nowrap;">
          Complete Enrollment in Phase 3 →
        </button>
      </div>
    `;
  }
}

function updateMonitorUserStatusHint() {
  const hintEl = document.getElementById('monitor-user-status-hint');
  const sel = document.getElementById('monitor-username-select');
  if (!hintEl || !sel) return;

  const username = sel.value;
  const user = cachedUsers.find(u => u.username === username);
  if (!user) {
    hintEl.innerHTML = '';
    return;
  }

  if (user.is_enrolled) {
    hintEl.innerHTML = `<span style="color: #34d399; font-size: 0.72rem;">✓ Profile enrolled & ready for session monitoring.</span>`;
  } else {
    hintEl.innerHTML = `<span style="color: #f59e0b; font-size: 0.72rem;">⚠️ Profile pending enrollment (${user.enrollment_count}/3 samples).</span>`;
  }
}

async function deleteAllProfiles() {
  if (!confirm('Are you sure you want to delete ALL registered profiles and enrollment data?\n\nThis will reset user profiles and retrain the baseline model.')) {
    return;
  }
  try {
    const res = await fetch(`${API_BASE}/api/users`, { method: 'DELETE' });
    const data = await res.json();
    if (res.ok) {
      alert('✓ All user profiles have been deleted.');
      await loadUsers();
      await loadSystemStatus();
      await loadModelMetrics();
      await loadAuditLogs();
    } else {
      alert('Delete failed: ' + (data.detail || data.message || 'Error'));
    }
  } catch (err) {
    alert('Network error: ' + err);
  }
}

async function deleteUserProfile(username) {
  if (!confirm(`Are you sure you want to delete profile '${username}'?`)) {
    return;
  }
  try {
    const res = await fetch(`${API_BASE}/api/users/${encodeURIComponent(username)}`, { method: 'DELETE' });
    const data = await res.json();
    if (res.ok) {
      await loadUsers();
      await loadSystemStatus();
      await loadModelMetrics();
      await loadAuditLogs();
    } else {
      alert('Delete failed: ' + (data.detail || data.message || 'Error'));
    }
  } catch (err) {
    alert('Network error: ' + err);
  }
}

async function handleRegister(e) {
  e.preventDefault();
  const username = document.getElementById('reg-username').value.trim();
  const password = document.getElementById('reg-password').value;
  const fullname = document.getElementById('reg-fullname').value;

  try {
    const res = await fetch(`${API_BASE}/api/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password, full_name: fullname })
    });
    const data = await res.json();
    if (res.ok) {
      // Clear inputs
      document.getElementById('reg-username').value = '';
      document.getElementById('reg-password').value = '';
      document.getElementById('reg-fullname').value = '';

      // Reload users and immediately set new username as active selection
      await loadUsers(username);
      loadSystemStatus();

      // Scroll to Step 2 and focus
      const enrollInput = document.getElementById('enroll-input');
      if (enrollInput) {
        enrollInput.scrollIntoView({ behavior: 'smooth', block: 'center' });
        enrollInput.focus();
      }

      alert(`✓ User '${username}' successfully registered!\n\nNow complete Step 2 below (type the pangram and click the targets 3 times) to enroll your biometric profile for Phase 4 authentication.`);
    } else {
      alert(data.detail || 'Registration failed');
    }
  } catch (err) {
    alert('Network error: ' + err);
  }
}

async function submitEnrollmentSample() {
  const username = document.getElementById('enroll-username-select').value;
  if (!username) {
    alert('Please register or select a user to enroll.');
    return;
  }
  const payload = window.enrollCapture.getPayload();

  if (payload.keystroke_events.length < 10) {
    alert('Please type the full pangram phrase to capture sufficient cadence data.');
    return;
  }

  try {
    const res = await fetch(`${API_BASE}/api/enroll`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        username,
        keystroke_events: payload.keystroke_events,
        mouse_events: payload.mouse_events
      })
    });
    const data = await res.json();
    if (res.ok) {
      // Populate live metrics panel
      showEnrollmentMetrics(data);

      document.getElementById('enroll-input').value = '';
      window.enrollCapture.reset();
      document.getElementById('enroll-key-count').innerText = '0';
      await loadUsers(username);
      loadSystemStatus();
      loadModelMetrics();

      if (data.is_enrolled) {
        alert(`🎉 Profile '${username}' is now FULLY ENROLLED (3/3 samples)!\n\nThe Dual-Tier XGBoost classifier has been updated automatically. You can now switch to Phase 4 and authenticate with your unique cadence.`);
      } else {
        const remaining = data.needed_for_full_enrollment || 1;
        alert(`Sample recorded! (${data.enrollment_count}/3 completed). Please submit ${remaining} more sample${remaining > 1 ? 's' : ''} to finalize enrollment.`);
      }
    } else {
      alert(data.detail || 'Enrollment failed');
    }
  } catch (err) {
    alert('Enrollment error: ' + err);
  }
}

function showEnrollmentMetrics(data) {
  const panel = document.getElementById('enroll-metrics-panel');
  if (!panel) return;

  const f = data.features_extracted || {};
  const sc = data.sample_counts || {};

  const set = (id, val, decimals = 1) => {
    const el = document.getElementById(id);
    if (el) el.innerText = val !== undefined && val !== null ? (typeof val === 'number' ? val.toFixed(decimals) : val) : '--';
  };

  set('em-dwell-mean', f.dwell_mean);
  set('em-dwell-std', f.dwell_std);
  set('em-dwell-med', f.dwell_median);
  set('em-flight-ud', f.flight_ud_mean);
  set('em-flight-dd', f.flight_dd_mean);
  set('em-speed', f.typing_speed_cps, 2);
  set('em-pause', f.pause_frequency !== undefined ? (f.pause_frequency * 100).toFixed(1) : '--', 0);
  set('em-backspace', f.backspace_ratio !== undefined ? (f.backspace_ratio * 100).toFixed(1) : '--', 0);
  set('em-keys', sc.keystrokes, 0);
  set('em-sample-count', data.enrollment_count, 0);

  // Show panel with animation
  panel.style.display = 'block';
  panel.style.animation = 'none';
  panel.offsetHeight; // reflow
  panel.style.animation = 'fadeIn 0.4s ease-out';
}

async function handleLoginAuth(e) {
  e.preventDefault();
  const username = document.getElementById('auth-username').value;
  const password = document.getElementById('auth-password').value;
  const payload = window.authCapture.getPayload();

  const decisionBox = document.getElementById('auth-decision-result');

  if (!payload.keystroke_events || payload.keystroke_events.length === 0) {
    decisionBox.innerHTML = `
      <div style="background: rgba(245, 158, 11, 0.1); border: 1px solid #f59e0b; padding: 1rem; border-radius: 8px; color: #fbbf24; font-size: 0.85rem;">
        ⚠️ <strong>No biometric keystrokes recorded:</strong> Please click into the password field and type your password manually (or click one of the simulation shortcuts below) so your typing cadence can be verified.
      </div>
    `;
    return;
  }

  decisionBox.innerHTML = '<div style="color: var(--accent-cyan); font-size: 0.9rem; padding: 1rem 0;">Evaluating Dual-Tier Biometric AI (XGBoost + Anomaly Detector)...</div>';

  try {
    // Check if this run is from a simulated persona test
    const persona = window.authCapture.simulatedPersona;
    const groundTruth = persona ? (persona === 'fast' || persona === 'alice' ? 'genuine' : 'impostor') : 'unlabelled';

    const res = await fetch(`${API_BASE}/api/authenticate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        username,
        password,
        keystroke_events: payload.keystroke_events,
        mouse_events: payload.mouse_events,
        ground_truth_label: groundTruth
      })
    });
    const result = await res.json();
    renderAuthDecision(decisionBox, result);
    loadAuditLogs();
    loadSiameseShadowStats();
    // Reset simulated persona after execution
    window.authCapture.simulatedPersona = null;
  } catch (err) {
    decisionBox.innerHTML = `<div style="color: #f43f5e;">Authentication error: ${err}</div>`;
  }
}

function resetAuthForm() {
  const pwdInput = document.getElementById('auth-password');
  if (pwdInput) {
    pwdInput.value = '';
    pwdInput.focus();
  }
  if (window.authCapture) {
    window.authCapture.reset();
  }
  const countEl = document.getElementById('auth-key-count');
  const dwellEl = document.getElementById('auth-live-dwell');
  const flightEl = document.getElementById('auth-live-flight');
  if (countEl) countEl.innerText = '0';
  if (dwellEl) dwellEl.innerText = '--';
  if (flightEl) flightEl.innerText = '--';

  const decisionBox = document.getElementById('auth-decision-result');
  if (decisionBox) {
    decisionBox.innerHTML = `
      <p style="color: #64748b; font-size: 0.85rem; padding: 2rem 0; text-align: center;">
        Awaiting authentication attempt... Type credentials on the left or select a simulation shortcut to evaluate.
      </p>
    `;
  }
}

function renderAuthDecision(container, res) {
  let styleClass = 'decision-granted';
  let badgeColor = '#10b981';
  let title = 'ACCESS GRANTED';
  let icon = '✓';

  if (res.decision === 'STEP_UP_2FA') {
    styleClass = 'decision-stepup';
    badgeColor = '#f59e0b';
    title = 'STEP-UP 2FA REQUIRED';
    icon = '⚠';
  } else if (res.decision === 'DENIED') {
    styleClass = 'decision-denied';
    badgeColor = '#f43f5e';
    title = 'ACCESS DENIED';
    icon = '✕';
  }

  container.innerHTML = `
    <div class="decision-card ${styleClass}">
      <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 12px;">
        <div>
          <span style="font-size: 1.25rem; font-weight: 700; color: ${badgeColor}; display: flex; align-items: center; gap: 8px;">
            ${icon} ${title}
          </span>
          <p style="font-size: 0.85rem; color: #cbd5e1; margin-top: 4px;">${res.decision_message || res.reason || ''}</p>
          ${(res.decision_message || res.reason || '').toLowerCase().includes('not enrolled') ? `
            <button class="btn btn-secondary" onclick="switchTab('tab-enrollment')" style="margin-top: 8px; padding: 5px 12px; font-size: 0.78rem; color: #fbbf24; border-color: rgba(245,158,11,0.4);">
              Go to Profile Enrollment (Step 2) →
            </button>
          ` : ''}
        </div>
        <div style="text-align: right;">
          <div style="font-size: 1.5rem; font-weight: 700; font-family: var(--font-mono); color: ${badgeColor};">
            ${res.trust_score !== undefined ? res.trust_score + '%' : '--'}
          </div>
          <div style="font-size: 0.7rem; color: #94a3b8; text-transform: uppercase;">Biometric Trust Score</div>
        </div>
      </div>

      <div class="${res.siamese_verification?.available ? 'grid-4' : 'grid-3'}" style="margin-top: 16px;">
        <div class="metric-box">
          <div class="metric-label">Anomaly Score</div>
          <div class="metric-val" style="color: ${badgeColor}; font-size: 1.15rem;">${res.anomaly_score !== undefined ? res.anomaly_score : '--'}</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Risk Level</div>
          <div class="metric-val" style="color: ${badgeColor}; font-size: 0.95rem; font-weight: 700; white-space: nowrap;">${res.risk_level || 'UNKNOWN'}</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">XGBoost Match</div>
          <div class="metric-val" style="font-size: 0.95rem; color: ${(res.decision === 'GRANTED' || res.xgb_verification?.is_identity_match) ? '#34d399' : '#f59e0b'}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">
            ${(res.decision === 'GRANTED' || res.xgb_verification?.is_identity_match)
              ? `MATCHED (${res.username || res.xgb_verification?.predicted_user || 'Verified'})` 
              : (res.xgb_verification?.predicted_user && !res.xgb_verification.predicted_user.startsWith('user_') 
                  ? `MISMATCH (${res.xgb_verification.predicted_user})` 
                  : 'MISMATCH (Impostor)')}
          </div>
        </div>
        ${res.siamese_verification?.available ? `
        <div class="metric-box">
          <div class="metric-label" title="Phase 2 Controlled Shadow Validation - Non-blocking diagnostic">Siamese MLP (Shadow)</div>
          <div class="metric-val" style="font-size: 0.95rem; color: ${res.siamese_verification.is_match ? '#c084fc' : '#f43f5e'}; white-space: nowrap;">
            ${(res.siamese_verification.similarity_score * 100).toFixed(1)}% (${res.siamese_verification.is_match ? 'MATCH' : 'MISMATCH'})
          </div>
          <div style="font-size: 0.65rem; color: #94a3b8; margin-top: 2px;">tau=${res.siamese_verification.threshold || 0.9888} (Median)</div>
        </div>` : ''}
      </div>


      ${res.comparison && res.comparison.has_baseline ? `
        <!-- Biometric Profile Overlap Section -->
        <div style="margin-top: 18px; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 14px;">
          <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 12px; flex-wrap: wrap; gap: 8px;">
            <div>
              <div style="font-size: 0.88rem; font-weight: 700; color: #f8fafc; display: flex; align-items: center; gap: 8px;">
                <span>📊 BIOMETRIC PROFILE OVERLAP: YOU vs ORIGINAL BASELINE</span>
              </div>
              <div style="font-size: 0.74rem; color: #94a3b8; margin-top: 2px;">
                Visual congruence between your current typing attempt and ${res.username}'s enrolled baseline
              </div>
            </div>
            <div style="display: flex; align-items: center; gap: 8px;">
              <span class="badge" style="background: ${res.comparison.overall_overlap_pct >= 75 ? 'rgba(16,185,129,0.15)' : (res.comparison.overall_overlap_pct >= 50 ? 'rgba(245,158,11,0.15)' : 'rgba(244,63,94,0.15)')}; border-color: ${badgeColor}; color: ${badgeColor}; font-size: 0.78rem; font-weight: 700;">
                ${res.comparison.overall_overlap_pct}% Overlap Match
              </span>
            </div>
          </div>

          <!-- Color Legend -->
          <div style="display: flex; gap: 16px; margin-bottom: 12px; font-size: 0.74rem; background: rgba(0,0,0,0.22); padding: 8px 12px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.05); flex-wrap: wrap;">
            <div style="display: flex; align-items: center; gap: 6px;">
              <span style="display: inline-block; width: 12px; height: 12px; border-radius: 2px; background: rgba(56, 189, 248, 0.25); border: 2px solid #38bdf8;"></span>
              <span style="color: #cbd5e1;">Original Profile (Baseline Mean)</span>
            </div>
            <div style="display: flex; align-items: center; gap: 6px;">
              <span style="display: inline-block; width: 12px; height: 12px; border-radius: 2px; background: ${badgeColor}33; border: 2px solid ${badgeColor};"></span>
              <span style="color: #cbd5e1;">Current Attempt (Your Cadence)</span>
            </div>
          </div>

          <!-- Canvas Graph Container -->
          <div style="background: rgba(10, 14, 23, 0.65); border: 1px solid rgba(255,255,255,0.07); border-radius: 8px; padding: 12px 8px; margin-bottom: 14px;">
            <canvas id="auth-overlap-canvas" style="width: 100%; height: 290px; display: block;"></canvas>
          </div>

          <!-- Feature-by-Feature Difference Breakdown -->
          <div style="margin-top: 14px;">
            <div style="font-size: 0.78rem; font-weight: 700; color: #94a3b8; margin-bottom: 8px; text-transform: uppercase; letter-spacing: 0.05em; display: flex; justify-content: space-between;">
              <span>Biometric Difference & Overlap Breakdown</span>
              <span>Metric Congruence</span>
            </div>
            <div id="auth-comparison-metrics-list" style="display: flex; flex-direction: column; gap: 8px;"></div>
          </div>
        </div>
      ` : ''}

      <div style="margin-top: 14px; padding-top: 10px; border-top: 1px solid rgba(255,255,255,0.06); display: flex; justify-content: flex-end;">
        <button class="btn btn-secondary" onclick="resetAuthForm()" style="padding: 6px 14px; font-size: 0.8rem; display: flex; align-items: center; gap: 6px;">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>
          Try Again / Retry
        </button>
      </div>
    </div>
  `;

  if (res.comparison && res.comparison.has_baseline) {
    const canvas = document.getElementById('auth-overlap-canvas');
    if (canvas) {
      BiometricVisualizer.drawBiometricOverlapGraph(canvas, res.comparison, res.decision);
    }
    const metricsContainer = document.getElementById('auth-comparison-metrics-list');
    if (metricsContainer) {
      BiometricVisualizer.renderComparisonBreakdown(metricsContainer, res.comparison, res.decision);
    }
  }
}

// Continuous Monitor Check
async function checkContinuousSession() {
  const username = document.getElementById('monitor-username-select').value;
  const payload = window.monitorCapture.getPayload();
  const monitorStatusBox = document.getElementById('monitor-status-box');

  if (payload.keystroke_events.length < 5) {
    alert('Please type a sentence or move your mouse in the secure session field to evaluate.');
    return;
  }

  try {
    const res = await fetch(`${API_BASE}/api/continuous_monitor`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        username,
        keystroke_events: payload.keystroke_events,
        mouse_events: payload.mouse_events
      })
    });
    const result = await res.json();
    renderContinuousResult(monitorStatusBox, result);
    loadAuditLogs();
    window.monitorCapture.reset();
  } catch (err) {
    alert('Monitor error: ' + err);
  }
}

function renderContinuousResult(container, res) {
  let badgeColor = '#10b981';
  if (res.decision === 'STEP_UP_2FA') badgeColor = '#f59e0b';
  else if (res.decision === 'DENIED') badgeColor = '#f43f5e';

  container.innerHTML = `
    <div style="padding: 1rem; border-radius: var(--radius-md); background: rgba(0,0,0,0.4); border: 1px solid ${badgeColor};">
      <div style="display: flex; justify-content: space-between; align-items: center;">
        <span style="font-weight: 700; color: ${badgeColor}; font-size: 1.1rem;">
          SESSION STATUS: ${res.decision}
        </span>
        <span class="badge" style="color: ${badgeColor}; border-color: ${badgeColor};">
          TRUST ${res.trust_score}%
        </span>
      </div>
      <p style="font-size: 0.85rem; color: #cbd5e1; margin-top: 6px;">${res.decision_message || ''}</p>
      <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 4px; font-family: var(--font-mono);">
        Anomaly Score: ${res.anomaly_score} | Risk: ${res.risk_level}
      </div>
    </div>
  `;
}

// Seed Demo Profiles
async function seedDemo() {
  const btn = document.getElementById('btn-seed-demo');
  btn.disabled = true;
  btn.innerText = 'Seeding Profiles...';
  try {
    const res = await fetch(`${API_BASE}/api/seed_demo`, { method: 'POST' });
    const data = await res.json();
    alert('Enrolled 2 Demo Profiles:\n1. alice_admin (Fast typist, 82ms dwell)\n2. bob_engineer (Methodical typist, 155ms dwell)\nPassword for alice_admin: password123\nPassword for bob_engineer: securepass456');
    await loadUsers();
    await loadSystemStatus();
  } catch (err) {
    alert('Failed to seed: ' + err);
  } finally {
    btn.disabled = false;
    btn.innerText = 'Seed Demo Profiles';
  }
}

// Simulate Typing Personas
function simulateTyping(persona) {
  const userSelect = document.getElementById('auth-username');
  const targetUser = userSelect && userSelect.value ? userSelect.value : 'selected user';

  const pwdInput = document.getElementById('auth-password');
  let phrase = pwdInput.value.trim();
  if (!phrase) {
    if (targetUser.toLowerCase().includes('bob')) {
      phrase = 'securepass456';
    } else {
      phrase = 'password123';
    }
    pwdInput.value = phrase;
  }
  window.authCapture.reset();
  window.authCapture.simulatedPersona = persona;

  let t = performance.now();
  let dwellMean = 82;
  let flightMean = 95;

  if (persona === 'impostor') {
    dwellMean = 275; // Sluggish, hesitant hunt-and-peck typist
    flightMean = 410;
  } else if (persona === 'bot') {
    dwellMean = 2; // Superhuman programmatic replay attack
    flightMean = 3;
  }

  for (let ch of phrase) {
    const press = t;
    const dwell = Math.max(1, dwellMean + (persona === 'bot' ? 0 : (Math.random() * 14 - 7)));
    const release = press + dwell;
    window.authCapture.keystrokeEvents.push({ type: 'keydown', key: ch, code: `Key${ch.toUpperCase()}`, timestamp: press });
    window.authCapture.keystrokeEvents.push({ type: 'keyup', key: ch, code: `Key${ch.toUpperCase()}`, timestamp: release });
    const flight = Math.max(1, flightMean + (persona === 'bot' ? 0 : (Math.random() * 18 - 9)));
    t = release + flight;
  }

  // Update live feedback ribbon
  const countEl = document.getElementById('auth-key-count');
  const dwellEl = document.getElementById('auth-live-dwell');
  const flightEl = document.getElementById('auth-live-flight');
  if (countEl) countEl.innerText = phrase.length;
  if (dwellEl) dwellEl.innerText = Math.round(dwellMean);
  if (flightEl) flightEl.innerText = Math.round(flightMean);

  const desc = (persona === 'alice' || persona === 'fast')
    ? 'Fast Typist (~82ms Dwell, 95ms Flight)' 
    : persona === 'impostor' 
      ? 'Slow Impostor (~275ms Dwell, 410ms Flight)' 
      : 'Automated Bot Attack (~2ms Dwell, 3ms Flight)';

  const decisionBox = document.getElementById('auth-decision-result');
  if (decisionBox) {
    decisionBox.innerHTML = `
      <div style="background: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.25); padding: 1rem; border-radius: 8px; font-size: 0.85rem; color: #cbd5e1;">
        Loaded <strong>${desc}</strong> cadence for <code>${targetUser}</code>.<br/>
        Click <strong style="color: #38bdf8;">"Authenticate User"</strong> above to evaluate!
      </div>
    `;
  }
}

async function loadAuditLogs() {
  try {
    const res = await fetch(`${API_BASE}/api/logs`);
    const logs = await res.json();
    const tbody = document.getElementById('audit-logs-tbody');
    if (!tbody) return;
    tbody.innerHTML = '';

    if (logs.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" style="text-align: center; color: #64748b; padding: 1.5rem;">No authentication logs recorded yet.</td></tr>';
      return;
    }

    logs.forEach(l => {
      let badgeClass = 'badge-live';
      if (l.decision === 'STEP_UP_2FA') badgeClass = 'badge-stepup';
      else if (l.decision === 'DENIED') badgeClass = 'badge-denied';

      const tr = document.createElement('tr');
      tr.style.borderBottom = '1px solid rgba(255,255,255,0.04)';
      tr.innerHTML = `
        <td style="padding: 10px; font-family: var(--font-mono); font-size: 0.75rem; color: #64748b;">${l.id}</td>
        <td style="padding: 10px; font-weight: 600;">${l.username}</td>
        <td style="padding: 10px; font-size: 0.8rem; color: #94a3b8;">${l.event_type}</td>
        <td style="padding: 10px;">
          <span class="badge" style="
            background: ${l.decision === 'GRANTED' ? 'rgba(16,185,129,0.15)' : l.decision === 'STEP_UP_2FA' ? 'rgba(245,158,11,0.15)' : 'rgba(244,63,94,0.15)'};
            color: ${l.decision === 'GRANTED' ? '#34d399' : l.decision === 'STEP_UP_2FA' ? '#fbbf24' : '#f87171'};
            border-color: currentColor;
          ">${l.decision}</span>
        </td>
        <td style="padding: 10px; font-family: var(--font-mono);">${l.confidence_score ? l.confidence_score + '%' : '--'}</td>
        <td style="padding: 10px; font-family: var(--font-mono);">${l.anomaly_score !== null ? l.anomaly_score : '--'}</td>
        <td style="padding: 10px; font-size: 0.75rem; color: #64748b;">${new Date(l.timestamp).toLocaleTimeString()}</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error('Failed to load logs:', err);
  }
}

// Phase 2: Siamese MLP Shadow Validation Stats & Diagnostic Logs
async function loadSiameseShadowStats() {
  try {
    const res = await fetch(`${API_BASE}/api/model/siamese/shadow_stats`);
    if (!res.ok) return;
    const data = await res.json();

    const threshEl = document.getElementById('shadow-stat-threshold');
    const aggEl = document.getElementById('shadow-stat-aggregation');
    const totalEl = document.getElementById('shadow-stat-total');
    const agreeEl = document.getElementById('shadow-stat-agreement');
    const labelledEl = document.getElementById('shadow-stat-labelled');
    const unlabelledEl = document.getElementById('shadow-stat-unlabelled');

    if (threshEl) threshEl.innerText = data.operating_threshold !== undefined ? data.operating_threshold : '0.9888';
    if (aggEl) aggEl.innerText = data.gallery_aggregation ? (data.gallery_aggregation.toUpperCase() + ' Similarity') : 'Median Similarity';
    if (totalEl) totalEl.innerText = data.total_evaluations !== undefined ? data.total_evaluations : '--';
    if (agreeEl) agreeEl.innerText = data.agreement_rate_pct !== undefined ? `${data.agreement_rate_pct}%` : '--%';
    if (labelledEl) labelledEl.innerText = `${data.verified_genuine_count || 0} / ${data.verified_impostor_count || 0}`;
    if (unlabelledEl) unlabelledEl.innerText = data.unlabelled_count !== undefined ? data.unlabelled_count : '--';

    // Empirical metrics
    const msgEl = document.getElementById('shadow-empirical-message');
    const valsBox = document.getElementById('shadow-empirical-values');
    const farEl = document.getElementById('shadow-emp-far');
    const frrEl = document.getElementById('shadow-emp-frr');

    if (data.empirical_metrics && data.empirical_metrics.sufficient_labelled_data) {
      if (valsBox) valsBox.style.display = 'flex';
      if (farEl) farEl.innerText = `${data.empirical_metrics.far_pct}%`;
      if (frrEl) frrEl.innerText = `${data.empirical_metrics.frr_pct}%`;
      if (msgEl) msgEl.innerText = data.empirical_metrics.message;
    } else {
      if (valsBox) valsBox.style.display = 'none';
      if (msgEl) msgEl.innerText = data.empirical_metrics ? data.empirical_metrics.message : 'Awaiting sufficient labelled data.';
    }

    // Populate recent shadow logs table
    const tbody = document.getElementById('shadow-logs-tbody');
    if (!tbody) return;

    if (!data.recent_evaluations || data.recent_evaluations.length === 0) {
      tbody.innerHTML = '<tr><td colspan="9" style="text-align: center; color: #64748b; padding: 1rem;">No shadow evaluations recorded yet. Authenticate in Phase 4 to observe diagnostic logging.</td></tr>';
      return;
    }

    tbody.innerHTML = '';
    data.recent_evaluations.forEach(r => {
      const isMatch = Boolean(r.predicted_match);
      const isDecisionGranted = r.existing_decision === 'GRANTED';
      const agreement = (isMatch && isDecisionGranted) || (!isMatch && !isDecisionGranted);

      const tr = document.createElement('tr');
      tr.style.borderBottom = '1px solid rgba(255,255,255,0.04)';
      tr.innerHTML = `
        <td style="padding: 8px; font-family: var(--font-mono); font-size: 0.72rem; color: #64748b;">${new Date(r.timestamp).toLocaleTimeString()}</td>
        <td style="padding: 8px; font-weight: 600;">${r.claimed_user}</td>
        <td style="padding: 8px; font-family: var(--font-mono); color: ${isMatch ? '#c084fc' : '#f43f5e'};">
          ${(r.similarity_score !== null && r.similarity_score !== undefined) ? (r.similarity_score * 100).toFixed(1) + '%' : '--'}
        </td>
        <td style="padding: 8px; font-family: var(--font-mono); color: #38bdf8;">${r.gallery_size}</td>
        <td style="padding: 8px; font-size: 0.75rem; color: #94a3b8;">${r.aggregation_method}</td>
        <td style="padding: 8px;">
          <span class="badge" style="
            background: ${isMatch ? 'rgba(192,132,252,0.15)' : 'rgba(244,63,94,0.15)'};
            color: ${isMatch ? '#c084fc' : '#f87171'};
            border-color: currentColor;
            padding: 1px 6px;
            font-size: 0.7rem;
          ">${isMatch ? 'MATCH' : 'MISMATCH'}</span>
        </td>
        <td style="padding: 8px;">
          <span class="badge" style="
            background: ${r.existing_decision === 'GRANTED' ? 'rgba(16,185,129,0.15)' : r.existing_decision === 'STEP_UP_2FA' ? 'rgba(245,158,11,0.15)' : 'rgba(244,63,94,0.15)'};
            color: ${r.existing_decision === 'GRANTED' ? '#34d399' : r.existing_decision === 'STEP_UP_2FA' ? '#fbbf24' : '#f87171'};
            border-color: currentColor;
            padding: 1px 6px;
            font-size: 0.7rem;
          ">${r.existing_decision}</span>
        </td>
        <td style="padding: 8px;">
          <span style="font-weight: 700; color: ${agreement ? '#34d399' : '#f59e0b'};">
            ${agreement ? '✓ Agree' : '⚠ Disagree'}
          </span>
        </td>
        <td style="padding: 8px;">
          <span style="font-size: 0.7rem; color: ${r.ground_truth_label === 'genuine' ? '#34d399' : r.ground_truth_label === 'impostor' ? '#f43f5e' : '#64748b'};">
            ${r.ground_truth_label}
          </span>
        </td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error('Failed to load Siamese shadow stats:', err);
  }
}
