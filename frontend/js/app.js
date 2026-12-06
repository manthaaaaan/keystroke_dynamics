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
  initVisualGestureStudio();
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

  // Privacy protection: Stop camera stream if user navigates away from Visual Gesture, Face Verification, or Unified tab
  if (targetId !== 'tab-gesture' && window.visualGestureEngine && window.visualGestureEngine.isRunning) {
    window.visualGestureEngine.stop();
  }
  if (targetId !== 'tab-face' && window.faceStudio && window.faceStudio.isRunning) {
    window.faceStudio.stopCamera();
  }
  if (targetId !== 'tab-unified' && window.unifiedUI) {
    window.unifiedUI.stopSession();
  }

  // Always sync latest state across tabs
  const usersLoadPromise = loadUsers();
  loadSystemStatus();
  if (targetId === 'tab-model') {
    loadModelMetrics();
    loadSiameseShadowStats();
  } else if (targetId === 'tab-logs') {
    loadAuditLogs();
  } else if (targetId === 'tab-face') {
    if (window.faceStudio) {
      window.faceStudio.onTabActivated();
    }
  } else if (targetId === 'tab-unified') {
    if (window.unifiedUI) {
      usersLoadPromise.finally(() => {
        if (window.unifiedUI) {
          window.unifiedUI.onTabActivated();
        }
      });
    }
  } else if (targetId === 'tab-gesture') {
    mountGestureModules('standalone');
    const userSel = document.getElementById('gesture-active-user-select') || document.getElementById('gesture-enroll-user');
    const u = userSel && userSel.value ? userSel.value : 'alice_admin';
    loadUserVisualGestureTemplates(u);
    loadVisualGestureLogs();
    if (typeof navigateToGestureScreen === 'function') {
      navigateToGestureScreen('gesture-screen-landing');
    }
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
    if (!res.ok) {
      throw new Error(`Status HTTP ${res.status}`);
    }
    const data = await res.json();
    const setStatusText = (id, text) => {
      const el = document.getElementById(id);
      if (el) el.innerText = text;
    };
    setStatusText('status-model-type', data.model_type || 'XGBoost');
    setStatusText('status-dl-type', data.siamese_model_loaded ? 'Siamese MLP' : 'Offline');
    setStatusText('status-accuracy', data.model_accuracy ? `${(data.model_accuracy * 100).toFixed(1)}%` : '--');
    setStatusText('status-users-count', data.total_registered_users);
    setStatusText('status-enrolled-count', data.enrolled_users);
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
                ${u.is_enrolled ? '<span class="badge badge-live">✓ ENROLLED</span>' : ''}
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

    // Populate all username dropdown selects (Step 2 Enrollment, Phase 4 Login, Phase 4 Continuous Guard, Phase 2.2 Gesture, Phase F Face, Phase U Unified)
    const selects = [
      document.getElementById('enroll-username-select'),
      document.getElementById('auth-username'),
      document.getElementById('monitor-username-select'),
      document.getElementById('gesture-enroll-user'),
      document.getElementById('gesture-active-user-select'),
      document.getElementById('face-active-user-select'),
      document.getElementById('unified-user-select')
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
        opt.innerText = u.is_enrolled
          ? `${u.username} (${u.full_name || 'User'}) — ✓ Enrolled`
          : `${u.username} (${u.full_name || 'User'})`;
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

// ============================================================================
// Phase 2.1: Visual Gesture Studio Integration
// ============================================================================

window.visualGestureEngine = null;

// ============================================================================
// Visual Gesture Studio — Authentication-First UX Architecture & State Machine
// ============================================================================

const PRESET_PATTERNS = {
  DOUBLE_BLINK: {
    id: "DOUBLE_BLINK",
    name: "Double Blink Signature",
    token: "DOUBLE_BLINK",
    sequence: ["DOUBLE_BLINK"],
    desc: "Blink twice.",
    icon: "👀"
  },
  TRIPLE_BLINK: {
    id: "TRIPLE_BLINK",
    name: "Triple Blink Signature",
    token: "TRIPLE_BLINK",
    sequence: ["TRIPLE_BLINK"],
    desc: "Blink three times.",
    icon: "⚡"
  },
  OPEN_PALM: {
    id: "OPEN_PALM",
    name: "Open Palm Signature",
    token: "OPEN_PALM",
    sequence: ["OPEN_PALM"],
    desc: "Show an open palm.",
    icon: "🖐️"
  },
  INDEX_FINGER_RAISED: {
    id: "INDEX_FINGER_RAISED",
    name: "Index Finger Signature",
    token: "INDEX_FINGER_RAISED",
    sequence: ["INDEX_FINGER_RAISED"],
    desc: "Raise the index finger.",
    icon: "☝️"
  }
};

// Global Visual Gesture Controller State
let activeGestureScreen = 'gesture-screen-landing';
let currentActiveGestureUser = 'alice_admin';

// Workflow A: Create New Signature State
let createEnrollMode = 'preset';
let createSelectedPreset = 'DOUBLE_BLINK';
let createCustomSequence = ["DOUBLE_BLINK", "OPEN_PALM"];
let createTargetSequence = ["DOUBLE_BLINK"];
let isCreateEnrolling = false;
let createCurrentAttempt = 0;
let createSuccessfulAttempts = [];
let createActiveStepIndex = 0;
let createAttemptTokens = [];
let createAttemptTimestamps = [];

// Workflow B: Update Existing Signature State
let activeUpdateTemplate = null;
let activeUpdateAuthToken = null; // Mandatory one-time token issued upon successful verification
let isUpdateVerifying = false;
let updateVerifyStepIndex = 0;
let updateVerifyTokens = [];
let updateVerifyTimestamps = [];

let modifyEnrollMode = 'preset';
let modifySelectedPreset = 'DOUBLE_BLINK';
let modifyCustomSequence = ["DOUBLE_BLINK", "OPEN_PALM"];
let modifyTargetSequence = ["DOUBLE_BLINK"];
let isModifyEnrolling = false;
let modifyCurrentAttempt = 0;
let modifySuccessfulAttempts = [];
let modifyActiveStepIndex = 0;
let modifyAttemptTokens = [];
let modifyAttemptTimestamps = [];

// Workflow C: Test Authentication State
let isTestVerifying = false;
let isTestSubmitting = false;
let testVerifyTimeoutTimer = null;
let activeTestTemplate = null;
let testVerifyStepIndex = 0;
let testVerifyTokens = [];
let testVerifyTimestamps = [];

const GESTURE_METADATA = {
  DOUBLE_BLINK: {
    icon: '👀',
    name: 'Double Blink',
    instruction: 'Blink twice in rapid succession.'
  },
  TRIPLE_BLINK: {
    icon: '⚡',
    name: 'Triple Blink',
    instruction: 'Blink three times in rapid succession.'
  },
  OPEN_PALM: {
    icon: '🖐️',
    name: 'Open Palm',
    instruction: 'Show an open palm with all 5 fingers spread.'
  },
  INDEX_FINGER_RAISED: {
    icon: '☝️',
    name: 'Index Finger Raised',
    instruction: 'Raise your index finger with other fingers folded.'
  }
};

function updateCameraOverlay({
  token,
  stepIndex = 0,
  totalSteps = 1,
  mode = 'preset',
  attempt = 1,
  feedbackText = null,
  feedbackState = 'idle' // 'idle' | 'matched' | 'failed' | 'calibrating'
}) {
  const iconEl = document.getElementById('overlay-gesture-icon');
  const titleEl = document.getElementById('overlay-gesture-title');
  const textEl = document.getElementById('overlay-instruction-text');
  const badgeEl = document.getElementById('overlay-step-badge');
  const promptEl = document.getElementById('overlay-feedback-prompt');
  const cardEl = document.getElementById('gesture-instruction-card');

  // Attempt indicator in top HUD
  const attemptLabel = document.getElementById('gesture-overlay-attempt-label');
  if (attemptLabel) {
    attemptLabel.textContent = `Attempt ${attempt} of 3`;
  }
  [1, 2, 3].forEach(num => {
    const dot = document.getElementById(`dot-attempt-${num}`);
    if (dot) {
      dot.classList.remove('active', 'completed');
      if (num < attempt) {
        dot.classList.add('completed');
      } else if (num === attempt) {
        dot.classList.add('active');
      }
    }
  });

  const meta = GESTURE_METADATA[token] || {
    icon: '✨',
    name: token || 'Target Gesture',
    instruction: 'Perform the indicated biometric gesture in view.'
  };

  if (iconEl) iconEl.textContent = meta.icon;
  if (titleEl) titleEl.textContent = meta.name;
  if (textEl) textEl.textContent = meta.instruction;

  if (badgeEl) {
    if (mode === 'preset') {
      badgeEl.innerHTML = `<span>🎯 PRESET GESTURE</span><span style="color:var(--text-dim);">• Single Action</span>`;
    } else {
      badgeEl.innerHTML = `<span>⚙️ CUSTOM SEQUENCE</span><span style="color:var(--text-dim);">• Step ${stepIndex + 1} of ${totalSteps}</span>`;
    }
  }

  if (cardEl) {
    cardEl.classList.remove('state-matched', 'state-failed', 'state-calibrating');
    if (feedbackState === 'matched') cardEl.classList.add('state-matched');
    else if (feedbackState === 'failed') cardEl.classList.add('state-failed');
    else if (feedbackState === 'calibrating') cardEl.classList.add('state-calibrating');
  }

  if (promptEl) {
    if (feedbackState === 'matched') {
      promptEl.style.color = '#34d399';
      promptEl.innerHTML = feedbackText || '✓ Gesture Matched! Hold cadence...';
    } else if (feedbackState === 'failed') {
      promptEl.style.color = '#f87171';
      promptEl.innerHTML = feedbackText || '✕ Gesture mismatch. Resetting attempt...';
    } else if (feedbackState === 'calibrating') {
      promptEl.style.color = '#fbbf24';
      promptEl.innerHTML = feedbackText || '⏱️ Calibrating neutral eye baseline... (hold steady)';
    } else {
      promptEl.style.color = 'var(--accent-cyan)';
      promptEl.innerHTML = feedbackText || '⚡ Perform gesture clearly in front of the camera';
    }
  }
}

function getActiveGestureUser() {
  const unifiedTab = document.getElementById('tab-unified');
  const unifiedSel = document.getElementById('unified-user-select');
  if (unifiedTab && unifiedTab.classList.contains('active') && unifiedSel && unifiedSel.value) {
    return unifiedSel.value.trim();
  }
  const activeSel = document.getElementById('gesture-active-user-select');
  if (activeSel && activeSel.value) return activeSel.value.trim();
  const legacySel = document.getElementById('gesture-enroll-user');
  if (legacySel && legacySel.value) return legacySel.value.trim();
  return currentActiveGestureUser || 'alice_admin';
}

function mountCameraTo(targetMountId) {
  const mount = document.getElementById(targetMountId);
  const cam = document.getElementById('gesture-camera-viewport');
  if (mount && cam) {
    mount.appendChild(cam);
  }
}

function mountGestureModules(mode = 'standalone') {
  const pairs = mode === 'unified'
    ? [
        ['gesture-error-banner', 'unified-gesture-error-mount'],
        ['gesture-create-module-root', 'unified-gesture-enroll-mount'],
        ['gesture-update-select-module-root', 'unified-gesture-update-select-mount'],
        ['gesture-update-verify-module-root', 'unified-gesture-update-verify-mount'],
        ['gesture-update-enroll-module-root', 'unified-gesture-update-enroll-mount'],
        ['gesture-logs-module-root', 'unified-gesture-logs-mount']
      ]
    : [
        ['gesture-error-banner', 'gesture-error-standalone-mount'],
        ['gesture-create-module-root', 'gesture-create-standalone-mount'],
        ['gesture-update-select-module-root', 'gesture-update-select-standalone-mount'],
        ['gesture-update-verify-module-root', 'gesture-update-verify-standalone-mount'],
        ['gesture-update-enroll-module-root', 'gesture-update-enroll-standalone-mount'],
        ['gesture-logs-module-root', 'gesture-logs-standalone-mount']
      ];

  for (const [moduleId, mountId] of pairs) {
    const moduleEl = document.getElementById(moduleId);
    const mountEl = document.getElementById(mountId);
    if (moduleEl && mountEl && moduleEl.parentElement !== mountEl) {
      mountEl.appendChild(moduleEl);
    }
  }
}

async function startStudioCamera() {
  const video = document.getElementById('gesture-video');
  const canvas = document.getElementById('gesture-canvas');
  if (window.visualGestureEngine && !window.visualGestureEngine.isRunning) {
    try {
      await window.visualGestureEngine.start(video, canvas);
    } catch (err) {
      console.error('Camera startup failed:', err);
    }
  }
}

function stopStudioCamera() {
  if (window.visualGestureEngine && window.visualGestureEngine.isRunning) {
    window.visualGestureEngine.stop();
  }
}

function updateCameraButtonsState(isRunning) {
  const prefixes = ['create', 'update-verify', 'modify', 'test'];
  prefixes.forEach(p => {
    const startBtn = document.getElementById(`btn-${p}-cam-start`);
    const stopBtn = document.getElementById(`btn-${p}-cam-stop`);
    if (startBtn) startBtn.disabled = isRunning;
    if (stopBtn) stopBtn.disabled = !isRunning;
  });
}

function navigateToGestureScreen(screenId) {
  // Always stop camera when switching screens to preserve hardware & privacy
  stopStudioCamera();

  // Reset active in-flight states
  isCreateEnrolling = false;
  isUpdateVerifying = false;
  isModifyEnrolling = false;
  isTestVerifying = false;
  isTestSubmitting = false;
  if (testVerifyTimeoutTimer) {
    clearTimeout(testVerifyTimeoutTimer);
    testVerifyTimeoutTimer = null;
  }

  const isUnified = Boolean(document.getElementById('tab-unified')?.classList.contains('active'));

  if (isUnified) {
    const selectMount = document.getElementById('unified-gesture-update-select-mount');
    const verifyMount = document.getElementById('unified-gesture-update-verify-mount');
    const enrollMount = document.getElementById('unified-gesture-update-enroll-mount');

    if (screenId === 'gesture-screen-update-enroll' && !activeUpdateAuthToken) {
      alert('Security violation: Prior signature verification is required before editing.');
      navigateToGestureScreen('gesture-screen-update-select');
      return;
    }

    if (selectMount && verifyMount && enrollMount) {
      if (screenId === 'gesture-screen-update-select' || screenId === 'gesture-screen-landing') {
        selectMount.style.display = 'block';
        verifyMount.style.display = 'none';
        enrollMount.style.display = 'none';
      } else if (screenId === 'gesture-screen-update-verify') {
        selectMount.style.display = 'none';
        verifyMount.style.display = 'block';
        enrollMount.style.display = 'none';
      } else if (screenId === 'gesture-screen-update-enroll') {
        selectMount.style.display = 'none';
        verifyMount.style.display = 'none';
        enrollMount.style.display = 'block';
      }
    }
  } else {
    // Toggle active class on screens (pure CSS visibility, no inline display fighting)
    document.querySelectorAll('.gesture-screen').forEach(scr => {
      scr.classList.remove('active');
    });

    const target = document.getElementById(screenId);
    if (!target) return;

    target.classList.add('active');
  }
  activeGestureScreen = screenId;

  const currentUser = getActiveGestureUser();

  // Route-specific screen initialization
  if (screenId === 'gesture-screen-landing') {
    loadUserVisualGestureTemplates(currentUser);
    loadVisualGestureLogs();
  } else if (screenId === 'gesture-screen-create-new') {
    mountCameraTo('camera-mount-create');
    updateCreateTargetSequence();
    resetCreateEnrollmentUI();
  } else if (screenId === 'gesture-screen-update-select') {
    renderUpdateSelectTemplates(currentUser);
  } else if (screenId === 'gesture-screen-update-verify') {
    mountCameraTo('camera-mount-update-verify');
    setupUpdateVerifyScreen();
  } else if (screenId === 'gesture-screen-update-enroll') {
    if (!activeUpdateAuthToken) {
      alert('Security violation: Prior signature verification is required before editing.');
      navigateToGestureScreen('gesture-screen-update-select');
      return;
    }
    mountCameraTo('camera-mount-modify');
    setupUpdateEnrollScreen();
  } else if (screenId === 'gesture-screen-test-auth') {
    mountCameraTo('camera-mount-test');
    setupTestAuthScreen(currentUser);
  }
}

// ----------------------------------------------------------------------------
// Core Visual Gesture Studio Initialization
// ----------------------------------------------------------------------------

function initVisualGestureStudio() {
  const video = document.getElementById('gesture-video');
  const canvas = document.getElementById('gesture-canvas');
  const placeholder = document.getElementById('gesture-placeholder');
  const hudText = document.getElementById('gesture-hud-text');
  const statusDot = document.getElementById('gesture-status-dot');
  const fpsBadge = document.getElementById('gesture-fps-badge');
  const errorBanner = document.getElementById('gesture-error-banner');
  const errorMessage = document.getElementById('gesture-error-message');
  const eventFeed = document.getElementById('gesture-event-feed');
  const feedEmpty = document.getElementById('gesture-feed-empty');

  // Telemetry elements
  const telemetryEar = document.getElementById('telemetry-ear');
  const telemetryEyeState = document.getElementById('telemetry-eye-state');
  const telemetryHandPresence = document.getElementById('telemetry-hand-presence');
  const telemetryCandidatePose = document.getElementById('telemetry-candidate-pose');
  const telemetryHoldDuration = document.getElementById('telemetry-hold-duration');

  if (!video || !canvas || typeof VisualGestureCapture === 'undefined') {
    return;
  }

  // Instantiate client-side engine
  window.visualGestureEngine = new VisualGestureCapture();

  // Status lifecycle listener
  window.visualGestureEngine.onStatusChange(({ status, message }) => {
    if (status === 'LOADING_MODELS' || status === 'INITIALIZING') {
      hudText.textContent = message || status;
      statusDot.style.background = '#f59e0b'; // amber
      updateCameraButtonsState(true);
      placeholder.style.display = 'none';
      video.style.display = 'block';
      canvas.style.display = 'block';
      if (errorBanner) errorBanner.style.display = 'none';

      if (activeGestureScreen === 'gesture-screen-test-auth') {
        const guidance = document.getElementById('test-live-guidance');
        if (guidance) guidance.innerHTML = '🔄 Initializing edge vision models & camera stream...';
      }
    } else if (status === 'CALIBRATING' || status === 'ACTIVE' || status === 'TRACKING') {
      const isCalib = (status === 'CALIBRATING');
      hudText.textContent = isCalib ? 'CALIBRATING...' : 'TRACKING ACTIVE';
      statusDot.style.background = isCalib ? '#f59e0b' : '#10b981';
      updateCameraButtonsState(true);
      placeholder.style.display = 'none';
      video.style.display = 'block';
      canvas.style.display = 'block';
      if (errorBanner) errorBanner.style.display = 'none';

      if (isCalib) {
        updateCameraOverlay({
          feedbackText: 'Calibrating neutral facial baseline... Look naturally at camera',
          feedbackState: 'calibrating'
        });
        if (activeGestureScreen === 'gesture-screen-test-auth') {
          const guidance = document.getElementById('test-live-guidance');
          if (guidance) guidance.innerHTML = '⏱️ Calibrating neutral facial baseline... Live verification will begin automatically in a moment.';
        }
      } else {
        // Active / Tracking ready: trigger automatic verification in Test screen
        if (activeGestureScreen === 'gesture-screen-test-auth' && activeTestTemplate && !isTestVerifying && !isTestSubmitting) {
          startTestVerificationSession();
        }
      }
    } else if (status === 'STOPPED') {
      hudText.textContent = 'CAMERA OFFLINE';
      statusDot.style.background = '#94a3b8'; // slate
      fpsBadge.textContent = '0 FPS';
      updateCameraButtonsState(false);
      placeholder.style.display = 'flex';
      video.style.display = 'none';
      canvas.style.display = 'none';

      if (telemetryEar) telemetryEar.textContent = '--';
      if (telemetryEyeState) telemetryEyeState.textContent = 'OPEN';
      if (telemetryHandPresence) telemetryHandPresence.textContent = 'None';
      if (telemetryCandidatePose) telemetryCandidatePose.textContent = 'None';
      if (telemetryHoldDuration) telemetryHoldDuration.textContent = '0 ms / 320 ms';

      if (activeGestureScreen === 'gesture-screen-test-auth') {
        if (testVerifyTimeoutTimer) {
          clearTimeout(testVerifyTimeoutTimer);
          testVerifyTimeoutTimer = null;
        }
        isTestVerifying = false;
        const resultContainer = document.getElementById('test-verification-result-container');
        if (!resultContainer || resultContainer.style.display === 'none') {
          const guidance = document.getElementById('test-live-guidance');
          if (guidance) guidance.innerHTML = 'Camera stopped. Click <strong>Start Camera & Verify</strong> to test your signature.';
        }
      }
    } else if (status === 'ERROR') {
      hudText.textContent = 'ERROR';
      statusDot.style.background = '#ef4444'; // red
      fpsBadge.textContent = '0 FPS';
      updateCameraButtonsState(false);
      placeholder.style.display = 'flex';
      video.style.display = 'none';
      canvas.style.display = 'none';
      if (errorBanner && errorMessage) {
        errorMessage.textContent = message || 'An error occurred while accessing the camera.';
        errorBanner.style.display = 'flex';
      }

      if (activeGestureScreen === 'gesture-screen-test-auth') {
        if (testVerifyTimeoutTimer) {
          clearTimeout(testVerifyTimeoutTimer);
          testVerifyTimeoutTimer = null;
        }
        isTestVerifying = false;
        const guidance = document.getElementById('test-live-guidance');
        if (guidance) guidance.innerHTML = `<span style="color:#f87171;">⚠️ Camera error: ${message || 'Camera access unavailable.'}. Please check camera permissions.</span>`;
        const btnRetry = document.getElementById('btn-test-retry');
        if (btnRetry) {
          btnRetry.style.display = 'inline-flex';
          btnRetry.textContent = '🔄 Try Again';
        }
      }
    }
  });

  // Telemetry stream listener
  window.visualGestureEngine.onTelemetry(data => {
    if (fpsBadge) fpsBadge.textContent = `${data.fps || 0} FPS`;
    if (telemetryEar) telemetryEar.textContent = (data.ear !== null && data.ear !== undefined) ? Number(data.ear).toFixed(3) : '--';
    if (telemetryEyeState) telemetryEyeState.textContent = data.eyeState || 'OPEN';
    if (telemetryHandPresence) {
      telemetryHandPresence.textContent = data.handsCount > 0 ? `${data.handsCount} hand detected` : 'None';
    }
    if (telemetryCandidatePose) telemetryCandidatePose.textContent = data.candidatePose || 'None';
    if (telemetryHoldDuration) {
      const hold = Math.round(data.candidateHoldMs || 0);
      telemetryHoldDuration.textContent = `${hold} ms / 320 ms`;
    }
  });

  // Main event dispatching listener
  window.visualGestureEngine.onGesture(evt => {
    // 1. Highlight detector card in drawer
    const card = document.getElementById(`detector-card-${evt.gesture}`);
    const badge = document.getElementById(`badge-${evt.gesture}`);
    if (card && badge) {
      card.classList.add('active');
      badge.textContent = 'TRIGGERED';
      badge.style.background = 'rgba(56, 189, 248, 0.25)';
      badge.style.color = '#38bdf8';

      setTimeout(() => {
        card.classList.remove('active');
        badge.textContent = 'IDLE';
        badge.style.background = 'rgba(255, 255, 255, 0.06)';
        badge.style.color = '#94a3b8';
      }, 900);
    }

    // 2. Prepend event to drawer feed if present
    if (eventFeed) {
      if (feedEmpty) feedEmpty.style.display = 'none';

      const isBlink = evt.gesture.includes('BLINK');
      const pill = document.createElement('div');
      pill.className = `gesture-event-pill ${isBlink ? 'blink' : 'hand'}`;

      const timeStr = new Date().toLocaleTimeString();
      const simTag = evt.details?.simulated
        ? `<span class="badge" style="background:rgba(251,191,36,0.2);color:#fbbf24;border-color:rgba(251,191,36,0.4);font-size:0.62rem;padding:0 5px;margin-left:4px;">SIMULATED</span>`
        : '';
      const detailStr = evt.details?.holdDurationMs
        ? `Hold: ${Math.round(evt.details.holdDurationMs)}ms`
        : (evt.details?.blinkCount ? `Blinks: ${evt.details.blinkCount}` : '');

      pill.innerHTML = `
        <div>
          <div style="font-weight: 700; color: #f8fafc; display: flex; align-items: center; gap: 4px;">
            ${isBlink ? '👀' : '🖐️'} ${evt.gesture} ${simTag}
          </div>
          <div style="font-size: 0.7rem; color: var(--text-muted); font-family: var(--font-mono); margin-top: 2px;">
            Confidence: ${(evt.confidence * 100).toFixed(1)}% ${detailStr ? ' • ' + detailStr : ''}
          </div>
        </div>
        <span style="font-family: var(--font-mono); font-size: 0.7rem; color: var(--text-dim);">${timeStr}</span>
      `;

      eventFeed.insertBefore(pill, eventFeed.firstChild);
      while (eventFeed.children.length > 21) {
        eventFeed.removeChild(eventFeed.lastChild);
      }
    }

    // 3. Dispatch to active workflow state machine
    if (isCreateEnrolling) {
      handleGestureDuringCreateEnroll(evt);
    } else if (isUpdateVerifying) {
      handleGestureDuringUpdateVerify(evt);
    } else if (isModifyEnrolling) {
      handleGestureDuringUpdateEnroll(evt);
    } else if (isTestVerifying) {
      handleGestureDuringTestVerify(evt);
    }
  });

  // Ensure camera hardware release on page unload
  window.addEventListener('beforeunload', () => {
    stopStudioCamera();
  });

  // Wire UI event listeners
  initLandingScreenEvents();
  initChoiceScreenEvents();
  initCreateWizardEvents();
  initUpdateFlowEvents();
  initTestAuthEvents();

  // Initial landing screen load
  navigateToGestureScreen('gesture-screen-landing');
}

// ----------------------------------------------------------------------------
// Screen 1: Landing View Controller
// ----------------------------------------------------------------------------

function initLandingScreenEvents() {
  const cardEnroll = document.getElementById('btn-card-enroll-manage');
  const cardTest = document.getElementById('btn-card-test-auth');
  const userSelect = document.getElementById('gesture-active-user-select');
  const toggleDiagBtn = document.getElementById('btn-toggle-diagnostics');
  const diagDrawer = document.getElementById('gesture-diagnostics-drawer');
  const chevron = document.getElementById('diagnostics-toggle-chevron');

  if (cardEnroll) {
    cardEnroll.addEventListener('click', () => {
      navigateToGestureScreen('gesture-screen-enroll-choice');
    });
  }

  if (cardTest) {
    cardTest.addEventListener('click', () => {
      navigateToGestureScreen('gesture-screen-test-auth');
    });
  }

  if (userSelect) {
    userSelect.addEventListener('change', () => {
      currentActiveGestureUser = userSelect.value;
      loadUserVisualGestureTemplates(currentActiveGestureUser);
      loadVisualGestureLogs();
    });
  }

  if (toggleDiagBtn && diagDrawer) {
    toggleDiagBtn.addEventListener('click', () => {
      const isHidden = diagDrawer.style.display === 'none';
      diagDrawer.style.display = isHidden ? 'block' : 'none';
      if (chevron) chevron.textContent = isHidden ? '▴' : '▾';
      if (isHidden) {
        loadVisualGestureLogs();
      }
    });
  }
}

// ----------------------------------------------------------------------------
// Screen 2: Choice Screen Controller
// ----------------------------------------------------------------------------

function initChoiceScreenEvents() {
  const btnBack = document.getElementById('btn-back-to-landing-from-choice');
  const choiceCreate = document.getElementById('btn-choice-create-new');
  const choiceUpdate = document.getElementById('btn-choice-update-existing');

  if (btnBack) {
    btnBack.addEventListener('click', () => {
      navigateToGestureScreen('gesture-screen-landing');
    });
  }

  if (choiceCreate) {
    choiceCreate.addEventListener('click', () => {
      navigateToGestureScreen('gesture-screen-create-new');
    });
  }

  if (choiceUpdate) {
    choiceUpdate.addEventListener('click', () => {
      navigateToGestureScreen('gesture-screen-update-select');
    });
  }
}

// ----------------------------------------------------------------------------
// Screen 3: Create New Signature Wizard
// ----------------------------------------------------------------------------

function initCreateWizardEvents() {
  const btnBack = document.getElementById('btn-back-to-choice-from-create');
  const btnCamStart = document.getElementById('btn-create-cam-start');
  const btnCamStop = document.getElementById('btn-create-cam-stop');
  const btnModePreset = document.getElementById('create-btn-mode-preset');
  const btnModeCustom = document.getElementById('create-btn-mode-custom');
  const viewPreset = document.getElementById('create-view-preset');
  const viewCustom = document.getElementById('create-view-custom');
  const presetDesc = document.getElementById('create-preset-desc');
  const btnStartEnroll = document.getElementById('btn-create-start-enrollment');
  const btnCancelEnroll = document.getElementById('btn-create-cancel-enrollment');

  if (btnBack) {
    btnBack.addEventListener('click', () => {
      navigateToGestureScreen('gesture-screen-enroll-choice');
    });
  }

  if (btnCamStart) {
    btnCamStart.addEventListener('click', startStudioCamera);
  }
  if (btnCamStop) {
    btnCamStop.addEventListener('click', stopStudioCamera);
  }

  if (btnModePreset && btnModeCustom) {
    btnModePreset.addEventListener('click', () => {
      createEnrollMode = 'preset';
      btnModePreset.classList.add('active');
      btnModeCustom.classList.remove('active');
      if (viewPreset) viewPreset.style.display = 'block';
      if (viewCustom) viewCustom.style.display = 'none';
      updateCreateTargetSequence();
    });

    btnModeCustom.addEventListener('click', () => {
      createEnrollMode = 'custom';
      btnModeCustom.classList.add('active');
      btnModePreset.classList.remove('active');
      if (viewPreset) viewPreset.style.display = 'none';
      if (viewCustom) viewCustom.style.display = 'block';
      renderCreateCustomChips();
      updateCreateTargetSequence();
    });
  }

  // Preset Selection Cards
  const createPresetCards = document.querySelectorAll('#create-preset-grid .preset-gesture-card');
  createPresetCards.forEach(card => {
    const handleSelect = () => {
      createPresetCards.forEach(c => {
        c.classList.remove('selected');
        c.setAttribute('aria-pressed', 'false');
      });
      card.classList.add('selected');
      card.setAttribute('aria-pressed', 'true');
      const token = card.getAttribute('data-token');
      const p = PRESET_PATTERNS[token];
      createSelectedPreset = token;
      if (p && presetDesc) {
        presetDesc.textContent = p.desc;
        const nameInput = document.getElementById('create-sig-name');
        if (nameInput) nameInput.value = p.name;
      }
      updateCreateTargetSequence();
    };

    card.addEventListener('click', handleSelect);
    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        handleSelect();
      }
    });
  });

  document.querySelectorAll('.create-btn-add-token').forEach(btn => {
    btn.addEventListener('click', () => {
      const token = btn.getAttribute('data-token');
      if (!token) return;
      if (createCustomSequence.length >= 5) {
        alert('Maximum 5 gestures permitted per sequence.');
        return;
      }
      createCustomSequence.push(token);
      renderCreateCustomChips();
      updateCreateTargetSequence();
    });
  });

  if (btnStartEnroll) {
    btnStartEnroll.addEventListener('click', startCreateEnrollmentSession);
  }
  if (btnCancelEnroll) {
    btnCancelEnroll.addEventListener('click', resetCreateEnrollmentUI);
  }
}

function updateCreateTargetSequence() {
  if (createEnrollMode === 'preset') {
    const p = PRESET_PATTERNS[createSelectedPreset] || PRESET_PATTERNS.DOUBLE_BLINK;
    createTargetSequence = p ? [...p.sequence] : ["DOUBLE_BLINK"];
  } else {
    createTargetSequence = [...createCustomSequence];
  }
  renderSequenceChips('create-preview-chips', createTargetSequence);

  const curToken = createTargetSequence[0] || 'DOUBLE_BLINK';
  updateCameraOverlay({
    token: curToken,
    stepIndex: 0,
    totalSteps: createTargetSequence.length,
    mode: createEnrollMode,
    attempt: 1,
    feedbackText: 'Click Start Camera & Begin Enrollment to calibrate',
    feedbackState: 'idle'
  });
}

function renderCreateCustomChips() {
  const container = document.getElementById('create-custom-chips');
  const counter = document.getElementById('create-custom-counter');
  if (!container) return;
  container.innerHTML = '';

  if (counter) {
    counter.textContent = `${createCustomSequence.length} / 5 gestures`;
    counter.style.color = (createCustomSequence.length >= 2 && createCustomSequence.length <= 5) ? '#34d399' : '#fbbf24';
  }

  if (createCustomSequence.length === 0) {
    container.innerHTML = '<span style="color:var(--text-dim); font-size:0.78rem;">Click buttons above to add gestures (minimum 2, maximum 5).</span>';
    return;
  }

  createCustomSequence.forEach((token, idx) => {
    const isBlink = token.includes('BLINK');
    const chip = document.createElement('div');
    chip.className = `gesture-chip ${isBlink ? 'blink' : 'hand'}`;
    const icon = isBlink ? '👀' : '🖐️';

    chip.innerHTML = `
      <span>${icon} ${token}</span>
      <div style="display:flex; gap:2px; margin-left:4px;">
        ${idx > 0 ? `<button class="gesture-chip-btn" onclick="moveCreateToken(${idx}, -1)">←</button>` : ''}
        ${idx < createCustomSequence.length - 1 ? `<button class="gesture-chip-btn" onclick="moveCreateToken(${idx}, 1)">→</button>` : ''}
        <button class="gesture-chip-btn delete" onclick="removeCreateToken(${idx})">✕</button>
      </div>
    `;
    container.appendChild(chip);
  });
}

window.moveCreateToken = function (idx, dir) {
  const target = idx + dir;
  if (target < 0 || target >= createCustomSequence.length) return;
  const temp = createCustomSequence[idx];
  createCustomSequence[idx] = createCustomSequence[target];
  createCustomSequence[target] = temp;
  renderCreateCustomChips();
  updateCreateTargetSequence();
};

window.removeCreateToken = function (idx) {
  createCustomSequence.splice(idx, 1);
  renderCreateCustomChips();
  updateCreateTargetSequence();
};

async function startCreateEnrollmentSession() {
  if (createEnrollMode === 'preset') {
    if (createTargetSequence.length !== 1) {
      alert('Preset signature must contain exactly 1 gesture.');
      return;
    }
  } else {
    if (createTargetSequence.length < 2 || createTargetSequence.length > 5) {
      alert('Please configure between 2 and 5 gestures for your sequence.');
      return;
    }
  }

  const nameInput = document.getElementById('create-sig-name');
  const sigName = nameInput ? nameInput.value.trim() : '';
  if (!sigName) {
    alert('Please enter a name for this signature.');
    return;
  }

  // Ensure camera is active
  await startStudioCamera();

  isCreateEnrolling = true;
  createCurrentAttempt = 0;
  createSuccessfulAttempts = [];

  document.getElementById('btn-create-start-enrollment').disabled = true;
  document.getElementById('btn-create-cancel-enrollment').disabled = false;

  setupCreateAttempt(0);
}

function setupCreateAttempt(attemptIdx) {
  createCurrentAttempt = attemptIdx;
  createActiveStepIndex = 0;
  createAttemptTokens = [];
  createAttemptTimestamps = [];

  // Update Stepper
  [1, 2, 3].forEach(stepNum => {
    const el = document.getElementById(`create-step-${stepNum}`);
    if (!el) return;
    el.classList.remove('active', 'completed');
    if (stepNum - 1 < attemptIdx) {
      el.classList.add('completed');
    } else if (stepNum - 1 === attemptIdx) {
      el.classList.add('active');
    }
  });

  const badge = document.getElementById('create-stepper-badge');
  if (badge) {
    badge.textContent = `Attempt ${attemptIdx + 1} of 3`;
  }

  renderLiveTrackNodes('create-live-track', createTargetSequence, 0);

  const firstGesture = createTargetSequence[0];
  const guidance = document.getElementById('create-live-guidance');
  if (guidance) {
    guidance.innerHTML = `
      <span>
        ⚡ <strong>Attempt ${attemptIdx + 1}/3:</strong> Perform Step 1:
        <span style="color:#38bdf8; font-weight:700;">[${firstGesture}]</span>
        in front of the camera.
      </span>
    `;
  }

  // Update In-Camera Dynamic Overlay
  updateCameraOverlay({
    token: firstGesture,
    stepIndex: 0,
    totalSteps: createTargetSequence.length,
    mode: createEnrollMode,
    attempt: attemptIdx + 1,
    feedbackText: `⚡ Attempt ${attemptIdx + 1}/3: Perform [${firstGesture}] in front of camera`,
    feedbackState: 'idle'
  });
}

function handleGestureDuringCreateEnroll(evt) {
  if (!isCreateEnrolling) return;

  const expectedToken = createTargetSequence[createActiveStepIndex];
  const detectedToken = evt.gesture;

  const node = document.getElementById(`create-live-track-node-${createActiveStepIndex}`);

  if (detectedToken === expectedToken) {
    if (node) {
      node.classList.remove('active-target');
      node.classList.add('matched');
      node.innerHTML = `✓ ${detectedToken}`;
    }

    createAttemptTokens.push(detectedToken);
    createAttemptTimestamps.push(evt.timestamp);
    createActiveStepIndex++;

    const guidance = document.getElementById('create-live-guidance');

    if (createActiveStepIndex < createTargetSequence.length) {
      const nextNode = document.getElementById(`create-live-track-node-${createActiveStepIndex}`);
      if (nextNode) {
        nextNode.classList.add('active-target');
        nextNode.innerHTML = `▶ ${createTargetSequence[createActiveStepIndex]}`;
      }
      const nextToken = createTargetSequence[createActiveStepIndex];
      if (guidance) {
        guidance.innerHTML = `
          <span>
            ✓ Step ${createActiveStepIndex} matched! Next perform:
            <span style="color:#38bdf8; font-weight:700;">[${nextToken}]</span>.
          </span>
        `;
      }
      updateCameraOverlay({
        token: nextToken,
        stepIndex: createActiveStepIndex,
        totalSteps: createTargetSequence.length,
        mode: createEnrollMode,
        attempt: createCurrentAttempt + 1,
        feedbackText: `✓ Step ${createActiveStepIndex} matched! Next: [${nextToken}]`,
        feedbackState: 'matched'
      });
    } else {
      // Completed full sequence for current attempt
      createSuccessfulAttempts.push({
        tokens: [...createAttemptTokens],
        timestamps: [...createAttemptTimestamps]
      });

      const currentStepEl = document.getElementById(`create-step-${createCurrentAttempt + 1}`);
      if (currentStepEl) {
        currentStepEl.classList.remove('active');
        currentStepEl.classList.add('completed');
      }

      if (createSuccessfulAttempts.length === 3) {
        if (guidance) {
          guidance.innerHTML = `
            <span style="color:#34d399; font-weight:700;">
              🎉 All 3 calibration attempts completed! Calibrating behavioral timing profile and saving...
            </span>
          `;
        }
        updateCameraOverlay({
          token: expectedToken,
          stepIndex: createActiveStepIndex - 1,
          totalSteps: createTargetSequence.length,
          mode: createEnrollMode,
          attempt: 3,
          feedbackText: '🎉 All 3 calibration attempts complete! Saving...',
          feedbackState: 'matched'
        });
        finalizeCreateEnrollment();
      } else {
        const nextAttempt = createCurrentAttempt + 1;
        if (guidance) {
          guidance.innerHTML = `
            <span style="color:#34d399;">
              ✓ Attempt ${createCurrentAttempt + 1} verified! Next calibration attempt starts in 1.2s...
            </span>
          `;
        }
        updateCameraOverlay({
          token: expectedToken,
          stepIndex: createActiveStepIndex - 1,
          totalSteps: createTargetSequence.length,
          mode: createEnrollMode,
          attempt: createCurrentAttempt + 1,
          feedbackText: `✓ Attempt ${createCurrentAttempt + 1} verified! Next attempt in 1.2s...`,
          feedbackState: 'matched'
        });
        setTimeout(() => {
          if (isCreateEnrolling) setupCreateAttempt(nextAttempt);
        }, 1200);
      }
    }
  } else {
    // Mismatch in sequence order
    if (node) {
      node.classList.remove('active-target');
      node.classList.add('failed');
      node.innerHTML = `✕ ${detectedToken}`;
    }

    const guidance = document.getElementById('create-live-guidance');
    if (guidance) {
      guidance.innerHTML = `
        <span style="color:#f87171;">
          ⚠️ Detected '${detectedToken}' instead of '${expectedToken}'. Resetting Attempt ${createCurrentAttempt + 1} in 1.2s...
        </span>
      `;
    }

    updateCameraOverlay({
      token: expectedToken,
      stepIndex: createActiveStepIndex,
      totalSteps: createTargetSequence.length,
      mode: createEnrollMode,
      attempt: createCurrentAttempt + 1,
      feedbackText: `✕ Detected '${detectedToken}' instead of '${expectedToken}'. Resetting...`,
      feedbackState: 'failed'
    });

    setTimeout(() => {
      if (isCreateEnrolling) setupCreateAttempt(createCurrentAttempt);
    }, 1200);
  }
}

async function finalizeCreateEnrollment() {
  const username = getActiveGestureUser();
  const nameInput = document.getElementById('create-sig-name');
  const sigName = nameInput ? nameInput.value.trim() : 'Enrolled Signature';

  try {
    const res = await fetch(`${API_BASE}/api/visual-gesture/template`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-User-Identity': username
      },
      body: JSON.stringify({
        username,
        signature_name: sigName,
        sequence: createTargetSequence,
        mode: createEnrollMode,
        enrollment_attempts: createSuccessfulAttempts
      })
    });
    const data = await res.json();
    if (res.ok) {
      alert(`✓ Visual gesture signature '${sigName}' successfully enrolled with calibrated timing profile!`);
      loadUserVisualGestureTemplates(username);
      loadVisualGestureLogs();
      if (typeof window !== 'undefined' && window.unifiedUI && typeof window.unifiedUI.refreshTemplates === 'function') {
        window.unifiedUI.refreshTemplates();
      }
      if (document.getElementById('tab-unified')?.classList.contains('active')) {
        resetCreateEnrollmentUI();
        renderUpdateSelectTemplates(username);
      } else {
        navigateToGestureScreen('gesture-screen-landing');
      }
    } else {
      alert('Enrollment error: ' + (data.detail || 'Failed to save template.'));
    }
  } catch (err) {
    alert('Network error saving template: ' + err);
  } finally {
    isCreateEnrolling = false;
    document.getElementById('btn-create-start-enrollment').disabled = false;
    document.getElementById('btn-create-cancel-enrollment').disabled = true;
  }
}

function resetCreateEnrollmentUI() {
  isCreateEnrolling = false;
  createCurrentAttempt = 0;
  createSuccessfulAttempts = [];
  createActiveStepIndex = 0;

  [1, 2, 3].forEach(num => {
    const el = document.getElementById(`create-step-${num}`);
    if (el) el.classList.remove('active', 'completed');
  });

  const badge = document.getElementById('create-stepper-badge');
  if (badge) badge.textContent = '0 / 3 Complete';

  const track = document.getElementById('create-live-track');
  if (track) track.innerHTML = '<span style="color:var(--text-dim); font-size:0.75rem;">Awaiting enrollment start...</span>';

  const guidance = document.getElementById('create-live-guidance');
  if (guidance) guidance.innerHTML = 'Start your camera and click <strong>Begin 3-Attempt Enrollment</strong> when positioned.';

  const btnStart = document.getElementById('btn-create-start-enrollment');
  const btnCancel = document.getElementById('btn-create-cancel-enrollment');
  if (btnStart) btnStart.disabled = false;
  if (btnCancel) btnCancel.disabled = true;
}

// ----------------------------------------------------------------------------
// Screen 4, 5, 6: Update Workflow Controller (Mandatory Prior Verification)
// ----------------------------------------------------------------------------

function initUpdateFlowEvents() {
  // Select Screen
  const btnBackSelect = document.getElementById('btn-back-to-choice-from-update-select');
  const btnRefreshUpdate = document.getElementById('btn-refresh-update-templates');
  if (btnBackSelect) {
    btnBackSelect.addEventListener('click', () => {
      navigateToGestureScreen('gesture-screen-enroll-choice');
    });
  }
  if (btnRefreshUpdate) {
    btnRefreshUpdate.addEventListener('click', () => {
      renderUpdateSelectTemplates(getActiveGestureUser());
    });
  }

  // Verify Screen
  const btnBackVerify = document.getElementById('btn-back-to-update-select-from-verify');
  const btnCamStartVerify = document.getElementById('btn-update-verify-cam-start');
  const btnCamStopVerify = document.getElementById('btn-update-verify-cam-stop');
  const btnStartVerify = document.getElementById('btn-update-verify-start');
  const btnCancelVerify = document.getElementById('btn-update-verify-cancel');
  const btnProceedModify = document.getElementById('btn-proceed-to-modify');
  const btnRetryVerify = document.getElementById('btn-update-verify-retry');

  if (btnBackVerify) {
    btnBackVerify.addEventListener('click', () => {
      activeUpdateTemplate = null;
      activeUpdateAuthToken = null;
      navigateToGestureScreen('gesture-screen-update-select');
    });
  }
  if (btnCamStartVerify) btnCamStartVerify.addEventListener('click', startStudioCamera);
  if (btnCamStopVerify) btnCamStopVerify.addEventListener('click', stopStudioCamera);

  if (btnStartVerify) {
    btnStartVerify.addEventListener('click', startUpdateVerificationSession);
  }
  if (btnCancelVerify) {
    btnCancelVerify.addEventListener('click', cancelUpdateVerificationSession);
  }
  if (btnRetryVerify) {
    btnRetryVerify.addEventListener('click', startUpdateVerificationSession);
  }
  if (btnProceedModify) {
    btnProceedModify.addEventListener('click', () => {
      if (!activeUpdateAuthToken) {
        alert('Verification token missing. Please verify your signature first.');
        return;
      }
      navigateToGestureScreen('gesture-screen-update-enroll');
    });
  }

  // Modify / Enroll Screen
  const btnBackModify = document.getElementById('btn-back-to-choice-from-modify');
  const btnCamStartModify = document.getElementById('btn-modify-cam-start');
  const btnCamStopModify = document.getElementById('btn-modify-cam-stop');
  const btnModePresetModify = document.getElementById('modify-btn-mode-preset');
  const btnModeCustomModify = document.getElementById('modify-btn-mode-custom');
  const viewPresetModify = document.getElementById('modify-view-preset');
  const viewCustomModify = document.getElementById('modify-view-custom');
  const presetDescModify = document.getElementById('modify-preset-desc');
  const btnStartEnrollModify = document.getElementById('btn-modify-start-enrollment');
  const btnCancelEnrollModify = document.getElementById('btn-modify-cancel-enrollment');

  if (btnBackModify) {
    btnBackModify.addEventListener('click', () => {
      if (confirm('Cancel updating signature? The existing signature will remain unmodified.')) {
        activeUpdateTemplate = null;
        activeUpdateAuthToken = null;
        navigateToGestureScreen('gesture-screen-enroll-choice');
      }
    });
  }

  if (btnCamStartModify) btnCamStartModify.addEventListener('click', startStudioCamera);
  if (btnCamStopModify) btnCamStopModify.addEventListener('click', stopStudioCamera);

  if (btnModePresetModify && btnModeCustomModify) {
    btnModePresetModify.addEventListener('click', () => {
      modifyEnrollMode = 'preset';
      btnModePresetModify.classList.add('active');
      btnModeCustomModify.classList.remove('active');
      if (viewPresetModify) viewPresetModify.style.display = 'block';
      if (viewCustomModify) viewCustomModify.style.display = 'none';
      updateModifyTargetSequence();
    });

    btnModeCustomModify.addEventListener('click', () => {
      modifyEnrollMode = 'custom';
      btnModeCustomModify.classList.add('active');
      btnModePresetModify.classList.remove('active');
      if (viewPresetModify) viewPresetModify.style.display = 'none';
      if (viewCustomModify) viewCustomModify.style.display = 'block';
      renderModifyCustomChips();
      updateModifyTargetSequence();
    });
  }

  // Preset Selection Cards
  const modifyPresetCards = document.querySelectorAll('#modify-preset-grid .preset-gesture-card');
  modifyPresetCards.forEach(card => {
    const handleSelect = () => {
      modifyPresetCards.forEach(c => {
        c.classList.remove('selected');
        c.setAttribute('aria-pressed', 'false');
      });
      card.classList.add('selected');
      card.setAttribute('aria-pressed', 'true');
      const token = card.getAttribute('data-token');
      const p = PRESET_PATTERNS[token];
      modifySelectedPreset = token;
      if (p && presetDescModify) {
        presetDescModify.textContent = p.desc;
        const nameInput = document.getElementById('modify-sig-name');
        if (nameInput) nameInput.value = p.name;
      }
      updateModifyTargetSequence();
    };

    card.addEventListener('click', handleSelect);
    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        handleSelect();
      }
    });
  });

  document.querySelectorAll('.modify-btn-add-token').forEach(btn => {
    btn.addEventListener('click', () => {
      const token = btn.getAttribute('data-token');
      if (!token) return;
      if (modifyCustomSequence.length >= 5) {
        alert('Maximum 5 gestures permitted per sequence.');
        return;
      }
      modifyCustomSequence.push(token);
      renderModifyCustomChips();
      updateModifyTargetSequence();
    });
  });

  if (btnStartEnrollModify) {
    btnStartEnrollModify.addEventListener('click', startModifyEnrollmentSession);
  }
  if (btnCancelEnrollModify) {
    btnCancelEnrollModify.addEventListener('click', resetModifyEnrollmentUI);
  }
}

async function renderUpdateSelectTemplates(username) {
  const container = document.getElementById('update-signatures-list');
  if (!container) return;
  container.innerHTML = '<div style="text-align:center; color:var(--text-dim); padding:2rem 0;">Loading signatures...</div>';

  try {
    const res = await fetch(`${API_BASE}/api/visual-gesture/templates/${encodeURIComponent(username)}`, {
      headers: { 'X-User-Identity': username }
    });
    const data = await res.json();
    const templates = data.templates || [];

    if (templates.length === 0) {
      container.innerHTML = `
        <div style="text-align:center; color:var(--text-dim); font-size:0.9rem; padding:2rem 0;">
          No active gesture signatures found for <strong>${username}</strong>.<br>
          <button class="btn btn-primary" onclick="navigateToGestureScreen('gesture-screen-create-new')" style="margin-top:12px; font-size:0.85rem;">
            Enroll Your First Signature →
          </button>
        </div>
      `;
      return;
    }

    container.innerHTML = '';
    templates.forEach(t => {
      const card = document.createElement('div');
      card.className = 'gesture-choice-card';
      card.style.padding = '1.25rem 1.5rem';

      const sequenceHtml = t.sequence.map((tok, i) => {
        const isBlink = tok.includes('BLINK');
        return `<span class="badge" style="background:${isBlink ? 'rgba(56,189,248,0.15)' : 'rgba(192,132,252,0.15)'}; color:${isBlink ? '#38bdf8' : '#c084fc'}; font-size:0.72rem; padding:2px 8px;">${i + 1}. ${tok}</span>`;
      }).join(' <span style="color:#64748b;font-size:0.75rem;">→</span> ');

      card.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:8px;">
          <div>
            <h3 style="font-size:1.1rem; color:#f8fafc; font-weight:700; margin-bottom:4px;">${t.signature_name}</h3>
            <span style="font-size:0.72rem; color:var(--text-dim); font-family:var(--font-mono);">Enrolled on ${new Date(t.created_at).toLocaleDateString()}</span>
          </div>
          <span class="badge" style="background:rgba(52,211,153,0.15); color:#34d399; font-size:0.7rem;">Active</span>
        </div>
        <div style="margin-bottom:14px;">${sequenceHtml}</div>
        <div style="display:flex; justify-content:flex-end; gap:8px;">
          <button class="btn btn-secondary" onclick="deleteVisualGestureTemplate(${t.id})" style="border-color:rgba(248,113,113,0.4); color:#f87171; font-weight:600; padding:8px 12px; font-size:0.82rem;" title="Delete Signature">
            Delete
          </button>
          <button class="btn btn-secondary" onclick="selectSignatureForUpdate(${t.id})" style="border-color:rgba(192,132,252,0.4); color:#c084fc; font-weight:600; padding:8px 16px; font-size:0.82rem;">
            Select & Authenticate →
          </button>
        </div>
      `;
      container.appendChild(card);
    });
  } catch (err) {
    container.innerHTML = `<div style="text-align:center; color:#f87171; padding:1.5rem 0;">Error loading signatures: ${err}</div>`;
  }
}

window.selectSignatureForUpdate = async function (templateId) {
  const username = getActiveGestureUser();
  try {
    const res = await fetch(`${API_BASE}/api/visual-gesture/templates/${encodeURIComponent(username)}`, {
      headers: { 'X-User-Identity': username }
    });
    const data = await res.json();
    const template = (data.templates || []).find(t => t.id === templateId);
    if (!template) {
      alert('Template not found.');
      return;
    }

    activeUpdateTemplate = template;
    activeUpdateAuthToken = null; // Clear any old token
    navigateToGestureScreen('gesture-screen-update-verify');
  } catch (err) {
    alert('Error selecting template: ' + err);
  }
};

function setupUpdateVerifyScreen() {
  if (!activeUpdateTemplate) return;

  const targetName = document.getElementById('update-verify-target-name');
  if (targetName) targetName.textContent = activeUpdateTemplate.signature_name;

  renderSequenceChips('update-verify-sequence-chips', activeUpdateTemplate.sequence);

  const badge = document.getElementById('update-verify-status-badge');
  if (badge) {
    badge.textContent = 'AWAITING START';
    badge.style.background = 'rgba(255,255,255,0.08)';
    badge.style.color = '#94a3b8';
  }

  const resultBox = document.getElementById('update-verify-result-box');
  if (resultBox) resultBox.style.display = 'none';

  const guidance = document.getElementById('update-verify-guidance');
  if (guidance) {
    guidance.innerHTML = `Click <strong>Start Camera</strong>, then click <strong>Begin Verification</strong> to execute your current signature.`;
  }

  const track = document.getElementById('update-verify-live-track');
  if (track) track.innerHTML = '<span style="color:var(--text-dim); font-size:0.75rem;">Awaiting verification session...</span>';

  const btnStart = document.getElementById('btn-update-verify-start');
  const btnCancel = document.getElementById('btn-update-verify-cancel');
  if (btnStart) btnStart.disabled = false;
  if (btnCancel) btnCancel.disabled = true;

  const firstTok = activeUpdateTemplate.sequence[0] || 'DOUBLE_BLINK';
  updateCameraOverlay({
    token: firstTok,
    stepIndex: 0,
    totalSteps: activeUpdateTemplate.sequence.length,
    mode: activeUpdateTemplate.sequence.length === 1 ? 'preset' : 'custom',
    attempt: 1,
    feedbackText: 'Click Start Camera & Begin Verification to authenticate',
    feedbackState: 'idle'
  });
}

async function startUpdateVerificationSession() {
  if (!activeUpdateTemplate) return;

  await startStudioCamera();

  isUpdateVerifying = true;
  updateVerifyStepIndex = 0;
  updateVerifyTokens = [];
  updateVerifyTimestamps = [];

  const badge = document.getElementById('update-verify-status-badge');
  if (badge) {
    badge.textContent = 'LISTENING...';
    badge.style.background = 'rgba(56, 189, 248, 0.2)';
    badge.style.color = '#38bdf8';
  }

  renderLiveTrackNodes('update-verify-live-track', activeUpdateTemplate.sequence, 0);

  const guidance = document.getElementById('update-verify-guidance');
  if (guidance) {
    const first = activeUpdateTemplate.sequence[0];
    guidance.innerHTML = `Perform Step 1: <strong style="color:#38bdf8;">[${first}]</strong> in front of the camera.`;
  }

  const resultBox = document.getElementById('update-verify-result-box');
  if (resultBox) resultBox.style.display = 'none';

  document.getElementById('btn-update-verify-start').disabled = true;
  document.getElementById('btn-update-verify-cancel').disabled = false;

  const firstTok = activeUpdateTemplate.sequence[0];
  updateCameraOverlay({
    token: firstTok,
    stepIndex: 0,
    totalSteps: activeUpdateTemplate.sequence.length,
    mode: activeUpdateTemplate.sequence.length === 1 ? 'preset' : 'custom',
    attempt: 1,
    feedbackText: `Perform gesture 1 of ${activeUpdateTemplate.sequence.length} in front of camera`,
    feedbackState: 'idle'
  });
}

function handleGestureDuringUpdateVerify(evt) {
  if (!isUpdateVerifying || !activeUpdateTemplate) return;

  const expectedToken = activeUpdateTemplate.sequence[updateVerifyStepIndex];
  const detectedToken = evt.gesture;

  updateVerifyTokens.push(detectedToken);
  updateVerifyTimestamps.push(evt.timestamp);

  const node = document.getElementById(`update-verify-live-track-node-${updateVerifyStepIndex}`);

  if (detectedToken === expectedToken) {
    if (node) {
      node.classList.remove('active-target');
      node.classList.add('matched');
      node.innerHTML = `✓ ${detectedToken}`;
    }
    updateVerifyStepIndex++;

    if (updateVerifyStepIndex < activeUpdateTemplate.sequence.length) {
      const nextNode = document.getElementById(`update-verify-live-track-node-${updateVerifyStepIndex}`);
      if (nextNode) {
        nextNode.classList.add('active-target');
        nextNode.innerHTML = `▶ ${activeUpdateTemplate.sequence[updateVerifyStepIndex]}`;
      }
      const guidance = document.getElementById('update-verify-guidance');
      if (guidance) {
        guidance.innerHTML = `✓ Step ${updateVerifyStepIndex} matched! Next perform: <strong style="color:#38bdf8;">[${activeUpdateTemplate.sequence[updateVerifyStepIndex]}]</strong>.`;
      }
      updateCameraOverlay({
        token: activeUpdateTemplate.sequence[updateVerifyStepIndex],
        stepIndex: updateVerifyStepIndex,
        totalSteps: activeUpdateTemplate.sequence.length,
        mode: activeUpdateTemplate.sequence.length === 1 ? 'preset' : 'custom',
        attempt: 1,
        feedbackText: `✓ Step ${updateVerifyStepIndex} matched! Next perform: [${activeUpdateTemplate.sequence[updateVerifyStepIndex]}]`,
        feedbackState: 'matched'
      });
    } else {
      updateCameraOverlay({
        token: detectedToken,
        stepIndex: activeUpdateTemplate.sequence.length - 1,
        totalSteps: activeUpdateTemplate.sequence.length,
        mode: activeUpdateTemplate.sequence.length === 1 ? 'preset' : 'custom',
        attempt: 1,
        feedbackText: '✓ Full sequence matched! Submitting for authorization check...',
        feedbackState: 'matched'
      });
      // Completed full signature! Submit for authorization check
      submitUpdateVerification();
    }
  } else {
    // Mismatch in sequence order
    if (node) {
      node.classList.remove('active-target');
      node.classList.add('failed');
      node.innerHTML = `✕ ${detectedToken}`;
    }
    updateCameraOverlay({
      token: expectedToken,
      stepIndex: updateVerifyStepIndex,
      totalSteps: activeUpdateTemplate.sequence.length,
      mode: activeUpdateTemplate.sequence.length === 1 ? 'preset' : 'custom',
      attempt: 1,
      feedbackText: `✕ Detected '${detectedToken}' instead of '${expectedToken}'.`,
      feedbackState: 'failed'
    });
    submitUpdateVerification();
  }
}

async function submitUpdateVerification() {
  if (!activeUpdateTemplate) return;
  isUpdateVerifying = false;

  const username = getActiveGestureUser();
  const badge = document.getElementById('update-verify-status-badge');
  if (badge) {
    badge.textContent = 'EVALUATING...';
    badge.style.background = 'rgba(192, 132, 252, 0.2)';
    badge.style.color = '#c084fc';
  }

  try {
    const res = await fetch(`${API_BASE}/api/visual-gesture/verify`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-User-Identity': username
      },
      body: JSON.stringify({
        username,
        template_id: activeUpdateTemplate.id,
        tokens: updateVerifyTokens,
        timestamps: updateVerifyTimestamps,
        purpose: 'update_authorization'
      })
    });
    const data = await res.json();
    renderUpdateVerifyResult(data);
    loadVisualGestureLogs();
  } catch (err) {
    alert('Verification error: ' + err);
  } finally {
    document.getElementById('btn-update-verify-start').disabled = false;
    document.getElementById('btn-update-verify-cancel').disabled = true;
  }
}

function renderUpdateVerifyResult(data) {
  const box = document.getElementById('update-verify-result-box');
  const title = document.getElementById('update-verify-result-title');
  const badge = document.getElementById('update-verify-result-badge');
  const expl = document.getElementById('update-verify-result-explanation');
  const successActions = document.getElementById('update-verify-success-actions');
  const failActions = document.getElementById('update-verify-failure-actions');

  if (!box) return;
  box.style.display = 'block';
  box.className = 'verification-result-box';

  if (data.result === 'MATCH' && data.update_auth_token) {
    activeUpdateAuthToken = data.update_auth_token;
    box.classList.add('match');
    title.textContent = 'Identity Verified — Update Authorization Unlocked';
    badge.style.background = 'rgba(16, 185, 129, 0.2)';
    badge.style.color = '#34d399';
    badge.textContent = 'MATCH (AUTHORIZED)';
    expl.textContent = 'Your visual signature was verified successfully. A single-use update authorization token has been issued. You may now proceed to configure your replacement signature.';
    if (successActions) successActions.style.display = 'block';
    if (failActions) failActions.style.display = 'none';

    updateCameraOverlay({
      feedbackText: '✓ Identity verified! Update authorization unlocked.',
      feedbackState: 'matched'
    });
  } else {
    activeUpdateAuthToken = null;
    box.classList.add('mismatch');
    title.textContent = 'Update Blocked — Verification Failed';
    badge.style.background = 'rgba(239, 68, 68, 0.2)';
    badge.style.color = '#f87171';
    badge.textContent = data.result || 'BLOCKED';
    expl.textContent = `Security Gate: ${data.explanation || 'Verification did not match the enrolled template. Modifying this signature is blocked until you successfully authenticate.'}`;
    if (successActions) successActions.style.display = 'none';
    if (failActions) failActions.style.display = 'block';

    updateCameraOverlay({
      feedbackText: `✕ Verification failed: ${data.result || 'BLOCKED'}. Access blocked.`,
      feedbackState: 'failed'
    });
  }
}

function cancelUpdateVerificationSession() {
  isUpdateVerifying = false;
  setupUpdateVerifyScreen();
}

// Update Screen 6: Modify & Recalibrate
function setupUpdateEnrollScreen() {
  if (!activeUpdateTemplate) return;

  const nameInput = document.getElementById('modify-sig-name');
  if (nameInput) {
    nameInput.value = activeUpdateTemplate.signature_name;
  }

  if (activeUpdateTemplate.sequence.length === 1 && PRESET_PATTERNS[activeUpdateTemplate.sequence[0]]) {
    modifyEnrollMode = 'preset';
    modifySelectedPreset = activeUpdateTemplate.sequence[0];
    const btnPreset = document.getElementById('modify-btn-mode-preset');
    const btnCustom = document.getElementById('modify-btn-mode-custom');
    const viewPreset = document.getElementById('modify-view-preset');
    const viewCustom = document.getElementById('modify-view-custom');
    if (btnPreset) btnPreset.classList.add('active');
    if (btnCustom) btnCustom.classList.remove('active');
    if (viewPreset) viewPreset.style.display = 'block';
    if (viewCustom) viewCustom.style.display = 'none';

    const cards = document.querySelectorAll('#modify-preset-grid .preset-gesture-card');
    cards.forEach(c => {
      const isMatch = c.getAttribute('data-token') === modifySelectedPreset;
      c.classList.toggle('selected', isMatch);
      c.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
    });
    const p = PRESET_PATTERNS[modifySelectedPreset];
    const desc = document.getElementById('modify-preset-desc');
    if (desc && p) desc.textContent = p.desc;
  } else {
    modifyEnrollMode = 'custom';
    const btnPreset = document.getElementById('modify-btn-mode-preset');
    const btnCustom = document.getElementById('modify-btn-mode-custom');
    const viewPreset = document.getElementById('modify-view-preset');
    const viewCustom = document.getElementById('modify-view-custom');
    if (btnPreset) btnPreset.classList.remove('active');
    if (btnCustom) btnCustom.classList.add('active');
    if (viewPreset) viewPreset.style.display = 'none';
    if (viewCustom) viewCustom.style.display = 'block';
  }

  modifyTargetSequence = [...activeUpdateTemplate.sequence];
  modifyCustomSequence = [...activeUpdateTemplate.sequence];
  renderSequenceChips('modify-preview-chips', modifyTargetSequence);
  renderModifyCustomChips();
  resetModifyEnrollmentUI();
}

function updateModifyTargetSequence() {
  if (modifyEnrollMode === 'preset') {
    const p = PRESET_PATTERNS[modifySelectedPreset] || PRESET_PATTERNS.DOUBLE_BLINK;
    modifyTargetSequence = p ? [...p.sequence] : ["DOUBLE_BLINK"];
  } else {
    modifyTargetSequence = [...modifyCustomSequence];
  }
  renderSequenceChips('modify-preview-chips', modifyTargetSequence);

  const curToken = modifyTargetSequence[0] || 'DOUBLE_BLINK';
  updateCameraOverlay({
    token: curToken,
    stepIndex: 0,
    totalSteps: modifyTargetSequence.length,
    mode: modifyEnrollMode,
    attempt: 1,
    feedbackText: 'Click Start Camera & Begin Recalibration when ready',
    feedbackState: 'idle'
  });
}

function renderModifyCustomChips() {
  const container = document.getElementById('modify-custom-chips');
  const counter = document.getElementById('modify-custom-counter');
  if (!container) return;
  container.innerHTML = '';

  if (counter) {
    counter.textContent = `${modifyCustomSequence.length} / 5 gestures`;
    counter.style.color = (modifyCustomSequence.length >= 2 && modifyCustomSequence.length <= 5) ? '#34d399' : '#fbbf24';
  }

  if (modifyCustomSequence.length === 0) {
    container.innerHTML = '<span style="color:var(--text-dim); font-size:0.78rem;">Click buttons above to add gestures (minimum 2, maximum 5).</span>';
    return;
  }

  modifyCustomSequence.forEach((token, idx) => {
    const isBlink = token.includes('BLINK');
    const chip = document.createElement('div');
    chip.className = `gesture-chip ${isBlink ? 'blink' : 'hand'}`;
    const icon = isBlink ? '👀' : '🖐️';

    chip.innerHTML = `
      <span>${icon} ${token}</span>
      <div style="display:flex; gap:2px; margin-left:4px;">
        ${idx > 0 ? `<button class="gesture-chip-btn" onclick="moveModifyToken(${idx}, -1)">←</button>` : ''}
        ${idx < modifyCustomSequence.length - 1 ? `<button class="gesture-chip-btn" onclick="moveModifyToken(${idx}, 1)">→</button>` : ''}
        <button class="gesture-chip-btn delete" onclick="removeModifyToken(${idx})">✕</button>
      </div>
    `;
    container.appendChild(chip);
  });
}

window.moveModifyToken = function (idx, dir) {
  const target = idx + dir;
  if (target < 0 || target >= modifyCustomSequence.length) return;
  const temp = modifyCustomSequence[idx];
  modifyCustomSequence[idx] = modifyCustomSequence[target];
  modifyCustomSequence[target] = temp;
  renderModifyCustomChips();
  updateModifyTargetSequence();
};

window.removeModifyToken = function (idx) {
  modifyCustomSequence.splice(idx, 1);
  renderModifyCustomChips();
  updateModifyTargetSequence();
};

async function startModifyEnrollmentSession() {
  if (!activeUpdateAuthToken) {
    alert('Security Gate: Active update authorization token required.');
    navigateToGestureScreen('gesture-screen-update-select');
    return;
  }

  if (modifyEnrollMode === 'preset') {
    if (modifyTargetSequence.length !== 1) {
      alert('Preset signature must contain exactly 1 gesture.');
      return;
    }
  } else {
    if (modifyTargetSequence.length < 2 || modifyTargetSequence.length > 5) {
      alert('Please configure between 2 and 5 gestures for your sequence.');
      return;
    }
  }

  const nameInput = document.getElementById('modify-sig-name');
  const sigName = nameInput ? nameInput.value.trim() : '';
  if (!sigName) {
    alert('Please enter a name for this signature.');
    return;
  }

  await startStudioCamera();

  isModifyEnrolling = true;
  modifyCurrentAttempt = 0;
  modifySuccessfulAttempts = [];

  document.getElementById('btn-modify-start-enrollment').disabled = true;
  document.getElementById('btn-modify-cancel-enrollment').disabled = false;

  setupModifyAttempt(0);
}

function setupModifyAttempt(attemptIdx) {
  modifyCurrentAttempt = attemptIdx;
  modifyActiveStepIndex = 0;
  modifyAttemptTokens = [];
  modifyAttemptTimestamps = [];

  [1, 2, 3].forEach(stepNum => {
    const el = document.getElementById(`modify-step-${stepNum}`);
    if (!el) return;
    el.classList.remove('active', 'completed');
    if (stepNum - 1 < attemptIdx) {
      el.classList.add('completed');
    } else if (stepNum - 1 === attemptIdx) {
      el.classList.add('active');
    }
  });

  const badge = document.getElementById('modify-stepper-badge');
  if (badge) badge.textContent = `Attempt ${attemptIdx + 1} of 3`;

  renderLiveTrackNodes('modify-live-track', modifyTargetSequence, 0);

  const guidance = document.getElementById('modify-live-guidance');
  if (guidance) {
    const first = modifyTargetSequence[0];
    guidance.innerHTML = `⚡ <strong>Attempt ${attemptIdx + 1}/3:</strong> Perform Step 1: <strong style="color:#38bdf8;">[${first}]</strong> in front of camera.`;
  }

  const curToken = modifyTargetSequence[0] || 'DOUBLE_BLINK';
  updateCameraOverlay({
    token: curToken,
    stepIndex: 0,
    totalSteps: modifyTargetSequence.length,
    mode: modifyEnrollMode,
    attempt: attemptIdx + 1,
    feedbackText: `Attempt ${attemptIdx + 1} of 3 — Perform Step 1: [${curToken}]`,
    feedbackState: 'idle'
  });
}

function handleGestureDuringUpdateEnroll(evt) {
  if (!isModifyEnrolling) return;

  const expectedToken = modifyTargetSequence[modifyActiveStepIndex];
  const detectedToken = evt.gesture;

  const node = document.getElementById(`modify-live-track-node-${modifyActiveStepIndex}`);

  if (detectedToken === expectedToken) {
    if (node) {
      node.classList.remove('active-target');
      node.classList.add('matched');
      node.innerHTML = `✓ ${detectedToken}`;
    }

    modifyAttemptTokens.push(detectedToken);
    modifyAttemptTimestamps.push(evt.timestamp);
    modifyActiveStepIndex++;

    const guidance = document.getElementById('modify-live-guidance');

    if (modifyActiveStepIndex < modifyTargetSequence.length) {
      const nextNode = document.getElementById(`modify-live-track-node-${modifyActiveStepIndex}`);
      if (nextNode) {
        nextNode.classList.add('active-target');
        nextNode.innerHTML = `▶ ${modifyTargetSequence[modifyActiveStepIndex]}`;
      }
      if (guidance) {
        guidance.innerHTML = `✓ Step ${modifyActiveStepIndex} matched! Next perform: <strong style="color:#38bdf8;">[${modifyTargetSequence[modifyActiveStepIndex]}]</strong>.`;
      }
      updateCameraOverlay({
        token: modifyTargetSequence[modifyActiveStepIndex],
        stepIndex: modifyActiveStepIndex,
        totalSteps: modifyTargetSequence.length,
        mode: modifyEnrollMode,
        attempt: modifyCurrentAttempt + 1,
        feedbackText: `✓ Step ${modifyActiveStepIndex} matched! Next: [${modifyTargetSequence[modifyActiveStepIndex]}]`,
        feedbackState: 'matched'
      });
    } else {
      modifySuccessfulAttempts.push({
        tokens: [...modifyAttemptTokens],
        timestamps: [...modifyAttemptTimestamps]
      });

      const currentStepEl = document.getElementById(`modify-step-${modifyCurrentAttempt + 1}`);
      if (currentStepEl) {
        currentStepEl.classList.remove('active');
        currentStepEl.classList.add('completed');
      }

      if (modifySuccessfulAttempts.length === 3) {
        if (guidance) {
          guidance.innerHTML = `<span style="color:#34d399; font-weight:700;">🎉 All 3 calibration attempts completed! Submitting update to server with authorization token...</span>`;
        }
        updateCameraOverlay({
          token: expectedToken,
          stepIndex: modifyActiveStepIndex - 1,
          totalSteps: modifyTargetSequence.length,
          mode: modifyEnrollMode,
          attempt: 3,
          feedbackText: '🎉 All 3 calibration attempts completed! Submitting update...',
          feedbackState: 'matched'
        });
        finalizeModifyEnrollment();
      } else {
        const nextAttempt = modifyCurrentAttempt + 1;
        if (guidance) {
          guidance.innerHTML = `<span style="color:#34d399;">✓ Attempt ${modifyCurrentAttempt + 1} passed! Next attempt in 1.2s...</span>`;
        }
        updateCameraOverlay({
          token: expectedToken,
          stepIndex: modifyActiveStepIndex - 1,
          totalSteps: modifyTargetSequence.length,
          mode: modifyEnrollMode,
          attempt: modifyCurrentAttempt + 1,
          feedbackText: `✓ Attempt ${modifyCurrentAttempt + 1} passed! Next attempt in 1.2s...`,
          feedbackState: 'matched'
        });
        setTimeout(() => {
          if (isModifyEnrolling) setupModifyAttempt(nextAttempt);
        }, 1200);
      }
    }
  } else {
    if (node) {
      node.classList.remove('active-target');
      node.classList.add('failed');
      node.innerHTML = `✕ ${detectedToken}`;
    }

    const guidance = document.getElementById('modify-live-guidance');
    if (guidance) {
      guidance.innerHTML = `<span style="color:#f87171;">⚠️ Detected '${detectedToken}' instead of '${expectedToken}'. Resetting Attempt ${modifyCurrentAttempt + 1} in 1.2s...</span>`;
    }

    updateCameraOverlay({
      token: expectedToken,
      stepIndex: modifyActiveStepIndex,
      totalSteps: modifyTargetSequence.length,
      mode: modifyEnrollMode,
      attempt: modifyCurrentAttempt + 1,
      feedbackText: `✕ Detected '${detectedToken}' instead of '${expectedToken}'. Resetting attempt...`,
      feedbackState: 'failed'
    });

    setTimeout(() => {
      if (isModifyEnrolling) setupModifyAttempt(modifyCurrentAttempt);
    }, 1200);
  }
}

async function finalizeModifyEnrollment() {
  if (!activeUpdateTemplate || !activeUpdateAuthToken) return;

  const username = getActiveGestureUser();
  const nameInput = document.getElementById('modify-sig-name');
  const sigName = nameInput ? nameInput.value.trim() : activeUpdateTemplate.signature_name;

  try {
    const res = await fetch(`${API_BASE}/api/visual-gesture/templates/${activeUpdateTemplate.id}`, {
      method: 'PUT',
      headers: {
        'Content-Type': 'application/json',
        'X-User-Identity': username
      },
      body: JSON.stringify({
        username,
        signature_name: sigName,
        sequence: modifyTargetSequence,
        mode: modifyEnrollMode,
        enrollment_attempts: modifySuccessfulAttempts,
        update_auth_token: activeUpdateAuthToken
      })
    });

    const data = await res.json();
    if (res.ok) {
      alert(`✓ Visual gesture signature '${sigName}' successfully updated and recalibrated!`);
      activeUpdateTemplate = null;
      activeUpdateAuthToken = null;
      loadUserVisualGestureTemplates(username);
      loadVisualGestureLogs();
      if (typeof window !== 'undefined' && window.unifiedUI && typeof window.unifiedUI.refreshTemplates === 'function') {
        window.unifiedUI.refreshTemplates();
      }
      if (document.getElementById('tab-unified')?.classList.contains('active')) {
        navigateToGestureScreen('gesture-screen-update-select');
      } else {
        navigateToGestureScreen('gesture-screen-landing');
      }
    } else {
      alert('Update Error: ' + (data.detail || 'Failed to update template.'));
    }
  } catch (err) {
    alert('Network error updating template: ' + err);
  } finally {
    isModifyEnrolling = false;
    document.getElementById('btn-modify-start-enrollment').disabled = false;
    document.getElementById('btn-modify-cancel-enrollment').disabled = true;
  }
}

function resetModifyEnrollmentUI() {
  isModifyEnrolling = false;
  modifyCurrentAttempt = 0;
  modifySuccessfulAttempts = [];
  modifyActiveStepIndex = 0;

  [1, 2, 3].forEach(num => {
    const el = document.getElementById(`modify-step-${num}`);
    if (el) el.classList.remove('active', 'completed');
  });

  const badge = document.getElementById('modify-stepper-badge');
  if (badge) badge.textContent = '0 / 3 Complete';

  const track = document.getElementById('modify-live-track');
  if (track) track.innerHTML = '<span style="color:var(--text-dim); font-size:0.75rem;">Awaiting recalibration start...</span>';

  const guidance = document.getElementById('modify-live-guidance');
  if (guidance) guidance.innerHTML = 'Start camera and click <strong>Begin 3-Attempt Recalibration</strong> when positioned.';

  const btnStart = document.getElementById('btn-modify-start-enrollment');
  const btnCancel = document.getElementById('btn-modify-cancel-enrollment');
  if (btnStart) btnStart.disabled = false;
  if (btnCancel) btnCancel.disabled = true;
}

// ----------------------------------------------------------------------------
// Screen 7: Test Authentication Controller
// ----------------------------------------------------------------------------

function initTestAuthEvents() {
  const btnBack = document.getElementById('btn-back-to-landing-from-test');
  const selectSig = document.getElementById('test-auth-signature-select');
  const btnCamStart = document.getElementById('btn-test-cam-start');
  const btnCamStop = document.getElementById('btn-test-cam-stop');
  const btnRetry = document.getElementById('btn-test-retry');

  if (btnBack) {
    btnBack.addEventListener('click', () => {
      navigateToGestureScreen('gesture-screen-landing');
    });
  }

  if (btnCamStart) {
    btnCamStart.addEventListener('click', async () => {
      const btnRetry = document.getElementById('btn-test-retry');
      if (btnRetry) btnRetry.style.display = 'none';
      await startStudioCamera();
    });
  }

  if (btnCamStop) {
    btnCamStop.addEventListener('click', () => {
      stopTestVerificationSession();
      stopStudioCamera();
    });
  }

  if (btnRetry) {
    btnRetry.addEventListener('click', async () => {
      btnRetry.style.display = 'none';
      const resultContainer = document.getElementById('test-verification-result-container');
      if (resultContainer) resultContainer.style.display = 'none';

      if (window.visualGestureEngine && window.visualGestureEngine.isRunning) {
        startTestVerificationSession();
      } else {
        await startStudioCamera();
      }
    });
  }

  if (selectSig) {
    selectSig.addEventListener('change', () => {
      const templateId = Number(selectSig.value);
      if (!templateId) {
        renderSequenceChips('test-target-sequence-preview', []);
        activeTestTemplate = null;
        return;
      }
      const username = getActiveGestureUser();
      fetch(`${API_BASE}/api/visual-gesture/templates/${encodeURIComponent(username)}`, {
        headers: { 'X-User-Identity': username }
      })
        .then(res => res.json())
        .then(data => {
          const t = (data.templates || []).find(tmpl => tmpl.id === templateId);
          if (t) {
            activeTestTemplate = t;
            renderSequenceChips('test-target-sequence-preview', t.sequence);
            const curToken = t.sequence[0] || 'DOUBLE_BLINK';
            updateCameraOverlay({
              token: curToken,
              stepIndex: 0,
              totalSteps: t.sequence.length,
              mode: t.sequence.length === 1 ? 'preset' : 'custom',
              attempt: 1,
              feedbackText: 'Click Start Camera & Verify to evaluate your signature',
              feedbackState: 'idle'
            });

            // If camera is already running, immediately re-arm verification for this new signature
            if (window.visualGestureEngine && window.visualGestureEngine.isRunning && !isTestSubmitting) {
              startTestVerificationSession();
            }
          }
        });
    });
  }
}

async function setupTestAuthScreen(username) {
  const select = document.getElementById('test-auth-signature-select');
  if (!select) return;

  select.innerHTML = '<option value="">Loading signatures...</option>';

  const resultContainer = document.getElementById('test-verification-result-container');
  if (resultContainer) resultContainer.style.display = 'none';

  const btnRetry = document.getElementById('btn-test-retry');
  if (btnRetry) btnRetry.style.display = 'none';

  try {
    const res = await fetch(`${API_BASE}/api/visual-gesture/templates/${encodeURIComponent(username)}`, {
      headers: { 'X-User-Identity': username }
    });
    const data = await res.json();
    const templates = data.templates || [];

    select.innerHTML = '';
    if (templates.length === 0) {
      select.innerHTML = '<option value="">-- No enrolled signatures --</option>';
      renderSequenceChips('test-target-sequence-preview', []);
      activeTestTemplate = null;
      const guidance = document.getElementById('test-live-guidance');
      if (guidance) guidance.innerHTML = '<span style="color:#fbbf24;">No enrolled visual gesture signatures found for this identity. Please enroll a signature first in Signature Management.</span>';
      return;
    }

    templates.forEach(t => {
      const opt = document.createElement('option');
      opt.value = t.id;
      opt.textContent = `${t.signature_name} (${t.sequence.length} gestures)`;
      select.appendChild(opt);
    });

    // Select first template by default
    select.value = templates[0].id;
    activeTestTemplate = templates[0];
    renderSequenceChips('test-target-sequence-preview', templates[0].sequence);

    const curToken = templates[0].sequence[0] || 'DOUBLE_BLINK';
    updateCameraOverlay({
      token: curToken,
      stepIndex: 0,
      totalSteps: templates[0].sequence.length,
      mode: templates[0].sequence.length === 1 ? 'preset' : 'custom',
      attempt: 1,
      feedbackText: 'Click Start Camera & Verify to begin automatic evaluation',
      feedbackState: 'idle'
    });

    const guidance = document.getElementById('test-live-guidance');
    if (guidance) guidance.innerHTML = 'Select an enrolled signature and click <strong>Start Camera & Verify</strong>. Verification will begin automatically when the camera is ready.';

    // If camera is already active, auto-trigger verification
    if (window.visualGestureEngine && window.visualGestureEngine.isRunning && !isTestVerifying && !isTestSubmitting) {
      startTestVerificationSession();
    }
  } catch (err) {
    select.innerHTML = '<option value="">Error loading signatures</option>';
  }
}

async function startTestVerificationSession() {
  if (!activeTestTemplate) {
    alert('Please select an enrolled visual gesture signature to test.');
    return;
  }

  // Guard against duplicate / concurrent verification runs
  if (isTestVerifying || isTestSubmitting) return;

  isTestVerifying = true;
  isTestSubmitting = false;
  testVerifyStepIndex = 0;
  testVerifyTokens = [];
  testVerifyTimestamps = [];

  // Setup 25-second timeout safeguard
  if (testVerifyTimeoutTimer) clearTimeout(testVerifyTimeoutTimer);
  testVerifyTimeoutTimer = setTimeout(() => {
    if (isTestVerifying && !isTestSubmitting) {
      handleTestVerificationTimeout();
    }
  }, 25000);

  renderLiveTrackNodes('test-live-track', activeTestTemplate.sequence, 0);

  const guidance = document.getElementById('test-live-guidance');
  if (guidance) {
    guidance.innerHTML = `⚡ <strong>Live Verification Active:</strong> Perform Step 1: <strong style="color:#38bdf8;">[${activeTestTemplate.sequence[0]}]</strong> in front of camera.`;
  }

  const resultContainer = document.getElementById('test-verification-result-container');
  if (resultContainer) resultContainer.style.display = 'none';

  const btnRetry = document.getElementById('btn-test-retry');
  if (btnRetry) btnRetry.style.display = 'none';

  const curToken = activeTestTemplate.sequence[0];
  updateCameraOverlay({
    token: curToken,
    stepIndex: 0,
    totalSteps: activeTestTemplate.sequence.length,
    mode: activeTestTemplate.sequence.length === 1 ? 'preset' : 'custom',
    attempt: 1,
    feedbackText: `Waiting for gesture 1 of ${activeTestTemplate.sequence.length}... Position face or hand clearly`,
    feedbackState: 'idle'
  });
}

function handleGestureDuringTestVerify(evt) {
  if (!isTestVerifying || isTestSubmitting || !activeTestTemplate) return;

  const expectedToken = activeTestTemplate.sequence[testVerifyStepIndex];
  const detectedToken = evt.gesture;

  testVerifyTokens.push(detectedToken);
  testVerifyTimestamps.push(evt.timestamp);

  const node = document.getElementById(`test-live-track-node-${testVerifyStepIndex}`);

  if (detectedToken === expectedToken) {
    if (node) {
      node.classList.remove('active-target');
      node.classList.add('matched');
      node.innerHTML = `✓ ${detectedToken}`;
    }
    testVerifyStepIndex++;

    if (testVerifyStepIndex < activeTestTemplate.sequence.length) {
      const nextNode = document.getElementById(`test-live-track-node-${testVerifyStepIndex}`);
      if (nextNode) {
        nextNode.classList.add('active-target');
        nextNode.innerHTML = `▶ ${activeTestTemplate.sequence[testVerifyStepIndex]}`;
      }
      const guidance = document.getElementById('test-live-guidance');
      if (guidance) {
        guidance.innerHTML = `✓ Step ${testVerifyStepIndex} matched! Next perform: <strong style="color:#38bdf8;">[${activeTestTemplate.sequence[testVerifyStepIndex]}]</strong>.`;
      }
      updateCameraOverlay({
        token: activeTestTemplate.sequence[testVerifyStepIndex],
        stepIndex: testVerifyStepIndex,
        totalSteps: activeTestTemplate.sequence.length,
        mode: activeTestTemplate.sequence.length === 1 ? 'preset' : 'custom',
        attempt: 1,
        feedbackText: `✓ Step ${testVerifyStepIndex} matched! Next: [${activeTestTemplate.sequence[testVerifyStepIndex]}]`,
        feedbackState: 'matched'
      });
    } else {
      if (testVerifyTimeoutTimer) {
        clearTimeout(testVerifyTimeoutTimer);
        testVerifyTimeoutTimer = null;
      }
      updateCameraOverlay({
        token: detectedToken,
        stepIndex: activeTestTemplate.sequence.length - 1,
        totalSteps: activeTestTemplate.sequence.length,
        mode: activeTestTemplate.sequence.length === 1 ? 'preset' : 'custom',
        attempt: 1,
        feedbackText: '✓ Full sequence matched! Submitting for biometric evaluation...',
        feedbackState: 'matched'
      });
      submitTestVerification();
    }
  } else {
    if (testVerifyTimeoutTimer) {
      clearTimeout(testVerifyTimeoutTimer);
      testVerifyTimeoutTimer = null;
    }
    if (node) {
      node.classList.remove('active-target');
      node.classList.add('failed');
      node.innerHTML = `✕ ${detectedToken}`;
    }
    updateCameraOverlay({
      token: expectedToken,
      stepIndex: testVerifyStepIndex,
      totalSteps: activeTestTemplate.sequence.length,
      mode: activeTestTemplate.sequence.length === 1 ? 'preset' : 'custom',
      attempt: 1,
      feedbackText: `✕ Detected '${detectedToken}' instead of '${expectedToken}'.`,
      feedbackState: 'failed'
    });
    submitTestVerification();
  }
}

async function submitTestVerification() {
  if (!activeTestTemplate) return;
  isTestVerifying = false;
  isTestSubmitting = true;

  if (testVerifyTimeoutTimer) {
    clearTimeout(testVerifyTimeoutTimer);
    testVerifyTimeoutTimer = null;
  }

  const username = getActiveGestureUser();
  const guidance = document.getElementById('test-live-guidance');
  if (guidance) guidance.innerHTML = 'Evaluating visual gesture biometrics and temporal cadence...';

  try {
    const res = await fetch(`${API_BASE}/api/visual-gesture/verify`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-User-Identity': username
      },
      body: JSON.stringify({
        username,
        template_id: activeTestTemplate.id,
        tokens: testVerifyTokens,
        timestamps: testVerifyTimestamps,
        purpose: 'verification'
      })
    });
    const data = await res.json();
    renderTestVerificationResult(data);
    loadVisualGestureLogs();
  } catch (err) {
    alert('Verification error: ' + err);
  } finally {
    isTestSubmitting = false;
  }
}

function renderTestVerificationResult(data) {
  const container = document.getElementById('test-verification-result-container');
  const title = document.getElementById('test-verify-result-title');
  const badge = document.getElementById('test-verify-result-badge');
  const statusTag = document.getElementById('test-verify-result-status-tag');
  const icon = document.getElementById('test-verify-result-icon');
  const explanation = document.getElementById('test-verify-result-explanation');
  const metricMatch = document.getElementById('test-metric-match-score');
  const metricTiming = document.getElementById('test-metric-timing-score');
  const metricDelta = document.getElementById('test-metric-interval-delta');
  const btnRetry = document.getElementById('btn-test-retry');
  const guidance = document.getElementById('test-live-guidance');

  if (!container) return;

  const username = getActiveGestureUser();
  container.className = 'verification-result-box';

  if (data.result === 'MATCH') {
    container.classList.add('match');
    if (badge) {
      badge.style.background = '#10b981';
      badge.style.color = '#020617';
      badge.style.border = 'none';
      badge.textContent = 'ACCESS GRANTED';
    }
    if (statusTag) {
      statusTag.textContent = 'Identity Verified';
      statusTag.style.color = '#34d399';
    }
    if (icon) {
      icon.innerHTML = '✓';
      icon.style.background = 'rgba(16, 185, 129, 0.2)';
      icon.style.borderColor = '#10b981';
      icon.style.color = '#34d399';
    }
    if (title) {
      title.innerHTML = `Verified as <span style="color:#34d399;">@${username}</span>`;
    }
    if (guidance) {
      guidance.innerHTML = `<span style="color:#34d399; font-weight:700;">✓ ACCESS GRANTED — Identity verified for @${username}.</span>`;
    }

    updateCameraOverlay({
      feedbackText: `✓ ACCESS GRANTED: Verified as @${username} (${(data.match_score * 100).toFixed(0)}% pattern, ${(data.timing_score * 100).toFixed(0)}% timing)`,
      feedbackState: 'matched'
    });

    if (btnRetry) {
      btnRetry.style.display = 'inline-flex';
      btnRetry.textContent = '✓ Test Again';
    }

    // Cleanly stop camera stream upon successful authentication
    setTimeout(() => {
      stopStudioCamera();
    }, 500);
  } else if (data.result === 'MISMATCH') {
    container.classList.add('mismatch');
    if (badge) {
      badge.style.background = '#ef4444';
      badge.style.color = '#ffffff';
      badge.style.border = 'none';
      badge.textContent = 'VERIFICATION FAILED';
    }
    if (statusTag) {
      statusTag.textContent = 'Pattern or Cadence Discrepancy';
      statusTag.style.color = '#f87171';
    }
    if (icon) {
      icon.innerHTML = '✕';
      icon.style.background = 'rgba(239, 68, 68, 0.2)';
      icon.style.borderColor = '#ef4444';
      icon.style.color = '#f87171';
    }
    if (title) {
      title.textContent = 'Signature Alignment Failed';
    }
    if (guidance) {
      guidance.innerHTML = `<span style="color:#f87171;">✕ Verification failed (${data.result}). Click <strong>Try Again</strong> to re-evaluate your signature.</span>`;
    }

    updateCameraOverlay({
      feedbackText: `✕ Alignment Failed: ${data.result}. Click Try Again to retry.`,
      feedbackState: 'failed'
    });

    if (btnRetry) {
      btnRetry.style.display = 'inline-flex';
      btnRetry.textContent = '🔄 Try Again';
    }
  } else {
    container.classList.add('insufficient');
    if (badge) {
      badge.style.background = '#f59e0b';
      badge.style.color = '#020617';
      badge.style.border = 'none';
      badge.textContent = 'INSUFFICIENT DATA';
    }
    if (statusTag) {
      statusTag.textContent = 'Incomplete Sequence';
      statusTag.style.color = '#fbbf24';
    }
    if (icon) {
      icon.innerHTML = '!';
      icon.style.background = 'rgba(245, 158, 11, 0.2)';
      icon.style.borderColor = '#f59e0b';
      icon.style.color = '#fbbf24';
    }
    if (title) {
      title.textContent = 'Incomplete Gesture Sequence';
    }
    if (guidance) {
      guidance.innerHTML = `<span style="color:#fbbf24;">⚠️ Incomplete gesture sequence. Click <strong>Try Again</strong> to retry.</span>`;
    }

    updateCameraOverlay({
      feedbackText: `⚠️ Insufficient gestures captured. Click Try Again to retry.`,
      feedbackState: 'calibrating'
    });

    if (btnRetry) {
      btnRetry.style.display = 'inline-flex';
      btnRetry.textContent = '🔄 Try Again';
    }
  }

  if (explanation) explanation.textContent = data.explanation;
  if (metricMatch) metricMatch.textContent = `${(data.match_score * 100).toFixed(1)}%`;
  if (metricTiming) metricTiming.textContent = `${(data.timing_score * 100).toFixed(1)}%`;
  if (metricDelta) {
    const d = data.details?.mean_interval_delta_ms;
    metricDelta.textContent = d !== undefined ? `±${Math.round(d)}ms` : '--';
  }

  container.style.display = 'block';
}

function handleTestVerificationTimeout() {
  isTestVerifying = false;
  isTestSubmitting = false;

  const container = document.getElementById('test-verification-result-container');
  const title = document.getElementById('test-verify-result-title');
  const badge = document.getElementById('test-verify-result-badge');
  const statusTag = document.getElementById('test-verify-result-status-tag');
  const icon = document.getElementById('test-verify-result-icon');
  const explanation = document.getElementById('test-verify-result-explanation');
  const metricMatch = document.getElementById('test-metric-match-score');
  const metricTiming = document.getElementById('test-metric-timing-score');
  const metricDelta = document.getElementById('test-metric-interval-delta');
  const btnRetry = document.getElementById('btn-test-retry');
  const guidance = document.getElementById('test-live-guidance');

  if (container) {
    container.className = 'verification-result-box insufficient';
    if (badge) {
      badge.style.background = '#f59e0b';
      badge.style.color = '#020617';
      badge.textContent = 'TIMEOUT';
    }
    if (statusTag) {
      statusTag.textContent = 'No Gesture Detected';
      statusTag.style.color = '#fbbf24';
    }
    if (icon) {
      icon.innerHTML = '⏱️';
      icon.style.background = 'rgba(245, 158, 11, 0.2)';
      icon.style.borderColor = '#f59e0b';
      icon.style.color = '#fbbf24';
    }
    if (title) title.textContent = 'Verification Timed Out';
    if (explanation) explanation.textContent = 'No visual gestures were detected within the 25-second evaluation window. Please ensure your camera has a clear, well-lit view of your face or hand and click Try Again.';
    if (metricMatch) metricMatch.textContent = '--';
    if (metricTiming) metricTiming.textContent = '--';
    if (metricDelta) metricDelta.textContent = '--';
    container.style.display = 'block';
  }

  if (guidance) {
    guidance.innerHTML = `<span style="color:#fbbf24;">⏱️ Verification timed out. No gesture detected within 25 seconds. Click <strong>Try Again</strong> to retry.</span>`;
  }

  updateCameraOverlay({
    feedbackText: '⏱️ Verification timed out. Click Try Again below.',
    feedbackState: 'failed'
  });

  if (btnRetry) {
    btnRetry.style.display = 'inline-flex';
    btnRetry.textContent = '🔄 Try Again';
  }
}

function stopTestVerificationSession() {
  if (testVerifyTimeoutTimer) {
    clearTimeout(testVerifyTimeoutTimer);
    testVerifyTimeoutTimer = null;
  }
  isTestVerifying = false;
  isTestSubmitting = false;
  const track = document.getElementById('test-live-track');
  if (track) track.innerHTML = '<span style="color:var(--text-dim); font-size:0.75rem;">Verification session stopped.</span>';
  const guidance = document.getElementById('test-live-guidance');
  if (guidance) guidance.innerHTML = 'Verification session stopped. Click <strong>Start Camera & Verify</strong> to retry.';
}

// ----------------------------------------------------------------------------
// Shared Rendering Helpers
// ----------------------------------------------------------------------------

function renderSequenceChips(containerId, sequence) {
  const container = document.getElementById(containerId);
  if (!container) return;
  container.innerHTML = '';

  if (!sequence || sequence.length === 0) {
    container.innerHTML = '<span style="color:var(--text-dim);font-size:0.75rem;">No gestures configured.</span>';
    return;
  }

  sequence.forEach((tok, idx) => {
    const isBlink = tok.includes('BLINK');
    const badge = document.createElement('span');
    badge.className = `gesture-chip ${isBlink ? 'blink' : 'hand'}`;
    const icon = isBlink ? '👀' : '🖐️';
    badge.innerHTML = `
      <span style="font-size:0.7rem; color:var(--text-dim); font-family:var(--font-mono);">${idx + 1}.</span>
      <span>${icon} ${tok}</span>
    `;
    container.appendChild(badge);

    if (idx < sequence.length - 1) {
      const arrow = document.createElement('span');
      arrow.style.color = '#64748b';
      arrow.style.fontSize = '0.75rem';
      arrow.textContent = '→';
      container.appendChild(arrow);
    }
  });
}

function renderLiveTrackNodes(containerId, sequence, activeIdx) {
  const track = document.getElementById(containerId);
  if (!track) return;
  track.innerHTML = '';

  sequence.forEach((tok, idx) => {
    const node = document.createElement('div');
    node.id = `${containerId}-node-${idx}`;
    node.className = 'live-token-node';

    if (idx < activeIdx) {
      node.classList.add('matched');
      node.innerHTML = `✓ ${tok}`;
    } else if (idx === activeIdx) {
      node.classList.add('active-target');
      node.innerHTML = `▶ ${tok}`;
    } else {
      node.innerHTML = `○ ${tok}`;
    }
    track.appendChild(node);

    if (idx < sequence.length - 1) {
      const arrow = document.createElement('span');
      arrow.style.color = '#475569';
      arrow.style.fontSize = '0.75rem';
      arrow.textContent = '→';
      track.appendChild(arrow);
    }
  });
}

// ----------------------------------------------------------------------------
// Loaders: Templates & Logs
// ----------------------------------------------------------------------------

async function loadUserVisualGestureTemplates(username) {
  if (!username) username = getActiveGestureUser();

  const container = document.getElementById('saved-signatures-list');
  if (!container) return;

  try {
    const res = await fetch(`${API_BASE}/api/visual-gesture/templates/${encodeURIComponent(username)}`, {
      headers: { 'X-User-Identity': username }
    });
    const data = await res.json();
    const templates = data.templates || [];

    if (templates.length === 0) {
      container.innerHTML = `
        <div style="text-align:center; color:var(--text-dim); font-size:0.78rem; padding:1.25rem 0;">
          No visual gesture signatures enrolled for <strong>${username}</strong>.
        </div>
      `;
      return;
    }

    container.innerHTML = '';
    templates.forEach(t => {
      const card = document.createElement('div');
      card.className = 'gesture-sig-card';

      const sequenceHtml = t.sequence.map((tok, i) => {
        const isBlink = tok.includes('BLINK');
        return `<span class="badge" style="background:${isBlink ? 'rgba(56,189,248,0.15)' : 'rgba(192,132,252,0.15)'}; color:${isBlink ? '#38bdf8' : '#c084fc'}; font-size:0.68rem; padding:1px 6px;">${i + 1}. ${tok}</span>`;
      }).join(' <span style="color:#64748b;font-size:0.7rem;">→</span> ');

      card.innerHTML = `
        <div>
          <div style="font-weight:700; color:#f8fafc; font-size:0.85rem; margin-bottom:4px;">
            ${t.signature_name}
          </div>
          <div style="margin-bottom:6px;">
            ${sequenceHtml}
          </div>
          <div style="font-size:0.7rem; color:var(--text-dim); font-family:var(--font-mono);">
            Enrolled: ${new Date(t.created_at).toLocaleDateString()} (${t.enrollment_attempts_count} attempts)
          </div>
        </div>
        <div style="display:flex; gap:6px;">
          <button class="btn btn-secondary" onclick="deleteVisualGestureTemplate(${t.id})" style="padding:4px 8px; font-size:0.75rem; color:#f87171;" title="Delete Template">
            ✕
          </button>
        </div>
      `;
      container.appendChild(card);
    });
  } catch (err) {
    console.error('Failed to load user templates:', err);
  }
}

window.deleteVisualGestureTemplate = async function (templateId) {
  if (!confirm('Are you sure you want to delete this enrolled gesture signature?')) return;
  const username = getActiveGestureUser();

  try {
    const res = await fetch(`${API_BASE}/api/visual-gesture/templates/${templateId}?username=${encodeURIComponent(username)}`, {
      method: 'DELETE',
      headers: { 'X-User-Identity': username }
    });
    if (res.ok) {
      loadUserVisualGestureTemplates(username);
      if (activeGestureScreen === 'gesture-screen-update-select' || document.getElementById('tab-unified')?.classList.contains('active')) {
        renderUpdateSelectTemplates(username);
      }
      if (typeof window !== 'undefined' && window.unifiedUI && typeof window.unifiedUI.refreshTemplates === 'function') {
        window.unifiedUI.refreshTemplates();
      }
    } else {
      const errData = await res.json().catch(() => ({}));
      alert('Failed to delete template: ' + (errData.detail || 'Access denied'));
    }
  } catch (err) {
    alert('Error deleting template: ' + err);
  }
};

window.loadVisualGestureLogs = async function () {
  const tbody = document.getElementById('gesture-logs-tbody');
  if (!tbody) return;

  const username = getActiveGestureUser();

  try {
    const url = username
      ? `${API_BASE}/api/visual-gesture/logs?limit=30&username=${encodeURIComponent(username)}`
      : `${API_BASE}/api/visual-gesture/logs?limit=30`;

    const res = await fetch(url, {
      headers: username ? { 'X-User-Identity': username } : {}
    });
    const data = await res.json();
    const logs = data.logs || [];

    if (logs.length === 0) {
      tbody.innerHTML = `
        <tr>
          <td colspan="8" style="padding: 20px; text-align: center; color: var(--text-dim);">
            No visual gesture shadow verifications recorded yet.
          </td>
        </tr>
      `;
      return;
    }

    tbody.innerHTML = '';
    logs.forEach(l => {
      const tr = document.createElement('tr');
      tr.style.borderBottom = '1px solid rgba(255,255,255,0.04)';

      let badgeBg = 'rgba(16, 185, 129, 0.15)';
      let badgeColor = '#34d399';
      if (l.result === 'MISMATCH') {
        badgeBg = 'rgba(239, 68, 68, 0.15)';
        badgeColor = '#f87171';
      } else if (l.result === 'INSUFFICIENT_DATA') {
        badgeBg = 'rgba(245, 158, 11, 0.15)';
        badgeColor = '#fbbf24';
      }

      tr.innerHTML = `
        <td style="padding: 8px; font-family: var(--font-mono); font-size: 0.72rem; color: #64748b;">${new Date(l.timestamp).toLocaleTimeString()}</td>
        <td style="padding: 8px; font-weight: 600;">${l.username}</td>
        <td style="padding: 8px; font-size: 0.8rem; color: #cbd5e1;">${l.signature_name}</td>
        <td style="padding: 8px; font-family: var(--font-mono); font-size: 0.72rem; color: #94a3b8;">${l.attempted_sequence.join(' → ')}</td>
        <td style="padding: 8px;">
          <span class="badge" style="background:${badgeBg}; color:${badgeColor}; border:1px solid currentColor; padding:1px 6px; font-size:0.7rem;">
            ${l.result}
          </span>
        </td>
        <td style="padding: 8px; font-family: var(--font-mono); color: #38bdf8;">${(l.match_score * 100).toFixed(1)}%</td>
        <td style="padding: 8px; font-family: var(--font-mono); color: #c084fc;">${(l.timing_score * 100).toFixed(1)}%</td>
        <td style="padding: 8px; font-size: 0.75rem; color: #94a3b8; max-width: 240px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="${l.explanation}">
          ${l.explanation}
        </td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error('Failed to load visual gesture logs:', err);
  }
};

window.mountGestureModules = mountGestureModules;
window.mountCameraTo = mountCameraTo;
window.stopStudioCamera = stopStudioCamera;
window.navigateToGestureScreen = navigateToGestureScreen;
window.renderUpdateSelectTemplates = renderUpdateSelectTemplates;
window.updateCreateTargetSequence = updateCreateTargetSequence;
window.resetCreateEnrollmentUI = resetCreateEnrollmentUI;
window.getActiveGestureUser = getActiveGestureUser;
