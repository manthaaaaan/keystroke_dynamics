/**
 * UnifiedVerificationUI (Phase U-3)
 * UI & Integration Controller for Unified Face + Visual Gesture Verification
 *
 * Uses UnifiedBiometricSession as the sole camera & verification controller.
 * Shadow-only evaluation: BehavioralAnomalyDetector remains sole authentication authority (weight = 1.0).
 */

class UnifiedVerificationUI {
  constructor(options = {}) {
    this.apiBase = options.apiBase !== undefined
      ? options.apiBase
      : (typeof API_BASE !== 'undefined' ? API_BASE : '');
    this.fetchFn = options.fetchFn || (
      typeof window !== 'undefined' && typeof window.fetch === 'function'
        ? window.fetch.bind(window)
        : (typeof fetch !== 'undefined' ? fetch : null)
    );
    this.session = options.session || null;

    this.hasFaceTemplate = false;
    this.gestureTemplates = [];
    this.selectedGestureTemplate = null;
    this._templateLoadSeq = 0;
    this.activeSubTab = 'unified-subtab-verify';
  }

  init() {
    const userSel = document.getElementById('unified-user-select');
    const gestureSel = document.getElementById('unified-gesture-select');

    if (userSel) {
      userSel.addEventListener('change', () => this.onUserChanged());
    }
    if (gestureSel) {
      gestureSel.addEventListener('change', () => this.onGestureSelectionChanged());
    }
    document.querySelectorAll('.unified-subnav-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const targetId = btn.getAttribute('data-unified-subtab');
        if (targetId) {
          this.switchSubTab(targetId);
        }
      });
    });
  }

  getActiveUser() {
    const sel = document.getElementById('unified-user-select');
    return (sel && sel.value) ? sel.value.trim() : 'alice_admin';
  }

  _ensureSession() {
    if (!this.session) {
      const SessionCls = typeof UnifiedBiometricSession !== 'undefined'
        ? UnifiedBiometricSession
        : (typeof require !== 'undefined' ? require('./unified_biometric_session.js').UnifiedBiometricSession : null);
      if (!SessionCls) {
        throw new Error('UnifiedBiometricSession is not loaded.');
      }
      this.session = new SessionCls({
        apiBase: this.apiBase,
        fetchFn: this.fetchFn,
        onStateChange: (state) => this.renderSessionState(state),
        onTelemetry: (telemetry) => this.renderTelemetry(telemetry)
      });
    } else {
      this.session.onStateChange = (state) => this.renderSessionState(state);
      this.session.onTelemetry = (telemetry) => this.renderTelemetry(telemetry);
    }
    return this.session;
  }

  _mountUnifiedModules() {
    if (typeof window === 'undefined') return;
    if (window.faceStudio && typeof window.faceStudio.mountModules === 'function') {
      window.faceStudio.mountModules('unified');
    }
    if (typeof window.mountGestureModules === 'function') {
      window.mountGestureModules('unified');
    }
  }

  _stopAllCameras() {
    this.stopSession();
    if (typeof window !== 'undefined') {
      if (window.faceStudio && typeof window.faceStudio.stopCamera === 'function') {
        window.faceStudio.stopCamera();
      }
      if (typeof window.stopStudioCamera === 'function') {
        window.stopStudioCamera();
      }
    }
  }

  _syncBadgeMirror(mirrorId, sourceBadge) {
    const mirror = document.getElementById(mirrorId);
    if (!mirror || !sourceBadge) return;
    mirror.textContent = sourceBadge.textContent;
    mirror.style.color = sourceBadge.style.color;
    mirror.style.borderColor = sourceBadge.style.borderColor;
    mirror.style.background = sourceBadge.style.background;
  }

  switchSubTab(targetId) {
    // Safe camera teardown before changing sections
    this._stopAllCameras();

    this.activeSubTab = targetId;

    document.querySelectorAll('.unified-subnav-btn').forEach(btn => {
      if (btn.getAttribute('data-unified-subtab') === targetId) {
        btn.classList.add('active');
      } else {
        btn.classList.remove('active');
      }
    });

    document.querySelectorAll('.unified-subtab-panel').forEach(panel => {
      if (panel.id === targetId) {
        panel.classList.add('active');
        panel.style.display = 'block';
      } else {
        panel.classList.remove('active');
        panel.style.display = 'none';
      }
    });

    this._mountUnifiedModules();

    if (targetId === 'unified-subtab-enroll' && typeof window !== 'undefined') {
      if (typeof window.mountCameraTo === 'function') {
        window.mountCameraTo('camera-mount-create');
      }
      if (typeof window.updateCreateTargetSequence === 'function') {
        window.updateCreateTargetSequence();
      }
      if (typeof window.resetCreateEnrollmentUI === 'function') {
        window.resetCreateEnrollmentUI();
      }
    } else if (targetId === 'unified-subtab-templates' && typeof window !== 'undefined') {
      if (window.faceStudio) {
        if (typeof window.faceStudio.loadTemplateStatus === 'function') {
          window.faceStudio.loadTemplateStatus();
        }
        if (typeof window.faceStudio.loadShadowLogs === 'function') {
          window.faceStudio.loadShadowLogs(0);
        }
      }
      if (typeof window.navigateToGestureScreen === 'function') {
        window.navigateToGestureScreen('gesture-screen-update-select');
      } else if (typeof window.renderUpdateSelectTemplates === 'function') {
        window.renderUpdateSelectTemplates(this.getActiveUser());
      }
      if (typeof window.loadVisualGestureLogs === 'function') {
        window.loadVisualGestureLogs();
      }
    } else if (targetId === 'unified-subtab-verify') {
      this.refreshTemplates();
    }
  }

  async onTabActivated() {
    this._mountUnifiedModules();
    await this.refreshTemplates();
    if (this.activeSubTab === 'unified-subtab-enroll' && typeof window !== 'undefined') {
      if (typeof window.mountCameraTo === 'function') {
        window.mountCameraTo('camera-mount-create');
      }
      if (typeof window.updateCreateTargetSequence === 'function') {
        window.updateCreateTargetSequence();
      }
    } else if (this.activeSubTab === 'unified-subtab-templates' && typeof window !== 'undefined') {
      if (window.faceStudio) {
        if (typeof window.faceStudio.loadTemplateStatus === 'function') {
          window.faceStudio.loadTemplateStatus();
        }
        if (typeof window.faceStudio.loadShadowLogs === 'function') {
          window.faceStudio.loadShadowLogs(0);
        }
      }
      if (typeof window.renderUpdateSelectTemplates === 'function') {
        window.renderUpdateSelectTemplates(this.getActiveUser());
      }
      if (typeof window.loadVisualGestureLogs === 'function') {
        window.loadVisualGestureLogs();
      }
    }
  }

  async onUserChanged() {
    this._stopAllCameras();
    if (typeof window !== 'undefined') {
      if (window.faceStudio && typeof window.faceStudio.resetEnrollment === 'function') {
        window.faceStudio.resetEnrollment();
      }
      if (typeof window.resetCreateEnrollmentUI === 'function') {
        window.resetCreateEnrollmentUI();
      }
    }
    this._resetResultCards();
    await this.refreshTemplates();
    if (this.activeSubTab === 'unified-subtab-templates' && typeof window !== 'undefined') {
      if (window.faceStudio) {
        if (typeof window.faceStudio.loadTemplateStatus === 'function') {
          window.faceStudio.loadTemplateStatus();
        }
        if (typeof window.faceStudio.loadShadowLogs === 'function') {
          window.faceStudio.loadShadowLogs(0);
        }
      }
      if (typeof window.navigateToGestureScreen === 'function') {
        window.navigateToGestureScreen('gesture-screen-update-select');
      } else if (typeof window.renderUpdateSelectTemplates === 'function') {
        window.renderUpdateSelectTemplates(this.getActiveUser());
      }
      if (typeof window.loadVisualGestureLogs === 'function') {
        window.loadVisualGestureLogs();
      }
    }
  }

  onGestureSelectionChanged() {
    const gestureSel = document.getElementById('unified-gesture-select');
    const id = gestureSel ? Number(gestureSel.value) : 0;
    this.selectedGestureTemplate = this.gestureTemplates.find(t => t.id === id) || null;
    this._updateStartButtonAvailability();
  }

  async refreshTemplates() {
    const reqSeq = ++this._templateLoadSeq;
    const username = this.getActiveUser();
    const faceBadge = document.getElementById('unified-face-template-badge');
    const gestureBadge = document.getElementById('unified-gesture-template-badge');
    const gestureSel = document.getElementById('unified-gesture-select');

    this.hasFaceTemplate = false;
    this.gestureTemplates = [];
    this.selectedGestureTemplate = null;

    if (faceBadge) {
      faceBadge.textContent = 'Face Template: Checking...';
      faceBadge.style.color = 'var(--text-muted)';
      faceBadge.style.borderColor = 'rgba(255,255,255,0.12)';
      faceBadge.style.background = 'transparent';
    }
    if (gestureBadge) {
      gestureBadge.textContent = 'Gesture Template: Checking...';
      gestureBadge.style.color = 'var(--text-muted)';
      gestureBadge.style.borderColor = 'rgba(255,255,255,0.12)';
      gestureBadge.style.background = 'transparent';
    }

    const [faceSettled, gestureSettled] = await Promise.allSettled([
      (async () => {
        const res = await this.fetchFn(`${this.apiBase}/api/face/templates/${encodeURIComponent(username)}`, {
          headers: { 'X-User-Identity': username }
        });
        const data = await res.json();
        return { res, data };
      })(),
      (async () => {
        const res = await this.fetchFn(`${this.apiBase}/api/visual-gesture/templates/${encodeURIComponent(username)}`, {
          headers: { 'X-User-Identity': username }
        });
        const data = await res.json();
        return { res, data };
      })()
    ]);

    if (reqSeq !== this._templateLoadSeq) {
      return;
    }

    const faceRes = faceSettled.status === 'fulfilled' ? faceSettled.value.res : { ok: false };
    const faceData = faceSettled.status === 'fulfilled' ? faceSettled.value.data : null;
    const faceFailed = faceSettled.status !== 'fulfilled' || !faceRes.ok;

    const gestureRes = gestureSettled.status === 'fulfilled' ? gestureSettled.value.res : { ok: false };
    const gestureData = gestureSettled.status === 'fulfilled' ? gestureSettled.value.data : null;
    const gestureFailed = gestureSettled.status !== 'fulfilled' || !gestureRes.ok;

    this.hasFaceTemplate = Boolean(!faceFailed && faceData && faceData.has_active_template && faceData.template);
    if (faceBadge) {
      if (faceFailed) {
        faceBadge.textContent = 'Face Template: Error';
        faceBadge.style.color = '#f87171';
        faceBadge.style.borderColor = 'rgba(244,63,94,0.35)';
        faceBadge.style.background = 'rgba(244,63,94,0.1)';
      } else if (this.hasFaceTemplate) {
        faceBadge.textContent = 'Face Template: Ready';
        faceBadge.style.color = '#4ade80';
        faceBadge.style.borderColor = 'rgba(34,197,94,0.35)';
        faceBadge.style.background = 'rgba(34,197,94,0.1)';
      } else {
        faceBadge.textContent = 'Face Template: Missing';
        faceBadge.style.color = '#fbbf24';
        faceBadge.style.borderColor = 'rgba(251,191,36,0.35)';
        faceBadge.style.background = 'rgba(251,191,36,0.1)';
      }
      this._syncBadgeMirror('unified-enroll-face-status', faceBadge);
    }

    this.gestureTemplates = (!gestureFailed && gestureData && Array.isArray(gestureData.templates))
      ? gestureData.templates
      : [];

    if (gestureSel) {
      gestureSel.innerHTML = '';
      if (gestureFailed) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = '-- Error loading gestures --';
        gestureSel.appendChild(opt);
      } else if (this.gestureTemplates.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = '-- No enrolled gesture --';
        gestureSel.appendChild(opt);
      } else {
        this.gestureTemplates.forEach(t => {
          const opt = document.createElement('option');
          opt.value = t.id;
          opt.textContent = `${t.signature_name} (${(t.sequence || []).length} gestures)`;
          gestureSel.appendChild(opt);
        });
        gestureSel.value = this.gestureTemplates[0].id;
        this.selectedGestureTemplate = this.gestureTemplates[0];
      }
    }

    if (gestureBadge) {
      if (gestureFailed) {
        gestureBadge.textContent = 'Gesture Template: Error';
        gestureBadge.style.color = '#f87171';
        gestureBadge.style.borderColor = 'rgba(244,63,94,0.35)';
        gestureBadge.style.background = 'rgba(244,63,94,0.1)';
      } else if (this.gestureTemplates.length > 0) {
        gestureBadge.textContent = `Gesture Template: ${this.gestureTemplates.length} Enrolled`;
        gestureBadge.style.color = '#4ade80';
        gestureBadge.style.borderColor = 'rgba(34,197,94,0.35)';
        gestureBadge.style.background = 'rgba(34,197,94,0.1)';
      } else {
        gestureBadge.textContent = 'Gesture Template: Missing';
        gestureBadge.style.color = '#fbbf24';
        gestureBadge.style.borderColor = 'rgba(251,191,36,0.35)';
        gestureBadge.style.background = 'rgba(251,191,36,0.1)';
      }
      this._syncBadgeMirror('unified-enroll-gesture-status', gestureBadge);
    }

    this._updateStartButtonAvailability();
  }

  _updateStartButtonAvailability() {
    const startBtn = document.getElementById('btn-unified-start');
    const isRunning = Boolean(this.session && this.session.isRunning);
    if (startBtn) {
      startBtn.disabled = isRunning || !this.hasFaceTemplate || !this.selectedGestureTemplate;
    }
  }

  async startSession() {
    if (!this.hasFaceTemplate || !this.selectedGestureTemplate) {
      alert('Both an active Face Template and an enrolled Visual Gesture signature are required.');
      return false;
    }

    const username = this.getActiveUser();
    const video = document.getElementById('unified-video');
    const overlay = document.getElementById('unified-overlay');
    const startBtn = document.getElementById('btn-unified-start');
    const stopBtn = document.getElementById('btn-unified-stop');
    const retryBtn = document.getElementById('btn-unified-retry');
    const camBadge = document.getElementById('unified-camera-badge');
    const hudText = document.getElementById('unified-hud-text');

    this._resetResultCards();
    const session = this._ensureSession();

    if (startBtn) startBtn.disabled = true;
    if (retryBtn) retryBtn.style.display = 'none';
    if (hudText) hudText.textContent = 'Initializing shared camera & MediaPipe models...';

    try {
      await session.startSession({
        username,
        gestureTemplate: this.selectedGestureTemplate,
        videoElement: video,
        overlayCanvas: overlay
      });

      if (camBadge) {
        camBadge.textContent = 'CAMERA LIVE';
        camBadge.style.color = '#4ade80';
        camBadge.style.borderColor = 'rgba(74,222,128,0.4)';
        camBadge.style.background = 'rgba(74,222,128,0.1)';
      }
      if (stopBtn) stopBtn.disabled = false;
      if (hudText) {
        const firstToken = this.selectedGestureTemplate.sequence[0] || '';
        hudText.textContent = `Session active — Look at camera & perform: ${firstToken}`;
      }
      return true;
    } catch (err) {
      if (camBadge) camBadge.textContent = 'CAMERA ERROR';
      if (hudText) hudText.textContent = err.message || 'Failed to start unified session.';
      if (stopBtn) stopBtn.disabled = true;
      if (retryBtn) retryBtn.style.display = 'inline-flex';
      this._updateStartButtonAvailability();
      return false;
    }
  }

  stopSession() {
    if (this.session && this.session.isRunning) {
      this.session.stop('USER_STOPPED');
    }
    const camBadge = document.getElementById('unified-camera-badge');
    const stopBtn = document.getElementById('btn-unified-stop');
    const retryBtn = document.getElementById('btn-unified-retry');
    const hudText = document.getElementById('unified-hud-text');

    if (camBadge) {
      camBadge.textContent = 'CAMERA IDLE';
      camBadge.style.color = 'var(--text-muted)';
      camBadge.style.borderColor = 'rgba(255,255,255,0.1)';
      camBadge.style.background = 'transparent';
    }
    if (stopBtn) stopBtn.disabled = true;
    if (retryBtn && this.session && this.session.sessionEndedAt) {
      retryBtn.style.display = 'inline-flex';
    }
    if (hudText && (!this.session || !this.session.cameraInterrupted)) {
      hudText.textContent = 'Session stopped. Click Start Session or Retry to evaluate again.';
    }
    this._updateStartButtonAvailability();
  }

  async retrySession() {
    this.stopSession();
    return this.startSession();
  }

  renderTelemetry(t) {
    const yawEl = document.getElementById('unified-hud-yaw');
    const eyeEl = document.getElementById('unified-hud-eye');
    const hudText = document.getElementById('unified-hud-text');

    if (yawEl) yawEl.textContent = (t.yawDeg !== null && t.yawDeg !== undefined) ? `${t.yawDeg > 0 ? '+' : ''}${t.yawDeg}°` : '--';
    if (eyeEl) eyeEl.textContent = t.eyeState || '--';
    if (hudText && this.session && this.session.isRunning) {
      if (t.multiFaceViolation || t.faceCount > 1) {
        hudText.textContent = 'Multiple faces detected — only one person allowed.';
      } else if (t.faceCount === 0) {
        hudText.textContent = 'No face detected — keep face centered in view.';
      } else if (this.selectedGestureTemplate) {
        const idx = this.session.gestureState.stepIndex || 0;
        const seq = this.selectedGestureTemplate.sequence || [];
        const target = seq[idx] || seq[seq.length - 1] || '';
        hudText.textContent = `Tracking active — Perform gesture ${idx + 1}/${seq.length}: ${target}`;
      }
    }
  }

  renderSessionState(state) {
    const faceBadge = document.getElementById('unified-face-status-badge');
    const faceSim = document.getElementById('unified-face-similarity');
    const snap1El = document.getElementById('unified-snap-1-status');
    const snap2El = document.getElementById('unified-snap-2-status');
    const faceDetail = document.getElementById('unified-face-detail');

    const gestureBadge = document.getElementById('unified-gesture-status-badge');
    const gestureProg = document.getElementById('unified-gesture-progress');
    const gestureScore = document.getElementById('unified-gesture-score');
    const gestureDetail = document.getElementById('unified-gesture-detail');

    const resultCard = document.getElementById('unified-result-card');
    const verdictIcon = document.getElementById('unified-verdict-icon');
    const verdictTitle = document.getElementById('unified-verdict-title');
    const verdictDesc = document.getElementById('unified-verdict-desc');
    const timestampsEl = document.getElementById('unified-timestamps');
    const stopBtn = document.getElementById('btn-unified-stop');
    const retryBtn = document.getElementById('btn-unified-retry');
    const camBadge = document.getElementById('unified-camera-badge');

    // 1. Face Modality Card
    const f = state.face;
    if (faceBadge) faceBadge.textContent = f.status;
    if (faceSim) faceSim.textContent = typeof f.latestSimilarity === 'number' ? f.latestSimilarity.toFixed(4) : '--';
    const s1 = (f.snapshots || []).find(s => s.label === 'snapshot_1');
    const s2 = (f.snapshots || []).find(s => s.label === 'snapshot_2');
    if (snap1El) snap1El.textContent = s1 ? s1.result : (f.snapshotsAttempted >= 1 ? 'Evaluating...' : 'Pending');
    if (snap2El) snap2El.textContent = s2 ? s2.result : (f.snapshotsAttempted >= 2 ? 'Evaluating...' : 'Pending');
    if (faceDetail) faceDetail.textContent = f.error || f.explanation || `Status: ${f.status}`;

    // 2. Gesture Modality Card
    const g = state.gesture;
    if (gestureBadge) gestureBadge.textContent = g.status;
    if (gestureProg) gestureProg.textContent = `${g.stepIndex || 0} / ${(g.expectedSequence || []).length}`;
    if (gestureScore) gestureScore.textContent = typeof g.matchScore === 'number' ? `${(g.matchScore * 100).toFixed(0)}%` : '--';
    if (gestureDetail) gestureDetail.textContent = g.error || g.explanation || `Status: ${g.status}`;

    // 3. Synchronized Timestamps
    if (timestampsEl) {
      const fTs = f.completedAt ? new Date(f.completedAt).toLocaleTimeString() : '--';
      const gTs = g.completedAt ? new Date(g.completedAt).toLocaleTimeString() : '--';
      timestampsEl.textContent = `Face: ${fTs} · Gesture: ${gTs}`;
    }

    // 4. Unified Result Banner (PASS only when both actual results are MATCH and no multi-face violation)
    if (state.unifiedVerdict === 'MATCH') {
      if (verdictIcon) verdictIcon.textContent = '✅';
      if (verdictTitle) {
        verdictTitle.textContent = 'UNIFIED VERIFICATION PASS';
        verdictTitle.style.color = '#4ade80';
      }
      if (verdictDesc) {
        verdictDesc.textContent = `Both Face Identity (sim ${typeof f.latestSimilarity === 'number' ? f.latestSimilarity.toFixed(4) : '--'}) and Visual Gesture matched for ${state.username}.`;
      }
      if (resultCard) {
        resultCard.style.borderColor = 'rgba(34,197,94,0.5)';
        resultCard.style.background = 'rgba(34,197,94,0.08)';
      }
    } else if (state.unifiedVerdict === 'FAIL') {
      if (verdictIcon) verdictIcon.textContent = '🚫';
      if (verdictTitle) {
        verdictTitle.textContent = 'UNIFIED VERIFICATION FAILED';
        verdictTitle.style.color = '#f87171';
      }
      if (verdictDesc) {
        const reasons = [];
        if (state.cameraInterrupted) reasons.push('Camera interrupted');
        if (state.multiFaceViolation) reasons.push('Multiple faces detected');
        if (f.status !== 'MATCH') reasons.push(`Face: ${f.status}`);
        if (g.status !== 'MATCH') reasons.push(`Gesture: ${g.status}`);
        verdictDesc.textContent = reasons.join(' · ') || 'Verification did not satisfy both biometric checks.';
      }
      if (resultCard) {
        resultCard.style.borderColor = 'rgba(244,63,94,0.5)';
        resultCard.style.background = 'rgba(244,63,94,0.08)';
      }
    }

    if (state.unifiedVerdict !== 'PENDING') {
      if (camBadge) {
        camBadge.textContent = 'CAMERA IDLE';
        camBadge.style.color = 'var(--text-muted)';
      }
      if (stopBtn) stopBtn.disabled = true;
      if (retryBtn) retryBtn.style.display = 'inline-flex';
      this._updateStartButtonAvailability();
    }
  }

  _resetResultCards() {
    const resultCard = document.getElementById('unified-result-card');
    const verdictIcon = document.getElementById('unified-verdict-icon');
    const verdictTitle = document.getElementById('unified-verdict-title');
    const verdictDesc = document.getElementById('unified-verdict-desc');
    const timestampsEl = document.getElementById('unified-timestamps');

    if (verdictIcon) verdictIcon.textContent = '🛡️';
    if (verdictTitle) {
      verdictTitle.textContent = 'Awaiting Unified Session';
      verdictTitle.style.color = '#f8fafc';
    }
    if (verdictDesc) {
      verdictDesc.textContent = 'Unified verification passes only when both Face Identity and Visual Gesture independently return MATCH without multi-face violations.';
    }
    if (resultCard) {
      resultCard.style.borderColor = 'rgba(255,255,255,0.15)';
      resultCard.style.background = 'rgba(15,23,42,0.65)';
    }
    if (timestampsEl) timestampsEl.textContent = 'Face: -- · Gesture: --';
  }
}

if (typeof window !== 'undefined' && typeof document !== 'undefined') {
  window.unifiedUI = new UnifiedVerificationUI();
  document.addEventListener('DOMContentLoaded', () => {
    window.unifiedUI.init();
  });
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { UnifiedVerificationUI };
}
