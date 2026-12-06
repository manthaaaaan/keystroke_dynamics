/**
 * Face Verification Studio (Phase F-3 / F-3.1 / F-3.2 Guided Video Verification)
 * AI-Enhanced Authentication Framework — InceptionResnetV1-VGGFace2 Identity Verification
 * 
 * Strict Architecture Rules:
 * 1. Zero Raw Image Persistence — images are strictly ephemeral in canvas/memory, never saved to disk.
 * 2. Zero Authentication Authority — face verification operates exclusively in shadow mode (weight = 0.0).
 * 3. Keystroke Dynamics Sole Decision Authority — anomaly detection retains 100% login decision authority.
 * 4. Fail-closed security & safe DOM rendering across all telemetry and API states.
 */

function escapeHtml(str) {
  if (str === null || str === undefined) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

/**
 * MediaPipe FaceLandmarker Wrapper for Guided Video Verification
 */
class FaceMeshTracker {
  constructor() {
    this.faceLandmarker = null;
    this.isLoading = false;
    this.isReady = false;
    this.loadError = null;
  }

  async init() {
    if (this.isReady) return true;
    if (this.isLoading) {
      while (this.isLoading) {
        await new Promise(r => setTimeout(r, 100));
      }
      return this.isReady;
    }

    this.isLoading = true;
    this.loadError = null;
    try {
      const vision = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14');
      const { FaceLandmarker, FilesetResolver } = vision;

      const filesetResolver = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
      );

      this.faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
          delegate: 'GPU'
        },
        outputFaceBlendshapes: false,
        outputFacialTransformationMatrixes: false,
        runningMode: 'VIDEO',
        numFaces: 2,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5
      });

      this.isReady = true;
      this.isLoading = false;
      return true;
    } catch (err) {
      console.warn('[FaceMeshTracker] MediaPipe FaceLandmarker load failed:', err);
      this.loadError = err;
      this.isLoading = false;
      this.isReady = false;
      return false;
    }
  }

  detectForVideo(videoEl, timestamp) {
    if (!this.isReady || !this.faceLandmarker || !videoEl || videoEl.readyState < 2) {
      return null;
    }
    try {
      return this.faceLandmarker.detectForVideo(videoEl, timestamp);
    } catch (err) {
      return null;
    }
  }
}

class FaceVerificationStudio {
  constructor() {
    this.mediaStream = null;
    this.activeVideoEl = null;
    this.activeCanvasEl = null;
    this.activeOvalEl = null;
    this.activeOverlayCanvas = null;
    this.activeOverlayCtx = null;
    this.scratchCanvas = null;
    this.qualityCheckInterval = null;
    this.animationFrameId = null;
    this.isRunning = false;
    this.isAcquiringCamera = false; // LOW-02: Camera acquisition race lock

    // F-3.2 Edge AI Landmark Tracker & Guided Sequence State
    this.tracker = new FaceMeshTracker();
    this.smoothBox = null;
    this.currentTrackedFace = null;
    this.guidedStep = 1;
    this.isGuidedActive = false;
    this.stepHoldStartTime = null;
    this.stepRequiredHoldMs = {
      1: 600,
      2: 450,
      3: 450,
      4: 500
    };
    this.ephemeralFrames = {};
    this.verifiedProbeCrop = null;

    // Enrollment State
    this.enrollSamples = [null, null, null];
    this.enrollQuality = [null, null, null];
    this.currentEnrollSlot = 0;
    this.enrollFaceCount = 0;
    this.enrollLastQuality = null;

    // Logs Pagination State
    this.logsLimit = 10;
    this.logsOffset = 0;
    this.logsTotal = 0;

    this.activeSubTab = 'face-subtab-enroll';
    this.processTrackingLoop = this.processTrackingLoop.bind(this);
  }

  init() {
    this.bindEvents();
  }

  bindEvents() {
    // Sub-navigation tabs
    const subNavBtns = document.querySelectorAll('.face-subnav-btn');
    subNavBtns.forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.preventDefault();
        const target = btn.getAttribute('data-subtab');
        this.switchSubTab(target);
      });
    });

    // User select change
    const userSelect = document.getElementById('face-active-user-select');
    if (userSelect) {
      userSelect.addEventListener('change', () => {
        this.onUserChanged();
      });
    }

    // MED-04: Camera privacy teardown on document visibility change (e.g. switching browser tab or minimizing)
    document.addEventListener('visibilitychange', () => {
      if (document.hidden && this.isRunning) {
        this.stopCamera();
      }
    });

    // Teardown camera on window beforeunload
    window.addEventListener('beforeunload', () => {
      if (this.isRunning) {
        this.stopCamera();
      }
    });
  }

  getActiveUser() {
    const unifiedTab = document.getElementById('tab-unified');
    const unifiedSel = document.getElementById('unified-user-select');
    if (unifiedTab && unifiedTab.classList.contains('active') && unifiedSel && unifiedSel.value) {
      return unifiedSel.value.trim();
    }
    const sel = document.getElementById('face-active-user-select');
    return (sel && sel.value) ? sel.value.trim() : 'alice_admin';
  }

  mountModules(mode = 'standalone') {
    const pairs = mode === 'unified'
      ? [
          ['face-enroll-module-root', 'unified-face-enroll-mount'],
          ['face-template-module-root', 'unified-face-template-mount'],
          ['face-logs-module-root', 'unified-face-logs-mount']
        ]
      : [
          ['face-enroll-module-root', 'face-enroll-standalone-mount'],
          ['face-template-module-root', 'face-template-standalone-mount'],
          ['face-logs-module-root', 'face-logs-standalone-mount']
        ];

    for (const [moduleId, mountId] of pairs) {
      const moduleEl = document.getElementById(moduleId);
      const mountEl = document.getElementById(mountId);
      if (moduleEl && mountEl && moduleEl.parentElement !== mountEl) {
        mountEl.appendChild(moduleEl);
      }
    }
  }

  switchSubTab(targetId) {
    if (this.activeSubTab !== targetId) {
      // If leaving a camera subtab, stop the camera for privacy
      if (['face-subtab-enroll', 'face-subtab-verify'].includes(this.activeSubTab)) {
        this.stopCamera();
      }
    }

    this.activeSubTab = targetId;

    // Update button states
    document.querySelectorAll('.face-subnav-btn').forEach(btn => {
      if (btn.getAttribute('data-subtab') === targetId) {
        btn.classList.add('active');
      } else {
        btn.classList.remove('active');
      }
    });

    // Update panel visibility
    document.querySelectorAll('.face-subtab-panel').forEach(panel => {
      if (panel.id === targetId) {
        panel.classList.add('active');
        panel.style.display = 'block';
      } else {
        panel.classList.remove('active');
        panel.style.display = 'none';
      }
    });

    // Trigger loads based on subtab
    if (targetId === 'face-subtab-template') {
      this.loadTemplateStatus();
    } else if (targetId === 'face-subtab-logs') {
      this.loadShadowLogs(0);
    }
  }

  onTabActivated() {
    // Called when the main nav tab EXP F is clicked
    this.mountModules('standalone');
    this.loadTemplateStatus();
    if (this.activeSubTab === 'face-subtab-logs') {
      this.loadShadowLogs(0);
    }
  }

  onUserChanged() {
    this.resetEnrollment();
    this.resetGuidedSequence();
    if (this.activeSubTab === 'face-subtab-template') {
      this.loadTemplateStatus();
    } else if (this.activeSubTab === 'face-subtab-logs') {
      this.loadShadowLogs(0);
    }
  }

  // ==========================================
  // Camera & Quality Pipeline
  // ==========================================

  async startEnrollCamera() {
    const video = document.getElementById('face-enroll-video');
    const canvas = document.getElementById('face-enroll-canvas');
    const overlay = document.getElementById('face-enroll-overlay');
    const scanner = document.getElementById('face-enroll-scanner');
    const badge = document.getElementById('face-enroll-camera-badge');
    const startBtn = document.getElementById('btn-face-enroll-start-cam');
    const stopBtn = document.getElementById('btn-face-enroll-stop-cam');
    const captureBtn = document.getElementById('btn-face-enroll-capture');

    this.isGuidedActive = false;

    await this.startCamera(video, canvas, null, badge, startBtn, stopBtn, (quality) => {
      this.enrollLastQuality = quality;
      const lightEl = document.getElementById('face-enroll-hud-light');
      const centerEl = document.getElementById('face-enroll-hud-center');
      const textEl = document.getElementById('face-enroll-hud-text');

      if (lightEl) lightEl.innerText = `${Math.round(quality.brightness)} (${quality.lightStatus})`;
      if (!this.currentTrackedFace) {
        if (centerEl) centerEl.innerText = quality.isGoodQuality ? 'Awaiting Face' : 'Adjust Lighting';
        if (textEl && !this.tracker.isReady) {
          textEl.innerText = quality.guidanceMessage;
        }
      }
    });

    if (this.isRunning) {
      if (badge) badge.innerText = 'CAMERA ACTIVE';
      if (scanner) scanner.setAttribute('data-state', 'scanning');
      if (startBtn) startBtn.style.display = 'none';
      if (stopBtn) stopBtn.style.display = 'inline-flex';
      this.updateEnrollProgress();

      this.activeOverlayCanvas = overlay;
      this.activeOverlayCtx = overlay ? overlay.getContext('2d') : null;

      // Start MediaPipe landmark tracking for multi-angle enrollment validation
      this.tracker.init().then((ready) => {
        if (!this.isRunning || this.isGuidedActive || this.activeSubTab !== 'face-subtab-enroll') {
          return;
        }
        if (!ready) {
          const textEl = document.getElementById('face-enroll-hud-text');
          const centerEl = document.getElementById('face-enroll-hud-center');
          if (centerEl) centerEl.innerText = 'Tracker Unavailable';
          if (textEl) textEl.innerText = 'MediaPipe FaceLandmarker unavailable — cannot validate head angles.';
          return;
        }
        if (this.animationFrameId) {
          cancelAnimationFrame(this.animationFrameId);
          this.animationFrameId = null;
        }
        const loop = (ts) => {
          if (!this.isRunning || this.isGuidedActive || !this.activeVideoEl) {
            this.animationFrameId = null;
            return;
          }
          const v = this.activeVideoEl;
          const ov = this.activeOverlayCanvas;
          const octx = this.activeOverlayCtx;
          if (v.readyState >= 2 && ov && octx) {
            const vw = v.videoWidth || 640;
            const vh = v.videoHeight || 480;
            if (ov.width !== vw || ov.height !== vh) {
              ov.width = vw;
              ov.height = vh;
            }
            octx.clearRect(0, 0, ov.width, ov.height);
            const det = this.tracker.detectForVideo(v, ts);
            const count = (det && det.faceLandmarks) ? det.faceLandmarks.length : 0;
            this.enrollFaceCount = count;
            const centerEl = document.getElementById('face-enroll-hud-center');
            const textEl = document.getElementById('face-enroll-hud-text');

            if (count === 1) {
              const faceData = this.analyzeFaceLandmarks(det.faceLandmarks[0], vw, vh);
              this.currentTrackedFace = faceData;
              if (scanner) scanner.setAttribute('data-state', 'tracked');
              this.renderTrackingReticle(octx, ov.width, ov.height, faceData, 1);

              const targetSlot = this.getTargetEnrollSlot();
              const check = this.validateEnrollmentPose(faceData, targetSlot, this.enrollLastQuality);
              if (centerEl) {
                centerEl.innerText = `Yaw ${faceData.yawDeg > 0 ? '+' : ''}${faceData.yawDeg}° (${check.ok ? 'Ready' : check.shortStatus})`;
              }
              if (textEl) {
                textEl.innerText = check.message;
              }
            } else {
              this.currentTrackedFace = null;
              if (scanner) scanner.setAttribute('data-state', 'scanning');
              if (count > 1) {
                this.renderTrackingReticle(octx, ov.width, ov.height, null, count);
                if (centerEl) centerEl.innerText = 'Multiple Faces';
                if (textEl) textEl.innerText = 'Multiple faces detected. Ensure only one person is visible.';
              } else {
                if (centerEl) centerEl.innerText = 'No Face';
                if (textEl) textEl.innerText = 'No face detected. Position your face in the frame.';
              }
            }
          }
          if (this.isRunning && !this.isGuidedActive) {
            this.animationFrameId = requestAnimationFrame(loop);
          } else {
            this.animationFrameId = null;
          }
        };
        this.animationFrameId = requestAnimationFrame(loop);
      }).catch(() => {});
    }
  }

  async startVerifyCamera() {
    if (this.isAcquiringCamera) return;
    this.isAcquiringCamera = true;

    const video = document.getElementById('face-verify-video');
    const overlay = document.getElementById('face-verify-overlay');
    const badge = document.getElementById('face-verify-camera-badge');
    const startBtn = document.getElementById('btn-face-verify-start');
    const stopBtn = document.getElementById('btn-face-verify-stop');
    const resetBtn = document.getElementById('btn-face-verify-reset');
    const identityBtn = document.getElementById('btn-face-verify-identity');
    const hudText = document.getElementById('face-verify-hud-text');
    const poseMetric = document.getElementById('face-verify-pose-metric');
    const instructionText = document.getElementById('face-verify-instruction-text');

    if (startBtn) {
      startBtn.disabled = true;
      startBtn.dataset.originalHtml = startBtn.innerHTML;
      startBtn.innerText = 'Connecting...';
    }

    this.stopCamera();

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        const msg = 'Camera API is not supported in this browser environment.';
        if (hudText) hudText.textContent = msg;
        if (instructionText) instructionText.textContent = msg;
        alert(msg);
        return;
      }

      if (hudText) hudText.textContent = 'Initializing FaceLandmarker...';
      if (poseMetric) poseMetric.textContent = 'Loading MediaPipe...';

      const trackerReady = await this.tracker.init();
      if (!trackerReady) {
        const errDetail = this.tracker.loadError ? (this.tracker.loadError.message || String(this.tracker.loadError)) : 'MediaPipe FaceLandmarker failed to load.';
        if (badge) {
          badge.innerText = 'TRACKER ERROR';
          badge.style.color = '#f87171';
          badge.style.borderColor = 'rgba(244,63,94,0.4)';
          badge.style.background = 'rgba(244,63,94,0.12)';
        }
        if (hudText) hudText.textContent = `Tracker Error: ${errDetail}`;
        if (poseMetric) poseMetric.textContent = 'Tracker Unavailable';
        if (instructionText) {
          instructionText.textContent = `MediaPipe FaceLandmarker initialization failed (${errDetail}). Check network/WebGL support and click Start Guided Verification to retry.`;
        }
        return;
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: 'user'
        },
        audio: false
      });

      this.mediaStream = stream;
      this.activeVideoEl = video;
      this.activeOverlayCanvas = overlay;
      this.activeOverlayCtx = overlay ? overlay.getContext('2d') : null;
      this.isRunning = true;
      this.isGuidedActive = true;
      this.smoothBox = null;
      this.currentTrackedFace = null;

      video.srcObject = stream;
      await video.play();

      if (badge) {
        badge.innerText = 'TRACKER ACTIVE';
        badge.style.color = '#4ade80';
        badge.style.borderColor = 'rgba(74,222,128,0.4)';
        badge.style.background = 'rgba(74,222,128,0.1)';
      }

      if (startBtn) startBtn.style.display = 'none';
      if (stopBtn) stopBtn.style.display = 'inline-flex';
      if (resetBtn) resetBtn.style.display = 'inline-flex';
      if (identityBtn) {
        identityBtn.style.display = 'none';
        identityBtn.disabled = false;
      }

      this.resetGuidedSequence();

      if (this.animationFrameId) {
        cancelAnimationFrame(this.animationFrameId);
        this.animationFrameId = null;
      }
      this.animationFrameId = requestAnimationFrame(this.processTrackingLoop);
    } catch (err) {
      console.error('Failed to start guided verification camera:', err);
      const errMsg = err && err.message ? err.message : 'Permission denied or no camera device found.';
      this.stopCamera();
      if (hudText) hudText.textContent = `Camera Error: ${errMsg}`;
      if (poseMetric) poseMetric.textContent = 'Camera Unavailable';
      if (instructionText) {
        instructionText.textContent = `Camera Access Error: ${errMsg}. Allow camera access and click Start Guided Verification to retry.`;
      }
    } finally {
      this.isAcquiringCamera = false;
      if (startBtn && !this.isRunning) {
        startBtn.disabled = false;
        if (startBtn.dataset.originalHtml) {
          startBtn.innerHTML = startBtn.dataset.originalHtml;
        }
      }
    }
  }

  async startCamera(videoEl, canvasEl, ovalEl, badgeEl, startBtn, stopBtn, qualityCallback) {
    // LOW-02: Camera acquisition lock to prevent concurrent initialization races
    if (this.isAcquiringCamera) return;
    this.isAcquiringCamera = true;

    if (startBtn) {
      startBtn.disabled = true;
      startBtn.dataset.originalHtml = startBtn.innerHTML;
      startBtn.innerText = 'Connecting...';
    }

    this.stopCamera();

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        alert('Camera API is not supported in this browser environment.');
        return;
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: 'user'
        },
        audio: false
      });

      this.mediaStream = stream;
      this.activeVideoEl = videoEl;
      this.activeCanvasEl = canvasEl;
      this.activeOvalEl = ovalEl;
      this.isRunning = true;

      videoEl.srcObject = stream;
      await videoEl.play();

      if (badgeEl) {
        badgeEl.innerText = 'CAMERA LIVE';
        badgeEl.style.color = '#4ade80';
        badgeEl.style.borderColor = 'rgba(74,222,128,0.4)';
        badgeEl.style.background = 'rgba(74,222,128,0.1)';
      }

      // Start continuous quality assessment loop
      this.qualityCheckInterval = setInterval(() => {
        if (!this.isRunning || !this.activeVideoEl || this.activeVideoEl.readyState < 2) return;
        const quality = this.evaluateCurrentFrameQuality();
        if (quality && this.activeOvalEl) {
          if (quality.isGoodQuality) {
            this.activeOvalEl.className = 'face-guide-oval ready';
          } else {
            this.activeOvalEl.className = 'face-guide-oval warning';
          }
        }
        if (quality && qualityCallback) {
          qualityCallback(quality);
        }
      }, 250);

    } catch (err) {
      console.error('Failed to access camera:', err);
      alert(`Camera Access Error: ${err.message || 'Permission denied or no camera device found.'}`);
      this.stopCamera();
    } finally {
      this.isAcquiringCamera = false;
      if (startBtn && !this.isRunning) {
        startBtn.disabled = false;
        if (startBtn.dataset.originalHtml) {
          startBtn.innerHTML = startBtn.dataset.originalHtml;
        }
      }
    }
  }

  stopCamera() {
    if (this.animationFrameId) {
      cancelAnimationFrame(this.animationFrameId);
      this.animationFrameId = null;
    }

    if (this.qualityCheckInterval) {
      clearInterval(this.qualityCheckInterval);
      this.qualityCheckInterval = null;
    }

    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach(track => {
        try { track.stop(); } catch (e) {}
      });
      this.mediaStream = null;
    }

    if (this.activeVideoEl) {
      this.activeVideoEl.srcObject = null;
    }

    if (this.activeOvalEl) {
      this.activeOvalEl.className = 'face-guide-oval';
    }

    if (this.activeOverlayCanvas && this.activeOverlayCtx) {
      this.activeOverlayCtx.clearRect(0, 0, this.activeOverlayCanvas.width, this.activeOverlayCanvas.height);
    }

    this.isRunning = false;
    this.isGuidedActive = false;
    this.smoothBox = null;
    this.currentTrackedFace = null;
    this.enrollFaceCount = 0;
    this.enrollLastQuality = null;
    this.stepHoldStartTime = null;
    this.ephemeralFrames = {};
    this.verifiedProbeCrop = null;

    // Reset buttons and badges for enrollment
    const enrollBadge = document.getElementById('face-enroll-camera-badge');
    const enrollScanner = document.getElementById('face-enroll-scanner');
    const enrollHudText = document.getElementById('face-enroll-hud-text');
    const enrollHudLight = document.getElementById('face-enroll-hud-light');
    const enrollHudCenter = document.getElementById('face-enroll-hud-center');
    const enrollStart = document.getElementById('btn-face-enroll-start-cam');
    const enrollStop = document.getElementById('btn-face-enroll-stop-cam');
    const enrollCapture = document.getElementById('btn-face-enroll-capture');

    if (enrollBadge) {
      enrollBadge.innerText = 'CAMERA IDLE';
      enrollBadge.style.color = 'var(--text-muted)';
      enrollBadge.style.borderColor = 'rgba(255,255,255,0.1)';
      enrollBadge.style.background = 'transparent';
    }
    if (enrollScanner) enrollScanner.setAttribute('data-state', 'idle');
    if (enrollHudText) enrollHudText.innerText = "Camera Idle — Click 'Start Camera' to begin";
    if (enrollHudLight) enrollHudLight.innerText = '--';
    if (enrollHudCenter) enrollHudCenter.innerText = '--';
    if (enrollStart) {
      enrollStart.style.display = 'inline-flex';
      enrollStart.disabled = false;
      if (enrollStart.dataset.originalHtml) {
        enrollStart.innerHTML = enrollStart.dataset.originalHtml;
      }
    }
    if (enrollStop) enrollStop.style.display = 'none';
    if (enrollCapture) enrollCapture.disabled = true;

    // Reset buttons and badges for verification
    const verifyBadge = document.getElementById('face-verify-camera-badge');
    const verifyStart = document.getElementById('btn-face-verify-start');
    const verifyStop = document.getElementById('btn-face-verify-stop');
    const verifyReset = document.getElementById('btn-face-verify-reset');
    const verifyIdentityBtn = document.getElementById('btn-face-verify-identity');
    const dirIndicator = document.getElementById('face-verify-direction-indicator');
    const verifyHudText = document.getElementById('face-verify-hud-text');
    const verifyPoseMetric = document.getElementById('face-verify-pose-metric');
    const verifyProgress = document.getElementById('face-verify-hold-progress');

    if (verifyBadge) {
      verifyBadge.innerText = 'READY';
      verifyBadge.style.color = 'var(--text-muted)';
      verifyBadge.style.borderColor = 'rgba(255,255,255,0.1)';
      verifyBadge.style.background = 'transparent';
    }
    if (verifyStart) {
      verifyStart.style.display = 'inline-flex';
      verifyStart.disabled = false;
      if (verifyStart.dataset.originalHtml) {
        verifyStart.innerHTML = verifyStart.dataset.originalHtml;
      }
    }
    if (verifyStop) verifyStop.style.display = 'none';
    if (verifyReset) verifyReset.style.display = 'none';
    if (verifyIdentityBtn) verifyIdentityBtn.style.display = 'none';
    if (dirIndicator) dirIndicator.style.display = 'none';
    if (verifyHudText) verifyHudText.textContent = 'Camera Idle';
    if (verifyPoseMetric) verifyPoseMetric.textContent = 'Yaw: 0° · Awaiting Camera';
    if (verifyProgress) verifyProgress.style.width = '0%';

    this.activeVideoEl = null;
    this.activeCanvasEl = null;
    this.activeOvalEl = null;
    this.activeOverlayCanvas = null;
    this.activeOverlayCtx = null;
  }

  // ==========================================
  // F-3.2 Real-Time Guided Verification Loop
  // ==========================================

  processTrackingLoop(timestamp) {
    if (!this.isRunning || !this.isGuidedActive || !this.activeVideoEl) {
      this.animationFrameId = null;
      return;
    }

    const video = this.activeVideoEl;
    const canvas = this.activeOverlayCanvas;
    const ctx = this.activeOverlayCtx;

    if (video.readyState >= 2 && canvas && ctx) {
      const vWidth = video.videoWidth || 640;
      const vHeight = video.videoHeight || 480;
      if (canvas.width !== vWidth || canvas.height !== vHeight) {
        canvas.width = vWidth;
        canvas.height = vHeight;
      }

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      let detection = null;
      if (this.tracker && this.tracker.isReady) {
        detection = this.tracker.detectForVideo(video, timestamp);
      }

      const faceCount = (detection && detection.faceLandmarks) ? detection.faceLandmarks.length : 0;
      let faceData = null;

      if (faceCount > 0) {
        faceData = this.analyzeFaceLandmarks(detection.faceLandmarks[0], vWidth, vHeight);
        this.currentTrackedFace = faceData;
      } else {
        this.currentTrackedFace = null;
      }

      this.renderTrackingReticle(ctx, canvas.width, canvas.height, faceData, faceCount);
      this.updateGuidedSequence(faceData, faceCount, timestamp);
    }

    if (this.isRunning && this.isGuidedActive) {
      this.animationFrameId = requestAnimationFrame(this.processTrackingLoop);
    } else {
      this.animationFrameId = null;
    }
  }

  analyzeFaceLandmarks(landmarks, width, height) {
    const ptNose = landmarks[1];
    const ptLeft = landmarks[234];
    const ptRight = landmarks[454];
    const ptTop = landmarks[10];
    const ptChin = landmarks[152];

    let minX = 1.0, maxX = 0.0, minY = 1.0, maxY = 0.0;
    for (let i = 0; i < landmarks.length; i++) {
      const p = landmarks[i];
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }

    const boxW = maxX - minX;
    const boxH = maxY - minY;
    const padX = boxW * 0.18;
    const padY = boxH * 0.18;

    const rawBox = {
      x: Math.max(0, minX - padX),
      y: Math.max(0, minY - padY),
      w: Math.min(1.0, boxW + padX * 2),
      h: Math.min(1.0, boxH + padY * 2),
      cx: (minX + maxX) / 2,
      cy: (minY + maxY) / 2
    };

    if (!this.smoothBox) {
      this.smoothBox = { ...rawBox };
    } else {
      const alpha = 0.35;
      this.smoothBox.x += (rawBox.x - this.smoothBox.x) * alpha;
      this.smoothBox.y += (rawBox.y - this.smoothBox.y) * alpha;
      this.smoothBox.w += (rawBox.w - this.smoothBox.w) * alpha;
      this.smoothBox.h += (rawBox.h - this.smoothBox.h) * alpha;
      this.smoothBox.cx += (rawBox.cx - this.smoothBox.cx) * alpha;
      this.smoothBox.cy += (rawBox.cy - this.smoothBox.cy) * alpha;
    }

    const dLeft = Math.abs(ptNose.x - ptLeft.x);
    const dRight = Math.abs(ptNose.x - ptRight.x);
    const faceSpan = Math.abs(ptRight.x - ptLeft.x);

    const rawYaw = faceSpan > 0 ? (dRight - dLeft) / faceSpan : 0;
    const yawDeg = Math.round(rawYaw * 80);

    const dTop = Math.abs(ptNose.y - ptTop.y);
    const dBottom = Math.abs(ptChin.y - ptNose.y);
    const rawPitch = (dTop + dBottom) > 0 ? (dTop - dBottom) / (dTop + dBottom) : 0;
    const pitchDeg = Math.round(rawPitch * 70);

    let pose = 'CENTER';
    if (rawYaw < -0.13) {
      pose = 'LEFT';
    } else if (rawYaw > 0.13) {
      pose = 'RIGHT';
    }

    let distanceStatus = 'OPTIMAL';
    if (this.smoothBox.w < 0.20) {
      distanceStatus = 'TOO_FAR';
    } else if (this.smoothBox.w > 0.65) {
      distanceStatus = 'TOO_CLOSE';
    }

    const isCentered = Math.abs(this.smoothBox.cx - 0.5) < 0.16 && Math.abs(this.smoothBox.cy - 0.5) < 0.18;

    return {
      box: this.smoothBox,
      nose: ptNose,
      rawYaw,
      yawDeg,
      rawPitch,
      pitchDeg,
      pose,
      distanceStatus,
      isCentered,
      isFrontal: Math.abs(rawYaw) <= 0.08 && Math.abs(rawPitch) <= 0.16
    };
  }

  renderTrackingReticle(ctx, width, height, faceData, faceCount) {
    if (faceCount === 0) {
      const cx = width / 2;
      const cy = height / 2;
      const r = Math.min(width, height) * 0.26;
      ctx.save();
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.3)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 6]);
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '600 11px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('NO FACE DETECTED', cx, cy);
      ctx.restore();
      return;
    }

    if (faceCount > 1) {
      ctx.save();
      ctx.fillStyle = 'rgba(239, 68, 68, 0.14)';
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 2;
      ctx.fillRect(0, 0, width, height);
      ctx.fillStyle = '#ef4444';
      ctx.font = '700 12px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('MULTIPLE FACES DETECTED — ONLY ONE PERSON ALLOWED', width / 2, 34);
      ctx.restore();
      return;
    }

    const box = faceData.box;
    const bx = (1 - (box.x + box.w)) * width;
    const by = box.y * height;
    const bw = box.w * width;
    const bh = box.h * height;

    let strokeColor = '#38bdf8';
    let statusLabel = `TRACKED · YAW ${faceData.yawDeg > 0 ? '+' : ''}${faceData.yawDeg}°`;

    if (faceData.distanceStatus === 'TOO_FAR') {
      strokeColor = '#fbbf24';
      statusLabel = 'MOVE CLOSER';
    } else if (faceData.distanceStatus === 'TOO_CLOSE') {
      strokeColor = '#fbbf24';
      statusLabel = 'MOVE BACK';
    } else if (!faceData.isCentered) {
      strokeColor = '#fbbf24';
      statusLabel = 'ALIGN TO CENTER';
    } else if (faceData.isFrontal) {
      strokeColor = '#22c55e';
      statusLabel = 'OPTIMAL ALIGNMENT';
    }

    ctx.save();
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2.5;
    const arm = Math.min(bw, bh) * 0.18;
    const r = 8;

    ctx.beginPath();
    ctx.moveTo(bx, by + arm);
    ctx.lineTo(bx, by + r);
    ctx.arcTo(bx, by, bx + r, by, r);
    ctx.lineTo(bx + arm, by);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(bx + bw - arm, by);
    ctx.lineTo(bx + bw - r, by);
    ctx.arcTo(bx + bw, by, bx + bw, by + r, r);
    ctx.lineTo(bx + bw, by + arm);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(bx, by + bh - arm);
    ctx.lineTo(bx, by + bh - r);
    ctx.arcTo(bx, by + bh, bx + r, by + bh, r);
    ctx.lineTo(bx + arm, by + bh);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(bx + bw - arm, by + bh);
    ctx.lineTo(bx + bw - r, by + bh);
    ctx.arcTo(bx + bw, by + bh, bx + bw, by + bh - r, r);
    ctx.lineTo(bx + bw, by + bh - arm);
    ctx.stroke();

    ctx.fillStyle = strokeColor;
    ctx.font = '700 10px monospace';
    ctx.textAlign = 'center';
    ctx.fillText(statusLabel, bx + bw / 2, Math.max(14, by - 8));
    ctx.restore();
  }

  setGuidedStep(stepNum) {
    this.guidedStep = stepNum;
    this.stepHoldStartTime = null;

    for (let i = 1; i <= 5; i++) {
      const stepEl = document.getElementById(`face-step-${i}`);
      const lineEl = document.getElementById(`face-line-${i}`);
      if (stepEl) {
        stepEl.classList.remove('active', 'completed');
        const numEl = stepEl.querySelector('.face-step-num');
        if (i < stepNum) {
          stepEl.classList.add('completed');
          if (numEl) numEl.textContent = '✓';
        } else if (i === stepNum) {
          stepEl.classList.add('active');
          if (numEl) numEl.textContent = `${i}`;
        } else {
          if (numEl) numEl.textContent = `${i}`;
        }
      }
      if (lineEl) {
        lineEl.classList.toggle('completed', i < stepNum);
      }
    }

    const stepBadge = document.getElementById('face-verify-step-badge');
    const instructionText = document.getElementById('face-verify-instruction-text');
    const dirIndicator = document.getElementById('face-verify-direction-indicator');
    const dirIcon = document.getElementById('face-direction-icon');
    const dirText = document.getElementById('face-direction-text');
    const progressBar = document.getElementById('face-verify-hold-progress');

    if (progressBar) progressBar.style.width = '0%';

    switch (stepNum) {
      case 1:
        if (stepBadge) stepBadge.textContent = 'STEP 1: CENTER';
        if (instructionText) instructionText.textContent = 'Face the camera directly and hold steady.';
        if (dirIndicator) {
          dirIndicator.style.display = 'inline-flex';
          if (dirIcon) dirIcon.textContent = '🎯';
          if (dirText) dirText.textContent = 'Hold Center';
        }
        break;
      case 2:
        if (stepBadge) stepBadge.textContent = 'STEP 2: TURN LEFT';
        if (instructionText) instructionText.textContent = 'Slowly turn your head slightly to your left and hold.';
        if (dirIndicator) {
          dirIndicator.style.display = 'inline-flex';
          if (dirIcon) dirIcon.textContent = '⤹';
          if (dirText) dirText.textContent = 'Turn Left';
        }
        break;
      case 3:
        if (stepBadge) stepBadge.textContent = 'STEP 3: TURN RIGHT';
        if (instructionText) instructionText.textContent = 'Slowly turn your head slightly to your right and hold.';
        if (dirIndicator) {
          dirIndicator.style.display = 'inline-flex';
          if (dirIcon) dirIcon.textContent = '⤸';
          if (dirText) dirText.textContent = 'Turn Right';
        }
        break;
      case 4:
        if (stepBadge) stepBadge.textContent = 'STEP 4: RETURN CENTER';
        if (instructionText) instructionText.textContent = 'Return to the center and look straight into the camera.';
        if (dirIndicator) {
          dirIndicator.style.display = 'inline-flex';
          if (dirIcon) dirIcon.textContent = '🎯';
          if (dirText) dirText.textContent = 'Return Center';
        }
        break;
      case 5:
        if (stepBadge) stepBadge.textContent = 'STEP 5: COMPLETE';
        if (instructionText) instructionText.textContent = 'Guided sequence complete. Click Verify Identity to evaluate.';
        if (dirIndicator) dirIndicator.style.display = 'none';
        break;
    }
  }

  updateGuidedSequence(faceData, faceCount, now) {
    if (this.guidedStep >= 5) return;

    const poseMetric = document.getElementById('face-verify-pose-metric');
    const progressBar = document.getElementById('face-verify-hold-progress');
    const instructionText = document.getElementById('face-verify-instruction-text');
    const hudText = document.getElementById('face-verify-hud-text');

    if (!faceData || faceCount === 0) {
      if (poseMetric) poseMetric.textContent = 'No face detected';
      if (hudText) hudText.textContent = 'No face detected — position your face in front of the camera.';
      this.stepHoldStartTime = null;
      if (progressBar) progressBar.style.width = '0%';
      return;
    }

    if (faceCount > 1) {
      if (poseMetric) poseMetric.textContent = 'Multiple subjects detected';
      if (hudText) hudText.textContent = 'Multiple faces detected — ensure only one person is visible.';
      this.stepHoldStartTime = null;
      if (progressBar) progressBar.style.width = '0%';
      return;
    }

    if (poseMetric) {
      poseMetric.textContent = `Yaw: ${faceData.yawDeg > 0 ? '+' : ''}${faceData.yawDeg}° · ${faceData.pose}`;
    }
    if (hudText) {
      hudText.textContent = `Tracking Active · ${faceData.distanceStatus}`;
    }

    let meetsCondition = false;
    let feedback = '';

    if (this.guidedStep === 1) {
      if (faceData.distanceStatus === 'TOO_FAR') {
        feedback = 'Move slightly closer to the camera.';
      } else if (faceData.distanceStatus === 'TOO_CLOSE') {
        feedback = 'Move slightly back from the camera.';
      } else if (!faceData.isCentered) {
        feedback = 'Align your face in the center of the frame.';
      } else if (!faceData.isFrontal) {
        feedback = 'Look directly at the camera.';
      } else {
        meetsCondition = true;
      }
    } else if (this.guidedStep === 2) {
      if (faceData.pose === 'LEFT') {
        meetsCondition = true;
      } else if (faceData.pose === 'RIGHT') {
        feedback = 'Turn to your LEFT, not right.';
      } else {
        feedback = 'Slowly turn your head slightly to your left and hold.';
      }
    } else if (this.guidedStep === 3) {
      if (faceData.pose === 'RIGHT') {
        meetsCondition = true;
      } else if (faceData.pose === 'LEFT') {
        feedback = 'Turn to your RIGHT, not left.';
      } else {
        feedback = 'Slowly turn your head slightly to your right and hold.';
      }
    } else if (this.guidedStep === 4) {
      if (faceData.isFrontal && faceData.isCentered && faceData.distanceStatus === 'OPTIMAL') {
        meetsCondition = true;
      } else {
        feedback = 'Return to the center and look straight into the camera.';
      }
    }

    const reqMs = this.stepRequiredHoldMs[this.guidedStep] || 500;

    if (meetsCondition) {
      if (!this.stepHoldStartTime) {
        this.stepHoldStartTime = now;
      }
      const elapsed = now - this.stepHoldStartTime;
      const pct = Math.min(100, Math.round((elapsed / reqMs) * 100));
      if (progressBar) progressBar.style.width = `${pct}%`;
      if (instructionText) {
        instructionText.textContent = `Hold steady... ${pct}%`;
      }

      if (elapsed >= reqMs) {
        this._captureGuidedKeyframe(this.guidedStep, faceData);
        if (this.guidedStep < 4) {
          this.setGuidedStep(this.guidedStep + 1);
        } else {
          this._onSequenceComplete();
        }
      }
    } else {
      this.stepHoldStartTime = null;
      if (progressBar) progressBar.style.width = '0%';
      if (feedback && instructionText) {
        instructionText.textContent = feedback;
      }
    }
  }

  _captureGuidedKeyframe(stepNum, faceData) {
    if (!this.activeVideoEl) return;
    const crop = this.extractTrackedFaceCrop(this.activeVideoEl, faceData.box, 160);
    if (!crop) return;

    if (stepNum === 1) this.ephemeralFrames.center1 = crop;
    if (stepNum === 2) this.ephemeralFrames.left = crop;
    if (stepNum === 3) this.ephemeralFrames.right = crop;
    if (stepNum === 4) this.ephemeralFrames.center2 = crop;
  }

  _selectBestFrontalFrame() {
    const candidates = [this.ephemeralFrames.center2, this.ephemeralFrames.center1].filter(
      c => c && typeof c.dataUri === 'string' && c.dataUri.length > 0 && typeof c.brightness === 'number'
    );
    if (candidates.length === 0) return null;

    // Prefer optimal brightness range [45, 215], otherwise accept [35, 225]
    const optimal = candidates.find(c => c.brightness >= 45 && c.brightness <= 215);
    if (optimal) return optimal;

    const acceptable = candidates.find(c => c.brightness >= 35 && c.brightness <= 225);
    return acceptable || null;
  }

  _onSequenceComplete() {
    this.setGuidedStep(5);
    const bestCrop = this._selectBestFrontalFrame();
    const identityBtn = document.getElementById('btn-face-verify-identity');
    const instructionText = document.getElementById('face-verify-instruction-text');
    const progressBar = document.getElementById('face-verify-hold-progress');

    if (!bestCrop) {
      this.verifiedProbeCrop = null;
      if (identityBtn) identityBtn.style.display = 'none';
      if (progressBar) progressBar.style.width = '0%';
      if (instructionText) {
        instructionText.textContent = 'Frontal frames failed brightness/quality checks. Adjust lighting and click Restart Sequence.';
      }
      return;
    }

    this.verifiedProbeCrop = bestCrop;
    if (progressBar) progressBar.style.width = '100%';
    if (instructionText) {
      instructionText.textContent = 'Guided sequence complete! Click Verify Identity to evaluate your face template.';
    }
    if (identityBtn) {
      identityBtn.style.display = 'inline-flex';
      identityBtn.disabled = false;
    }
  }

  resetGuidedSequence() {
    this.ephemeralFrames = {};
    this.verifiedProbeCrop = null;
    this.stepHoldStartTime = null;
    const identityBtn = document.getElementById('btn-face-verify-identity');
    if (identityBtn) {
      identityBtn.style.display = 'none';
      identityBtn.disabled = false;
    }
    this.setGuidedStep(1);
  }

  extractTrackedFaceCrop(videoEl, box, targetSize = 160) {
    if (!videoEl || videoEl.readyState < 2) return null;

    const vw = videoEl.videoWidth || 640;
    const vh = videoEl.videoHeight || 480;

    let sx, sy, sDim;
    if (box && typeof box.x === 'number') {
      const cx = (box.x + box.w / 2) * vw;
      const cy = (box.y + box.h / 2) * vh;
      sDim = Math.max(box.w * vw, box.h * vh) * 1.15;
      sx = Math.max(0, cx - sDim / 2);
      sy = Math.max(0, cy - sDim / 2);
      if (sx + sDim > vw) sDim = vw - sx;
      if (sy + sDim > vh) sDim = vh - sy;
    } else {
      sDim = Math.min(vw, vh) * 0.6;
      sx = (vw - sDim) / 2;
      sy = (vh - sDim) / 2;
    }

    if (!this.scratchCanvas) {
      this.scratchCanvas = document.createElement('canvas');
    }
    this.scratchCanvas.width = targetSize;
    this.scratchCanvas.height = targetSize;
    const ctx = this.scratchCanvas.getContext('2d');
    if (!ctx) return null;

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.translate(targetSize, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(videoEl, sx, sy, sDim, sDim, 0, 0, targetSize, targetSize);

    const imgData = ctx.getImageData(0, 0, targetSize, targetSize);
    const data = imgData.data;
    let totalLuma = 0;
    for (let i = 0; i < data.length; i += 4) {
      totalLuma += (0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
    }
    const brightness = totalLuma / (targetSize * targetSize);
    const dataUri = this.scratchCanvas.toDataURL('image/jpeg', 0.92);

    return {
      dataUri,
      brightness: Math.round(brightness),
      width: targetSize,
      height: targetSize
    };
  }

  evaluateCurrentFrameQuality() {
    if (!this.activeVideoEl || !this.activeCanvasEl) return null;
    const video = this.activeVideoEl;
    const canvas = this.activeCanvasEl;

    // Sample down to 80x80 for fast performance check
    canvas.width = 80;
    canvas.height = 80;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    // Calculate center bounding box of video
    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    const cropSize = Math.min(vw, vh) * 0.55;
    const sx = (vw - cropSize) / 2;
    const sy = (vh - cropSize) / 2;

    ctx.drawImage(video, sx, sy, cropSize, cropSize, 0, 0, 80, 80);
    const imgData = ctx.getImageData(0, 0, 80, 80);
    const data = imgData.data;

    let totalLuma = 0;
    let minLuma = 255;
    let maxLuma = 0;
    const numPixels = 80 * 80;

    for (let i = 0; i < data.length; i += 4) {
      // Standard Rec. 601 luma calculation
      const luma = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      totalLuma += luma;
      if (luma < minLuma) minLuma = luma;
      if (luma > maxLuma) maxLuma = luma;
    }

    const avgLuma = totalLuma / numPixels;
    const contrast = maxLuma - minLuma;

    let lightStatus = 'Optimal';
    let isGoodQuality = true;
    let guidanceMessage = 'Face aligned nicely. Ready to capture.';

    if (avgLuma < 45) {
      lightStatus = 'Too Dark';
      isGoodQuality = false;
      guidanceMessage = 'Environment too dark. Increase lighting.';
    } else if (avgLuma > 215) {
      lightStatus = 'Too Bright';
      isGoodQuality = false;
      guidanceMessage = 'Glare or washed out. Reduce bright backlight.';
    } else if (contrast < 40) {
      lightStatus = 'Low Contrast';
      isGoodQuality = false;
      guidanceMessage = 'Low contrast detected. Align closer to camera.';
    }

    return {
      brightness: avgLuma,
      contrast: contrast,
      lightStatus: lightStatus,
      isGoodQuality: isGoodQuality,
      guidanceMessage: guidanceMessage
    };
  }

  captureFaceCrop(videoEl, targetSize = 160) {
    if (!videoEl || videoEl.readyState < 2) return null;

    const vw = videoEl.videoWidth || 640;
    const vh = videoEl.videoHeight || 480;

    // Use center crop corresponding to oval guide
    const cropDimension = Math.min(vw, vh) * 0.6;
    const sx = (vw - cropDimension) / 2;
    const sy = (vh - cropDimension) / 2;

    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = targetSize;
    tempCanvas.height = targetSize;
    const ctx = tempCanvas.getContext('2d');
    if (!ctx) return null;

    // Mirror image horizontally to match mirrored video display
    ctx.translate(targetSize, 0);
    ctx.scale(-1, 1);

    ctx.drawImage(videoEl, sx, sy, cropDimension, cropDimension, 0, 0, targetSize, targetSize);

    // Compute quality metrics on final crop
    const imgData = ctx.getImageData(0, 0, targetSize, targetSize);
    const data = imgData.data;
    let totalLuma = 0;
    for (let i = 0; i < data.length; i += 4) {
      totalLuma += (0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
    }
    const brightness = totalLuma / (targetSize * targetSize);

    const dataUri = tempCanvas.toDataURL('image/jpeg', 0.92);

    return {
      dataUri: dataUri,
      brightness: Math.round(brightness),
      width: targetSize,
      height: targetSize
    };
  }

  // ==========================================
  // Enrollment Workflow
  // ==========================================

  onConsentChanged() {
    this.updateEnrollSubmitButtonState();
  }

  getTargetEnrollSlot() {
    if (this.enrollSamples[this.currentEnrollSlot] === null) {
      return this.currentEnrollSlot;
    }
    return this.enrollSamples.findIndex(s => s === null);
  }

  validateEnrollmentPose(faceData, slotIndex, quality = null) {
    if (!faceData) {
      return { ok: false, shortStatus: 'No Face', message: 'No face detected. Ensure one face is clearly visible.' };
    }
    if (faceData.distanceStatus === 'TOO_FAR') {
      return { ok: false, shortStatus: 'Too Far', message: 'Move slightly closer to the camera.' };
    }
    if (faceData.distanceStatus === 'TOO_CLOSE') {
      return { ok: false, shortStatus: 'Too Close', message: 'Move slightly back from the camera.' };
    }
    if (!faceData.isCentered) {
      return { ok: false, shortStatus: 'Off Center', message: 'Center your face inside the frame.' };
    }
    if (quality && !quality.isGoodQuality) {
      return { ok: false, shortStatus: quality.lightStatus, message: quality.guidanceMessage };
    }

    const yaw = faceData.yawDeg;
    const pitch = faceData.pitchDeg || 0;

    if (slotIndex === 0) {
      if (Math.abs(yaw) <= 8 && Math.abs(pitch) <= 12) {
        return { ok: true, shortStatus: 'Front Ready', message: 'FRONT pose aligned. Click Capture Sample.' };
      }
      return { ok: false, shortStatus: 'Look Front', message: `Look directly at the camera (current yaw: ${yaw > 0 ? '+' : ''}${yaw}°).` };
    }

    if (slotIndex === 1) {
      if (yaw <= -12 && yaw >= -25) {
        return { ok: true, shortStatus: 'Left Ready', message: `LEFT pose (${yaw}°) aligned. Click Capture Sample.` };
      }
      if (yaw < -25) {
        return { ok: false, shortStatus: 'Too Far Left', message: `Turn slightly back toward center (target: 15–20° left, current: ${yaw}°).` };
      }
      return { ok: false, shortStatus: 'Turn Left', message: `Turn your head 15–20° to your LEFT (current: ${yaw > 0 ? '+' : ''}${yaw}°).` };
    }

    if (slotIndex === 2) {
      if (yaw >= 12 && yaw <= 25) {
        return { ok: true, shortStatus: 'Right Ready', message: `RIGHT pose (+${yaw}°) aligned. Click Capture Sample.` };
      }
      if (yaw > 25) {
        return { ok: false, shortStatus: 'Too Far Right', message: `Turn slightly back toward center (target: 15–20° right, current: +${yaw}°).` };
      }
      return { ok: false, shortStatus: 'Turn Right', message: `Turn your head 15–20° to your RIGHT (current: ${yaw > 0 ? '+' : ''}${yaw}°).` };
    }

    return { ok: false, shortStatus: 'Complete', message: 'All 3 angles captured.' };
  }

  captureCurrentSample() {
    if (!this.isRunning || !this.activeVideoEl) return;

    // LOW-01: Prevent accidental overwriting of captured samples when all 3 slots are full
    const capturedCount = this.enrollSamples.filter(s => s !== null).length;
    if (capturedCount >= 3) {
      alert('All 3 enrollment samples are already captured. Click "Retake" on any sample card if you want to replace one, or click "Create Biometric Face Template" to complete enrollment.');
      return;
    }

    const targetSlot = this.getTargetEnrollSlot();
    if (targetSlot === -1) return;

    // Enforce MediaPipe landmark & multi-angle validation (never silently accept 3 frontal images)
    if (this.enrollFaceCount > 1) {
      alert('Multiple faces detected. Ensure only one person is in view before capturing.');
      return;
    }
    if (!this.currentTrackedFace || this.enrollFaceCount !== 1) {
      alert('Face landmarks not detected. Ensure your face is visible and MediaPipe FaceLandmarker is active.');
      return;
    }

    const liveQuality = this.evaluateCurrentFrameQuality() || this.enrollLastQuality;
    const poseCheck = this.validateEnrollmentPose(this.currentTrackedFace, targetSlot, liveQuality);
    if (!poseCheck.ok) {
      const textEl = document.getElementById('face-enroll-hud-text');
      if (textEl) textEl.innerText = poseCheck.message;
      alert(`Capture blocked: ${poseCheck.message}`);
      return;
    }

    const crop = this.extractTrackedFaceCrop(this.activeVideoEl, this.currentTrackedFace.box, 160);
    if (!crop) {
      alert('Could not capture frame. Ensure camera is running.');
      return;
    }

    // Client-side illumination gate on final crop
    if (crop.brightness < 35 || crop.brightness > 225) {
      alert(`Illumination out of range (${crop.brightness}). Adjust lighting to 45–215 and retry.`);
      return;
    }

    this.enrollSamples[targetSlot] = crop.dataUri;
    this.enrollQuality[targetSlot] = crop.brightness;

    // Update slot UI
    this.renderSampleSlot(targetSlot, crop.dataUri, crop.brightness);

    // Advance to next empty slot
    const nextSlot = this.enrollSamples.findIndex(s => s === null);
    this.currentEnrollSlot = nextSlot !== -1 ? nextSlot : 0;

    this.updateEnrollProgress();
    this.updateEnrollSubmitButtonState();
  }

  renderSampleSlot(slotIndex, dataUri, brightness) {
    const slotEl = document.getElementById(`face-sample-slot-${slotIndex + 1}`);
    const previewEl = document.getElementById(`face-sample-preview-${slotIndex + 1}`);
    const statusEl = document.getElementById(`face-sample-status-${slotIndex + 1}`);
    const retakeBtn = slotEl ? slotEl.querySelector('.face-sample-retake-btn') : null;

    if (slotEl) slotEl.classList.add('captured');
    if (previewEl) {
      // Safe image rendering (dataUri created by canvas in this origin)
      previewEl.innerHTML = '';
      const img = document.createElement('img');
      img.src = dataUri;
      img.alt = `Sample ${slotIndex + 1}`;
      img.style.cssText = 'width:100%; height:100%; object-fit:cover; border-radius:6px;';
      previewEl.appendChild(img);
    }
    if (statusEl) {
      statusEl.textContent = `✓ Captured (${brightness})`;
      statusEl.style.color = '#4ade80';
    }
    if (retakeBtn) {
      retakeBtn.style.display = 'inline-block';
    }
  }

  retakeSample(slotIndex) {
    this.enrollSamples[slotIndex] = null;
    this.enrollQuality[slotIndex] = null;
    this.currentEnrollSlot = slotIndex;

    const slotEl = document.getElementById(`face-sample-slot-${slotIndex + 1}`);
    const previewEl = document.getElementById(`face-sample-preview-${slotIndex + 1}`);
    const statusEl = document.getElementById(`face-sample-status-${slotIndex + 1}`);
    const retakeBtn = slotEl ? slotEl.querySelector('.face-sample-retake-btn') : null;

    const labels = ['Front (0°)', 'Left (15–20°)', 'Right (15–20°)'];

    if (slotEl) slotEl.classList.remove('captured');
    if (previewEl) {
      previewEl.innerHTML = `
        <span class="face-sample-placeholder-icon">👤</span>
        <span class="face-sample-placeholder-text">Sample ${slotIndex + 1}<br><small style="color:var(--text-dim);">${labels[slotIndex]}</small></span>
      `;
    }
    if (statusEl) {
      statusEl.textContent = 'Pending';
      statusEl.style.color = 'var(--text-muted)';
    }
    if (retakeBtn) {
      retakeBtn.style.display = 'none';
    }

    this.updateEnrollProgress();
    this.updateEnrollSubmitButtonState();
  }

  resetEnrollment() {
    for (let i = 0; i < 3; i++) {
      this.retakeSample(i);
    }
    this.currentEnrollSlot = 0;
    const banner = document.getElementById('face-enroll-result-banner');
    if (banner) {
      banner.style.display = 'none';
      banner.textContent = '';
    }
    this.updateEnrollProgress();
    this.updateEnrollSubmitButtonState();
  }

  updateEnrollProgress() {
    const capturedCount = this.enrollSamples.filter(s => s !== null).length;
    const countEl = document.getElementById('face-enroll-samples-count');
    const pillEl = document.getElementById('face-enroll-progress-pill');
    const hintEl = document.getElementById('face-enroll-positioning-hint');
    const stepLabel = document.getElementById('face-enroll-step-label');
    const captureBtn = document.getElementById('btn-face-enroll-capture');

    if (countEl) countEl.textContent = `${capturedCount} / 3 Captured`;

    const activeSlot = capturedCount === 3 ? -1 : this.getTargetEnrollSlot();
    const instructions = [
      'Step 1 of 3 — FRONT: Look directly at the camera.',
      'Step 2 of 3 — LEFT: Turn your head 15–20° to your left.',
      'Step 3 of 3 — RIGHT: Turn your head 15–20° to your right.'
    ];

    if (hintEl) {
      hintEl.textContent = activeSlot === -1
        ? 'All 3 angles captured (Front, Left, Right). Review samples and create template.'
        : instructions[activeSlot];
    }

    for (let i = 0; i < 3; i++) {
      const stepEl = document.getElementById(`face-enroll-angle-step-${i + 1}`);
      const lineEl = document.getElementById(`face-enroll-angle-line-${i + 1}`);
      if (stepEl) {
        stepEl.classList.remove('active', 'completed');
        if (this.enrollSamples[i] !== null) {
          stepEl.classList.add('completed');
        } else if (i === activeSlot) {
          stepEl.classList.add('active');
        }
      }
      if (lineEl) {
        lineEl.classList.toggle('completed', this.enrollSamples[i] !== null);
      }
    }

    // LOW-01: Update capture button state based on slot availability
    if (capturedCount === 3) {
      if (pillEl) pillEl.textContent = '3 of 3 Captured';
      if (stepLabel) stepLabel.textContent = '(3/3 Complete)';
      if (captureBtn) captureBtn.disabled = true;
    } else {
      const angleTags = ['Front', 'Left', 'Right'];
      const slotIdx = activeSlot !== -1 ? activeSlot : 0;
      if (pillEl) pillEl.textContent = `Sample ${slotIdx + 1} of 3`;
      if (stepLabel) stepLabel.textContent = `(${slotIdx + 1}/3 · ${angleTags[slotIdx]})`;
      if (captureBtn && this.isRunning) captureBtn.disabled = false;
    }
  }

  updateEnrollSubmitButtonState() {
    const consentChecked = document.getElementById('face-enroll-consent-check')?.checked || false;
    const capturedCount = this.enrollSamples.filter(s => s !== null).length;
    const submitBtn = document.getElementById('btn-face-enroll-submit');

    if (submitBtn) {
      submitBtn.disabled = !(consentChecked && capturedCount === 3);
    }
  }

  async submitEnrollment() {
    const consentChecked = document.getElementById('face-enroll-consent-check')?.checked || false;
    const capturedCount = this.enrollSamples.filter(s => s !== null).length;
    const username = this.getActiveUser();
    const banner = document.getElementById('face-enroll-result-banner');
    const submitBtn = document.getElementById('btn-face-enroll-submit');

    if (!consentChecked) {
      alert('Biometric consent is required before creating a face template.');
      return;
    }

    if (capturedCount !== 3) {
      alert('All 3 face samples are required for template enrollment.');
      return;
    }

    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.innerText = 'Extracting Embeddings...';
    }

    // MED-03: DOM XSS prevention
    const safeUser = escapeHtml(username);
    if (banner) {
      banner.style.display = 'block';
      banner.style.background = 'rgba(56,189,248,0.1)';
      banner.style.border = '1px solid rgba(56,189,248,0.3)';
      banner.style.color = '#38bdf8';
      banner.innerHTML = `Extracting 512-d VGGFace2 embeddings for <strong>${safeUser}</strong> and verifying cosine consistency...`;
    }

    try {
      const payload = {
        username: username,
        consent: true,
        samples: this.enrollSamples
      };

      const res = await fetch(`${API_BASE}/api/face/template`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-User-Identity': username
        },
        body: JSON.stringify(payload)
      });

      const data = await res.json();

      // HIGH-02: Fix resolving template metadata from nested data.template
      if (res.ok && data.template && data.template.id) {
        const tmpl = data.template;
        const templateId = escapeHtml(tmpl.id);
        const sampleCount = Number(tmpl.sample_count) || 3;
        const qualityPct = (tmpl.quality_score !== null && tmpl.quality_score !== undefined)
          ? `${(Number(tmpl.quality_score) * 100).toFixed(1)}%`
          : 'N/A';

        if (banner) {
          banner.style.background = 'rgba(34,197,94,0.12)';
          banner.style.border = '1px solid rgba(34,197,94,0.35)';
          banner.style.color = '#4ade80';
          banner.innerHTML = `
            <strong>✓ Template Enrolled Successfully!</strong><br>
            Template ID: <code>${templateId}</code> &middot; Samples: ${sampleCount} &middot; Quality Score: ${qualityPct}<br>
            <span style="font-size:0.75rem; color:#cbd5e1;">Ephemeral camera frames purged from client memory. Biometric embedding securely stored in SQLite.</span>
          `;
        }

        // Ephemeral cleanup: purge sample buffers immediately
        this.enrollSamples = [null, null, null];
        this.enrollQuality = [null, null, null];

        // Refresh template status tab in background
        this.loadTemplateStatus();
        if (typeof window !== 'undefined' && window.unifiedUI && typeof window.unifiedUI.refreshTemplates === 'function') {
          window.unifiedUI.refreshTemplates();
        }

      } else {
        // MED-03: DOM XSS prevention on error message
        const errorMsg = escapeHtml(data.detail || data.message || 'Enrollment rejected by server.');
        if (banner) {
          banner.style.background = 'rgba(244,63,94,0.12)';
          banner.style.border = '1px solid rgba(244,63,94,0.35)';
          banner.style.color = '#f87171';
          banner.innerHTML = `<strong>Enrollment Failed:</strong> ${errorMsg}`;
        }
      }

    } catch (err) {
      console.error('Enrollment error:', err);
      if (banner) {
        const errMsg = escapeHtml(err.message || 'Network error');
        banner.style.background = 'rgba(244,63,94,0.12)';
        banner.style.border = '1px solid rgba(244,63,94,0.35)';
        banner.style.color = '#f87171';
        banner.innerHTML = `<strong>Network/Server Error:</strong> ${errMsg}`;
      }
    } finally {
      if (submitBtn) {
        submitBtn.innerText = 'Create Biometric Face Template';
        this.updateEnrollSubmitButtonState();
      }
    }
  }

  // ==========================================
  // Verification Testing Workflow
  // ==========================================

  async verifyIdentity() {
    if (!this.verifiedProbeCrop) {
      alert('No verified frontal frame available. Complete the guided sequence first.');
      return;
    }

    const username = this.getActiveUser();
    const identityBtn = document.getElementById('btn-face-verify-identity');
    const titleEl = document.getElementById('face-verify-verdict-title');
    const descEl = document.getElementById('face-verify-verdict-desc');
    const iconEl = document.getElementById('face-verify-verdict-icon');
    const cardEl = document.getElementById('face-verify-verdict-card');
    const gridEl = document.getElementById('face-verify-metrics-grid');
    const scoreEl = document.getElementById('face-verify-metric-score');
    const threshEl = document.getElementById('face-verify-metric-thresh');
    const latencyEl = document.getElementById('face-verify-metric-latency');

    if (identityBtn) {
      identityBtn.disabled = true;
      identityBtn.dataset.originalHtml = identityBtn.innerHTML;
      identityBtn.innerText = 'Evaluating...';
    }

    const crop = this.verifiedProbeCrop;
    const safeUsername = escapeHtml(username);
    if (titleEl) titleEl.innerText = 'Extracting Embedding...';
    if (descEl) descEl.innerHTML = `Generating InceptionResnetV1 embedding for comparison against <strong>${safeUsername}</strong>...`;
    if (iconEl) iconEl.innerText = '⏳';
    if (cardEl) {
      cardEl.style.borderColor = 'rgba(56,189,248,0.4)';
      cardEl.style.background = 'rgba(56,189,248,0.05)';
    }

    try {
      const payload = {
        username: username,
        image_crop: crop.dataUri,
        threshold: 0.72,
        quality_metrics: {
          brightness: crop.brightness,
          width: crop.width,
          height: crop.height
        }
      };

      const res = await fetch(`${API_BASE}/api/face/verify`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-User-Identity': username
        },
        body: JSON.stringify(payload)
      });

      const data = await res.json();

      const similarity = (typeof data.similarity_score === 'number' && Number.isFinite(data.similarity_score))
        ? data.similarity_score : null;
      const threshold = (typeof data.threshold === 'number' && Number.isFinite(data.threshold))
        ? data.threshold : 0.72;
      const latency = (typeof data.execution_time_ms === 'number' && Number.isFinite(data.execution_time_ms))
        ? data.execution_time_ms : null;

      if (gridEl) gridEl.style.display = 'grid';
      if (scoreEl) scoreEl.textContent = similarity !== null ? similarity.toFixed(4) : '--';
      if (threshEl) threshEl.textContent = threshold.toFixed(2);
      if (latencyEl) latencyEl.textContent = latency !== null ? `${latency.toFixed(1)} ms` : '-- ms';

      const result = String(data.result || data.verdict || '').toUpperCase();
      const explanation = escapeHtml(data.explanation || data.message || '');
      const responseUser = escapeHtml(data.username || username);

      if (res.ok && result) {
        if (result === 'MATCH') {
          if (iconEl) iconEl.innerText = '🎯';
          if (titleEl) {
            titleEl.innerHTML = '<span style="color:#4ade80;">ACCESS MATCH</span>';
          }
          if (descEl) {
            const pct = similarity !== null ? `${(similarity * 100).toFixed(1)}%` : '--';
            descEl.innerHTML = `Facial identity verified for <strong>${responseUser}</strong> with high confidence. Similarity: <strong>${pct}</strong>.${explanation ? `<br><small style="color:var(--text-muted);">${explanation}</small>` : ''}`;
          }
          if (cardEl) {
            cardEl.style.borderColor = 'rgba(34,197,94,0.5)';
            cardEl.style.background = 'rgba(34,197,94,0.08)';
          }
        } else if (result === 'MISMATCH') {
          if (iconEl) iconEl.innerText = '🚫';
          if (titleEl) {
            titleEl.innerHTML = '<span style="color:#f87171;">IDENTITY MISMATCH</span>';
          }
          if (descEl) {
            const pct = similarity !== null ? `${(similarity * 100).toFixed(1)}%` : '--';
            const threshPct = `${(threshold * 100).toFixed(1)}%`;
            descEl.innerHTML = `Face embedding does not match enrolled template for <strong>${responseUser}</strong>. Similarity: <strong>${pct}</strong> (Threshold: ${threshPct}).${explanation ? `<br><small style="color:var(--text-muted);">${explanation}</small>` : ''}`;
          }
          if (cardEl) {
            cardEl.style.borderColor = 'rgba(244,63,94,0.5)';
            cardEl.style.background = 'rgba(244,63,94,0.08)';
          }
        } else if (result === 'INSUFFICIENT_QUALITY') {
          if (iconEl) iconEl.innerText = '⚠️';
          if (titleEl) {
            titleEl.innerHTML = '<span style="color:#fbbf24;">INSUFFICIENT QUALITY</span>';
          }
          if (descEl) {
            descEl.innerHTML = explanation || 'Sample quality was insufficient to extract a reliable biometric embedding.';
          }
          if (cardEl) {
            cardEl.style.borderColor = 'rgba(251,191,36,0.5)';
            cardEl.style.background = 'rgba(251,191,36,0.08)';
          }
        } else {
          if (iconEl) iconEl.innerText = '⚠️';
          if (titleEl) titleEl.innerText = 'Unrecognized Result';
          if (descEl) descEl.textContent = `Server returned unhandled result: ${result}`;
        }
      } else {
        const errDetail = escapeHtml(data.detail || data.message || 'Verification failed.');
        if (iconEl) iconEl.innerText = '⚠️';
        if (titleEl) titleEl.innerText = 'Verification Error';
        if (descEl) descEl.innerHTML = errDetail;
        if (cardEl) {
          cardEl.style.borderColor = 'rgba(244,63,94,0.4)';
          cardEl.style.background = 'rgba(244,63,94,0.05)';
        }
      }
    } catch (err) {
      console.error('Verification error:', err);
      if (iconEl) iconEl.innerText = '⚠️';
      if (titleEl) titleEl.innerText = 'Network Error';
      if (descEl) descEl.textContent = err.message || 'Network communication error.';
    } finally {
      this.verifiedProbeCrop = null;
      this.ephemeralFrames = {};
      if (identityBtn) {
        identityBtn.disabled = false;
        if (identityBtn.dataset.originalHtml) {
          identityBtn.innerHTML = identityBtn.dataset.originalHtml;
        }
        identityBtn.style.display = 'none';
      }
    }
  }

  async executeVerification() {
    return this.verifyIdentity();
  }

  // ==========================================
  // Template Management Workflow
  // ==========================================

  async loadTemplateStatus() {
    const username = this.getActiveUser();
    const container = document.getElementById('face-template-details-container');
    if (!container) return;

    const safeUser = escapeHtml(username);
    container.innerHTML = `
      <div style="text-align:center; padding:1.5rem; color:var(--text-muted); font-size:0.85rem;">
        Fetching biometric template status for <strong>${safeUser}</strong>...
      </div>
    `;

    try {
      const res = await fetch(`${API_BASE}/api/face/templates/${encodeURIComponent(username)}`, {
        headers: {
          'X-User-Identity': username
        }
      });

      const data = await res.json();

      if (!res.ok) {
        const errDetail = escapeHtml(data.detail || 'Server error');
        container.innerHTML = `
          <div style="padding:1rem; background:rgba(244,63,94,0.1); border:1px solid rgba(244,63,94,0.3); border-radius:8px; color:#f87171; font-size:0.85rem;">
            Failed to query template: ${errDetail}
          </div>
        `;
        return;
      }

      if (!data.has_active_template || !data.template) {
        container.innerHTML = `
          <div style="text-align:center; padding:2rem 1.5rem; border:1px dashed rgba(255,255,255,0.12); border-radius:8px;">
            <div style="font-size:2rem; margin-bottom:8px; opacity:0.6;">👤</div>
            <h4 style="font-size:1rem; font-weight:600; color:#f8fafc; margin-bottom:4px;">No Active Template Enrolled</h4>
            <p style="font-size:0.8rem; color:var(--text-muted); margin-bottom:1rem;">
              User <strong>${safeUser}</strong> does not have an active face recognition template in the database.
            </p>
            <button type="button" class="btn btn-primary" onclick="window.faceStudio.switchSubTab('face-subtab-enroll')">
              Enroll Face Template →
            </button>
          </div>
        `;
        return;
      }

      // HIGH-01: Correctly resolve metadata from nested template object
      const tmpl = data.template;
      const templateId = Number(tmpl.id);
      if (!Number.isInteger(templateId) || templateId <= 0) {
        container.innerHTML = `
          <div style="padding:1rem; background:rgba(244,63,94,0.1); border:1px solid rgba(244,63,94,0.3); border-radius:8px; color:#f87171; font-size:0.85rem;">
            Template data error: Invalid template ID returned by server.
          </div>
        `;
        return;
      }

      const modelVersion = escapeHtml(tmpl.model_version || 'InceptionResnetV1-VGGFace2');
      const sampleCount = Number(tmpl.sample_count) || 3;
      const createdDate = tmpl.created_at ? escapeHtml(new Date(tmpl.created_at).toLocaleString()) : 'N/A';
      const qualityScore = (tmpl.quality_score !== null && tmpl.quality_score !== undefined)
        ? `${(Number(tmpl.quality_score) * 100).toFixed(1)}%`
        : 'N/A';

      // MED-03: DOM XSS prevention & safe delete button event binding
      container.innerHTML = `
        <div style="display:flex; flex-direction:column; gap:14px;">
          <div style="display:flex; justify-content:space-between; align-items:center; background:rgba(34,197,94,0.08); border:1px solid rgba(34,197,94,0.25); border-radius:8px; padding:12px 16px;">
            <div style="display:flex; align-items:center; gap:10px;">
              <span style="font-size:1.3rem;">✓</span>
              <div>
                <div style="font-size:0.9rem; font-weight:600; color:#4ade80;">Active Biometric Template Ready</div>
                <div style="font-size:0.75rem; color:#cbd5e1;">Available for zero-authority shadow identity verification</div>
              </div>
            </div>
            <span class="badge badge-live">ACTIVE</span>
          </div>

          <div style="display:grid; grid-template-columns:repeat(2, 1fr); gap:12px; font-size:0.82rem;">
            <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.06); border-radius:6px; padding:10px;">
              <span style="font-size:0.7rem; color:var(--text-muted); display:block; margin-bottom:2px;">Template ID</span>
              <strong style="color:#f8fafc; font-family:var(--font-mono);">${templateId}</strong>
            </div>
            <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.06); border-radius:6px; padding:10px;">
              <span style="font-size:0.7rem; color:var(--text-muted); display:block; margin-bottom:2px;">Model Architecture</span>
              <strong style="color:#38bdf8; font-family:var(--font-mono);">${modelVersion}</strong>
            </div>
            <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.06); border-radius:6px; padding:10px;">
              <span style="font-size:0.7rem; color:var(--text-muted); display:block; margin-bottom:2px;">Enrolled Samples</span>
              <strong style="color:#cbd5e1; font-family:var(--font-mono);">${sampleCount} Samples (L2-Normalized)</strong>
            </div>
            <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.06); border-radius:6px; padding:10px;">
              <span style="font-size:0.7rem; color:var(--text-muted); display:block; margin-bottom:2px;">Mean Quality Score</span>
              <strong style="color:#cbd5e1; font-family:var(--font-mono);">${qualityScore}</strong>
            </div>
            <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.06); border-radius:6px; padding:10px; grid-column:span 2;">
              <span style="font-size:0.7rem; color:var(--text-muted); display:block; margin-bottom:2px;">Created Timestamp</span>
              <strong style="color:#cbd5e1; font-family:var(--font-mono);">${createdDate}</strong>
            </div>
          </div>

          <!-- Deletion Action (Clean Event Listener) -->
          <div style="display:flex; justify-content:flex-end; align-items:center; margin-top:8px; padding-top:12px; border-top:1px solid rgba(255,255,255,0.08);">
            <button type="button" class="btn btn-secondary" id="btn-face-template-delete" style="color:#f43f5e; border-color:rgba(244,63,94,0.35); font-size:0.78rem;">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="margin-right:4px;"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>
              Delete Face Template
            </button>
          </div>
        </div>
      `;

      // Safe event listener registration
      const delBtn = document.getElementById('btn-face-template-delete');
      if (delBtn) {
        delBtn.addEventListener('click', () => {
          this.deleteTemplate(templateId);
        });
      }

    } catch (err) {
      console.error('Failed to load template status:', err);
      const errMsg = escapeHtml(err.message || 'Network error');
      container.innerHTML = `
        <div style="padding:1rem; background:rgba(244,63,94,0.1); border:1px solid rgba(244,63,94,0.3); border-radius:8px; color:#f87171; font-size:0.85rem;">
          Network error querying template: ${errMsg}
        </div>
      `;
    }
  }

  async deleteTemplate(templateId) {
    // HIGH-01: Prevent deletion requests using undefined, null or invalid template IDs
    const validId = Number(templateId);
    if (!Number.isInteger(validId) || validId <= 0) {
      alert('Error: Cannot delete template with an invalid or undefined template ID.');
      return;
    }

    const username = this.getActiveUser();
    const confirmed = confirm(`Are you sure you want to permanently delete the face biometric template (ID: ${validId}) for user '${username}'?\n\nThis will soft-delete the template record in SQLite and deactivate identity matching.`);
    if (!confirmed) return;

    try {
      const res = await fetch(`${API_BASE}/api/face/templates/${validId}`, {
        method: 'DELETE',
        headers: {
          'X-User-Identity': username
        }
      });

      const data = await res.json();
      if (res.ok) {
        alert('Biometric face template deactivated successfully.');
        this.loadTemplateStatus();
        if (typeof window !== 'undefined' && window.unifiedUI && typeof window.unifiedUI.refreshTemplates === 'function') {
          window.unifiedUI.refreshTemplates();
        }
      } else {
        alert(`Deletion failed: ${data.detail || 'Server error'}`);
      }
    } catch (err) {
      alert(`Deletion network error: ${err.message || 'Network error'}`);
    }
  }

  // ==========================================
  // Shadow Diagnostic Logs Workflow
  // ==========================================

  async loadShadowLogs(offset = 0) {
    const username = this.getActiveUser();
    const tbody = document.getElementById('face-shadow-logs-tbody');
    const prevBtn = document.getElementById('btn-face-logs-prev');
    const nextBtn = document.getElementById('btn-face-logs-next');
    const pageInfo = document.getElementById('face-logs-page-info');

    if (!tbody) return;

    this.logsOffset = Math.max(0, Number(offset) || 0);
    tbody.innerHTML = `<tr><td colspan="8" style="padding:16px; text-align:center; color:var(--text-muted);">Loading logs...</td></tr>`;

    try {
      const res = await fetch(`${API_BASE}/api/face/shadow_logs?limit=${this.logsLimit}&offset=${this.logsOffset}`, {
        headers: {
          'X-User-Identity': username
        }
      });

      const data = await res.json();

      if (!res.ok) {
        const errDetail = escapeHtml(data.detail || 'Server error');
        tbody.innerHTML = `<tr><td colspan="8" style="padding:16px; text-align:center; color:#f87171;">Failed to load logs: ${errDetail}</td></tr>`;
        return;
      }

      const logs = Array.isArray(data.logs) ? data.logs : [];
      // MED-01: Correctly read data.total from backend
      this.logsTotal = typeof data.total === 'number' ? data.total : (data.total_count || 0);

      if (logs.length === 0) {
        const safeUser = escapeHtml(username);
        tbody.innerHTML = `<tr><td colspan="8" style="padding:20px; text-align:center; color:var(--text-muted);">No shadow verification logs found for ${safeUser}.</td></tr>`;
      } else {
        tbody.innerHTML = '';
        logs.forEach(log => {
          const tr = document.createElement('tr');
          tr.style.borderBottom = '1px solid rgba(255,255,255,0.04)';

          const timeStr = log.timestamp ? new Date(log.timestamp).toLocaleTimeString() : '--';
          
          // MED-02: Correctly resolve log.result
          const result = String(log.result || log.verdict || '').toUpperCase();
          let verdictBadge = '';
          if (result === 'MATCH') {
            verdictBadge = '<span class="badge" style="background:rgba(34,197,94,0.15); color:#4ade80; border-color:rgba(34,197,94,0.3);">MATCH</span>';
          } else if (result === 'MISMATCH') {
            verdictBadge = '<span class="badge" style="background:rgba(244,63,94,0.15); color:#f87171; border-color:rgba(244,63,94,0.3);">MISMATCH</span>';
          } else {
            verdictBadge = '<span class="badge" style="background:rgba(251,191,36,0.15); color:#fbbf24; border-color:rgba(251,191,36,0.3);">INSUFFICIENT</span>';
          }

          const simStr = typeof log.similarity_score === 'number' ? log.similarity_score.toFixed(4) : '--';
          const threshStr = typeof log.threshold === 'number' ? log.threshold.toFixed(2) : '--';
          const latencyStr = typeof log.execution_time_ms === 'number' ? `${log.execution_time_ms.toFixed(1)}ms` : '--';
          
          // MED-02: Inspect quality_metrics object
          let qualityStr = '--';
          if (log.quality_metrics && typeof log.quality_metrics === 'object' && log.quality_metrics.brightness !== undefined) {
            qualityStr = `Light: ${Math.round(log.quality_metrics.brightness)}`;
          } else if (typeof log.quality_score === 'number') {
            qualityStr = `${(log.quality_score * 100).toFixed(0)}%`;
          }

          // MED-03: DOM XSS prevention via textContent cell construction
          const tdId = document.createElement('td');
          tdId.style.cssText = 'padding:8px 10px; font-family:var(--font-mono); color:var(--text-muted); font-size:0.75rem;';
          tdId.textContent = `#${log.id}`;

          const tdTime = document.createElement('td');
          tdTime.style.cssText = 'padding:8px 10px; font-family:var(--font-mono); font-size:0.75rem;';
          tdTime.textContent = timeStr;

          const tdUser = document.createElement('td');
          tdUser.style.cssText = 'padding:8px 10px; font-weight:500; color:#f8fafc;';
          tdUser.textContent = log.username;

          const tdVerdict = document.createElement('td');
          tdVerdict.style.cssText = 'padding:8px 10px;';
          tdVerdict.innerHTML = verdictBadge;

          const tdSim = document.createElement('td');
          tdSim.style.cssText = 'padding:8px 10px; font-family:var(--font-mono); color:#38bdf8;';
          tdSim.textContent = simStr;

          const tdThresh = document.createElement('td');
          tdThresh.style.cssText = 'padding:8px 10px; font-family:var(--font-mono); color:var(--text-muted);';
          tdThresh.textContent = threshStr;

          const tdLatency = document.createElement('td');
          tdLatency.style.cssText = 'padding:8px 10px; font-family:var(--font-mono); color:#34d399;';
          tdLatency.textContent = latencyStr;

          const tdQuality = document.createElement('td');
          tdQuality.style.cssText = 'padding:8px 10px; font-family:var(--font-mono); color:var(--text-muted);';
          tdQuality.textContent = qualityStr;

          tr.appendChild(tdId);
          tr.appendChild(tdTime);
          tr.appendChild(tdUser);
          tr.appendChild(tdVerdict);
          tr.appendChild(tdSim);
          tr.appendChild(tdThresh);
          tr.appendChild(tdLatency);
          tr.appendChild(tdQuality);
          tbody.appendChild(tr);
        });
      }

      // MED-01: Accurate pagination calculation
      const currentPage = Math.floor(this.logsOffset / this.logsLimit) + 1;
      const totalPages = Math.max(1, Math.ceil(this.logsTotal / this.logsLimit));

      if (pageInfo) {
        pageInfo.textContent = `Page ${currentPage} of ${totalPages} (${this.logsTotal} total)`;
      }

      if (prevBtn) {
        prevBtn.disabled = this.logsOffset === 0;
      }
      if (nextBtn) {
        nextBtn.disabled = this.logsOffset + this.logsLimit >= this.logsTotal;
      }

    } catch (err) {
      console.error('Failed to load shadow logs:', err);
      const errMsg = escapeHtml(err.message || 'Network error');
      tbody.innerHTML = `<tr><td colspan="8" style="padding:16px; text-align:center; color:#f87171;">Network error loading logs: ${errMsg}</td></tr>`;
    }
  }

  prevLogsPage() {
    const newOffset = Math.max(0, this.logsOffset - this.logsLimit);
    this.loadShadowLogs(newOffset);
  }

  nextLogsPage() {
    if (this.logsOffset + this.logsLimit < this.logsTotal) {
      this.loadShadowLogs(this.logsOffset + this.logsLimit);
    }
  }
}

// Global initialization (browser) & module export (Node tests)
if (typeof window !== 'undefined' && typeof document !== 'undefined') {
  window.faceStudio = new FaceVerificationStudio();
  document.addEventListener('DOMContentLoaded', () => {
    window.faceStudio.init();
  });
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { FaceVerificationStudio, FaceMeshTracker, escapeHtml };
}
