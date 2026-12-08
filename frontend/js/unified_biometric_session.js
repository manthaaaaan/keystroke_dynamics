/**
 * UnifiedBiometricSession (Phase U-2)
 * Shared Camera Engine & Synchronized Face + Visual Gesture Verification Controller
 *
 * Architecture Guarantees:
 * 1. Exactly ONE shared MediaStream (single getUserMedia call) and ONE video source per session.
 * 2. One shared FaceLandmarker (numFaces: 2, outputFaceBlendshapes: true) + one HandLandmarker.
 * 3. Single requestAnimationFrame loop feeds the same frame detections to both independent engines.
 * 4. Two temporary face snapshots captured during the active gesture challenge (never continuous video).
 * 5. Face verification POST /api/face/verify requests are strictly serialized (preventing HTTP 429).
 * 6. Independent face & gesture result states with synchronized timestamps.
 * 7. Shadow-only evaluation: BehavioralAnomalyDetector remains sole authentication authority (weight = 1.0).
 */

class UnifiedBiometricSession {
  constructor(options = {}) {
    this.apiBase = options.apiBase !== undefined
      ? options.apiBase
      : (typeof API_BASE !== 'undefined' ? API_BASE : '');

    // Injectable dependencies for unit testing
    this.modelLoader = options.modelLoader || null;
    this.gestureEngine = options.gestureEngine || null;
    this.fetchFn = options.fetchFn || (
      typeof window !== 'undefined' && typeof window.fetch === 'function'
        ? window.fetch.bind(window)
        : (typeof fetch !== 'undefined' ? fetch : null)
    );

    // Media & Model Lifecycle
    this.stream = null;
    this.videoElement = null;
    this.overlayCanvas = null;
    this.overlayCtx = null;
    this.scratchCanvas = null;
    this.faceLandmarker = null;
    this.handLandmarker = null;
    this.isModelsReady = false;
    this.isModelsLoading = false;

    this.isRunning = false;
    this.isAcquiringCamera = false;
    this.animationFrameId = null;
    this.gestureTimeoutTimer = null;
    this.gestureTimeoutMs = options.gestureTimeoutMs || 25000;

    // Session Context
    this.username = null;
    this.gestureTemplate = null;
    this.sessionStartedAt = null;
    this.sessionEndedAt = null;

    // Tracking & Face Snapshot State
    this.smoothBox = null;
    this.currentFaceData = null;
    this.faceCount = 0;
    this.faceLossCount = 0;
    this.multiFaceViolation = false;
    this.cameraInterrupted = false;
    this.latestTelemetry = null;

    // Serialized Face Verification Queue (2 temporary snapshots during active challenge)
    this._inFlightFaceVerifyPromise = Promise.resolve();
    this._snapshot1Attempted = false;
    this._snapshot2Attempted = false;
    this._challengeStartPerfMs = 0;

    // Independent Modality Result States
    this.faceState = this._createInitialFaceState();
    this.gestureState = this._createInitialGestureState();

    // Callbacks
    this.onStateChange = typeof options.onStateChange === 'function' ? options.onStateChange : null;
    this.onTelemetry = typeof options.onTelemetry === 'function' ? options.onTelemetry : null;

    // Lifecycle Handlers
    this._boundProcessFrame = this._processFrame.bind(this);
    this._boundVisibilityHandler = () => {
      if (typeof document !== 'undefined' && document.hidden && this.isRunning) {
        this.stop('VISIBILITY_HIDDEN');
      }
    };
    this._boundBeforeUnloadHandler = () => {
      if (this.isRunning) {
        this.stop('PAGE_UNLOAD');
      }
    };

    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this._boundVisibilityHandler);
    }
    if (typeof window !== 'undefined') {
      window.addEventListener('beforeunload', this._boundBeforeUnloadHandler);
    }
  }

  _createInitialFaceState() {
    return {
      status: 'IDLE', // IDLE | TRACKING | VERIFYING | MATCH | MISMATCH | INSUFFICIENT_QUALITY | FACE_MISSING | MULTIPLE_FACES | ERROR
      snapshotsAttempted: 0,
      snapshots: [],
      latestSimilarity: null,
      latestResult: null,
      explanation: null,
      completedAt: null,
      error: null
    };
  }

  _createInitialGestureState() {
    return {
      status: 'IDLE', // IDLE | ACTIVE | MATCH | MISMATCH | TIMEOUT | ERROR
      stepIndex: 0,
      expectedSequence: [],
      tokens: [],
      timestamps: [],
      matchScore: null,
      timingScore: null,
      explanation: null,
      completedAt: null,
      error: null
    };
  }

  _emitState() {
    if (this.onStateChange) {
      try {
        this.onStateChange(this.getUnifiedResult());
      } catch (err) {
        console.error('[UnifiedBiometricSession] onStateChange error:', err);
      }
    }
  }

  /**
   * Initializes ONE shared FaceLandmarker (numFaces: 2, outputFaceBlendshapes: true)
   * and ONE HandLandmarker (numHands: 2).
   */
  async loadSharedModels() {
    if (this.isModelsReady && this.faceLandmarker && this.handLandmarker) {
      return true;
    }
    if (this.isModelsLoading) {
      while (this.isModelsLoading) {
        await new Promise(r => setTimeout(r, 50));
      }
      return this.isModelsReady;
    }

    this.isModelsLoading = true;
    try {
      if (this.modelLoader) {
        const loaded = await this.modelLoader();
        this.faceLandmarker = loaded.faceLandmarker;
        this.handLandmarker = loaded.handLandmarker;
      } else {
        const vision = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14');
        const { FaceLandmarker, HandLandmarker, FilesetResolver } = vision;
        const filesetResolver = await FilesetResolver.forVisionTasks(
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
        );

        this.faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
          baseOptions: {
            modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
            delegate: 'GPU'
          },
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: false,
          runningMode: 'VIDEO',
          numFaces: 2,
          minFaceDetectionConfidence: 0.5,
          minFacePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5
        });

        this.handLandmarker = await HandLandmarker.createFromOptions(filesetResolver, {
          baseOptions: {
            modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
            delegate: 'GPU'
          },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5
        });
      }

      this.isModelsReady = Boolean(this.faceLandmarker && this.handLandmarker);
      this.isModelsLoading = false;
      return this.isModelsReady;
    } catch (err) {
      this.isModelsLoading = false;
      this.isModelsReady = false;
      throw err;
    }
  }

  /**
   * Starts a unified verification session with a single shared camera acquisition.
   */
  async startSession({ username, gestureTemplate, videoElement, overlayCanvas = null }) {
    if (this.isAcquiringCamera) return false;
    if (!username || !String(username).trim()) {
      throw new Error('Username is required to start unified biometric verification.');
    }
    if (!gestureTemplate || !Array.isArray(gestureTemplate.sequence) || gestureTemplate.sequence.length === 0) {
      throw new Error('An active visual gesture template is required.');
    }
    if (!videoElement) {
      throw new Error('A video element is required for shared camera playback.');
    }

    this.isAcquiringCamera = true;
    this.stop('RESTART');

    this.username = String(username).trim();
    this.gestureTemplate = gestureTemplate;
    this.videoElement = videoElement;
    this.overlayCanvas = overlayCanvas;
    this.overlayCtx = overlayCanvas ? overlayCanvas.getContext('2d') : null;

    this.sessionStartedAt = new Date().toISOString();
    this.sessionEndedAt = null;
    this.smoothBox = null;
    this.currentFaceData = null;
    this.faceCount = 0;
    this.faceLossCount = 0;
    this.multiFaceViolation = false;
    this.cameraInterrupted = false;
    this._snapshot1Attempted = false;
    this._snapshot2Attempted = false;
    this._inFlightFaceVerifyPromise = Promise.resolve();
    this._challengeStartPerfMs = performance.now();

    this.faceState = this._createInitialFaceState();
    this.faceState.status = 'TRACKING';

    this.gestureState = this._createInitialGestureState();
    this.gestureState.status = 'ACTIVE';
    this.gestureState.expectedSequence = [...gestureTemplate.sequence];

    // Setup gesture engine in external-driver mode (never calls getUserMedia)
    if (!this.gestureEngine) {
      const GestureCls = typeof VisualGestureCapture !== 'undefined'
        ? VisualGestureCapture
        : (typeof require !== 'undefined' ? require('./visual_gesture_capture.js').VisualGestureCapture : null);
      if (!GestureCls) {
        this.isAcquiringCamera = false;
        throw new Error('VisualGestureCapture engine is not loaded.');
      }
      this.gestureEngine = new GestureCls();
    }

    this.gestureEngine.gestureCallbacks = [];
    this.gestureEngine.onGesture((evt) => this._handleGestureEvent(evt));
    this.gestureEngine.attachExternalCanvas(this.overlayCanvas);
    this.gestureEngine.startCalibration(this._challengeStartPerfMs);

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Webcam API (getUserMedia) is not supported in this browser.');
      }

      const modelsOk = await this.loadSharedModels();
      if (!modelsOk) {
        throw new Error('Shared MediaPipe vision models failed to initialize.');
      }

      // Single getUserMedia acquisition for the entire unified session
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: 'user'
        },
        audio: false
      });

      // Handle unexpected hardware camera disconnection
      this.stream.getTracks().forEach(track => {
        track.onended = () => {
          if (this.isRunning) {
            this.cameraInterrupted = true;
            this.faceState.status = 'ERROR';
            this.faceState.error = 'Camera stream interrupted unexpectedly.';
            this.gestureState.status = 'ERROR';
            this.gestureState.error = 'Camera stream interrupted unexpectedly.';
            this.stop('CAMERA_INTERRUPTED');
          }
        };
      });

      this.videoElement.srcObject = this.stream;
      await this.videoElement.play();

      this.isRunning = true;
      this._armGestureTimeout();
      this._emitState();

      if (this.animationFrameId) {
        cancelAnimationFrame(this.animationFrameId);
      }
      this.animationFrameId = requestAnimationFrame(this._boundProcessFrame);
      return true;
    } catch (err) {
      this.faceState.status = 'ERROR';
      this.faceState.error = err.message || 'Camera initialization failed.';
      this.gestureState.status = 'ERROR';
      this.gestureState.error = err.message || 'Camera initialization failed.';
      this.stop('INIT_ERROR');
      throw err;
    } finally {
      this.isAcquiringCamera = false;
    }
  }

  _armGestureTimeout() {
    if (this.gestureTimeoutTimer) {
      clearTimeout(this.gestureTimeoutTimer);
    }
    this.gestureTimeoutTimer = setTimeout(() => {
      if (this.isRunning && this.gestureState.status === 'ACTIVE') {
        this.gestureState.status = 'TIMEOUT';
        this.gestureState.completedAt = new Date().toISOString();
        this.gestureState.explanation = 'Gesture challenge timed out before sequence completion.';
        this._finalizeIfDone();
      }
    }, this.gestureTimeoutMs);
  }

  /**
   * Single shared requestAnimationFrame loop.
   * Runs one FaceLandmarker inference and one HandLandmarker inference per frame,
   * then dispatches the same frame results to both independent evaluators.
   */
  _processFrame(timestamp) {
    if (!this.isRunning || !this.videoElement) {
      this.animationFrameId = null;
      return;
    }

    const now = typeof timestamp === 'number' ? timestamp : performance.now();

    if (this.videoElement.readyState >= 2) {
      const vw = this.videoElement.videoWidth || 640;
      const vh = this.videoElement.videoHeight || 480;

      if (this.overlayCanvas && (this.overlayCanvas.width !== vw || this.overlayCanvas.height !== vh)) {
        this.overlayCanvas.width = vw;
        this.overlayCanvas.height = vh;
      }
      if (this.overlayCtx && this.overlayCanvas) {
        this.overlayCtx.clearRect(0, 0, this.overlayCanvas.width, this.overlayCanvas.height);
      }

      let faceResult = null;
      let handResult = null;
      try {
        if (this.faceLandmarker) {
          faceResult = this.faceLandmarker.detectForVideo(this.videoElement, now);
        }
        if (this.handLandmarker) {
          handResult = this.handLandmarker.detectForVideo(this.videoElement, now);
        }
      } catch (err) {
        console.warn('[UnifiedBiometricSession] Frame inference error:', err);
      }

      this.processSharedFrameDetections(faceResult, handResult, now, vw, vh);
    }

    if (this.isRunning) {
      this.animationFrameId = requestAnimationFrame(this._boundProcessFrame);
    } else {
      this.animationFrameId = null;
    }
  }

  /**
   * Processes one frame's shared FaceLandmarker + HandLandmarker detections
   * across both independent biometric pipelines.
   */
  processSharedFrameDetections(faceResult, handResult, now, vw = 640, vh = 480) {
    const faceCount = (faceResult && faceResult.faceLandmarks) ? faceResult.faceLandmarks.length : 0;
    this.faceCount = faceCount;

    // 1. Independent Face Tracking & Multi-Face / Face-Loss Evaluation
    let blinkScore = 0;
    if (faceCount === 1) {
      this.currentFaceData = this.analyzeFaceLandmarks(faceResult.faceLandmarks[0], vw, vh);
      if (!['MATCH', 'MISMATCH', 'ERROR'].includes(this.faceState.status)) {
        this.faceState.status = this.faceState.snapshotsAttempted > 0 ? 'VERIFYING' : 'TRACKING';
      }

      if (faceResult.faceBlendshapes && faceResult.faceBlendshapes.length > 0) {
        const cats = faceResult.faceBlendshapes[0].categories || [];
        const l = cats.find(c => c.categoryName === 'eyeBlinkLeft');
        const r = cats.find(c => c.categoryName === 'eyeBlinkRight');
        blinkScore = ((l ? l.score : 0) + (r ? r.score : 0)) / 2;
      }
    } else if (faceCount > 1) {
      this.currentFaceData = null;
      this.multiFaceViolation = true;
      this.faceState.status = 'MULTIPLE_FACES';
      this.faceState.error = 'Multiple faces detected during verification session.';
    } else {
      this.currentFaceData = null;
      this.faceLossCount++;
      if (this.faceState.status === 'TRACKING') {
        this.faceState.status = 'FACE_MISSING';
      }
    }

    // 2. Feed same frame to Gesture Engine (only pass face landmarks when single face is present)
    const gestureFaceInput = faceCount === 1 ? faceResult : { faceLandmarks: [], faceBlendshapes: [] };
    let telemetry;
    if (this.overlayCtx) {
      // #unified-video is CSS-mirrored (scaleX(-1)), whereas #unified-overlay is unmirrored
      // because _renderFaceReticle mirrors its own coordinates; flip canvas horizontally only
      // while VisualGestureCapture draws its raw [0..1] eye & hand landmarks.
      this.overlayCtx.save();
      this.overlayCtx.translate(vw, 0);
      this.overlayCtx.scale(-1, 1);
      try {
        telemetry = this.gestureEngine.processDetectionResults(
          gestureFaceInput,
          handResult,
          now,
          vw,
          vh,
          { draw: true }
        );
      } finally {
        this.overlayCtx.restore();
      }
    } else {
      telemetry = this.gestureEngine.processDetectionResults(
        gestureFaceInput,
        handResult,
        now,
        vw,
        vh,
        { draw: false }
      );
    }
    this.latestTelemetry = telemetry;

    // Draw dynamic face tracking reticle on shared overlay canvas
    if (this.overlayCtx) {
      this._renderFaceReticle(this.overlayCtx, vw, vh, this.currentFaceData, faceCount);
    }

    // 3. Capture Temporary Face Snapshots During Active Gesture Challenge
    if (this.gestureState.status === 'ACTIVE' && faceCount === 1 && this.currentFaceData && !this.multiFaceViolation) {
      const eyesOpen = telemetry.eyeState === 'OPEN' && blinkScore < 0.25;
      const aligned = this.currentFaceData.isCentered &&
        this.currentFaceData.distanceStatus === 'OPTIMAL' &&
        Math.abs(this.currentFaceData.yawDeg) <= 12;

      if (aligned && eyesOpen) {
        if (!this._snapshot1Attempted) {
          this._snapshot1Attempted = true;
          this._captureAndVerifySnapshot('snapshot_1');
        } else if (
          !this._snapshot2Attempted &&
          (this.gestureState.stepIndex > 0 || (now - this._challengeStartPerfMs) >= 1500)
        ) {
          this._snapshot2Attempted = true;
          this._captureAndVerifySnapshot('snapshot_2');
        }
      }
    }

    if (this.onTelemetry) {
      try {
        this.onTelemetry({
          ...telemetry,
          faceCount,
          faceTrackingState: this.faceState.status,
          yawDeg: this.currentFaceData ? this.currentFaceData.yawDeg : null,
          multiFaceViolation: this.multiFaceViolation
        });
      } catch (err) {
        console.error('[UnifiedBiometricSession] onTelemetry error:', err);
      }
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

    let distanceStatus = 'OPTIMAL';
    if (this.smoothBox.w < 0.20) distanceStatus = 'TOO_FAR';
    else if (this.smoothBox.w > 0.65) distanceStatus = 'TOO_CLOSE';

    const isCentered = Math.abs(this.smoothBox.cx - 0.5) < 0.16 && Math.abs(this.smoothBox.cy - 0.5) < 0.18;

    return {
      box: this.smoothBox,
      rawYaw,
      yawDeg,
      pitchDeg,
      distanceStatus,
      isCentered
    };
  }

  _renderFaceReticle(ctx, width, height, faceData, faceCount) {
    if (!ctx) return;
    if (faceCount === 0) {
      ctx.save();
      ctx.fillStyle = '#94a3b8';
      ctx.font = '600 11px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('NO FACE DETECTED', width / 2, 24);
      ctx.restore();
      return;
    }
    if (faceCount > 1) {
      ctx.save();
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 2.5;
      ctx.strokeRect(4, 4, width - 8, height - 8);
      ctx.fillStyle = '#ef4444';
      ctx.font = '700 12px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('MULTIPLE FACES DETECTED — ONLY ONE PERSON ALLOWED', width / 2, 24);
      ctx.restore();
      return;
    }
    if (!faceData || !faceData.box) return;

    const box = faceData.box;
    const bx = (1 - (box.x + box.w)) * width;
    const by = box.y * height;
    const bw = box.w * width;
    const bh = box.h * height;

    let strokeColor = '#38bdf8';
    if (this.faceState.status === 'MATCH') strokeColor = '#22c55e';
    else if (this.faceState.status === 'MISMATCH') strokeColor = '#ef4444';
    else if (!faceData.isCentered || faceData.distanceStatus !== 'OPTIMAL') strokeColor = '#fbbf24';

    ctx.save();
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2.2;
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

    ctx.restore();
  }

  _extractEphemeralFaceCrop(videoEl, box, targetSize = 160) {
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

    if (!this.scratchCanvas && typeof document !== 'undefined') {
      this.scratchCanvas = document.createElement('canvas');
    }
    if (!this.scratchCanvas) return null;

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
    const brightness = Math.round(totalLuma / (targetSize * targetSize));
    const dataUri = this.scratchCanvas.toDataURL('image/jpeg', 0.92);

    return { dataUri, brightness, width: targetSize, height: targetSize };
  }

  _captureAndVerifySnapshot(label) {
    if (!this.currentFaceData || !this.videoElement) return;
    let crop = this._extractEphemeralFaceCrop(this.videoElement, this.currentFaceData.box, 160);
    if (!crop || !crop.dataUri) return;

    // Enforce client illumination gate before sending snapshot
    if (crop.brightness < 40 || crop.brightness > 220) {
      this.faceState.snapshots.push({
        label,
        result: 'INSUFFICIENT_QUALITY',
        similarity: null,
        timestamp: new Date().toISOString(),
        reason: `Brightness ${crop.brightness} outside [40, 220]`
      });
      crop = null;
      return;
    }

    this.faceState.snapshotsAttempted++;
    this.faceState.status = 'VERIFYING';

    // Strictly serialize POST /api/face/verify calls to prevent HTTP 429
    this._inFlightFaceVerifyPromise = this._inFlightFaceVerifyPromise.then(async () => {
      try {
        if (!this.fetchFn) {
          throw new Error('fetch API is unavailable.');
        }
        const payload = {
          username: this.username,
          image_crop: crop.dataUri,
          threshold: 0.72,
          quality_metrics: {
            brightness: crop.brightness,
            width: crop.width,
            height: crop.height,
            snapshot_label: label
          }
        };

        // Immediately release crop reference from closure before awaiting network
        crop = null;

        const res = await this.fetchFn(`${this.apiBase}/api/face/verify`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-User-Identity': this.username
          },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        const completedAt = new Date().toISOString();

        if (!res.ok) {
          this.faceState.status = 'ERROR';
          this.faceState.error = data.detail || data.message || `HTTP ${res.status}`;
          this.faceState.completedAt = completedAt;
        } else {
          const result = String(data.result || '').toUpperCase();
          const sim = typeof data.similarity_score === 'number' ? data.similarity_score : null;
          this.faceState.snapshots.push({
            label,
            result,
            similarity: sim,
            timestamp: completedAt
          });
          this.faceState.latestResult = result;
          this.faceState.latestSimilarity = sim;
          this.faceState.explanation = data.explanation || null;
          this.faceState.completedAt = completedAt;

          if (this.multiFaceViolation) {
            this.faceState.status = 'MULTIPLE_FACES';
          } else if (result === 'MATCH') {
            this.faceState.status = 'MATCH';
          } else if (result === 'MISMATCH') {
            this.faceState.status = 'MISMATCH';
          } else if (result === 'INSUFFICIENT_QUALITY') {
            this.faceState.status = 'INSUFFICIENT_QUALITY';
          } else {
            this.faceState.status = 'ERROR';
            this.faceState.error = `Unrecognized face result: ${result}`;
          }
        }
      } catch (err) {
        this.faceState.status = 'ERROR';
        this.faceState.error = err.message || 'Face verification request failed.';
        this.faceState.completedAt = new Date().toISOString();
      } finally {
        crop = null;
        this._emitState();
        this._finalizeIfDone();
      }
    });
  }

  _handleGestureEvent(evt) {
    if (!this.isRunning || this.gestureState.status !== 'ACTIVE' || !this.gestureTemplate) {
      return;
    }

    const expectedToken = this.gestureState.expectedSequence[this.gestureState.stepIndex];
    this.gestureState.tokens.push(evt.gesture);
    this.gestureState.timestamps.push(evt.timestamp);

    if (evt.gesture === expectedToken) {
      this.gestureState.stepIndex++;
      if (this.gestureState.stepIndex >= this.gestureState.expectedSequence.length) {
        if (this.gestureTimeoutTimer) {
          clearTimeout(this.gestureTimeoutTimer);
          this.gestureTimeoutTimer = null;
        }
        // Trigger Snapshot 2 if not yet captured and eyes are open
        if (!this._snapshot2Attempted && this.faceCount === 1 && this.currentFaceData && !this.multiFaceViolation) {
          this._snapshot2Attempted = true;
          this._captureAndVerifySnapshot('snapshot_2');
        }
        this._submitGestureVerification();
      } else {
        this._emitState();
      }
    } else {
      if (this.gestureTimeoutTimer) {
        clearTimeout(this.gestureTimeoutTimer);
        this.gestureTimeoutTimer = null;
      }
      this._submitGestureVerification();
    }
  }

  async _submitGestureVerification() {
    if (!this.fetchFn || !this.gestureTemplate) return;
    try {
      const res = await this.fetchFn(`${this.apiBase}/api/visual-gesture/verify`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-User-Identity': this.username
        },
        body: JSON.stringify({
          username: this.username,
          template_id: this.gestureTemplate.id,
          tokens: this.gestureState.tokens,
          timestamps: this.gestureState.timestamps,
          purpose: 'verification'
        })
      });
      const data = await res.json();
      this.gestureState.completedAt = new Date().toISOString();
      if (!res.ok) {
        this.gestureState.status = 'ERROR';
        this.gestureState.error = data.detail || data.message || `HTTP ${res.status}`;
      } else {
        this.gestureState.status = String(data.result || 'MISMATCH').toUpperCase();
        this.gestureState.matchScore = data.match_score ?? null;
        this.gestureState.timingScore = data.timing_score ?? null;
        this.gestureState.explanation = data.explanation || null;
      }
    } catch (err) {
      this.gestureState.status = 'ERROR';
      this.gestureState.error = err.message || 'Gesture verification request failed.';
      this.gestureState.completedAt = new Date().toISOString();
    } finally {
      this._emitState();
      this._finalizeIfDone();
    }
  }

  _finalizeIfDone() {
    const gestureDone = ['MATCH', 'MISMATCH', 'TIMEOUT', 'ERROR'].includes(this.gestureState.status);
    const faceDone = ['MATCH', 'MISMATCH', 'INSUFFICIENT_QUALITY', 'MULTIPLE_FACES', 'ERROR'].includes(this.faceState.status) ||
      (this.faceState.snapshotsAttempted === 0 && gestureDone);

    if (gestureDone && faceDone) {
      if (this.faceState.snapshotsAttempted === 0 && this.faceState.status === 'TRACKING') {
        this.faceState.status = 'FACE_MISSING';
        this.faceState.completedAt = new Date().toISOString();
      }
      this.stop('COMPLETED');
    }
  }

  /**
   * Returns independent modality states and the combined unified shadow verdict.
   */
  getUnifiedResult() {
    const gestureMatched = this.gestureState.status === 'MATCH';
    const faceMatched = this.faceState.status === 'MATCH' && !this.multiFaceViolation;

    let unifiedVerdict = 'PENDING';
    const gestureDone = ['MATCH', 'MISMATCH', 'TIMEOUT', 'ERROR'].includes(this.gestureState.status);
    const faceInFlight = this.faceState.status === 'VERIFYING';

    if (gestureDone && !faceInFlight) {
      unifiedVerdict = (gestureMatched && faceMatched) ? 'MATCH' : 'FAIL';
    } else if (this.cameraInterrupted || this.gestureState.status === 'ERROR' || this.faceState.status === 'ERROR') {
      unifiedVerdict = 'FAIL';
    }

    return {
      username: this.username,
      unifiedVerdict,
      shadowMode: true,
      authenticationAuthority: 'BehavioralAnomalyDetector (Weight=1.0)',
      multiFaceViolation: this.multiFaceViolation,
      faceLossCount: this.faceLossCount,
      cameraInterrupted: this.cameraInterrupted,
      sessionStartedAt: this.sessionStartedAt,
      sessionEndedAt: this.sessionEndedAt,
      face: { ...this.faceState },
      gesture: { ...this.gestureState }
    };
  }

  /**
   * Immediately stops camera tracks, animation loop, timers, and clears ephemeral buffers.
   */
  stop(reason = 'STOPPED') {
    this.isRunning = false;

    if (this.animationFrameId) {
      if (typeof cancelAnimationFrame !== 'undefined') {
        cancelAnimationFrame(this.animationFrameId);
      }
      this.animationFrameId = null;
    }

    if (this.gestureTimeoutTimer) {
      clearTimeout(this.gestureTimeoutTimer);
      this.gestureTimeoutTimer = null;
    }

    if (this.stream) {
      this.stream.getTracks().forEach(track => {
        try {
          track.onended = null;
          track.stop();
        } catch (e) { }
      });
      this.stream = null;
    }

    if (this.videoElement) {
      this.videoElement.srcObject = null;
    }

    if (this.overlayCtx && this.overlayCanvas) {
      this.overlayCtx.clearRect(0, 0, this.overlayCanvas.width, this.overlayCanvas.height);
    }

    if (this.scratchCanvas) {
      const sctx = this.scratchCanvas.getContext('2d');
      if (sctx) sctx.clearRect(0, 0, this.scratchCanvas.width, this.scratchCanvas.height);
    }

    if (this.gestureEngine) {
      this.gestureEngine.reset();
    }

    this.smoothBox = null;
    this.currentFaceData = null;
    if (!this.sessionEndedAt && reason !== 'RESTART') {
      this.sessionEndedAt = new Date().toISOString();
    }
    this._emitState();
  }

  destroy() {
    this.stop('DESTROY');
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this._boundVisibilityHandler);
    }
    if (typeof window !== 'undefined') {
      window.removeEventListener('beforeunload', this._boundBeforeUnloadHandler);
    }
  }
}

if (typeof window !== 'undefined') {
  window.UnifiedBiometricSession = UnifiedBiometricSession;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { UnifiedBiometricSession };
}
