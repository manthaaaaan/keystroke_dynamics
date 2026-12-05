/**
 * VisualGestureCapture - Edge AI Browser-Based Landmark & Gesture Detection Engine
 * Implements Phase 2.1: Client-Side Face/Eye and Hand Gesture Tracking with MediaPipe Tasks Vision.
 *
 * Supported Detectors:
 *   1. DOUBLE_BLINK        - Rapid double intentional blink cycle (inter-blink Δt: 120ms - 650ms)
 *   2. TRIPLE_BLINK        - Rapid triple intentional blink cycle
 *   3. INDEX_FINGER_RAISED - Index finger vertically extended with middle, ring, and pinky folded
 *   4. OPEN_PALM           - All five fingers extended and spread outward
 *
 * Privacy Guarantees:
 *   - 100% Client-side execution in WebAssembly / WebGL.
 *   - Video stream and raw frames are NEVER recorded, saved to disk, or transmitted over network.
 *   - Camera hardware tracks are terminated immediately upon stop() or workspace tab switch.
 */

class VisualGestureCapture {
  constructor(options = {}) {
    this.videoElement = null;
    this.canvasElement = null;
    this.canvasCtx = null;
    this.stream = null;
    this.isRunning = false;
    this.animationFrameId = null;

    // Callbacks
    this.gestureCallbacks = [];
    this.statusCallbacks = [];
    this.telemetryCallbacks = [];

    // MediaPipe Models
    this.vision = null;
    this.faceLandmarker = null;
    this.handLandmarker = null;
    this.isModelsLoading = false;
    this.isModelsReady = false;

    // Calibration & Eye State Machine
    this.isCalibrating = false;
    this.calibrationStartTime = 0;
    this.calibrationDurationMs = 1200; // 1.2s neutral eye calibration
    this.baselineEyeOpenness = 0.28;   // Initial fallback baseline EAR
    this.calibrationSamples = [];

    // Blink Detector State
    this.eyeState = 'OPEN'; // 'OPEN' -> 'CLOSING' -> 'CLOSED' -> 'OPENING' -> 'OPEN'
    this.eyeClosureStartTime = null;
    this.recentBlinks = []; // timestamps of completed single blinks
    this.blinkTimer = null;
    this.lastBlinkEmitTime = 0;
    this.minBlinkDurationMs = 60;   // Discard instantaneous glitches (<60ms)
    this.maxBlinkDurationMs = 480;  // Discard prolonged sleep/closure (>480ms)

    // Hand Gesture State Machine & Hysteresis
    this.activeCandidatePose = null;
    this.candidatePoseStartTime = 0;
    this.requiredPoseHoldMs = 320;   // Must hold pose stably for >=320ms
    this.lastHandEmitTime = 0;
    this.handEmitDebounceMs = 800;   // Debounce before re-triggering same hand gesture

    // FPS & Diagnostics
    this.lastFrameTime = performance.now();
    this.currentFps = 0;

    // Bind methods
    this.processFrame = this.processFrame.bind(this);
  }

  /**
   * Registers a callback for detected visual gesture events.
   * Event payload: { gesture, timestamp, confidence, details }
   */
  onGesture(callback) {
    if (typeof callback === 'function') {
      this.gestureCallbacks.push(callback);
    }
  }

  /**
   * Registers a callback for camera & model lifecycle status transitions.
   */
  onStatusChange(callback) {
    if (typeof callback === 'function') {
      this.statusCallbacks.push(callback);
    }
  }

  /**
   * Registers a callback for real-time telemetry (FPS, blink score, EAR, active pose).
   */
  onTelemetry(callback) {
    if (typeof callback === 'function') {
      this.telemetryCallbacks.push(callback);
    }
  }

  _notifyStatus(status, message = '', details = null) {
    this.statusCallbacks.forEach(cb => {
      try {
        cb({ status, message, details, timestamp: performance.now() });
      } catch (err) {
        console.error('Status callback error:', err);
      }
    });
  }

  _emitGesture(gestureName, confidence = 0.95, details = {}) {
    const event = {
      gesture: gestureName,
      timestamp: performance.now(),
      isoTime: new Date().toISOString(),
      confidence: Math.min(1.0, Math.max(0.0, confidence)),
      details
    };

    console.log(`[VisualGestureCapture] EMIT: ${gestureName} (confidence: ${(event.confidence * 100).toFixed(1)}%)`, details);

    this.gestureCallbacks.forEach(cb => {
      try {
        cb(event);
      } catch (err) {
        console.error('Gesture callback error:', err);
      }
    });
  }

  /**
   * Dynamically loads MediaPipe Tasks Vision runtime and pre-trained models.
   */
  async loadModels() {
    if (this.isModelsReady) return true;
    if (this.isModelsLoading) {
      while (this.isModelsLoading) {
        await new Promise(r => setTimeout(r, 100));
      }
      return this.isModelsReady;
    }

    this.isModelsLoading = true;
    this._notifyStatus('LOADING_MODELS', 'Downloading edge vision models (WASM/SIMD)...');

    try {
      // Dynamic import of official MediaPipe Tasks Vision CDN
      const vision = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14');
      const { FaceLandmarker, HandLandmarker, FilesetResolver } = vision;

      const filesetResolver = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
      );

      // Initialize FaceLandmarker with blendshapes enabled for precise blink calculation
      this.faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
          delegate: 'GPU'
        },
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: false,
        runningMode: 'VIDEO',
        numFaces: 1,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5
      });

      // Initialize HandLandmarker for 21-joint 3D hand tracking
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

      this.isModelsReady = true;
      this.isModelsLoading = false;
      this._notifyStatus('MODELS_READY', 'MediaPipe vision engines initialized.');
      return true;
    } catch (err) {
      this.isModelsLoading = false;
      this.isModelsReady = false;
      console.error('[VisualGestureCapture] Failed to load MediaPipe models:', err);
      this._notifyStatus('ERROR', `Failed to load vision models: ${err.message || err}`, { error: err });
      return false;
    }
  }

  /**
   * Initializes the webcam stream, prepares canvas, and starts detection loop.
   */
  async start(videoElement, canvasElement) {
    if (this.isRunning) {
      console.warn('[VisualGestureCapture] Engine is already running.');
      return;
    }

    if (!videoElement || !canvasElement) {
      throw new Error('Video and Canvas DOM elements are required to start VisualGestureCapture.');
    }

    this.videoElement = videoElement;
    this.canvasElement = canvasElement;
    this.canvasCtx = canvasElement.getContext('2d');

    // Check secure context
    if (window.isSecureContext === false && location.hostname !== 'localhost' && location.hostname !== '127.0.0.1') {
      this._notifyStatus('ERROR', 'Webcam access requires HTTPS or localhost/127.0.0.1 secure context.');
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this._notifyStatus('ERROR', 'Webcam capture API (navigator.mediaDevices.getUserMedia) is not supported in this browser.');
      return;
    }

    this._notifyStatus('INITIALIZING', 'Requesting webcam permissions...');

    try {
      // 1. Load vision models
      const modelsOk = await this.loadModels();
      if (!modelsOk) return;

      // 2. Request user media with optimal resolution
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: 'user'
        },
        audio: false
      });

      this.videoElement.srcObject = this.stream;
      await this.videoElement.play();

      // Adjust canvas to match video stream dimensions
      this.canvasElement.width = this.videoElement.videoWidth || 640;
      this.canvasElement.height = this.videoElement.videoHeight || 480;

      this.isRunning = true;
      this.reset();

      // Begin neutral calibration
      this.isCalibrating = true;
      this.calibrationStartTime = performance.now();
      this.calibrationSamples = [];
      this._notifyStatus('CALIBRATING', 'Calibrating neutral eye geometry. Keep natural gaze on camera...');

      // Start requestAnimationFrame loop
      this.animationFrameId = requestAnimationFrame(this.processFrame);
    } catch (err) {
      this.stop();
      let errorMsg = 'Failed to access camera.';
      if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
        errorMsg = 'Webcam permission denied. Please allow camera access in your browser address bar.';
      } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
        errorMsg = 'No webcam hardware detected on this device.';
      } else if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
        errorMsg = 'Webcam is currently locked or in use by another application/tab.';
      } else if (err.name === 'OverconstrainedError') {
        errorMsg = 'Camera constraints cannot be satisfied by available hardware.';
      }
      console.error('[VisualGestureCapture] Camera startup error:', err);
      this._notifyStatus('ERROR', errorMsg, { name: err.name, originalError: err });
    }
  }

  /**
   * Stops video stream tracks, cancels frame processing, and cleans up canvas.
   */
  stop() {
    this.isRunning = false;

    if (this.animationFrameId) {
      cancelAnimationFrame(this.animationFrameId);
      this.animationFrameId = null;
    }

    if (this.blinkTimer) {
      clearTimeout(this.blinkTimer);
      this.blinkTimer = null;
    }

    // Terminate all hardware tracks immediately for user privacy
    if (this.stream) {
      this.stream.getTracks().forEach(track => {
        try {
          track.stop();
        } catch (e) {
          // ignore
        }
      });
      this.stream = null;
    }

    if (this.videoElement) {
      this.videoElement.srcObject = null;
    }

    if (this.canvasCtx && this.canvasElement) {
      this.canvasCtx.clearRect(0, 0, this.canvasElement.width, this.canvasElement.height);
    }

    this._notifyStatus('STOPPED', 'Camera stopped. Hardware resources released.');
  }

  /**
   * Resets active gesture sequences, blink counters, and timers.
   */
  reset() {
    this.eyeState = 'OPEN';
    this.eyeClosureStartTime = null;
    this.recentBlinks = [];
    if (this.blinkTimer) {
      clearTimeout(this.blinkTimer);
      this.blinkTimer = null;
    }
    this.activeCandidatePose = null;
    this.candidatePoseStartTime = 0;
    this.lastHandEmitTime = 0;
    this.lastBlinkEmitTime = 0;
  }

  /**
   * Attaches an optional overlay canvas when driven by an external shared camera loop.
   */
  attachExternalCanvas(canvasElement) {
    this.canvasElement = canvasElement || null;
    this.canvasCtx = canvasElement ? canvasElement.getContext('2d') : null;
  }

  /**
   * Initializes neutral eye calibration when driven externally.
   */
  startCalibration(now = performance.now()) {
    this.reset();
    this.isCalibrating = true;
    this.calibrationStartTime = now;
    this.calibrationSamples = [];
    this._notifyStatus('CALIBRATING', 'Calibrating neutral eye geometry. Keep natural gaze on camera...');
  }

  /**
   * Main real-time processing loop invoked on every animation frame.
   */
  processFrame() {
    if (!this.isRunning || !this.videoElement) return;

    const now = performance.now();

    // Compute FPS
    const delta = now - this.lastFrameTime;
    if (delta > 0) {
      this.currentFps = Math.round(1000 / delta);
    }
    this.lastFrameTime = now;

    if (this.videoElement.readyState >= 2) {
      // Sync canvas dimensions
      if (this.canvasElement.width !== this.videoElement.videoWidth && this.videoElement.videoWidth > 0) {
        this.canvasElement.width = this.videoElement.videoWidth;
        this.canvasElement.height = this.videoElement.videoHeight;
      }

      const w = this.canvasElement.width;
      const h = this.canvasElement.height;
      this.canvasCtx.clearRect(0, 0, w, h);

      // Run inference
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
        console.warn('[VisualGestureCapture] Detection cycle error:', err);
      }

      this.processDetectionResults(faceResult, handResult, now, w, h, { draw: true });
    }

    if (this.isRunning) {
      this.animationFrameId = requestAnimationFrame(this.processFrame);
    }
  }

  /**
   * Processes externally provided MediaPipe face & hand detection results
   * using the exact existing blink and hand-gesture state machines.
   */
  processDetectionResults(faceResult, handResult, now, w = 640, h = 480, options = {}) {
    const shouldDraw = options.draw !== false && Boolean(this.canvasCtx);

    // 1. Analyze Face & Blink Detection
    let blinkScore = 0;
    let ear = 0.3;
    let faceDetected = false;

    if (faceResult && faceResult.faceLandmarks && faceResult.faceLandmarks.length > 0) {
      faceDetected = true;
      const landmarks = faceResult.faceLandmarks[0];

      // Extract blendshapes if available
      if (faceResult.faceBlendshapes && faceResult.faceBlendshapes.length > 0) {
        const cats = faceResult.faceBlendshapes[0].categories;
        const leftBlink = cats.find(c => c.categoryName === 'eyeBlinkLeft');
        const rightBlink = cats.find(c => c.categoryName === 'eyeBlinkRight');
        const lScore = leftBlink ? leftBlink.score : 0;
        const rScore = rightBlink ? rightBlink.score : 0;
        blinkScore = (lScore + rScore) / 2;
      }

      // Calculate Eye Aspect Ratio (EAR) from geometry
      ear = this._computeEyeAspectRatio(landmarks);

      // Render facial eye contours on overlay canvas
      if (shouldDraw) {
        this._drawEyeLandmarks(landmarks, w, h, blinkScore > 0.45);
      }

      // Process Blink State Machine
      this._processBlinkLifecycle(blinkScore, ear, now);
    } else {
      // Face lost
      this.eyeState = 'OPEN';
      this.eyeClosureStartTime = null;
    }

    // 2. Analyze Hand Landmarks
    let activeHandPose = null;
    let handDetected = false;

    if (handResult && handResult.landmarks && handResult.landmarks.length > 0) {
      handDetected = true;
      const handLandmarks = handResult.landmarks[0]; // Primary dominant hand

      // Render hand skeleton on overlay canvas
      if (shouldDraw) {
        this._drawHandSkeleton(handLandmarks, w, h);
      }

      // Classify Hand Gesture
      activeHandPose = this._classifyHandGesture(handLandmarks);
      this._processHandLifecycle(activeHandPose, now);
    } else {
      this.activeCandidatePose = null;
      this.candidatePoseStartTime = 0;
    }

    const telemetry = {
      fps: this.currentFps,
      faceDetected,
      handDetected,
      blinkScore: roundTo(blinkScore, 3),
      ear: roundTo(ear, 3),
      activeHandPose,
      isCalibrating: this.isCalibrating,
      eyeState: this.eyeState
    };

    // Emit live telemetry for dashboard gauges
    this._emitTelemetry(telemetry);
    return telemetry;
  }

  /**
   * Computes Eye Aspect Ratio (EAR) from left and right eye landmark contours.
   */
  _computeEyeAspectRatio(landmarks) {
    // Left eye landmark indices (MediaPipe 468/478 mesh)
    // 33: outer corner, 133: inner corner, 160/158: upper, 144/153: lower
    const p33 = landmarks[33];
    const p133 = landmarks[133];
    const p160 = landmarks[160];
    const p144 = landmarks[144];
    const p158 = landmarks[158];
    const p153 = landmarks[153];

    // Right eye landmark indices
    // 362: inner corner, 263: outer corner, 385/387: upper, 380/373: lower
    const p362 = landmarks[362];
    const p263 = landmarks[263];
    const p385 = landmarks[385];
    const p380 = landmarks[380];
    const p387 = landmarks[387];
    const p373 = landmarks[373];

    const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

    const leftEar = (dist(p160, p144) + dist(p158, p153)) / (2 * Math.max(1e-4, dist(p33, p133)));
    const rightEar = (dist(p385, p380) + dist(p387, p373)) / (2 * Math.max(1e-4, dist(p362, p263)));

    return (leftEar + rightEar) / 2;
  }

  /**
   * Blink Detection Lifecycle State Machine with Neutral Eye Calibration.
   */
  _processBlinkLifecycle(blinkScore, ear, now) {
    // Calibration phase
    if (this.isCalibrating) {
      this.calibrationSamples.push(ear);
      if (now - this.calibrationStartTime >= this.calibrationDurationMs) {
        if (this.calibrationSamples.length > 5) {
          const sum = this.calibrationSamples.reduce((a, b) => a + b, 0);
          this.baselineEyeOpenness = sum / this.calibrationSamples.length;
        }
        this.isCalibrating = false;
        this._notifyStatus('TRACKING', `Calibration complete. Baseline eye openness: ${this.baselineEyeOpenness.toFixed(3)}`);
      }
      return;
    }

    // Adaptive hysteresis thresholds based on user calibration
    // Blendshape closure (>0.52) OR EAR drops 40% below neutral baseline
    const closedThresh = Math.min(0.20, this.baselineEyeOpenness * 0.65);
    const openThresh = Math.max(0.24, this.baselineEyeOpenness * 0.85);

    const isEyeClosed = (blinkScore >= 0.52) || (ear <= closedThresh);
    const isEyeOpen = (blinkScore <= 0.20) && (ear >= openThresh);

    switch (this.eyeState) {
      case 'OPEN':
        if (isEyeClosed) {
          this.eyeState = 'CLOSING';
          this.eyeClosureStartTime = now;
        }
        break;

      case 'CLOSING':
        this.eyeState = 'CLOSED';
        break;

      case 'CLOSED':
        if (isEyeOpen && this.eyeClosureStartTime) {
          const closureDuration = now - this.eyeClosureStartTime;

          // Validate blink duration: intentional human blinks last 65ms - 450ms
          if (closureDuration >= this.minBlinkDurationMs && closureDuration <= this.maxBlinkDurationMs) {
            this._handleValidSingleBlink(now, closureDuration);
          }
          this.eyeState = 'OPEN';
          this.eyeClosureStartTime = null;
        }
        break;
    }
  }

  /**
   * Aggregates completed single blinks to recognize DOUBLE_BLINK and TRIPLE_BLINK.
   */
  _handleValidSingleBlink(blinkEndTime, duration) {
    // Clean old blinks (>900ms ago)
    this.recentBlinks = this.recentBlinks.filter(t => (blinkEndTime - t) <= 900);
    this.recentBlinks.push(blinkEndTime);

    const count = this.recentBlinks.length;

    if (count === 2) {
      const interval = this.recentBlinks[1] - this.recentBlinks[0];
      // If two blinks occurred between 110ms and 650ms apart
      if (interval >= 110 && interval <= 650) {
        // Wait briefly (360ms) to see if a 3rd blink follows for TRIPLE_BLINK
        if (this.blinkTimer) clearTimeout(this.blinkTimer);

        this.blinkTimer = setTimeout(() => {
          // If no 3rd blink followed, emit DOUBLE_BLINK
          if (this.recentBlinks.length === 2) {
            this._emitGesture('DOUBLE_BLINK', 0.94, {
              interBlinkIntervalMs: Math.round(interval),
              blinkDurationMs: Math.round(duration)
            });
            this.recentBlinks = [];
          }
          this.blinkTimer = null;
        }, 360);
      }
    } else if (count >= 3) {
      if (this.blinkTimer) {
        clearTimeout(this.blinkTimer);
        this.blinkTimer = null;
      }
      const interval1 = this.recentBlinks[1] - this.recentBlinks[0];
      const interval2 = this.recentBlinks[2] - this.recentBlinks[1];

      this._emitGesture('TRIPLE_BLINK', 0.98, {
        intervalsMs: [Math.round(interval1), Math.round(interval2)],
        blinkDurationMs: Math.round(duration)
      });
      this.recentBlinks = [];
    }
  }

  /**
   * Classifies 21 3D hand landmarks into INDEX_FINGER_RAISED or OPEN_PALM.
   */
  _classifyHandGesture(landmarks) {
    if (!landmarks || landmarks.length < 21) return null;

    const wrist = landmarks[0];

    // Tips
    const thumbTip = landmarks[4];
    const indexTip = landmarks[8];
    const middleTip = landmarks[12];
    const ringTip = landmarks[16];
    const pinkyTip = landmarks[20];

    // PIPs (middle joint)
    const thumbPip = landmarks[2];
    const indexPip = landmarks[6];
    const middlePip = landmarks[10];
    const ringPip = landmarks[14];
    const pinkyPip = landmarks[18];

    // MCPs (knuckle joint)
    const indexMcp = landmarks[5];
    const middleMcp = landmarks[9];
    const ringMcp = landmarks[13];
    const pinkyMcp = landmarks[17];

    const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));

    // Finger extension checks
    // In camera coordinates, Y=0 is TOP and Y=1 is BOTTOM.
    // Extended finger tip is higher (smaller y) than PIP joint.
    const isIndexExtended = (indexTip.y < indexPip.y) && (dist(indexTip, wrist) > dist(indexPip, wrist) * 1.25);
    const isMiddleExtended = (middleTip.y < middlePip.y) && (dist(middleTip, wrist) > dist(middlePip, wrist) * 1.25);
    const isRingExtended = (ringTip.y < ringPip.y) && (dist(ringTip, wrist) > dist(ringPip, wrist) * 1.25);
    const isPinkyExtended = (pinkyTip.y < pinkyPip.y) && (dist(pinkyTip, wrist) > dist(pinkyPip, wrist) * 1.25);

    // Finger curl checks (tip is lower than or close to MCP/PIP)
    const isMiddleCurled = (middleTip.y > middlePip.y) || (dist(middleTip, middleMcp) < dist(middlePip, middleMcp) * 1.15);
    const isRingCurled = (ringTip.y > ringPip.y) || (dist(ringTip, ringMcp) < dist(ringPip, ringMcp) * 1.15);
    const isPinkyCurled = (pinkyTip.y > pinkyPip.y) || (dist(pinkyTip, pinkyMcp) < dist(pinkyPip, pinkyMcp) * 1.15);

    // Thumb extended away from palm
    const thumbExtension = dist(thumbTip, wrist) / Math.max(1e-4, dist(thumbPip, wrist));
    const isThumbExtended = thumbExtension > 1.20 && (dist(thumbTip, indexMcp) > 0.10);

    // 1. Check INDEX_FINGER_RAISED
    // Index extended, while middle, ring, and pinky are folded
    if (isIndexExtended && isMiddleCurled && isRingCurled && isPinkyCurled) {
      return 'INDEX_FINGER_RAISED';
    }

    // 2. Check OPEN_PALM
    // All 4 fingers extended + thumb extended and fingers spread
    if (isIndexExtended && isMiddleExtended && isRingExtended && isPinkyExtended && isThumbExtended) {
      // Finger spread validation
      const spreadIndexMiddle = Math.abs(indexTip.x - middleTip.x);
      const spreadMiddleRing = Math.abs(middleTip.x - ringTip.x);
      const spreadRingPinky = Math.abs(ringTip.x - pinkyTip.x);

      if (spreadIndexMiddle > 0.02 && spreadMiddleRing > 0.02 && spreadRingPinky > 0.02) {
        return 'OPEN_PALM';
      }
    }

    return null;
  }

  /**
   * Hand gesture lifecycle with stability duration check (hysteresis) and debounce.
   */
  _processHandLifecycle(detectedPose, now) {
    if (!detectedPose) {
      this.activeCandidatePose = null;
      this.candidatePoseStartTime = 0;
      return;
    }

    if (this.activeCandidatePose === detectedPose) {
      const holdDuration = now - this.candidatePoseStartTime;
      const sinceLastEmit = now - this.lastHandEmitTime;

      // Must be held continuously for >= requiredPoseHoldMs (320ms) and debounced
      if (holdDuration >= this.requiredPoseHoldMs && sinceLastEmit >= this.handEmitDebounceMs) {
        this._emitGesture(detectedPose, 0.96, {
          holdDurationMs: Math.round(holdDuration)
        });
        this.lastHandEmitTime = now;
      }
    } else {
      // New candidate pose started
      this.activeCandidatePose = detectedPose;
      this.candidatePoseStartTime = now;
    }
  }

  /**
   * Dispatches real-time frame telemetry to subscribers.
   */
  _emitTelemetry(data) {
    this.telemetryCallbacks.forEach(cb => {
      try {
        cb(data);
      } catch (e) {
        // ignore
      }
    });
  }

  /**
   * Overlay Canvas Renderer for Eye Contours.
   */
  _drawEyeLandmarks(landmarks, width, height, isBlinking) {
    if (!this.canvasCtx) return;
    const ctx = this.canvasCtx;

    const leftEyeIdxs = [33, 160, 158, 133, 153, 144, 33];
    const rightEyeIdxs = [362, 385, 387, 263, 373, 380, 362];

    ctx.save();
    ctx.lineWidth = isBlinking ? 2.5 : 1.5;
    ctx.strokeStyle = isBlinking ? '#f43f5e' : '#38bdf8';
    ctx.fillStyle = isBlinking ? 'rgba(244, 63, 94, 0.3)' : 'rgba(56, 189, 248, 0.15)';

    const drawPath = (idxs) => {
      ctx.beginPath();
      idxs.forEach((idx, i) => {
        const p = landmarks[idx];
        const x = p.x * width;
        const y = p.y * height;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.stroke();
      ctx.fill();
    };

    drawPath(leftEyeIdxs);
    drawPath(rightEyeIdxs);
    ctx.restore();
  }

  /**
   * Overlay Canvas Renderer for Hand Skeleton.
   */
  _drawHandSkeleton(landmarks, width, height) {
    if (!this.canvasCtx) return;
    const ctx = this.canvasCtx;

    const connections = [
      [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
      [0, 5], [5, 6], [6, 7], [7, 8],       // Index
      [5, 9], [9, 10], [10, 11], [11, 12],  // Middle
      [9, 13], [13, 14], [14, 15], [15, 16], // Ring
      [13, 17], [17, 18], [18, 19], [19, 20], // Pinky
      [0, 17]                               // Palm base
    ];

    ctx.save();
    ctx.strokeStyle = '#c084fc';
    ctx.lineWidth = 2;

    connections.forEach(([i, j]) => {
      const p1 = landmarks[i];
      const p2 = landmarks[j];
      ctx.beginPath();
      ctx.moveTo(p1.x * width, p1.y * height);
      ctx.lineTo(p2.x * width, p2.y * height);
      ctx.stroke();
    });

    // Draw landmark points
    ctx.fillStyle = '#38bdf8';
    landmarks.forEach((p, idx) => {
      ctx.beginPath();
      const radius = (idx === 4 || idx === 8 || idx === 12 || idx === 16 || idx === 20) ? 4.5 : 2.5;
      ctx.arc(p.x * width, p.y * height, radius, 0, 2 * Math.PI);
      ctx.fill();
    });

    ctx.restore();
  }

  /**
   * Manual simulator for testing gesture event propagation, UI rendering,
   * and automated verification without requiring physical camera hardware.
   */
  simulateGesture(gestureName) {
    const valid = ['DOUBLE_BLINK', 'TRIPLE_BLINK', 'INDEX_FINGER_RAISED', 'OPEN_PALM'];
    if (!valid.includes(gestureName)) {
      console.warn(`[VisualGestureCapture] Invalid simulated gesture '${gestureName}'.`);
      return;
    }

    this._emitGesture(gestureName, 0.99, {
      simulated: true,
      mode: 'MANUAL_TEST_TRIGGER'
    });
  }
}

// Helper rounding utility
function roundTo(val, dec = 2) {
  if (val === null || val === undefined || isNaN(val)) return 0;
  const p = Math.pow(10, dec);
  return Math.round(val * p) / p;
}

// Export class globally (browser) & module export (Node tests)
if (typeof window !== 'undefined') {
  window.VisualGestureCapture = VisualGestureCapture;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { VisualGestureCapture };
}
