/**
 * Real-Implementation Client & Regression Test Suite for Face Verification Studio (F-3.1 + F-3.2)
 * Imports and executes the actual `frontend/js/face_verification_studio.js` module
 * and verifies HTML/JS compatibility against `frontend/index.html`.
 */

const assert = require('assert');
const fs = require('fs');
const path = require('path');

// ============================================================================
// Lightweight DOM / Browser Environment Harness for Node.js
// ============================================================================

function createMockElement(id = '', tag = 'div') {
  const classes = new Set();
  const listeners = {};
  const attrs = {};
  return {
    id,
    tagName: tag.toUpperCase(),
    style: {},
    dataset: {},
    setAttribute: (k, v) => { attrs[k] = String(v); },
    getAttribute: (k) => (k in attrs ? attrs[k] : null),
    value: '',
    checked: false,
    disabled: false,
    innerText: '',
    textContent: '',
    innerHTML: '',
    srcObject: null,
    videoWidth: 640,
    videoHeight: 480,
    readyState: 4,
    width: 640,
    height: 480,
    play: async () => {},
    classList: {
      add: (...c) => c.forEach(x => classes.add(x)),
      remove: (...c) => c.forEach(x => classes.delete(x)),
      toggle: (c, force) => {
        if (force === undefined) {
          classes.has(c) ? classes.delete(c) : classes.add(c);
        } else if (force) {
          classes.add(c);
        } else {
          classes.delete(c);
        }
      },
      contains: (c) => classes.has(c)
    },
    querySelector: () => createMockElement(),
    appendChild: () => {},
    addEventListener: (ev, fn) => {
      listeners[ev] = listeners[ev] || [];
      listeners[ev].push(fn);
    },
    _listeners: listeners,
    getContext: () => ({
      clearRect: () => {},
      save: () => {},
      restore: () => {},
      beginPath: () => {},
      arc: () => {},
      stroke: () => {},
      fill: () => {},
      fillRect: () => {},
      fillText: () => {},
      moveTo: () => {},
      lineTo: () => {},
      arcTo: () => {},
      setLineDash: () => {},
      setTransform: () => {},
      translate: () => {},
      scale: () => {},
      drawImage: () => {},
      getImageData: (x = 0, y = 0, w = 160, h = 160) => {
        const data = new Uint8ClampedArray(w * h * 4);
        for (let i = 0; i < data.length; i += 4) {
          const val = (i % 8 === 0) ? 90 : 150;
          data[i] = val;
          data[i + 1] = val;
          data[i + 2] = val;
          data[i + 3] = 255;
        }
        return { data };
      }
    }),
    toDataURL: () => 'data:image/jpeg;base64,MOCKJPEGDATA'
  };
}

function setupMockEnv() {
  const elements = {};
  const ids = [
    'face-active-user-select',
    'face-verify-video',
    'face-verify-overlay',
    'face-verify-canvas',
    'face-verify-camera-badge',
    'btn-face-verify-start',
    'btn-face-verify-stop',
    'btn-face-verify-reset',
    'btn-face-verify-identity',
    'face-verify-hud-text',
    'face-verify-pose-metric',
    'face-verify-instruction-text',
    'face-verify-step-badge',
    'face-verify-hold-progress',
    'face-verify-direction-indicator',
    'face-direction-icon',
    'face-direction-text',
    'face-verify-verdict-title',
    'face-verify-verdict-desc',
    'face-verify-verdict-icon',
    'face-verify-verdict-card',
    'face-verify-metrics-grid',
    'face-verify-metric-score',
    'face-verify-metric-thresh',
    'face-verify-metric-latency',
    'face-step-1', 'face-step-2', 'face-step-3', 'face-step-4', 'face-step-5',
    'face-line-1', 'face-line-2', 'face-line-3', 'face-line-4',
    'face-enroll-video', 'face-enroll-canvas', 'face-enroll-overlay', 'face-enroll-scanner',
    'face-enroll-camera-badge', 'face-enroll-progress-pill', 'face-enroll-positioning-hint',
    'face-enroll-angle-stepper', 'face-enroll-angle-step-1', 'face-enroll-angle-step-2', 'face-enroll-angle-step-3',
    'face-enroll-angle-line-1', 'face-enroll-angle-line-2',
    'face-enroll-hud-text', 'face-enroll-hud-light', 'face-enroll-hud-center',
    'btn-face-enroll-start-cam',
    'btn-face-enroll-stop-cam', 'btn-face-enroll-capture',
    'face-enroll-samples-count', 'face-enroll-step-label',
    'btn-face-enroll-submit', 'face-enroll-consent-check',
    'face-enroll-result-banner',
    'face-sample-slot-1', 'face-sample-slot-2', 'face-sample-slot-3',
    'face-sample-preview-1', 'face-sample-preview-2', 'face-sample-preview-3',
    'face-sample-status-1', 'face-sample-status-2', 'face-sample-status-3',
    'face-template-details-container',
    'face-shadow-logs-tbody', 'btn-face-logs-prev', 'btn-face-logs-next', 'face-logs-page-info'
  ];
  ids.forEach(id => {
    elements[id] = createMockElement(id);
  });
  elements['face-active-user-select'].value = 'alice_admin';
  elements['btn-face-verify-identity'].style.display = 'none';

  const docListeners = {};
  const winListeners = {};
  let nextRafId = 1;
  const activeRafs = new Set();

  global.API_BASE = '';
  global.alert = () => {};
  global.confirm = () => true;
  global.document = {
    hidden: false,
    getElementById: (id) => elements[id] || null,
    querySelectorAll: () => [],
    createElement: (tag) => createMockElement('', tag),
    addEventListener: (ev, fn) => {
      docListeners[ev] = docListeners[ev] || [];
      docListeners[ev].push(fn);
    },
    _listeners: docListeners
  };
  global.window = {
    addEventListener: (ev, fn) => {
      winListeners[ev] = winListeners[ev] || [];
      winListeners[ev].push(fn);
    },
    _listeners: winListeners
  };
  global.requestAnimationFrame = () => {
    const id = nextRafId++;
    activeRafs.add(id);
    return id;
  };
  global.cancelAnimationFrame = (id) => {
    activeRafs.delete(id);
  };
  Object.defineProperty(global, 'navigator', {
    value: {
      mediaDevices: {
        getUserMedia: async () => ({
          getTracks: () => [{ stopped: false, stop() { this.stopped = true; } }]
        })
      }
    },
    configurable: true,
    writable: true
  });

  return { elements, activeRafs, docListeners };
}

const { FaceVerificationStudio, escapeHtml } = require('../frontend/js/face_verification_studio.js');

// ============================================================================
// Tests
// ============================================================================

function testHtmlJsCompatibility() {
  const htmlPath = path.join(__dirname, '..', 'frontend', 'index.html');
  const html = fs.readFileSync(htmlPath, 'utf8');

  // Verify cache-busting query string on script tag
  assert(
    /src="\/static\/js\/face_verification_studio\.js\?v=/.test(html),
    'index.html must include cache-busting query param on face_verification_studio.js'
  );

  // Extract all window.faceStudio.<method>(...) calls in index.html
  const methodMatches = [...html.matchAll(/window\.faceStudio\.([a-zA-Z0-9_]+)\s*\(/g)];
  assert(methodMatches.length > 0, 'Expected window.faceStudio method bindings in index.html');

  const studio = new FaceVerificationStudio();
  for (const m of methodMatches) {
    const methodName = m[1];
    assert.strictEqual(
      typeof studio[methodName],
      'function',
      `index.html references window.faceStudio.${methodName}(), which must exist on FaceVerificationStudio`
    );
  }

  // Verify key F-3.2 IDs exist in index.html
  const requiredIds = [
    'btn-face-verify-start',
    'btn-face-verify-identity',
    'btn-face-verify-reset',
    'btn-face-verify-stop',
    'face-verify-overlay',
    'face-verify-step-badge',
    'face-verify-pose-metric',
    'face-verify-instruction-text',
    'face-verify-hold-progress'
  ];
  for (const id of requiredIds) {
    assert(html.includes(`id="${id}"`), `index.html missing required element id="${id}"`);
  }

  console.log('✓ testHtmlJsCompatibility passed');
}

function testEscapeHtmlReal() {
  assert.strictEqual(escapeHtml('<script>alert("xss")</script>'), '&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;');
  assert.strictEqual(escapeHtml('<img src=x onerror=alert(1)>'), '&lt;img src=x onerror=alert(1)&gt;');
  assert.strictEqual(escapeHtml(null), '');
  console.log('✓ testEscapeHtmlReal passed');
}

async function testCameraInitFailureAndMediaPipeFailure() {
  const { elements } = setupMockEnv();
  const studio = new FaceVerificationStudio();

  // 1. MediaPipe initialization failure must be visible and NOT start tracking
  studio.tracker.init = async () => {
    studio.tracker.loadError = new Error('WASM load failed');
    return false;
  };
  await studio.startVerifyCamera();
  assert.strictEqual(studio.isRunning, false);
  assert.strictEqual(elements['face-verify-camera-badge'].innerText, 'TRACKER ERROR');
  assert(elements['face-verify-instruction-text'].textContent.includes('WASM load failed'));
  assert.strictEqual(elements['btn-face-verify-start'].disabled, false);

  // 2. Camera getUserMedia failure must display useful error and allow retry
  studio.tracker.init = async () => {
    studio.tracker.isReady = true;
    return true;
  };
  global.navigator.mediaDevices.getUserMedia = async () => {
    throw new Error('Permission denied by user');
  };
  await studio.startVerifyCamera();
  assert.strictEqual(studio.isRunning, false);
  assert(elements['face-verify-instruction-text'].textContent.includes('Permission denied by user'));
  assert.strictEqual(elements['btn-face-verify-start'].disabled, false);

  console.log('✓ testCameraInitFailureAndMediaPipeFailure passed');
}

async function testDetectionLoopLifecycleAndCleanup() {
  const { elements, activeRafs, docListeners } = setupMockEnv();
  const tracks = [{ stopped: false, stop() { this.stopped = true; } }];
  global.navigator.mediaDevices.getUserMedia = async () => ({ getTracks: () => tracks });

  const studio = new FaceVerificationStudio();
  studio.init();
  studio.tracker.init = async () => {
    studio.tracker.isReady = true;
    return true;
  };

  await studio.startVerifyCamera();
  assert.strictEqual(studio.isRunning, true);
  assert.strictEqual(studio.isGuidedActive, true);
  assert.strictEqual(elements['face-verify-camera-badge'].innerText, 'TRACKER ACTIVE');
  assert.strictEqual(elements['btn-face-verify-identity'].style.display, 'none');
  assert.strictEqual(activeRafs.size, 1);

  // Visibility change when hidden stops camera and cancels animation frame
  global.document.hidden = true;
  docListeners['visibilitychange'].forEach(fn => fn());
  assert.strictEqual(studio.isRunning, false);
  assert.strictEqual(studio.isGuidedActive, false);
  assert.strictEqual(tracks[0].stopped, true);
  assert.strictEqual(activeRafs.size, 0);
  assert.strictEqual(elements['btn-face-verify-identity'].style.display, 'none');

  console.log('✓ testDetectionLoopLifecycleAndCleanup passed');
}

function buildMockLandmarks({ noseX = 0.5, noseY = 0.5, leftX = 0.35, rightX = 0.65, topY = 0.32, chinY = 0.68 } = {}) {
  const arr = new Array(468).fill(null).map(() => ({ x: 0.5, y: 0.5, z: 0 }));
  arr[1] = { x: noseX, y: noseY, z: 0 };
  arr[234] = { x: leftX, y: 0.5, z: 0 };
  arr[454] = { x: rightX, y: 0.5, z: 0 };
  arr[10] = { x: noseX, y: topY, z: 0 };
  arr[152] = { x: noseX, y: chinY, z: 0 };
  return arr;
}

async function testGuidedSequenceProgressionAndButtonVisibility() {
  const { elements } = setupMockEnv();
  const studio = new FaceVerificationStudio();
  studio.tracker.init = async () => {
    studio.tracker.isReady = true;
    return true;
  };

  await studio.startVerifyCamera();
  assert.strictEqual(studio.guidedStep, 1);
  assert.strictEqual(elements['btn-face-verify-identity'].style.display, 'none');

  const centerLm = buildMockLandmarks({ noseX: 0.50, leftX: 0.35, rightX: 0.65 });
  const leftLm = buildMockLandmarks({ noseX: 0.56, leftX: 0.37, rightX: 0.63 });
  const rightLm = buildMockLandmarks({ noseX: 0.44, leftX: 0.37, rightX: 0.63 });

  const centerPose = studio.analyzeFaceLandmarks(centerLm, 640, 480);
  const leftPose = studio.analyzeFaceLandmarks(leftLm, 640, 480);
  const rightPose = studio.analyzeFaceLandmarks(rightLm, 640, 480);

  assert.strictEqual(centerPose.pose, 'CENTER');
  assert.strictEqual(centerPose.isFrontal, true);
  assert.strictEqual(leftPose.pose, 'LEFT');
  assert.strictEqual(rightPose.pose, 'RIGHT');

  // Step 1: Hold CENTER (600ms)
  studio.updateGuidedSequence(centerPose, 1, 1000);
  assert.strictEqual(studio.guidedStep, 1);
  // Invalid pose (RIGHT) during Step 1 resets hold timer
  studio.updateGuidedSequence(rightPose, 1, 1300);
  assert.strictEqual(studio.stepHoldStartTime, null);
  assert.strictEqual(elements['face-verify-hold-progress'].style.width, '0%');

  // Complete Step 1
  studio.updateGuidedSequence(centerPose, 1, 2000);
  studio.updateGuidedSequence(centerPose, 1, 2650);
  assert.strictEqual(studio.guidedStep, 2);
  assert.strictEqual(elements['btn-face-verify-identity'].style.display, 'none');

  // Step 2: Hold LEFT (450ms) — wrong direction RIGHT resets hold
  studio.updateGuidedSequence(leftPose, 1, 3000);
  studio.updateGuidedSequence(rightPose, 1, 3200);
  assert.strictEqual(studio.stepHoldStartTime, null);
  studio.updateGuidedSequence(leftPose, 1, 3300);
  studio.updateGuidedSequence(leftPose, 1, 3800);
  assert.strictEqual(studio.guidedStep, 3);
  assert.strictEqual(elements['btn-face-verify-identity'].style.display, 'none');

  // Step 3: Hold RIGHT (450ms)
  studio.updateGuidedSequence(rightPose, 1, 4000);
  studio.updateGuidedSequence(rightPose, 1, 4500);
  assert.strictEqual(studio.guidedStep, 4);
  assert.strictEqual(elements['btn-face-verify-identity'].style.display, 'none');

  // Step 4: Hold RETURN CENTER (500ms) -> triggers _onSequenceComplete()
  studio.updateGuidedSequence(centerPose, 1, 5000);
  studio.updateGuidedSequence(centerPose, 1, 5550);
  assert.strictEqual(studio.guidedStep, 5);
  assert(studio.verifiedProbeCrop && studio.verifiedProbeCrop.dataUri);
  assert.strictEqual(elements['btn-face-verify-identity'].style.display, 'inline-flex');
  assert.strictEqual(elements['btn-face-verify-identity'].disabled, false);

  // Test resetGuidedSequence() hides Verify Identity and returns to Step 1
  studio.resetGuidedSequence();
  assert.strictEqual(studio.guidedStep, 1);
  assert.strictEqual(studio.verifiedProbeCrop, null);
  assert.strictEqual(elements['btn-face-verify-identity'].style.display, 'none');

  studio.stopCamera();
  console.log('✓ testGuidedSequenceProgressionAndButtonVisibility passed');
}

function testSelectBestFrontalFrameBrightness() {
  setupMockEnv();
  const studio = new FaceVerificationStudio();

  // Reject too dark (<35) or too bright (>225)
  studio.ephemeralFrames = {
    center1: { dataUri: 'data:image/jpeg;base64,DARK', brightness: 15 },
    center2: { dataUri: 'data:image/jpeg;base64,BRIGHT', brightness: 240 }
  };
  assert.strictEqual(studio._selectBestFrontalFrame(), null);

  // _onSequenceComplete must keep btn-face-verify-identity hidden when no valid frame exists
  studio._onSequenceComplete();
  assert.strictEqual(studio.verifiedProbeCrop, null);
  assert.strictEqual(global.document.getElementById('btn-face-verify-identity').style.display, 'none');

  // Prefer optimal [45, 215]
  studio.ephemeralFrames = {
    center1: { dataUri: 'data:image/jpeg;base64,DIM', brightness: 38 },
    center2: { dataUri: 'data:image/jpeg;base64,OPT', brightness: 120 }
  };
  const selected = studio._selectBestFrontalFrame();
  assert.strictEqual(selected.dataUri, 'data:image/jpeg;base64,OPT');

  console.log('✓ testSelectBestFrontalFrameBrightness passed');
}

async function testVerifyIdentityApiInvocation() {
  const { elements } = setupMockEnv();
  const studio = new FaceVerificationStudio();

  let capturedUrl = null;
  let capturedHeaders = null;
  let capturedBody = null;

  global.fetch = async (url, opts) => {
    capturedUrl = url;
    capturedHeaders = opts.headers;
    capturedBody = JSON.parse(opts.body);
    return {
      ok: true,
      json: async () => ({
        status: 'success',
        username: 'alice_admin',
        result: 'MATCH',
        similarity_score: 0.9123,
        threshold: 0.72,
        execution_time_ms: 42.5,
        explanation: 'Face similarity 0.9123 meets threshold.'
      })
    };
  };

  studio.verifiedProbeCrop = {
    dataUri: 'data:image/jpeg;base64,VALIDCROP',
    brightness: 120,
    width: 160,
    height: 160
  };

  await studio.verifyIdentity();

  assert.strictEqual(capturedUrl, '/api/face/verify');
  assert.strictEqual(capturedHeaders['X-User-Identity'], 'alice_admin');
  assert.strictEqual(capturedBody.image_crop, 'data:image/jpeg;base64,VALIDCROP');
  assert.strictEqual(elements['face-verify-metric-score'].textContent, '0.9123');
  assert.strictEqual(elements['face-verify-metric-latency'].textContent, '42.5 ms');
  assert(elements['face-verify-verdict-title'].innerHTML.includes('ACCESS MATCH'));
  assert.strictEqual(studio.verifiedProbeCrop, null);
  assert.strictEqual(elements['btn-face-verify-identity'].style.display, 'none');

  console.log('✓ testVerifyIdentityApiInvocation passed');
}

async function testEnrollmentScannerAndWorkflow() {
  const html = fs.readFileSync(path.join(__dirname, '..', 'frontend', 'index.html'), 'utf8');
  assert(!html.includes('id="face-enroll-oval"'), 'Static face-enroll-oval must be removed from index.html');
  assert(html.includes('id="face-enroll-scanner"'), 'Modern corner-bracket face-enroll-scanner must exist');
  assert(html.includes('id="face-enroll-progress-pill"'), 'Enrollment progress pill must exist');
  assert(html.includes('id="face-enroll-angle-stepper"'), 'Multi-angle stepper must exist');

  const { elements } = setupMockEnv();
  const studio = new FaceVerificationStudio();
  studio.tracker.init = async () => false;

  await studio.startEnrollCamera();
  assert.strictEqual(studio.isRunning, true);
  assert.strictEqual(elements['face-enroll-camera-badge'].innerText, 'CAMERA ACTIVE');
  assert.strictEqual(elements['face-enroll-scanner'].getAttribute('data-state'), 'scanning');
  assert.strictEqual(elements['btn-face-enroll-capture'].disabled, false);

  const frontPose = studio.analyzeFaceLandmarks(buildMockLandmarks({ noseX: 0.50, leftX: 0.35, rightX: 0.65 }), 640, 480);
  const leftPose = studio.analyzeFaceLandmarks(buildMockLandmarks({ noseX: 0.53, leftX: 0.37, rightX: 0.63 }), 640, 480);
  const rightPose = studio.analyzeFaceLandmarks(buildMockLandmarks({ noseX: 0.47, leftX: 0.37, rightX: 0.63 }), 640, 480);

  // Reject capture when no face detected
  studio.enrollFaceCount = 0;
  studio.currentTrackedFace = null;
  studio.captureCurrentSample();
  assert.strictEqual(studio.enrollSamples.filter(s => s !== null).length, 0);

  // Sample 1: FRONT (must accept front, reject left)
  studio.enrollFaceCount = 1;
  studio.currentTrackedFace = leftPose;
  studio.captureCurrentSample();
  assert.strictEqual(studio.enrollSamples[0], null);

  studio.currentTrackedFace = frontPose;
  studio.captureCurrentSample();
  assert(studio.enrollSamples[0] !== null);
  assert.strictEqual(elements['face-enroll-progress-pill'].textContent, 'Sample 2 of 3');
  assert(elements['face-enroll-positioning-hint'].textContent.includes('LEFT'));

  // Sample 2: LEFT (must NOT silently accept frontal)
  studio.currentTrackedFace = frontPose;
  studio.captureCurrentSample();
  assert.strictEqual(studio.enrollSamples[1], null);

  studio.currentTrackedFace = leftPose;
  studio.captureCurrentSample();
  assert(studio.enrollSamples[1] !== null);
  assert.strictEqual(elements['face-enroll-progress-pill'].textContent, 'Sample 3 of 3');
  assert(elements['face-enroll-positioning-hint'].textContent.includes('RIGHT'));

  // Sample 3: RIGHT (must NOT silently accept frontal or left)
  studio.currentTrackedFace = frontPose;
  studio.captureCurrentSample();
  assert.strictEqual(studio.enrollSamples[2], null);

  studio.currentTrackedFace = rightPose;
  studio.captureCurrentSample();
  assert(studio.enrollSamples[2] !== null);
  assert.strictEqual(elements['face-enroll-progress-pill'].textContent, '3 of 3 Captured');
  assert.strictEqual(elements['btn-face-enroll-capture'].disabled, true);

  // Retake sample 2 (LEFT)
  studio.retakeSample(1);
  assert.strictEqual(studio.enrollSamples[1], null);
  assert.strictEqual(elements['face-enroll-progress-pill'].textContent, 'Sample 2 of 3');
  assert(elements['face-enroll-positioning-hint'].textContent.includes('LEFT'));
  assert.strictEqual(elements['btn-face-enroll-capture'].disabled, false);

  // Stop camera resets scanner & badge
  studio.stopCamera();
  assert.strictEqual(studio.isRunning, false);
  assert.strictEqual(elements['face-enroll-camera-badge'].innerText, 'CAMERA IDLE');
  assert.strictEqual(elements['face-enroll-scanner'].getAttribute('data-state'), 'idle');

  console.log('✓ testEnrollmentScannerAndWorkflow passed');
}

async function runAll() {
  console.log('Running Real-Implementation Face Verification Studio Client Tests...');
  testHtmlJsCompatibility();
  testEscapeHtmlReal();
  await testCameraInitFailureAndMediaPipeFailure();
  await testDetectionLoopLifecycleAndCleanup();
  await testGuidedSequenceProgressionAndButtonVisibility();
  testSelectBestFrontalFrameBrightness();
  await testVerifyIdentityApiInvocation();
  await testEnrollmentScannerAndWorkflow();
  console.log('\nAll 8 real-implementation Face Verification Studio tests passed!\n');
}

runAll().catch(err => {
  console.error(err);
  process.exit(1);
});
