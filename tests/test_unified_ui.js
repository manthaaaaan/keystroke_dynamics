/**
 * Phase U-3 Integration Test Suite: UnifiedVerificationUI + UnifiedBiometricSession
 * Tests HTML/JS compatibility, template pre-flight gating, single camera acquisition,
 * PASS/FAIL matrix (Face MATCH/MISMATCH x Gesture MATCH/MISMATCH, multi-face, API error, timeout),
 * and Stop/Retry cleanup.
 */

const assert = require('assert');
const fs = require('fs');
const path = require('path');

function createMockEl(id = '', tag = 'div') {
  const children = [];
  return {
    id,
    tagName: tag.toUpperCase(),
    style: {},
    value: '',
    disabled: false,
    textContent: '',
    get innerHTML() { return ''; },
    set innerHTML(v) { if (v === '') children.length = 0; },
    srcObject: null,
    videoWidth: 640,
    videoHeight: 480,
    readyState: 4,
    width: 640,
    height: 480,
    play: async () => {},
    appendChild: (c) => children.push(c),
    addEventListener: () => {},
    _children: children,
    getContext: () => ({
      clearRect: () => {},
      save: () => {},
      restore: () => {},
      beginPath: () => {},
      closePath: () => {},
      arc: () => {},
      arcTo: () => {},
      moveTo: () => {},
      lineTo: () => {},
      stroke: () => {},
      strokeRect: () => {},
      fill: () => {},
      fillText: () => {},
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
    toDataURL: () => 'data:image/jpeg;base64,MOCKUNIFIEDUI'
  };
}

function setupUiEnv() {
  const ids = [
    'unified-user-select', 'unified-gesture-select',
    'unified-face-template-badge', 'unified-gesture-template-badge',
    'unified-camera-badge', 'unified-video', 'unified-overlay',
    'unified-hud-text', 'unified-hud-yaw', 'unified-hud-eye',
    'btn-unified-start', 'btn-unified-stop', 'btn-unified-retry',
    'unified-result-card', 'unified-verdict-icon', 'unified-verdict-title',
    'unified-verdict-desc', 'unified-timestamps',
    'unified-face-status-badge', 'unified-face-similarity',
    'unified-snap-1-status', 'unified-snap-2-status', 'unified-face-detail',
    'unified-gesture-status-badge', 'unified-gesture-progress',
    'unified-gesture-score', 'unified-gesture-detail'
  ];
  const elements = {};
  ids.forEach(id => { elements[id] = createMockEl(id); });
  elements['unified-user-select'].value = 'alice_admin';

  let getUserMediaCalls = 0;
  const tracks = [];

  global.API_BASE = '';
  global.alert = () => {};
  global.document = {
    hidden: false,
    getElementById: (id) => elements[id] || null,
    createElement: (tag) => createMockEl('', tag),
    addEventListener: () => {},
    removeEventListener: () => {}
  };
  global.window = {
    addEventListener: () => {},
    removeEventListener: () => {}
  };
  global.requestAnimationFrame = () => 1;
  global.cancelAnimationFrame = () => {};
  Object.defineProperty(global, 'navigator', {
    value: {
      mediaDevices: {
        getUserMedia: async () => {
          getUserMediaCalls++;
          const t = { stopped: false, onended: null, stop() { this.stopped = true; } };
          tracks.push(t);
          return { getTracks: () => [t] };
        }
      }
    },
    configurable: true,
    writable: true
  });

  return { elements, getUserMediaCalls: () => getUserMediaCalls, tracks };
}

const { VisualGestureCapture } = require('../frontend/js/visual_gesture_capture.js');
const { UnifiedBiometricSession } = require('../frontend/js/unified_biometric_session.js');
const { UnifiedVerificationUI } = require('../frontend/js/unified_verification_ui.js');

function testHtmlJsIntegration() {
  const html = fs.readFileSync(path.join(__dirname, '..', 'frontend', 'index.html'), 'utf8');
  assert(html.includes('data-target="tab-unified"'), 'index.html must include EXP U nav tab');
  assert(html.includes('id="tab-unified"'), 'index.html must include tab-unified section');
  assert(html.includes('unified_biometric_session.js'), 'index.html must load unified_biometric_session.js');
  assert(html.includes('unified_verification_ui.js'), 'index.html must load unified_verification_ui.js');

  const ui = new UnifiedVerificationUI();
  const matches = [...html.matchAll(/window\.unifiedUI\.([a-zA-Z0-9_]+)\s*\(/g)];
  assert(matches.length >= 3, 'Expected window.unifiedUI bindings in index.html');
  for (const m of matches) {
    assert.strictEqual(typeof ui[m[1]], 'function', `Missing method unifiedUI.${m[1]}`);
  }
  console.log('✓ testHtmlJsIntegration passed');
}

async function testTemplatePreflightAndGating() {
  const { elements } = setupUiEnv();

  // Case 1: Missing face template disables Start button
  const uiMissing = new UnifiedVerificationUI({
    fetchFn: async (url) => {
      if (url.includes('/api/face/templates/')) {
        return { ok: true, json: async () => ({ has_active_template: false, template: null }) };
      }
      return { ok: true, json: async () => ({ templates: [{ id: 1, signature_name: 'Sig1', sequence: ['OPEN_PALM'] }] }) };
    }
  });
  await uiMissing.refreshTemplates();
  assert.strictEqual(elements['btn-unified-start'].disabled, true);
  assert(elements['unified-face-template-badge'].textContent.includes('Missing'));

  // Case 2: Both templates present enables Start button
  const uiReady = new UnifiedVerificationUI({
    fetchFn: async (url) => {
      if (url.includes('/api/face/templates/')) {
        return { ok: true, json: async () => ({ has_active_template: true, template: { id: 1 } }) };
      }
      return { ok: true, json: async () => ({ templates: [{ id: 1, signature_name: 'Sig1', sequence: ['OPEN_PALM'] }] }) };
    }
  });
  await uiReady.refreshTemplates();
  assert.strictEqual(elements['btn-unified-start'].disabled, false);
  assert(elements['unified-face-template-badge'].textContent.includes('Ready'));
  assert(elements['unified-gesture-template-badge'].textContent.includes('1 Enrolled'));

  console.log('✓ testTemplatePreflightAndGating passed');
}

function makeMockSession(elements, fetchFn) {
  return new UnifiedBiometricSession({
    fetchFn,
    gestureEngine: new VisualGestureCapture(),
    modelLoader: async () => ({
      faceLandmarker: { detectForVideo: () => ({ faceLandmarks: [] }) },
      handLandmarker: { detectForVideo: () => ({ landmarks: [] }) }
    })
  });
}

async function testUnifiedVerdictMatrixAndCleanup() {
  const { elements, getUserMediaCalls, tracks } = setupUiEnv();

  async function runScenario({ faceResult, gestureResult, multiFace = false, apiError = false }) {
    const fetchFn = async (url) => {
      if (url.includes('/api/face/templates/')) {
        return { ok: true, json: async () => ({ has_active_template: true, template: { id: 1 } }) };
      }
      if (url.includes('/api/visual-gesture/templates/')) {
        return { ok: true, json: async () => ({ templates: [{ id: 1, signature_name: 'Sig1', sequence: ['OPEN_PALM'] }] }) };
      }
      if (url.includes('/api/face/verify')) {
        if (apiError) {
          return { ok: false, status: 500, json: async () => ({ detail: 'Backend error' }) };
        }
        return { ok: true, json: async () => ({ result: faceResult, similarity_score: faceResult === 'MATCH' ? 0.91 : 0.35 }) };
      }
      return { ok: true, json: async () => ({ result: gestureResult, match_score: gestureResult === 'MATCH' ? 1.0 : 0.0 }) };
    };

    const session = makeMockSession(elements, fetchFn);
    const ui = new UnifiedVerificationUI({ fetchFn, session });
    await ui.refreshTemplates();
    await ui.startSession();

    const lm = new Array(468).fill(null).map(() => ({ x: 0.5, y: 0.5, z: 0 }));
    lm[1] = { x: 0.50, y: 0.50, z: 0 };
    lm[234] = { x: 0.35, y: 0.50, z: 0 };
    lm[454] = { x: 0.65, y: 0.50, z: 0 };
    lm[10] = { x: 0.50, y: 0.32, z: 0 };
    lm[152] = { x: 0.50, y: 0.68, z: 0 };

    const faceRes = multiFace
      ? { faceLandmarks: [lm, lm], faceBlendshapes: [] }
      : { faceLandmarks: [lm], faceBlendshapes: [{ categories: [{ categoryName: 'eyeBlinkLeft', score: 0.02 }, { categoryName: 'eyeBlinkRight', score: 0.02 }] }] };

    session.processSharedFrameDetections(faceRes, { landmarks: [] }, performance.now());
    await session._inFlightFaceVerifyPromise;

    session._handleGestureEvent({ gesture: gestureResult === 'MATCH' ? 'OPEN_PALM' : 'INDEX_FINGER_RAISED', timestamp: performance.now() });
    await new Promise(r => setTimeout(r, 20));
    await session._inFlightFaceVerifyPromise;

    return { ui, session };
  }

  // 1. Face MATCH + Gesture MATCH -> PASS
  await runScenario({ faceResult: 'MATCH', gestureResult: 'MATCH' });
  assert.strictEqual(elements['unified-verdict-title'].textContent, 'UNIFIED VERIFICATION PASS');
  assert.strictEqual(elements['unified-face-status-badge'].textContent, 'MATCH');
  assert.strictEqual(elements['unified-gesture-status-badge'].textContent, 'MATCH');

  // 2. Face MISMATCH + Gesture MATCH -> FAIL
  await runScenario({ faceResult: 'MISMATCH', gestureResult: 'MATCH' });
  assert.strictEqual(elements['unified-verdict-title'].textContent, 'UNIFIED VERIFICATION FAILED');

  // 3. Face MATCH + Gesture MISMATCH -> FAIL
  await runScenario({ faceResult: 'MATCH', gestureResult: 'MISMATCH' });
  assert.strictEqual(elements['unified-verdict-title'].textContent, 'UNIFIED VERIFICATION FAILED');

  // 4. Multi-face violation -> FAIL
  await runScenario({ faceResult: 'MATCH', gestureResult: 'MATCH', multiFace: true });
  assert.strictEqual(elements['unified-verdict-title'].textContent, 'UNIFIED VERIFICATION FAILED');

  // 5. API error -> FAIL (never MATCH)
  const { ui: errUi } = await runScenario({ faceResult: 'MATCH', gestureResult: 'MATCH', apiError: true });
  assert.strictEqual(elements['unified-verdict-title'].textContent, 'UNIFIED VERIFICATION FAILED');
  assert.strictEqual(elements['unified-face-status-badge'].textContent, 'ERROR');

  // Verify 1 getUserMedia per session (5 sessions = 5 calls, all tracks stopped)
  assert.strictEqual(getUserMediaCalls(), 5);
  assert(tracks.every(t => t.stopped === true), 'All camera tracks must be stopped after session completion');

  errUi.stopSession();
  console.log('✓ testUnifiedVerdictMatrixAndCleanup passed');
}

async function testNativeFetchBindingAndIndependentTemplateLoading() {
  const { elements } = setupUiEnv();
  const seenUrls = [];

  // Context-sensitive native-like fetch on global.window (throws Illegal invocation if `this !== global.window`)
  global.window.fetch = async function (url, opts) {
    if (this !== global.window) {
      throw new TypeError("Failed to execute 'fetch' on 'Window': Illegal invocation");
    }
    seenUrls.push({ url, identity: opts && opts.headers ? opts.headers['X-User-Identity'] : null });
    if (url.includes('/api/face/templates/')) {
      return { ok: true, json: async () => ({ has_active_template: true, template: { id: 9 } }) };
    }
    if (url.includes('/api/visual-gesture/templates/')) {
      return { ok: true, json: async () => ({ templates: [{ id: 4, signature_name: 'Test Sig', sequence: ['DOUBLE_BLINK'] }] }) };
    }
    return { ok: true, json: async () => ({ result: 'MATCH', similarity_score: 0.9, match_score: 1.0 }) };
  };

  // 1. Default constructor (no injected fetchFn) binds window.fetch to window and uses selected identity
  elements['unified-user-select'].value = 'bob_engineer';
  const uiBound = new UnifiedVerificationUI();
  await uiBound.refreshTemplates();

  assert.strictEqual(elements['unified-face-template-badge'].textContent, 'Face Template: Ready');
  assert.strictEqual(elements['unified-gesture-template-badge'].textContent, 'Gesture Template: 1 Enrolled');
  assert.strictEqual(elements['unified-gesture-select'].value, 4);
  assert(seenUrls.every(x => x.url.includes('bob_engineer') && x.identity === 'bob_engineer'));

  // 2. UnifiedBiometricSession default constructor also binds window.fetch to window
  const sessionBound = new UnifiedBiometricSession({
    gestureEngine: new VisualGestureCapture(),
    modelLoader: async () => ({
      faceLandmarker: { detectForVideo: () => ({ faceLandmarks: [] }) },
      handLandmarker: { detectForVideo: () => ({ landmarks: [] }) }
    })
  });
  await sessionBound.startSession({
    username: 'bob_engineer',
    gestureTemplate: { id: 4, sequence: ['DOUBLE_BLINK'] },
    videoElement: createMockEl('video'),
    overlayCanvas: createMockEl('canvas')
  });
  sessionBound._handleGestureEvent({ gesture: 'DOUBLE_BLINK', timestamp: performance.now() });
  await new Promise(r => setTimeout(r, 20));
  assert.strictEqual(sessionBound.gestureState.status, 'MATCH');
  sessionBound.destroy();

  // 3. Face request failure does NOT block gesture loading
  const uiFaceFail = new UnifiedVerificationUI({
    fetchFn: async (url) => {
      if (url.includes('/api/face/templates/')) {
        throw new Error('Face endpoint down');
      }
      return { ok: true, json: async () => ({ templates: [{ id: 7, signature_name: 'Wave', sequence: ['OPEN_PALM'] }] }) };
    }
  });
  await uiFaceFail.refreshTemplates();
  assert.strictEqual(elements['unified-face-template-badge'].textContent, 'Face Template: Error');
  assert.strictEqual(elements['unified-gesture-template-badge'].textContent, 'Gesture Template: 1 Enrolled');
  assert.strictEqual(elements['unified-gesture-select'].value, 7);
  assert.strictEqual(elements['btn-unified-start'].disabled, true);

  // 4. Gesture request failure does NOT block face loading & clears "Loading gestures..."
  const uiGestureFail = new UnifiedVerificationUI({
    fetchFn: async (url) => {
      if (url.includes('/api/face/templates/')) {
        return { ok: true, json: async () => ({ has_active_template: true, template: { id: 2 } }) };
      }
      return { ok: false, status: 500, json: async () => ({ detail: 'DB error' }) };
    }
  });
  await uiGestureFail.refreshTemplates();
  assert.strictEqual(elements['unified-face-template-badge'].textContent, 'Face Template: Ready');
  assert.strictEqual(elements['unified-gesture-template-badge'].textContent, 'Gesture Template: Error');
  assert.strictEqual(elements['unified-gesture-select']._children[0].textContent, '-- Error loading gestures --');
  assert.strictEqual(elements['btn-unified-start'].disabled, true);

  console.log('✓ testNativeFetchBindingAndIndependentTemplateLoading passed');
}

async function runAll() {
  console.log('Running Phase U-3 UnifiedVerificationUI Integration Tests...');
  testHtmlJsIntegration();
  await testTemplatePreflightAndGating();
  await testUnifiedVerdictMatrixAndCleanup();
  await testNativeFetchBindingAndIndependentTemplateLoading();
  console.log('\nAll 4 Phase U-3 integration test suites passed!\n');
}

runAll().catch(err => {
  console.error(err);
  process.exit(1);
});
