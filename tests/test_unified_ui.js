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
  const el = {
    id,
    tagName: tag.toUpperCase(),
    style: {},
    value: '',
    disabled: false,
    textContent: '',
    parentElement: null,
    _classes: new Set(),
    classList: {
      add: (c) => el._classes.add(c),
      remove: (c) => el._classes.delete(c),
      contains: (c) => el._classes.has(c)
    },
    getAttribute: (attr) => (el._attrs && el._attrs[attr]) || null,
    _attrs: {},
    get innerHTML() { return ''; },
    set innerHTML(v) { if (v === '') children.length = 0; },
    srcObject: null,
    videoWidth: 640,
    videoHeight: 480,
    readyState: 4,
    width: 640,
    height: 480,
    play: async () => {},
    appendChild: (c) => {
      if (c.parentElement && c.parentElement._children) {
        const idx = c.parentElement._children.indexOf(c);
        if (idx >= 0) c.parentElement._children.splice(idx, 1);
      }
      c.parentElement = el;
      children.push(c);
      return c;
    },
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
  return el;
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
    querySelectorAll: () => [],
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
  const appJs = fs.readFileSync(path.join(__dirname, '..', 'frontend', 'js', 'app.js'), 'utf8');
  assert(html.includes('data-target="tab-unified"'), 'index.html must include EXP U nav tab');
  assert(html.includes('id="tab-unified"'), 'index.html must include tab-unified section');
  assert(!html.includes('tab-monitor'), 'index.html must not include removed Phase 5 tab-monitor');
  assert(!html.includes('Wi-Vi') && !html.includes('PHASE 5'), 'index.html must not include Phase 5 Wi-Vi references');
  assert(!appJs.includes('Pending (') && !appJs.includes('PENDING ('), 'app.js must not display Pending (0/3) indicators');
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

async function testUnifiedSubtabsAndFaceModuleReparenting() {
  const html = fs.readFileSync(path.join(__dirname, '..', 'frontend', 'index.html'), 'utf8');

  // 1. Verify zero duplicate DOM IDs across frontend/index.html
  const idMatches = [...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
  const seenIds = new Set();
  const duplicates = [];
  for (const id of idMatches) {
    if (seenIds.has(id)) duplicates.push(id);
    seenIds.add(id);
  }
  assert.strictEqual(duplicates.length, 0, `Duplicate DOM IDs found in index.html: ${duplicates.join(', ')}`);

  // 2. Verify required Phase U-3.4 subtabs and mount points exist
  const requiredIds = [
    'unified-subtab-enroll', 'unified-subtab-templates', 'unified-subtab-verify',
    'face-enroll-standalone-mount', 'face-template-standalone-mount', 'face-logs-standalone-mount',
    'unified-face-enroll-mount', 'unified-face-template-mount', 'unified-face-logs-mount',
    'face-enroll-module-root', 'face-template-module-root', 'face-logs-module-root'
  ];
  for (const id of requiredIds) {
    assert(html.includes(`id="${id}"`), `index.html missing Phase U-3.4 id="${id}"`);
  }

  // 3. Setup DOM environment with standalone & unified mounts and FaceVerificationStudio
  const { elements } = setupUiEnv();
  const extraIds = [
    ...requiredIds,
    'tab-unified', 'tab-face', 'face-active-user-select'
  ];
  extraIds.forEach(id => { elements[id] = createMockEl(id); });
  elements['face-active-user-select'].value = 'alice_admin';
  elements['unified-user-select'].value = 'carol_sec';

  // Initial standalone parentage
  elements['face-enroll-standalone-mount'].appendChild(elements['face-enroll-module-root']);
  elements['face-template-standalone-mount'].appendChild(elements['face-template-module-root']);
  elements['face-logs-standalone-mount'].appendChild(elements['face-logs-module-root']);

  const subnavButtons = ['unified-subtab-enroll', 'unified-subtab-templates', 'unified-subtab-verify'].map(subId => {
    const btn = createMockEl('', 'button');
    btn._attrs['data-unified-subtab'] = subId;
    if (subId === 'unified-subtab-verify') btn.classList.add('active');
    return btn;
  });
  const subtabPanels = [
    elements['unified-subtab-enroll'],
    elements['unified-subtab-templates'],
    elements['unified-subtab-verify']
  ];
  elements['unified-subtab-verify'].classList.add('active');

  global.document.querySelectorAll = (selector) => {
    if (selector === '.unified-subnav-btn') return subnavButtons;
    if (selector === '.unified-subtab-panel') return subtabPanels;
    return [];
  };

  // Load FaceVerificationStudio in a clean mock global
  const faceStudioSrc = fs.readFileSync(path.join(__dirname, '..', 'frontend', 'js', 'face_verification_studio.js'), 'utf8');
  const FaceVerificationStudio = new Function(`${faceStudioSrc}; return FaceVerificationStudio;`)();

  const studioCalls = { stopCamera: 0, resetEnrollment: 0, loadTemplateStatus: 0, loadShadowLogs: 0 };
  const studio = new FaceVerificationStudio();
  studio.stopCamera = () => { studioCalls.stopCamera++; };
  studio.resetEnrollment = () => { studioCalls.resetEnrollment++; };
  studio.loadTemplateStatus = () => { studioCalls.loadTemplateStatus++; };
  studio.loadShadowLogs = () => { studioCalls.loadShadowLogs++; };
  global.window.faceStudio = studio;

  // Verify identity context switching: standalone vs unified active
  assert.strictEqual(studio.getActiveUser(), 'alice_admin');
  elements['tab-unified'].classList.add('active');
  assert.strictEqual(studio.getActiveUser(), 'carol_sec');

  const ui = new UnifiedVerificationUI({
    fetchFn: async (url) => {
      if (url.includes('/api/face/templates/')) {
        return { ok: true, json: async () => ({ has_active_template: true, template: { id: 1 } }) };
      }
      return { ok: true, json: async () => ({ templates: [{ id: 11, signature_name: 'Wave', sequence: ['OPEN_PALM'] }] }) };
    }
  });
  let stopSessionCalls = 0;
  const origStopSession = ui.stopSession.bind(ui);
  ui.stopSession = () => { stopSessionCalls++; return origStopSession(); };

  // Activating unified tab mounts face modules into unified mounts
  await ui.onTabActivated();
  assert.strictEqual(elements['face-enroll-module-root'].parentElement, elements['unified-face-enroll-mount']);
  assert.strictEqual(elements['face-template-module-root'].parentElement, elements['unified-face-template-mount']);
  assert.strictEqual(elements['face-logs-module-root'].parentElement, elements['unified-face-logs-mount']);
  assert.strictEqual(elements['face-enroll-standalone-mount']._children.length, 0);

  // Switching to Enrollment tears down cameras and displays enroll panel
  ui.switchSubTab('unified-subtab-enroll');
  assert.strictEqual(stopSessionCalls, 1);
  assert.strictEqual(studioCalls.stopCamera, 1);
  assert.strictEqual(elements['unified-subtab-enroll'].style.display, 'block');
  assert.strictEqual(elements['unified-subtab-verify'].style.display, 'none');

  // Switching to Template Management tears down cameras and loads template + shadow logs
  ui.switchSubTab('unified-subtab-templates');
  assert.strictEqual(stopSessionCalls, 2);
  assert.strictEqual(studioCalls.stopCamera, 2);
  assert.strictEqual(studioCalls.loadTemplateStatus, 1);
  assert.strictEqual(studioCalls.loadShadowLogs, 1);
  assert.strictEqual(elements['unified-subtab-templates'].style.display, 'block');

  // Changing identity on Template Management resets enrollment, stops camera, and reloads template/logs
  await ui.onUserChanged();
  assert.strictEqual(studioCalls.stopCamera, 3);
  assert.strictEqual(studioCalls.resetEnrollment, 1);
  assert.strictEqual(studioCalls.loadTemplateStatus, 2);
  assert.strictEqual(studioCalls.loadShadowLogs, 2);

  // Returning to standalone EXP F remounts modules back to standalone mounts
  studio.onTabActivated();
  assert.strictEqual(elements['face-enroll-module-root'].parentElement, elements['face-enroll-standalone-mount']);
  assert.strictEqual(elements['face-template-module-root'].parentElement, elements['face-template-standalone-mount']);
  assert.strictEqual(elements['face-logs-module-root'].parentElement, elements['face-logs-standalone-mount']);

  console.log('✓ testUnifiedSubtabsAndFaceModuleReparenting passed');
}

async function testUnifiedGestureIntegration() {
  const html = fs.readFileSync(path.join(__dirname, '..', 'frontend', 'index.html'), 'utf8');
  const appJs = fs.readFileSync(path.join(__dirname, '..', 'frontend', 'js', 'app.js'), 'utf8');

  // 1. Verify HTML mounts and separated FACE ENROLLMENT / GESTURE ENROLLMENT sections
  const requiredGestureIds = [
    'unified-gesture-error-mount', 'unified-enroll-face-status', 'unified-enroll-gesture-status',
    'unified-gesture-enroll-mount', 'unified-gesture-manage-mount',
    'unified-gesture-update-select-mount', 'unified-gesture-update-verify-mount',
    'unified-gesture-update-enroll-mount', 'unified-gesture-logs-mount',
    'gesture-error-standalone-mount', 'gesture-logs-standalone-mount', 'gesture-logs-module-root',
    'gesture-create-standalone-mount', 'gesture-create-module-root',
    'gesture-update-select-standalone-mount', 'gesture-update-select-module-root',
    'gesture-update-verify-standalone-mount', 'gesture-update-verify-module-root',
    'gesture-update-enroll-standalone-mount', 'gesture-update-enroll-module-root'
  ];
  for (const id of requiredGestureIds) {
    assert(html.includes(`id="${id}"`), `index.html missing Phase U-3.5 id="${id}"`);
  }
  assert(html.includes('FACE ENROLLMENT') && html.includes('GESTURE ENROLLMENT'), 'Enrollment subtab must clearly separate FACE ENROLLMENT and GESTURE ENROLLMENT');
  assert(html.includes('FACE TEMPLATE MANAGEMENT') && html.includes('GESTURE TEMPLATE MANAGEMENT'), 'Template Management subtab must clearly separate FACE and GESTURE sections');

  // 2. Verify app.js preserves 2-5 sequence restriction, 3 calibration attempts, update auth token, delete, and unified identity
  assert(appJs.includes('getActiveGestureUser'), 'app.js must define getActiveGestureUser');
  assert(appJs.includes('unified-user-select'), 'getActiveGestureUser must support unified-user-select');
  assert(appJs.includes('mountGestureModules'), 'app.js must define mountGestureModules');
  assert(appJs.includes('deleteVisualGestureTemplate(${t.id})'), 'renderUpdateSelectTemplates must expose deleteVisualGestureTemplate');
  assert(appJs.includes('selectSignatureForUpdate(${t.id})'), 'renderUpdateSelectTemplates must expose selectSignatureForUpdate');

  // 3. Setup DOM & test UnifiedVerificationUI gesture lifecycle, badge mirroring, camera teardown, and reparenting
  const { elements } = setupUiEnv();
  [
    ...requiredGestureIds,
    'unified-subtab-enroll', 'unified-subtab-templates', 'unified-subtab-verify',
    'tab-unified', 'tab-gesture', 'gesture-active-user-select', 'gesture-error-banner'
  ].forEach(id => { elements[id] = createMockEl(id); });
  elements['unified-user-select'].value = 'alice_admin';

  const subnavButtons = ['unified-subtab-enroll', 'unified-subtab-templates', 'unified-subtab-verify'].map(subId => {
    const btn = createMockEl('', 'button');
    btn._attrs['data-unified-subtab'] = subId;
    if (subId === 'unified-subtab-verify') btn.classList.add('active');
    return btn;
  });
  const subtabPanels = [
    elements['unified-subtab-enroll'],
    elements['unified-subtab-templates'],
    elements['unified-subtab-verify']
  ];
  global.document.querySelectorAll = (selector) => {
    if (selector === '.unified-subnav-btn') return subnavButtons;
    if (selector === '.unified-subtab-panel') return subtabPanels;
    return [];
  };

  const calls = {
    mountGesture: [],
    mountCameraTo: [],
    stopStudioCamera: 0,
    updateCreateSeq: 0,
    resetCreateUI: 0,
    navGesture: [],
    loadGestureLogs: 0,
    renderUpdateSelect: []
  };
  global.window.mountGestureModules = (mode) => { calls.mountGesture.push(mode); };
  global.window.mountCameraTo = (id) => { calls.mountCameraTo.push(id); };
  global.window.stopStudioCamera = () => { calls.stopStudioCamera++; };
  global.window.updateCreateTargetSequence = () => { calls.updateCreateSeq++; };
  global.window.resetCreateEnrollmentUI = () => { calls.resetCreateUI++; };
  global.window.navigateToGestureScreen = (scr) => { calls.navGesture.push(scr); };
  global.window.loadVisualGestureLogs = () => { calls.loadGestureLogs++; };
  global.window.renderUpdateSelectTemplates = (u) => { calls.renderUpdateSelect.push(u); };

  const ui = new UnifiedVerificationUI({
    fetchFn: async (url) => {
      if (url.includes('/api/face/templates/')) {
        return { ok: true, json: async () => ({ has_active_template: false, template: null }) };
      }
      return { ok: true, json: async () => ({ templates: [{ id: 12, signature_name: 'Two-Step', sequence: ['DOUBLE_BLINK', 'OPEN_PALM'] }] }) };
    }
  });

  await ui.onTabActivated();
  assert.strictEqual(calls.mountGesture[0], 'unified');
  assert.strictEqual(elements['unified-enroll-face-status'].textContent, 'Face Template: Missing');
  assert.strictEqual(elements['unified-enroll-gesture-status'].textContent, 'Gesture Template: 1 Enrolled');

  ui.switchSubTab('unified-subtab-enroll');
  assert.strictEqual(calls.stopStudioCamera, 1);
  assert(calls.mountCameraTo.includes('camera-mount-create'));
  assert.strictEqual(calls.updateCreateSeq, 1);
  assert.strictEqual(calls.resetCreateUI, 1);

  ui.switchSubTab('unified-subtab-templates');
  assert.strictEqual(calls.stopStudioCamera, 2);
  assert(calls.navGesture.includes('gesture-screen-update-select'));
  assert.strictEqual(calls.loadGestureLogs, 1);

  await ui.onUserChanged();
  assert.strictEqual(calls.stopStudioCamera, 3);
  assert.strictEqual(calls.resetCreateUI, 2);
  assert.strictEqual(calls.loadGestureLogs, 2);

  console.log('✓ testUnifiedGestureIntegration passed');
}

async function runAll() {
  console.log('Running Phase U-3 UnifiedVerificationUI Integration Tests...');
  testHtmlJsIntegration();
  await testTemplatePreflightAndGating();
  await testUnifiedVerdictMatrixAndCleanup();
  await testNativeFetchBindingAndIndependentTemplateLoading();
  await testUnifiedSubtabsAndFaceModuleReparenting();
  await testUnifiedGestureIntegration();
  console.log('\nAll 6 Phase U-3 / U-3.4 / U-3.5 integration test suites passed!\n');
}

runAll().catch(err => {
  console.error(err);
  process.exit(1);
});
