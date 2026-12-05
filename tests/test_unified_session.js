/**
 * Phase U-2 Automated Test Suite: UnifiedBiometricSession
 * Verifies single getUserMedia acquisition, single FaceLandmarker inference per frame,
 * concurrent gesture + face processing on the same frame, serialized face API calls,
 * face loss & multi-face handling, camera interruption, and cleanup.
 */

const assert = require('assert');

function createMockElement(tag = 'div') {
  return {
    tagName: tag.toUpperCase(),
    width: 640,
    height: 480,
    videoWidth: 640,
    videoHeight: 480,
    readyState: 4,
    srcObject: null,
    play: async () => {},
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
    toDataURL: () => 'data:image/jpeg;base64,MOCKUNIFIEDCROP'
  };
}

function buildFrontalFaceLandmarks() {
  const arr = new Array(468).fill(null).map(() => ({ x: 0.5, y: 0.5, z: 0 }));
  arr[1] = { x: 0.50, y: 0.50, z: 0 };
  arr[234] = { x: 0.35, y: 0.50, z: 0 };
  arr[454] = { x: 0.65, y: 0.50, z: 0 };
  arr[10] = { x: 0.50, y: 0.32, z: 0 };
  arr[152] = { x: 0.50, y: 0.68, z: 0 };
  // Eye landmarks for EAR
  arr[33] = { x: 0.42, y: 0.45, z: 0 };
  arr[133] = { x: 0.46, y: 0.45, z: 0 };
  arr[160] = { x: 0.43, y: 0.435, z: 0 };
  arr[144] = { x: 0.43, y: 0.465, z: 0 };
  arr[158] = { x: 0.45, y: 0.435, z: 0 };
  arr[153] = { x: 0.45, y: 0.465, z: 0 };

  arr[362] = { x: 0.54, y: 0.45, z: 0 };
  arr[263] = { x: 0.58, y: 0.45, z: 0 };
  arr[385] = { x: 0.55, y: 0.435, z: 0 };
  arr[380] = { x: 0.55, y: 0.465, z: 0 };
  arr[387] = { x: 0.57, y: 0.435, z: 0 };
  arr[373] = { x: 0.57, y: 0.465, z: 0 };
  return arr;
}

function buildOpenPalmHandLandmarks() {
  const arr = new Array(21).fill(null).map(() => ({ x: 0.5, y: 0.5, z: 0 }));
  arr[0] = { x: 0.5, y: 0.8, z: 0 };
  // Index, Middle, Ring, Pinky extended (tip.y < pip.y)
  arr[6] = { x: 0.46, y: 0.5, z: 0 };
  arr[8] = { x: 0.46, y: 0.3, z: 0 };
  arr[10] = { x: 0.50, y: 0.48, z: 0 };
  arr[12] = { x: 0.50, y: 0.25, z: 0 };
  arr[14] = { x: 0.54, y: 0.5, z: 0 };
  arr[16] = { x: 0.54, y: 0.3, z: 0 };
  arr[18] = { x: 0.58, y: 0.52, z: 0 };
  arr[20] = { x: 0.58, y: 0.35, z: 0 };
  return arr;
}

function setupHarness() {
  let getUserMediaCalls = 0;
  const activeTracks = [];
  const rafCallbacks = new Map();
  let nextRafId = 1;
  const docListeners = {};

  global.document = {
    hidden: false,
    createElement: (tag) => createMockElement(tag),
    addEventListener: (ev, fn) => {
      docListeners[ev] = docListeners[ev] || [];
      docListeners[ev].push(fn);
    },
    removeEventListener: (ev, fn) => {
      if (docListeners[ev]) {
        docListeners[ev] = docListeners[ev].filter(f => f !== fn);
      }
    }
  };
  global.window = {
    addEventListener: () => {},
    removeEventListener: () => {}
  };
  global.requestAnimationFrame = (cb) => {
    const id = nextRafId++;
    rafCallbacks.set(id, cb);
    return id;
  };
  global.cancelAnimationFrame = (id) => {
    rafCallbacks.delete(id);
  };
  Object.defineProperty(global, 'navigator', {
    value: {
      mediaDevices: {
        getUserMedia: async () => {
          getUserMediaCalls++;
          const track = {
            stopped: false,
            onended: null,
            stop() { this.stopped = true; }
          };
          activeTracks.push(track);
          return { getTracks: () => [track] };
        }
      }
    },
    configurable: true,
    writable: true
  });

  return {
    getUserMediaCalls: () => getUserMediaCalls,
    activeTracks,
    rafCallbacks,
    docListeners
  };
}

const { VisualGestureCapture } = require('../frontend/js/visual_gesture_capture.js');
const { UnifiedBiometricSession } = require('../frontend/js/unified_biometric_session.js');

async function testSingleGetUserMediaAndSingleInferencePerFrame() {
  const harness = setupHarness();
  let faceDetectCalls = 0;
  let handDetectCalls = 0;

  const faceLm = buildFrontalFaceLandmarks();
  const handLm = buildOpenPalmHandLandmarks();

  const session = new UnifiedBiometricSession({
    gestureEngine: new VisualGestureCapture(),
    modelLoader: async () => ({
      faceLandmarker: {
        detectForVideo: () => {
          faceDetectCalls++;
          return {
            faceLandmarks: [faceLm],
            faceBlendshapes: [{ categories: [{ categoryName: 'eyeBlinkLeft', score: 0.05 }, { categoryName: 'eyeBlinkRight', score: 0.05 }] }]
          };
        }
      },
      handLandmarker: {
        detectForVideo: () => {
          handDetectCalls++;
          return { landmarks: [handLm] };
        }
      }
    }),
    fetchFn: async (url) => ({
      ok: true,
      json: async () => ({
        result: 'MATCH',
        similarity_score: 0.91,
        match_score: 1.0,
        timing_score: 1.0
      })
    })
  });

  const video = createMockElement('video');
  const canvas = createMockElement('canvas');

  await session.startSession({
    username: 'alice_admin',
    gestureTemplate: { id: 1, sequence: ['OPEN_PALM'] },
    videoElement: video,
    overlayCanvas: canvas
  });

  // Exactly ONE getUserMedia acquisition
  assert.strictEqual(harness.getUserMediaCalls(), 1);

  // Trigger 1 frame via RAF
  const [rafId, cb] = [...harness.rafCallbacks.entries()][0];
  harness.rafCallbacks.delete(rafId);
  cb(performance.now());

  // Exactly ONE FaceLandmarker and ONE HandLandmarker inference for that frame
  assert.strictEqual(faceDetectCalls, 1);
  assert.strictEqual(handDetectCalls, 1);

  // Both gesture and face engines processed the same frame
  assert.strictEqual(session.latestTelemetry.faceDetected, true);
  assert.strictEqual(session.latestTelemetry.handDetected, true);
  assert.strictEqual(session.faceState.snapshotsAttempted, 1);

  session.destroy();
  assert.strictEqual(harness.activeTracks[0].stopped, true);
  console.log('✓ testSingleGetUserMediaAndSingleInferencePerFrame passed');
}

async function testSerializedFaceVerificationPreventsHttp429() {
  setupHarness();
  let concurrentFaceRequests = 0;
  let maxConcurrentFaceRequests = 0;
  let totalFaceRequests = 0;

  const session = new UnifiedBiometricSession({
    gestureEngine: new VisualGestureCapture(),
    modelLoader: async () => ({
      faceLandmarker: { detectForVideo: () => ({ faceLandmarks: [] }) },
      handLandmarker: { detectForVideo: () => ({ landmarks: [] }) }
    }),
    fetchFn: async (url) => {
      if (url.includes('/api/face/verify')) {
        concurrentFaceRequests++;
        totalFaceRequests++;
        maxConcurrentFaceRequests = Math.max(maxConcurrentFaceRequests, concurrentFaceRequests);
        await new Promise(r => setTimeout(r, 25));
        concurrentFaceRequests--;
        return {
          ok: true,
          json: async () => ({ result: 'MATCH', similarity_score: 0.89 })
        };
      }
      return {
        ok: true,
        json: async () => ({ result: 'MATCH', match_score: 1.0, timing_score: 1.0 })
      };
    }
  });

  await session.startSession({
    username: 'alice_admin',
    gestureTemplate: { id: 1, sequence: ['OPEN_PALM'] },
    videoElement: createMockElement('video'),
    overlayCanvas: createMockElement('canvas')
  });

  const faceLm = buildFrontalFaceLandmarks();
  const faceResult = {
    faceLandmarks: [faceLm],
    faceBlendshapes: [{ categories: [{ categoryName: 'eyeBlinkLeft', score: 0.02 }, { categoryName: 'eyeBlinkRight', score: 0.02 }] }]
  };

  // Frame 1 triggers Snapshot 1
  const t0 = performance.now();
  session.processSharedFrameDetections(faceResult, { landmarks: [] }, t0);
  // Frame 2 (1.6s later) triggers Snapshot 2 while Snapshot 1 is still in-flight!
  session.processSharedFrameDetections(faceResult, { landmarks: [] }, t0 + 1600);

  await session._inFlightFaceVerifyPromise;

  assert.strictEqual(totalFaceRequests, 2);
  assert.strictEqual(maxConcurrentFaceRequests, 1, 'Face API requests must be strictly serialized (max concurrency = 1)');

  session.destroy();
  console.log('✓ testSerializedFaceVerificationPreventsHttp429 passed');
}

async function testFaceLossAndMultipleFaceHandling() {
  setupHarness();
  const session = new UnifiedBiometricSession({
    gestureEngine: new VisualGestureCapture(),
    modelLoader: async () => ({
      faceLandmarker: { detectForVideo: () => ({ faceLandmarks: [] }) },
      handLandmarker: { detectForVideo: () => ({ landmarks: [] }) }
    }),
    fetchFn: async () => ({
      ok: true,
      json: async () => ({ result: 'MATCH', similarity_score: 0.90, match_score: 1.0, timing_score: 1.0 })
    })
  });

  await session.startSession({
    username: 'alice_admin',
    gestureTemplate: { id: 1, sequence: ['OPEN_PALM'] },
    videoElement: createMockElement('video'),
    overlayCanvas: createMockElement('canvas')
  });

  // 1. Face missing
  session.processSharedFrameDetections({ faceLandmarks: [] }, { landmarks: [] }, 1000);
  assert.strictEqual(session.faceLossCount, 1);
  assert.strictEqual(session.faceState.status, 'FACE_MISSING');

  // 2. Multiple faces detected
  const lm = buildFrontalFaceLandmarks();
  session.processSharedFrameDetections({ faceLandmarks: [lm, lm] }, { landmarks: [] }, 1100);
  assert.strictEqual(session.multiFaceViolation, true);
  assert.strictEqual(session.faceState.status, 'MULTIPLE_FACES');
  assert.strictEqual(session.faceState.snapshotsAttempted, 0, 'Must not capture snapshot when multiple faces present');

  session.destroy();
  console.log('✓ testFaceLossAndMultipleFaceHandling passed');
}

async function testCameraInterruptionAndCleanup() {
  const harness = setupHarness();
  const session = new UnifiedBiometricSession({
    gestureEngine: new VisualGestureCapture(),
    modelLoader: async () => ({
      faceLandmarker: { detectForVideo: () => ({ faceLandmarks: [] }) },
      handLandmarker: { detectForVideo: () => ({ landmarks: [] }) }
    }),
    fetchFn: async () => ({ ok: true, json: async () => ({}) })
  });

  const video = createMockElement('video');
  await session.startSession({
    username: 'alice_admin',
    gestureTemplate: { id: 1, sequence: ['OPEN_PALM'] },
    videoElement: video,
    overlayCanvas: createMockElement('canvas')
  });

  assert.strictEqual(session.isRunning, true);

  // Simulate hardware track ending unexpectedly
  harness.activeTracks[0].onended();

  assert.strictEqual(session.isRunning, false);
  assert.strictEqual(session.cameraInterrupted, true);
  assert.strictEqual(session.faceState.status, 'ERROR');
  assert.strictEqual(session.gestureState.status, 'ERROR');
  assert.strictEqual(video.srcObject, null);
  assert.strictEqual(harness.rafCallbacks.size, 0);

  session.destroy();
  console.log('✓ testCameraInterruptionAndCleanup passed');
}

async function runAll() {
  console.log('Running Phase U-2 UnifiedBiometricSession Tests...');
  await testSingleGetUserMediaAndSingleInferencePerFrame();
  await testSerializedFaceVerificationPreventsHttp429();
  await testFaceLossAndMultipleFaceHandling();
  await testCameraInterruptionAndCleanup();
  console.log('\nAll 4 Phase U-2 UnifiedBiometricSession tests passed!\n');
}

runAll().catch(err => {
  console.error(err);
  process.exit(1);
});
