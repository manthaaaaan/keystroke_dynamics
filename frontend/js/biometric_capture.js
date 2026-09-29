/**
 * BiometricCapture - Captures raw Keystroke and Mouse dynamics in high-resolution milliseconds.
 * Implements Phase 1: Data Collection & Preprocessing triggers.
 */
class BiometricCapture {
  constructor(options = {}) {
    this.keystrokeEvents = [];
    this.mouseEvents = [];
    this.isRecording = false;
    this.targetElement = options.targetElement || null;
    this.onKeyCallback = options.onKeyCallback || null;
    this.onMouseCallback = options.onMouseCallback || null;
    
    // Live metrics tracking
    this.lastKeyDownTime = null;
    this.lastKeyUpTime = null;
    this.activeKeys = new Map(); // key -> press timestamp
    this.sampleStartTime = null;

    this.bindHandlers();
  }

  bindHandlers() {
    this.handleKeyDown = this.handleKeyDown.bind(this);
    this.handleKeyUp = this.handleKeyUp.bind(this);
    this.handleMouseMove = this.handleMouseMove.bind(this);
    this.handleMouseDown = this.handleMouseDown.bind(this);
    this.handleMouseUp = this.handleMouseUp.bind(this);
  }

  start(targetElement = null) {
    this.reset();
    this.targetElement = targetElement || document;
    this.isRecording = true;
    this.sampleStartTime = performance.now();

    const el = this.targetElement;
    el.addEventListener('keydown', this.handleKeyDown);
    el.addEventListener('keyup', this.handleKeyUp);
    window.addEventListener('mousemove', this.handleMouseMove);
    window.addEventListener('mousedown', this.handleMouseDown);
    window.addEventListener('mouseup', this.handleMouseUp);
  }

  stop() {
    this.isRecording = false;
    if (this.targetElement) {
      this.targetElement.removeEventListener('keydown', this.handleKeyDown);
      this.targetElement.removeEventListener('keyup', this.handleKeyUp);
    }
    window.removeEventListener('mousemove', this.handleMouseMove);
    window.removeEventListener('mousedown', this.handleMouseDown);
    window.removeEventListener('mouseup', this.handleMouseUp);
  }

  reset() {
    this.keystrokeEvents = [];
    this.mouseEvents = [];
    this.activeKeys.clear();
    this.lastKeyDownTime = null;
    this.lastKeyUpTime = null;
    this.sampleStartTime = null;
  }

  handleKeyDown(e) {
    if (!this.isRecording) return;
    const now = performance.now();

    // Prevent infinite repeat spam when key held down
    if (e.repeat) return;

    this.activeKeys.set(e.key, now);

    // Calculate flight times
    let flightUD = null;
    let flightDD = null;
    if (this.lastKeyUpTime !== null) {
      flightUD = now - this.lastKeyUpTime;
    }
    if (this.lastKeyDownTime !== null) {
      flightDD = now - this.lastKeyDownTime;
    }
    this.lastKeyDownTime = now;

    const eventRecord = {
      type: 'keydown',
      key: e.key,
      code: e.code,
      timestamp: now
    };
    this.keystrokeEvents.push(eventRecord);

    if (this.onKeyCallback) {
      this.onKeyCallback({
        type: 'down',
        key: e.key,
        code: e.code,
        flightUD,
        flightDD,
        timestamp: now
      });
    }
  }

  handleKeyUp(e) {
    if (!this.isRecording) return;
    const now = performance.now();
    const pressTime = this.activeKeys.get(e.key);
    let dwellTime = null;

    if (pressTime) {
      dwellTime = now - pressTime;
      this.activeKeys.delete(e.key);
    }
    this.lastKeyUpTime = now;

    const eventRecord = {
      type: 'keyup',
      key: e.key,
      code: e.code,
      timestamp: now
    };
    this.keystrokeEvents.push(eventRecord);

    if (this.onKeyCallback) {
      this.onKeyCallback({
        type: 'up',
        key: e.key,
        code: e.code,
        dwellTime,
        timestamp: now
      });
    }
  }

  handleMouseMove(e) {
    if (!this.isRecording) return;
    const now = performance.now();
    
    // Throttled mouse tracking (every ~16ms)
    const lastMouse = this.mouseEvents[this.mouseEvents.length - 1];
    if (lastMouse && now - lastMouse.timestamp < 15) return;

    const record = {
      type: 'mousemove',
      x: e.clientX,
      y: e.clientY,
      timestamp: now
    };
    this.mouseEvents.push(record);

    if (this.onMouseCallback) {
      this.onMouseCallback(record);
    }
  }

  handleMouseDown(e) {
    if (!this.isRecording) return;
    const now = performance.now();
    this.mouseEvents.push({
      type: 'mousedown',
      button: e.button,
      x: e.clientX,
      y: e.clientY,
      timestamp: now
    });
  }

  handleMouseUp(e) {
    if (!this.isRecording) return;
    const now = performance.now();
    this.mouseEvents.push({
      type: 'mouseup',
      button: e.button,
      x: e.clientX,
      y: e.clientY,
      timestamp: now
    });
  }

  getPayload() {
    return {
      keystroke_events: this.keystrokeEvents,
      mouse_events: this.mouseEvents
    };
  }
}

window.BiometricCapture = BiometricCapture;
