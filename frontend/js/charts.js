/**
 * Charts and Visualizations for Keystroke & Mouse Behavioral Biometrics
 */

class BiometricVisualizer {
  static drawMouseTrajectory(canvas, points) {
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const width = canvas.width = canvas.offsetWidth;
    const height = canvas.height = canvas.offsetHeight;

    ctx.clearRect(0, 0, width, height);
    if (!points || points.length < 2) return;

    // Normalize coordinates to canvas box
    const minX = Math.min(...points.map(p => p.x));
    const maxX = Math.max(...points.map(p => p.x));
    const minY = Math.min(...points.map(p => p.y));
    const maxY = Math.max(...points.map(p => p.y));

    const spanX = Math.max(1, maxX - minX);
    const spanY = Math.max(1, maxY - minY);
    const pad = 20;

    ctx.strokeStyle = 'rgba(56, 189, 248, 0.7)';
    ctx.lineWidth = 2.5;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();

    points.forEach((p, idx) => {
      const nx = pad + ((p.x - minX) / spanX) * (width - pad * 2);
      const ny = pad + ((p.y - minY) / spanY) * (height - pad * 2);

      if (idx === 0) {
        ctx.moveTo(nx, ny);
      } else {
        ctx.lineTo(nx, ny);
      }
    });
    ctx.stroke();

    // Draw start and end nodes
    const startP = points[0];
    const endP = points[points.length - 1];

    const sx = pad + ((startP.x - minX) / spanX) * (width - pad * 2);
    const sy = pad + ((startP.y - minY) / spanY) * (height - pad * 2);
    ctx.fillStyle = '#10b981';
    ctx.beginPath();
    ctx.arc(sx, sy, 5, 0, Math.PI * 2);
    ctx.fill();

    const ex = pad + ((endP.x - minX) / spanX) * (width - pad * 2);
    const ey = pad + ((endP.y - minY) / spanY) * (height - pad * 2);
    ctx.fillStyle = '#f43f5e';
    ctx.beginPath();
    ctx.arc(ex, ey, 5, 0, Math.PI * 2);
    ctx.fill();
  }

  static renderFeatureImportance(container, features) {
    if (!container || !features) return;
    container.innerHTML = '';

    const topFeatures = features.slice(0, 8);
    const maxImp = Math.max(...topFeatures.map(f => f.importance), 0.01);

    topFeatures.forEach(item => {
      const pct = Math.round((item.importance / maxImp) * 100);
      const row = document.createElement('div');
      row.className = 'feature-row';
      row.innerHTML = `
        <span style="font-family: var(--font-mono); font-size: 0.8rem; color: #cbd5e1;">${item.feature}</span>
        <div style="display: flex; align-items: center; gap: 10px;">
          <div class="bar-container">
            <div class="bar-fill" style="width: ${pct}%;"></div>
          </div>
          <span style="font-family: var(--font-mono); font-size: 0.75rem; color: var(--accent-cyan); width: 45px; text-align: right;">
            ${(item.importance * 100).toFixed(1)}%
          </span>
        </div>
      `;
      container.appendChild(row);
    });
  }

  static renderDeviations(container, deviations) {
    if (!container || !deviations) return;
    container.innerHTML = '';

    deviations.forEach(d => {
      const z = d.z_score;
      let badgeColor = '#10b981';
      if (z > 2.5) badgeColor = '#f43f5e';
      else if (z > 1.5) badgeColor = '#f59e0b';

      const row = document.createElement('div');
      row.className = 'feature-row';
      row.innerHTML = `
        <div>
          <span style="font-weight: 600; color: #f1f5f9;">${d.feature}</span>
          <div style="font-size: 0.7rem; color: #64748b;">User Mean: ${d.user_mean} | Current: ${d.actual_value}</div>
        </div>
        <span class="badge" style="background: ${badgeColor}20; border-color: ${badgeColor}; color: ${badgeColor};">
          ${z.toFixed(2)}σ Dev
        </span>
      `;
      container.appendChild(row);
    });
  }

  /**
   * Renders the Overlapping Biometric Radar Chart
   * Displays Original Profile Baseline (Cyan) vs Current Attempt (Emerald/Amber/Red)
   */
  static drawBiometricOverlapGraph(canvas, comparisonData, decision) {
    if (!canvas || !comparisonData || !comparisonData.has_baseline) return;

    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;

    const width = canvas.offsetWidth || 560;
    const height = 290;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.resetTransform ? ctx.resetTransform() : ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.scale(dpr, dpr);

    ctx.clearRect(0, 0, width, height);

    const points = comparisonData.radar_points && comparisonData.radar_points.length >= 3
      ? comparisonData.radar_points
      : (comparisonData.metrics ? comparisonData.metrics.slice(0, 6) : []);

    if (points.length < 3) return;

    const numAxes = points.length;
    const cx = width / 2;
    const cy = height / 2;
    const maxRadius = Math.min(cx, cy) - 52;

    const isGranted = decision === 'GRANTED';
    const isStepUp = decision === 'STEP_UP_2FA';
    const currColor = isGranted ? '#10b981' : (isStepUp ? '#f59e0b' : '#f43f5e');
    const currFill = isGranted ? 'rgba(16, 185, 129, 0.28)' : (isStepUp ? 'rgba(245, 158, 11, 0.28)' : 'rgba(244, 63, 94, 0.28)');
    const baseColor = '#38bdf8';
    const baseFill = 'rgba(56, 189, 248, 0.20)';

    // Draw background concentric web/rings
    const rings = [0.25, 0.5, 0.75, 1.0];
    rings.forEach((rRatio, rIdx) => {
      ctx.beginPath();
      for (let i = 0; i < numAxes; i++) {
        const angle = (Math.PI * 2 / numAxes) * i - Math.PI / 2;
        const x = cx + Math.cos(angle) * (maxRadius * rRatio);
        const y = cy + Math.sin(angle) * (maxRadius * rRatio);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.strokeStyle = rIdx === rings.length - 1 ? 'rgba(255, 255, 255, 0.16)' : 'rgba(255, 255, 255, 0.06)';
      ctx.lineWidth = rIdx === rings.length - 1 ? 1.5 : 1;
      ctx.stroke();

      // Ring scale watermark
      ctx.fillStyle = 'rgba(148, 163, 184, 0.4)';
      ctx.font = '9px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`${Math.round(rRatio * 100)}%`, cx + 18, cy - (maxRadius * rRatio) + 3);
    });

    // Draw axis spokes and outer labels
    for (let i = 0; i < numAxes; i++) {
      const angle = (Math.PI * 2 / numAxes) * i - Math.PI / 2;
      const xEnd = cx + Math.cos(angle) * maxRadius;
      const yEnd = cy + Math.sin(angle) * maxRadius;

      // Spoke line
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(xEnd, yEnd);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
      ctx.lineWidth = 1;
      ctx.stroke();

      // Label positioning
      const labelDist = maxRadius + 22;
      const lx = cx + Math.cos(angle) * labelDist;
      const ly = cy + Math.sin(angle) * labelDist;

      const p = points[i];
      ctx.font = '600 11px Inter, sans-serif';
      ctx.fillStyle = '#cbd5e1';
      ctx.textAlign = Math.abs(Math.cos(angle)) < 0.2 ? 'center' : (Math.cos(angle) > 0 ? 'left' : 'right');
      ctx.textBaseline = 'middle';
      ctx.fillText(p.short_label || p.feature, lx, ly - 7);

      // Sub-values: e.g. Orig: 82ms | You: 89ms
      ctx.font = '10px "JetBrains Mono", monospace';
      const origText = `${p.original}${p.unit}`;
      const currText = `${p.current}${p.unit}`;
      ctx.fillStyle = '#94a3b8';
      const fullSubText = `${origText} vs ${currText}`;
      ctx.fillText(fullSubText, lx, ly + 7);
    }

    // Baseline Polygon: fixed at 60% nominal scale (normalized reference ring)
    // Current Attempt Polygon: scales as (current / original) * 0.60 clamped [0.08, 1.0]
    const baseCoords = [];
    const currCoords = [];

    for (let i = 0; i < numAxes; i++) {
      const angle = (Math.PI * 2 / numAxes) * i - Math.PI / 2;
      const p = points[i];

      // Normalized baseline radius
      const rBase = maxRadius * 0.60;
      baseCoords.push({
        x: cx + Math.cos(angle) * rBase,
        y: cy + Math.sin(angle) * rBase
      });

      // Normalized current attempt radius
      let ratio = 1.0;
      if (Math.abs(p.original) > 1e-4) {
        ratio = p.current / p.original;
      }
      const normRatio = Math.max(0.08, Math.min(1.0, 0.60 * ratio));
      const rCurr = maxRadius * normRatio;
      currCoords.push({
        x: cx + Math.cos(angle) * rCurr,
        y: cy + Math.sin(angle) * rCurr,
        val: p.current,
        origVal: p.original,
        diff: p.diff,
        pct: p.overlap_pct
      });
    }

    // 1. Draw Baseline Polygon (Original)
    ctx.beginPath();
    baseCoords.forEach((pt, i) => {
      if (i === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    });
    ctx.closePath();
    ctx.fillStyle = baseFill;
    ctx.fill();
    ctx.strokeStyle = baseColor;
    ctx.lineWidth = 2.2;
    ctx.stroke();

    // 2. Draw Current Attempt Polygon (You)
    ctx.beginPath();
    currCoords.forEach((pt, i) => {
      if (i === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    });
    ctx.closePath();
    ctx.fillStyle = currFill;
    ctx.fill();
    ctx.strokeStyle = currColor;
    ctx.lineWidth = 2.4;
    ctx.stroke();

    // 3. Draw Vertex Dots
    // Baseline vertices (Cyan)
    baseCoords.forEach(pt => {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 4, 0, Math.PI * 2);
      ctx.fillStyle = baseColor;
      ctx.fill();
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 1.8, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
    });

    // Current attempt vertices (Decision Color)
    currCoords.forEach(pt => {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = currColor;
      ctx.fill();
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 2, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
    });

    // Center summary badge
    const overlapPct = comparisonData.overall_overlap_pct !== undefined 
      ? comparisonData.overall_overlap_pct 
      : (comparisonData.avg_feature_overlap || '--');

    ctx.save();
    ctx.fillStyle = 'rgba(10, 14, 23, 0.88)';
    ctx.strokeStyle = currColor;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(cx, cy, 26, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = currColor;
    ctx.font = '700 12px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`${overlapPct}%`, cx, cy - 3);

    ctx.fillStyle = '#94a3b8';
    ctx.font = '8px Inter, sans-serif';
    ctx.fillText('OVERLAP', cx, cy + 9);
    ctx.restore();
  }

  /**
   * Renders the Detailed Feature-by-Feature Difference and Overlap Cards
   */
  static renderComparisonBreakdown(container, comparisonData, decision) {
    if (!container || !comparisonData || !comparisonData.metrics) return;
    container.innerHTML = '';

    // Show top 6 most informative features for clarity
    const keyFeatures = [
      'dwell_mean',
      'flight_ud_mean',
      'flight_dd_mean',
      'typing_speed_cps',
      'dwell_std',
      'pause_frequency'
    ];

    const displayMetrics = comparisonData.metrics.filter(m => keyFeatures.includes(m.feature));
    const items = displayMetrics.length > 0 ? displayMetrics : comparisonData.metrics.slice(0, 6);

    items.forEach(m => {
      const isPositive = m.diff > 0;
      const sign = isPositive ? '+' : '';
      const diffFormatted = `${sign}${m.diff} ${m.unit} (${sign}${m.diff_pct}%)`;

      // Status color based on overlap percentage
      let statusColor = '#10b981'; // green
      let diffBadgeBg = 'rgba(16, 185, 129, 0.15)';
      let diffBadgeBorder = 'rgba(16, 185, 129, 0.4)';

      if (m.overlap_pct < 50) {
        statusColor = '#f43f5e'; // red
        diffBadgeBg = 'rgba(244, 63, 94, 0.15)';
        diffBadgeBorder = 'rgba(244, 63, 94, 0.4)';
      } else if (m.overlap_pct < 75) {
        statusColor = '#f59e0b'; // amber
        diffBadgeBg = 'rgba(245, 158, 11, 0.15)';
        diffBadgeBorder = 'rgba(245, 158, 11, 0.4)';
      }

      const card = document.createElement('div');
      card.style.cssText = `
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 8px;
        padding: 10px 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
      `;

      card.innerHTML = `
        <div style="flex: 1; min-width: 140px;">
          <div style="font-size: 0.82rem; font-weight: 600; color: #f1f5f9;">${m.label}</div>
          <div style="font-size: 0.72rem; color: #94a3b8; display: flex; gap: 8px; margin-top: 3px;">
            <span>Orig: <strong style="color: #38bdf8; font-family: var(--font-mono);">${m.original}${m.unit}</strong></span>
            <span>•</span>
            <span>You: <strong style="color: ${statusColor}; font-family: var(--font-mono);">${m.current}${m.unit}</strong></span>
          </div>
        </div>

        <div style="text-align: right; display: flex; flex-direction: column; align-items: flex-end; gap: 4px;">
          <div style="font-size: 0.75rem; font-family: var(--font-mono); background: ${diffBadgeBg}; border: 1px solid ${diffBadgeBorder}; color: ${statusColor}; padding: 2px 8px; border-radius: 4px; font-weight: 600;">
            ${diffFormatted}
          </div>
          <div style="display: flex; align-items: center; gap: 6px; width: 130px;">
            <div style="flex: 1; height: 5px; background: rgba(255,255,255,0.08); border-radius: 3px; overflow: hidden;">
              <div style="width: ${m.overlap_pct}%; height: 100%; background: ${statusColor}; border-radius: 3px;"></div>
            </div>
            <span style="font-size: 0.7rem; font-family: var(--font-mono); color: ${statusColor}; width: 34px; text-align: right;">${m.overlap_pct}%</span>
          </div>
        </div>
      `;
      container.appendChild(card);
    });
  }
}

window.BiometricVisualizer = BiometricVisualizer;
