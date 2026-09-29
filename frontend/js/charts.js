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
}

window.BiometricVisualizer = BiometricVisualizer;
