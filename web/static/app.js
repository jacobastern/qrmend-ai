(() => {
  const $ = (id) => document.getElementById(id);
  const dropzone = $('dropzone');
  const fileInput = $('fileInput');
  const pickBtn = $('pickBtn');
  const sampleBtn = $('sampleBtn');
  const statusEl = $('status');
  const resultEl = $('result');
  const progressEl = $('progressSteps');
  if (!dropzone || !fileInput) return;

  let current = null;
  let lastFile = null;
  let progressTimer = null;

  function setStatus(msg, cls = '') {
    statusEl.textContent = msg;
    statusEl.className = 'tool-status ' + cls;
  }

  function readAsDataURL(file) {
    return new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(r.result);
      r.onerror = reject;
      r.readAsDataURL(file);
    });
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function startProgress() {
    if (!progressEl) return;
    progressEl.hidden = false;
    const steps = [...progressEl.querySelectorAll('.pstep')];
    steps.forEach(s => { s.classList.remove('active', 'done'); });
    let i = 0;
    steps[0]?.classList.add('active');
    progressTimer = setInterval(() => {
      if (i < steps.length) steps[i].classList.remove('active'), steps[i].classList.add('done');
      i = Math.min(i + 1, steps.length - 1);
      if (i < steps.length) steps[i].classList.add('active');
    }, 900);
  }

  function stopProgress() {
    if (progressTimer) clearInterval(progressTimer);
    progressTimer = null;
    if (progressEl) {
      progressEl.querySelectorAll('.pstep').forEach(s => { s.classList.remove('active'); s.classList.add('done'); });
      setTimeout(() => { if (progressEl) progressEl.hidden = true; }, 900);
    }
  }

  function renderReport(data) {
    const report = $('report');
    if (!report) return;
    const items = [
      ['Engine', data.method || 'qrfix'],
      ['Format', `V${data.version} · EC ${data.ec} · Mask ${data.mask}`],
      ['Validation', 'Bitstream + padding + format verified'],
      ['Latency', `${data.elapsed ? Number(data.elapsed).toFixed(2) : '—'}s`],
    ];
    if (data.used !== undefined && data.redundancy) {
      items[2] = ['Correction', `${data.used} of ${data.redundancy} EC symbols used`];
    }
    if (data.agent_steps) items.push(['AI fallback steps', String(data.agent_steps)]);
    if (data.agent_cost !== undefined && data.agent_cost !== null) items.push(['AI fallback cost', `$${Number(data.agent_cost).toFixed(4)}`]);
    report.innerHTML = items.map(([k, v]) => `<div class="report-item"><div class="report-k">${escapeHtml(k)}</div><div class="report-v mono">${escapeHtml(v)}</div></div>`).join('');
  }

  function resetResult() {
    current = null;
    resultEl.hidden = true;
    if (progressEl) progressEl.hidden = true;
    setStatus('');
    fileInput.value = '';
  }

  async function runFix(file) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setStatus('Please choose an image file (PNG, JPG or WEBP).', 'error');
      return;
    }
    if (file.size > 12 * 1024 * 1024) {
      setStatus('Image is larger than 12 MB. Please resize or crop the QR code first.', 'error');
      return;
    }
    lastFile = file;
    setStatus('Running AI recovery: restoration sweep, AI module classifier, Reed–Solomon correction, AI fallback if needed…');
    resultEl.hidden = true;
    startProgress();
    const origUrl = await readAsDataURL(file);
    const fd = new FormData();
    fd.append('file', file, file.name || 'qr.png');
    try {
      const t0 = performance.now();
      const resp = await fetch('/api/fix', { method: 'POST', body: fd });
      const data = await resp.json();
      const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
      stopProgress();
      if (!resp.ok || !data.ok) {
        setStatus(data.error || 'Could not verify a payload for this QR code. Try cropping closer, reducing glare, or uploading a sharper photo.', 'error');
        return;
      }
      current = data;
      $('decodedText').textContent = data.text;
      $('badges').innerHTML = [
        `Version ${data.version}`,
        `EC ${data.ec}`,
        `Mask ${data.mask}`,
        data.method ? `Engine: ${data.method}` : '',
        data.agent_steps ? `AI fallback: ${data.agent_steps} steps` : '',
        `${data.elapsed ? Number(data.elapsed).toFixed(2) : elapsed}s`,
      ].filter(Boolean).map(t => `<span class="badge">${escapeHtml(t)}</span>`).join('');
      renderReport({ ...data, elapsed: data.elapsed || Number(elapsed) });
      $('origImg').src = origUrl;
      const setPanel = (imgId, dlId, b64) => {
        const imgEl = $(imgId); const dlEl = $(dlId);
        const panel = imgEl.closest('.panel');
        if (b64) {
          imgEl.src = 'data:image/png;base64,' + b64; dlEl.href = imgEl.src; panel.hidden = false;
        } else {
          panel.hidden = true;
        }
      };
      setPanel('repairedImg', 'dlRepaired', data.repaired_png);
      setPanel('cleanImg', 'dlClean', data.clean_qr_png);
      setPanel('freshImg', 'dlFresh', data.fresh_png);
      if (data.fresh_svg) {
        const svgBlob = new Blob([data.fresh_svg], { type: 'image/svg+xml' });
        $('dlSvg').href = URL.createObjectURL(svgBlob);
      }
      const openBtn = $('openLinkBtn');
      if (/^https?:\/\//i.test(data.text)) {
        openBtn.href = data.text; openBtn.hidden = false;
      } else {
        openBtn.hidden = true;
      }
      resultEl.hidden = false;
      setStatus('QR code recovered and verified. Download the repaired photo, clean crop, or fresh QR code.', 'ok');
      resultEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    } catch (e) {
      stopProgress();
      setStatus('Network or server error while processing the image. Please try again.', 'error');
    }
  }

  async function runSample(path) {
    try {
      setStatus('Loading example damaged QR code…');
      const resp = await fetch(path);
      const blob = await resp.blob();
      const name = path.split('/').pop() || 'sample.jpg';
      const type = blob.type || (name.endsWith('.png') ? 'image/png' : 'image/jpeg');
      const file = new File([blob], name, { type });
      document.getElementById('fixer')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      runFix(file);
    } catch (err) {
      setStatus('Could not load sample image.', 'error');
    }
  }

  pickBtn.addEventListener('click', (e) => { e.stopPropagation(); fileInput.click(); });
  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });
  fileInput.addEventListener('change', () => { if (fileInput.files[0]) runFix(fileInput.files[0]); });
  ['dragenter', 'dragover'].forEach(ev => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach(ev => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove('drag'); }));
  dropzone.addEventListener('drop', (e) => { const f = e.dataTransfer.files[0]; if (f) runFix(f); });
  window.addEventListener('paste', (e) => {
    const item = [...(e.clipboardData?.items || [])].find(i => i.type.startsWith('image/'));
    if (item) runFix(item.getAsFile());
  });
  sampleBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    const samples = ['unnamed.jpg', '000000.jpg', '000001.jpg', '000002.jpg', '000003.jpg', 'commons_00041.jpg'];
    runSample('/static/samples/' + samples[Math.floor(Math.random() * samples.length)]);
  });
  document.querySelectorAll('.sample-chip, .try-example').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      const src = btn.getAttribute('data-sample');
      if (src) runSample(src);
    });
  });
  $('resetBtn')?.addEventListener('click', () => {
    resetResult();
    dropzone.scrollIntoView({ behavior: 'smooth', block: 'center' });
  });
  const copyBtn = $('copyBtn');
  if (copyBtn) copyBtn.addEventListener('click', async () => {
    if (!current) return;
    try { await navigator.clipboard.writeText(current.text); setStatus('Copied recovered text to clipboard.', 'ok'); }
    catch { setStatus('Copy failed — select the text manually.', 'error'); }
  });
})();
