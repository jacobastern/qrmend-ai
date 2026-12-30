(() => {
  const $ = (id) => document.getElementById(id);
  const dropzone = $('dropzone');
  const fileInput = $('fileInput');
  const pickBtn = $('pickBtn');
  const sampleBtn = $('sampleBtn');
  const statusEl = $('status');
  const resultEl = $('result');
  if (!dropzone || !fileInput) return;

  let current = null;
  let lastFile = null;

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
    setStatus('Analyzing QR code with AI module recovery and Reed–Solomon decoding…');
    resultEl.hidden = true;
    const origUrl = await readAsDataURL(file);
    const fd = new FormData();
    fd.append('file', file, file.name || 'qr.png');
    try {
      const t0 = performance.now();
      const resp = await fetch('/api/fix', { method: 'POST', body: fd });
      const data = await resp.json();
      const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
      if (!resp.ok || !data.ok) {
        setStatus(data.error || 'Could not decode this QR code yet. Try cropping closer to the QR code, reducing glare, or uploading a sharper photo.', 'error');
        return;
      }
      current = data;
      $('decodedText').textContent = data.text;
      $('badges').innerHTML = [
        `Version ${data.version}`,
        `EC ${data.ec}`,
        `Mask ${data.mask}`,
        data.method ? `Engine: ${data.method}` : '',
        data.agent_steps ? `Agent steps: ${data.agent_steps}` : '',
        `${data.elapsed ? data.elapsed.toFixed(2) : elapsed}s`,
      ].filter(Boolean).map(t => `<span class="badge">${escapeHtml(t)}</span>`).join('');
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
      const svgBlob = new Blob([data.fresh_svg], { type: 'image/svg+xml' });
      $('dlSvg').href = URL.createObjectURL(svgBlob);
      const openBtn = $('openLinkBtn');
      if (/^https?:\/\//i.test(data.text)) {
        openBtn.href = data.text; openBtn.hidden = false;
      } else {
        openBtn.hidden = true;
      }
      resultEl.hidden = false;
      setStatus('QR code recovered. Download the repaired photo, clean crop, or fresh QR code.', 'ok');
      resultEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    } catch (e) {
      setStatus('Network or server error while processing the image. Please try again.', 'error');
    }
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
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
  sampleBtn.addEventListener('click', async (e) => {
    e.stopPropagation();
    const samples = ['unnamed.jpg', '000000.jpg', '000001.jpg', '000002.jpg', '000003.jpg'];
    const name = samples[Math.floor(Math.random() * samples.length)];
    try {
      setStatus('Loading sample damaged QR code…');
      const resp = await fetch('/static/samples/' + name);
      const blob = await resp.blob();
      runFix(new File([blob], name, { type: 'image/jpeg' }));
    } catch (err) {
      setStatus('Could not load sample image.', 'error');
    }
  });
  const copyBtn = $('copyBtn');
  if (copyBtn) copyBtn.addEventListener('click', async () => {
    if (!current) return;
    try { await navigator.clipboard.writeText(current.text); setStatus('Copied recovered text to clipboard.', 'ok'); }
    catch { setStatus('Copy failed — select the text manually.', 'error'); }
  });
})();
