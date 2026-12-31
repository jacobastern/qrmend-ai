(() => {
  const $ = (id) => document.getElementById(id);
  const dropzone = $('dropzone');
  const fileInput = $('fileInput');
  const pickBtn = $('pickBtn');
  const sampleBtn = $('sampleBtn');
  const statusEl = $('status');
  const resultEl = $('result');
  const processingEl = $('processing');
  const processingLabel = $('processingLabel');
  const processingTime = $('processingTime');
  const funnelImg = $('funnelImg');
  const funnelRepaired = $('funnelRepaired');
  const selectionEl = $('selection');
  const selectionThumb = $('selectionThumb');
  const selectionName = $('selectionName');
  const selectionSize = $('selectionSize');
  const recoverBtn = $('recoverBtn');
  const clearSelectionBtn = $('clearSelectionBtn');
  const consentCheckbox = $('consentCheckbox');
  const sampleRow = document.querySelector('.sample-row');
  if (!dropzone || !fileInput) return;

  let current = null;
  let pendingFile = null;
  let pendingUrl = null;
  let elapsedTimer = null;
  let startTs = 0;
  let busy = false;

  function setStatus(msg, cls = '') {
    if (!statusEl) return;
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

  function setBusy(on) {
    busy = on;
    dropzone.classList.toggle('busy', on);
    if (sampleRow) sampleRow.classList.toggle('busy', on);
    if (selectionEl) selectionEl.classList.toggle('busy', on);
    [pickBtn, sampleBtn, recoverBtn, clearSelectionBtn].forEach(btn => {
      if (btn) btn.disabled = on;
    });
  }

  function clearPendingUrl() {
    if (pendingUrl) {
      URL.revokeObjectURL(pendingUrl);
      pendingUrl = null;
    }
  }

  function clearSelection() {
    pendingFile = null;
    clearPendingUrl();
    if (selectionEl) selectionEl.hidden = true;
    if (processingEl) processingEl.hidden = true;
    dropzone.hidden = false;
    if (selectionThumb) selectionThumb.removeAttribute('src');
    fileInput.value = '';
    if (!busy) setStatus('');
  }

  function selectFile(file) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setStatus('Please choose an image file (PNG, JPG or WEBP).', 'error');
      return;
    }
    if (file.size > 12 * 1024 * 1024) {
      setStatus('Image is larger than 12 MB. Please resize or crop the QR code first.', 'error');
      return;
    }
    pendingFile = file;
    clearPendingUrl();
    pendingUrl = URL.createObjectURL(file);
    if (selectionThumb) selectionThumb.src = pendingUrl;
    if (selectionName) selectionName.textContent = file.name || 'pasted-image';
    if (selectionSize) selectionSize.textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB`;
    if (selectionEl) selectionEl.hidden = false;
    if (processingEl) processingEl.hidden = true;
    dropzone.hidden = true;
    if (resultEl) resultEl.hidden = true;
    current = null;
    setStatus('');
  }

  function startProgress() {
    dropzone.hidden = true;
    if (selectionEl) selectionEl.hidden = true;
    if (processingEl) processingEl.hidden = false;
    if (funnelImg && pendingUrl) funnelImg.src = pendingUrl;
    if (funnelRepaired && pendingUrl) funnelRepaired.src = pendingUrl;
    if (processingLabel) processingLabel.textContent = 'Decoding incoming QR code…';
    if (processingTime) processingTime.textContent = '0.0s';
    startTs = performance.now();
    elapsedTimer = setInterval(() => {
      const sec = (performance.now() - startTs) / 1000;
      if (processingTime) processingTime.textContent = `${sec.toFixed(1)}s`;
      if (sec >= 20 && processingLabel && processingLabel.textContent !== 'Still working — badly damaged codes can take a minute.') {
        processingLabel.textContent = 'Still working — badly damaged codes can take a minute.';
      }
    }, 100);
  }

  function stopProgress(success) {
    if (elapsedTimer) clearInterval(elapsedTimer);
    elapsedTimer = null;
    if (processingEl) processingEl.hidden = true;
    setBusy(false);
    if (!success) {
      if (pendingFile) {
        if (selectionEl) selectionEl.hidden = false;
        dropzone.hidden = true;
      } else {
        if (selectionEl) selectionEl.hidden = true;
        dropzone.hidden = false;
      }
    }
  }

  function resetResult() {
    current = null;
    if (resultEl) resultEl.hidden = true;
    if (processingEl) processingEl.hidden = true;
    if (consentCheckbox) consentCheckbox.checked = false;
    clearSelection();
    setBusy(false);
    setStatus('');
    fileInput.value = '';
  }

  async function runFix(file) {
    if (!file || busy) return;
    setBusy(true);
    setStatus('');
    if (resultEl) resultEl.hidden = true;
    startProgress();
    const origUrl = await readAsDataURL(file);
    const fd = new FormData();
    fd.append('file', file, file.name || 'qr.png');
    if (consentCheckbox && consentCheckbox.checked) fd.append('allow_improve', '1');
    try {
      const resp = await fetch('/api/fix', { method: 'POST', body: fd });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        stopProgress(false);
        setStatus(data.error || 'Could not recover this QR code. Try cropping closer, reducing glare, or uploading a sharper photo.', 'error');
        return;
      }
      stopProgress(true);
      current = data;
      if (consentCheckbox) consentCheckbox.checked = false;
      $('decodedText').textContent = data.text;
      $('origImg').src = origUrl;
      const setOutput = (imgId, dlId, b64) => {
        const imgEl = $(imgId);
        const dlEl = $(dlId);
        const card = imgEl.closest('.output-card');
        if (b64) {
          imgEl.src = 'data:image/png;base64,' + b64;
          dlEl.href = imgEl.src;
          card.hidden = false;
        } else {
          card.hidden = true;
        }
      };
      setOutput('repairedImg', 'dlRepaired', data.repaired_png);
      setOutput('freshImg', 'dlFresh', data.fresh_png);
      if (data.fresh_svg) {
        const svgBlob = new Blob([data.fresh_svg], { type: 'image/svg+xml' });
        $('dlSvg').href = URL.createObjectURL(svgBlob);
      }
      const openBtn = $('openLinkBtn');
      if (/^https?:\/\//i.test(data.text)) {
        openBtn.href = data.text;
        openBtn.hidden = false;
      } else {
        openBtn.hidden = true;
      }
      resultEl.hidden = false;
      setStatus('QR code recovered. Download the repaired photo or fresh QR code.', 'ok');
      resultEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    } catch (e) {
      stopProgress(false);
      setStatus('Network or server error while processing the image. Please try again.', 'error');
    }
  }

  async function runSample(path) {
    try {
      setStatus('');
      const resp = await fetch(path);
      const blob = await resp.blob();
      const name = path.split('/').pop() || 'sample.jpg';
      const type = blob.type || (name.endsWith('.png') ? 'image/png' : 'image/jpeg');
      const file = new File([blob], name, { type });
      document.getElementById('fixer')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      selectFile(file);
    } catch (err) {
      setStatus('Could not load sample image.', 'error');
    }
  }

  pickBtn?.addEventListener('click', (e) => { e.stopPropagation(); fileInput.click(); });
  dropzone.addEventListener('click', () => { if (!busy) fileInput.click(); });
  dropzone.addEventListener('keydown', (e) => {
    if (busy) return;
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
  });
  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) selectFile(fileInput.files[0]);
  });
  ['dragenter', 'dragover'].forEach(ev => dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    if (!busy) dropzone.classList.add('drag');
  }));
  ['dragleave', 'drop'].forEach(ev => dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove('drag');
  }));
  dropzone.addEventListener('drop', (e) => {
    if (busy) return;
    const f = e.dataTransfer?.files?.[0];
    if (f) selectFile(f);
  });
  window.addEventListener('paste', (e) => {
    if (busy) return;
    const item = [...(e.clipboardData?.items || [])].find(i => i.type.startsWith('image/'));
    if (item) selectFile(item.getAsFile());
  });
  sampleBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    if (busy) return;
    const samples = ['unnamed.jpg', '000001.jpg', 'commons_00041.jpg'];
    runSample('/static/samples/' + samples[Math.floor(Math.random() * samples.length)]);
  });
  document.querySelectorAll('.sample-chip').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      if (busy) return;
      const src = btn.getAttribute('data-sample');
      if (src) runSample(src);
    });
  });
  recoverBtn?.addEventListener('click', () => {
    if (pendingFile && !busy) runFix(pendingFile);
  });
  clearSelectionBtn?.addEventListener('click', () => {
    if (!busy) clearSelection();
  });
  $('resetBtn')?.addEventListener('click', () => {
    resetResult();
    dropzone.scrollIntoView({ behavior: 'smooth', block: 'center' });
  });
  const copyBtn = $('copyBtn');
  if (copyBtn) copyBtn.addEventListener('click', async () => {
    if (!current) return;
    try { await navigator.clipboard.writeText(current.text); setStatus('Copied recovered content to clipboard.', 'ok'); }
    catch { setStatus('Copy failed — select the text manually.', 'error'); }
  });

  // Click-to-zoom lightbox for all zoomable images
  const lightbox = $('lightbox');
  const lightboxImg = $('lightboxImg');
  const lightboxClose = $('lightboxClose');
  function openLightbox(img) {
    if (!lightbox || !lightboxImg) return;
    lightboxImg.src = img.currentSrc || img.src;
    lightboxImg.alt = img.alt || '';
    lightbox.hidden = false;
    document.body.style.overflow = 'hidden';
  }
  function closeLightbox() {
    if (!lightbox) return;
    lightbox.hidden = true;
    if (lightboxImg) lightboxImg.removeAttribute('src');
    document.body.style.overflow = '';
  }
  document.querySelectorAll('.specimen-flow img, .bench-highlight img, .output-card img').forEach(img => {
    img.setAttribute('tabindex', '0');
    img.setAttribute('role', 'button');
    img.addEventListener('click', (e) => { e.stopPropagation(); openLightbox(img); });
    img.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openLightbox(img); }
    });
  });
  lightbox?.addEventListener('click', (e) => { if (e.target === lightbox) closeLightbox(); });
  lightboxClose?.addEventListener('click', (e) => { e.stopPropagation(); closeLightbox(); });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && lightbox && !lightbox.hidden) closeLightbox();
  });
})();
