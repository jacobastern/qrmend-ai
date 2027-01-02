(() => {
  const $ = (id) => document.getElementById(id);
  const dropzone = $('dropzone');
  const fileInput = $('fileInput');
  const pickBtn = $('pickBtn');
  const sampleBtn = $('sampleBtn');
  const statusEl = $('status');
  const flowEl = $('flow');
  const resetBtn = $('resetBtn');
  const processingLabel = $('processingLabel');
  const processingNote = $('processingNote');
  const workPhoto = $('workPhoto');
  const workHalo = $('workHalo');
  const canvas = $('flight');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let flight, finishTimer;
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
  let phaseTimer = null;
  let startTs = 0;
  let busy = false;

  function endFlight() {
    clearTimeout(finishTimer);
    flight?.stop();
    flight = null;
    canvas.classList.remove('flying');
  }

  function setStatus(msg, cls = '') {
    if (!statusEl) return;
    statusEl.textContent = msg;
    statusEl.className = 'tool-status ' + cls;
  }

  function setBusy(on) {
    busy = on;
    dropzone.classList.toggle('busy', on);
    if (sampleRow) sampleRow.classList.toggle('busy', on);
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

  function setFlowIdle() {
    if (!flowEl) return;
    endFlight();
    if (phaseTimer) clearTimeout(phaseTimer);
    phaseTimer = null;
    flowEl.hidden = false;
    flowEl.classList.remove('is-working', 'phase-2', 'is-done');
    flowEl.classList.add('is-idle');
    recoverBtn.hidden = false;
    recoverBtn.disabled = false;
    clearSelectionBtn.hidden = false;
    clearSelectionBtn.disabled = false;
    consentCheckbox.closest('label').hidden = false;
    selectionEl.classList.remove('completed');
    flowEl.querySelectorAll('.flow-loading').forEach(el => { el.hidden = false; });
    flowEl.querySelectorAll('.flow-populated').forEach(el => { el.hidden = true; });
    resetBtn.hidden = true;
    if (processingLabel) processingLabel.textContent = 'Recovery preview';
    if (processingNote) processingNote.hidden = false;
  }

  function resetFlowLoading() {
    if (!flowEl) return;
    flowEl.hidden = false;
    flowEl.classList.remove('is-done', 'is-idle');
    flowEl.querySelectorAll('.flow-loading').forEach(el => { el.hidden = false; });
    flowEl.querySelectorAll('.flow-populated').forEach(el => { el.hidden = true; });
    resetBtn.hidden = true;
    if (processingLabel) processingLabel.textContent = 'Decoding incoming QR code…';
    if (processingNote) processingNote.hidden = false;
  }

  function clearSelection() {
    if (busy) return;
    pendingFile = null;
    current = null;
    consentCheckbox.checked = false;
    clearPendingUrl();
    if (selectionEl) selectionEl.hidden = true;
    setFlowIdle();
    dropzone.hidden = false;
    workPhoto.removeAttribute('src');
    if (selectionThumb) selectionThumb.removeAttribute('src');
    fileInput.value = '';
    if (!busy) setStatus('');
  }

  function selectFile(file) {
    if (!file || busy) return;
    consentCheckbox.checked = false;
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
    setFlowIdle();
    dropzone.hidden = true;
    current = null;
    setStatus('');
  }

  function startProgress() {
    endFlight();
    if (phaseTimer) clearTimeout(phaseTimer);
    phaseTimer = null;
    if (flowEl) {
      resetFlowLoading();
      flowEl.hidden = false;
      flowEl.classList.add('is-working');
      if (workPhoto && pendingUrl) workPhoto.src = pendingUrl;
      const bounds = flowEl.getBoundingClientRect();
      const top = innerWidth > 940 ? 96 : 8;
      if (bounds.bottom > innerHeight-8 || bounds.top < top) {
        const offset = Math.max(top, (innerHeight-bounds.height+top)/2);
        window.scrollBy({ top: bounds.top-offset, behavior: reduced.matches ? 'instant' : 'smooth' });
      }
      if (!reduced.matches && window.angelFlight && canvas.getContext('2d')) {
        flight = window.angelFlight(canvas, () => {
          const r = workHalo.getBoundingClientRect();
          return [r.left+r.width/2,r.top+r.height/2,r.width/2];
        }, resume => {
          applyDoneState();
          requestAnimationFrame(() => requestAnimationFrame(resume));
        }, endFlight);
      }
      phaseTimer = setTimeout(() => {
        if (flowEl && flowEl.classList.contains('is-working')) flowEl.classList.add('phase-2');
      }, 1000);
    }
    startTs = performance.now();
    elapsedTimer = setTimeout(() => {
      processingLabel.textContent = 'Still working on this photo…';
    }, 20000);
  }

  function applyDoneState() {
    if (elapsedTimer) clearTimeout(elapsedTimer);
    if (phaseTimer) clearTimeout(phaseTimer);
    elapsedTimer = null;
    phaseTimer = null;
    if (flowEl) {
      flowEl.classList.remove('is-idle', 'is-working', 'phase-2');
      flowEl.classList.add('is-done');
      flowEl.querySelectorAll('.flow-loading').forEach(el => { el.hidden = true; });
      flowEl.querySelectorAll('.flow-populated').forEach(el => { el.hidden = false; });
    }
    resetBtn.hidden = false;
    if (processingLabel) processingLabel.textContent = 'Recovered';
    if (processingNote) processingNote.hidden = true;
    setBusy(false);
    recoverBtn.hidden = false;
    recoverBtn.disabled = true;
    clearSelectionBtn.hidden = false;
    clearSelectionBtn.disabled = false;
    consentCheckbox.closest('label').hidden = true;
    selectionEl.classList.add('completed');
  }

  function finishFlowSuccess() {
    clearTimeout(elapsedTimer);
    if (!flight || reduced.matches) {
      endFlight();
      applyDoneState();
      return;
    }
    // Let the initial scroll and crossfade settle even on local/cache hits.
    finishTimer = setTimeout(() => {
      canvas.classList.add('flying');
      flight.launch();
      finishTimer = setTimeout(() => { applyDoneState(); endFlight(); }, 4500);
    }, Math.max(0, 1100 - (performance.now()-startTs)));
  }

  reduced.addEventListener('change', () => {
    if (!reduced.matches) return;
    endFlight();
    if (busy && current) applyDoneState();
  });

  function failFlow() {
    if (elapsedTimer) clearTimeout(elapsedTimer);
    elapsedTimer = null;
    setFlowIdle();
    setBusy(false);
  }

  function resetResult() {
    clearSelection();
  }

  async function runFix(file) {
    if (!file || busy) return;
    current = null;
    setBusy(true);
    setStatus('');
    startProgress();
    const fd = new FormData();
    fd.append('file', file, file.name || 'qr.png');
    if (consentCheckbox && consentCheckbox.checked) fd.append('allow_improve', '1');
    try {
      const resp = await fetch('/api/fix', { method: 'POST', body: fd });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        failFlow();
        setStatus(data.error || 'Could not recover this QR code. Try cropping closer, reducing glare, or uploading a sharper photo.', 'error');
        return;
      }
      current = data;
      if (consentCheckbox) consentCheckbox.checked = false;
      $('decodedText').textContent = data.text;
      const setOutput = (imgId, dlId, b64) => {
        const imgEl = $(imgId);
        const dlEl = $(dlId);
        if (!imgEl || !dlEl) return;
        if (b64) {
          imgEl.src = 'data:image/png;base64,' + b64;
          dlEl.href = imgEl.src;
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
      $('openLinkBtn').closest('.flow-populated').querySelector('.link-warning').hidden = openBtn.hidden;
      await Promise.allSettled([$('repairedImg').decode(), $('freshImg').decode()]);
      finishFlowSuccess();
      setStatus('');
    } catch (e) {
      failFlow();
      setStatus('Network or server error while processing the image. Please try again.', 'error');
    }
  }

  async function runSample(path) {
    try {
      setStatus('');
      const resp = await fetch(path);
      const blob = await resp.blob();
      const name = (path.split('/').pop() || 'sample.jpg').split('?')[0];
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
  document.querySelectorAll('.sample-chip, .try-example').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      if (busy) return;
      const src = btn.getAttribute('data-sample');
      if (src) runSample(src);
    });
  });
  recoverBtn?.addEventListener('click', () => {
    if (pendingFile && !busy && !current) runFix(pendingFile);
  });
  clearSelectionBtn?.addEventListener('click', () => {
    if (!busy) clearSelection();
  });
  $('resetBtn')?.addEventListener('click', () => {
    resetResult();
    dropzone.scrollIntoView({ behavior: reduced.matches ? 'instant' : 'smooth', block: 'center' });
  });
  const copyBtn = $('copyBtn');
  if (copyBtn) copyBtn.addEventListener('click', async () => {
    if (!current) return;
    try { await navigator.clipboard.writeText(current.text); setStatus('Copied recovered content to clipboard.', 'ok'); }
    catch { setStatus('Copy failed — select the text manually.', 'error'); }
  });

  // Click-to-zoom lightbox for all zoomable images, with arrow-key example navigation
  const lightbox = $('lightbox');
  const lightboxImg = $('lightboxImg');
  const lightboxClose = $('lightboxClose');
  const lightboxCount = $('lightboxCount');
  let lightboxGroup = [];
  let lightboxIndex = 0;

  function showLightboxImage(img) {
    if (!lightboxImg) return;
    lightboxImg.src = img.currentSrc || img.src;
    lightboxImg.alt = img.alt || '';
    if (lightboxCount) {
      lightboxCount.textContent = lightboxGroup.length > 1 ? `${lightboxIndex + 1} / ${lightboxGroup.length}` : '';
    }
  }

  function openLightbox(img) {
    if (busy || !lightbox || !lightboxImg) return;
    const example = img.closest('.specimen-flow');
    lightboxGroup = example ? [...example.querySelectorAll('img')] : [img];
    lightboxIndex = Math.max(0, lightboxGroup.indexOf(img));
    showLightboxImage(img);
    lightbox.hidden = false;
    document.body.style.overflow = 'hidden';
  }

  function closeLightbox() {
    if (!lightbox) return;
    lightbox.hidden = true;
    lightboxGroup = [];
    lightboxIndex = 0;
    if (lightboxImg) lightboxImg.removeAttribute('src');
    if (lightboxCount) lightboxCount.textContent = '';
    document.body.style.overflow = '';
  }

  function stepLightbox(delta) {
    if (!lightbox || lightbox.hidden || lightboxGroup.length < 2) return;
    lightboxIndex = (lightboxIndex + delta + lightboxGroup.length) % lightboxGroup.length;
    showLightboxImage(lightboxGroup[lightboxIndex]);
  }

  document.querySelectorAll('.specimen-flow img, .bench-highlight img, .flow-card img, #selectionThumb').forEach(img => {
    img.setAttribute('tabindex', '0');
    img.setAttribute('role', 'button');
    img.addEventListener('click', (e) => { e.stopPropagation(); openLightbox(img); });
    img.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openLightbox(img); return; }
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        const example = img.closest('.specimen-flow');
        if (!example) return;
        const imgs = [...example.querySelectorAll('img')];
        const i = imgs.indexOf(img);
        if (i < 0) return;
        e.preventDefault();
        imgs[(i + (e.key === 'ArrowRight' ? 1 : -1) + imgs.length) % imgs.length].focus();
      }
    });
  });
  lightbox?.addEventListener('click', (e) => { if (e.target === lightbox) closeLightbox(); });
  lightboxClose?.addEventListener('click', (e) => { e.stopPropagation(); closeLightbox(); });
  document.addEventListener('keydown', (e) => {
    if (!lightbox || lightbox.hidden) return;
    if (e.key === 'Escape') closeLightbox();
    else if (e.key === 'ArrowLeft') { e.preventDefault(); stepLightbox(-1); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); stepLightbox(1); }
  });

  setFlowIdle();
})();
