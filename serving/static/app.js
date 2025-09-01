
const fileInput = document.getElementById('file');
const preview = document.getElementById('preview');
const btn = document.getElementById('btn-ocr');
const textArea = document.getElementById('text');
const statusEl = document.getElementById('status');

fileInput.addEventListener('change', (e)=>{
  const file = e.target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  preview.src = url;
  textArea.value = '';
});

btn.addEventListener('click', async ()=>{
  const file = fileInput.files && fileInput.files[0];
  if (!file){ alert('Selecciona una imagen primero'); return; }
  btn.disabled = true; statusEl.textContent = 'Procesando...'; textArea.value='';
  try {
    const form = new FormData();
    form.append('file', file);
    // Usa endpoint por líneas (mejor para CIE). Si no existe, caerá al /ocr básico.
    let resp = await fetch('/ocr_lines', { method:'POST', body: form });
    if (resp.status===404){ resp = await fetch('/ocr', { method:'POST', body: form }); }
    const data = await resp.json();
    if (data.error){ throw new Error(data.error); }
    const txt = data.full_text || data.text || '';
    textArea.value = txt;
    statusEl.textContent = data.kind ? `Tipo: ${data.kind}` : 'OK';
  } catch(err){
    console.error(err);
    statusEl.textContent = 'Error: ' + err.message;
  } finally {
    btn.disabled = false;
  }
});
