// SECURA v2.0 State Management
let currentEmbedding = null;
let currentFile = null;
let lastClientData = null;
let isSecuraEnabled = true;

// DOM Elements
const securaToggle = document.getElementById('secura-toggle');
const securaStatus = document.getElementById('secura-status');
const fileInput = document.getElementById('file-input');
const imagePreview = document.getElementById('image-preview');
const extractBtn = document.getElementById('extract-btn');
const loadingExtract = document.getElementById('loading-extract');
const epsilonSlider = document.getElementById('epsilon-slider');
const epsilonValue = document.getElementById('epsilon-value');
const privacyIndicator = document.getElementById('privacy-indicator');
const inversionToggle = document.getElementById('inversion-toggle');
const federatedBtn = document.getElementById('federated-btn');
const auditBtn = document.getElementById('audit-btn');
const evaluateBtn = document.getElementById('evaluate-btn');
const accuracyGraph = document.getElementById('accuracy-graph');
const loadSampleBtn = document.getElementById('load-sample-btn');

// SECURA Toggle Logic
securaToggle.addEventListener('change', (e) => {
    isSecuraEnabled = e.target.checked;
    if (isSecuraEnabled) {
        securaStatus.textContent = "ACTIVE (Protected)";
        securaStatus.style.color = "#238636";
        log("SECURA Protection Layers ENABLED.", 'success');
    } else {
        securaStatus.textContent = "DISABLED (Insecure Mode)";
        securaStatus.style.color = "#da3633";
        log("WARNING: SECURA Protection Layers DISABLED. System vulnerable to inversion.", 'error');
    }
});

// Helper: Logger
function log(message, type = 'info') {
    const logPanel = document.getElementById('log-panel');
    const timestamp = new Date().toLocaleTimeString();
    const div = document.createElement('div');
    div.className = `log-entry log-${type}`;
    div.innerHTML = `<span class="log-time">[${timestamp}]</span> ${message}`;
    logPanel.prepend(div);
}

// Extraction
extractBtn.addEventListener('click', async () => {
    if (!currentFile) return alert("Upload an image.");
    try {
        loadingExtract.style.display = 'block';
        log("MobileFaceNet initializing for research-level extraction...", 'info');
        const data = await Api.extract(currentFile);
        currentEmbedding = data.embedding;
        federatedBtn.disabled = false;
        auditBtn.disabled = false;
        log(`Extraction complete. Model: MobileFaceNet (512-D).`, 'success');
    } catch (err) {
        log(`Error: ${err.message}`, 'error');
    } finally {
        loadingExtract.style.display = 'none';
    }
});

// Load Sample Logic
loadSampleBtn.addEventListener('click', async () => {
    try {
        log("Fetching research sample from LFW dataset...", 'info');
        const samples = await Api.getSamples(1);
        if (samples && samples.length > 0) {
            const sample = samples[0];
            imagePreview.src = `data:image/jpeg;base64,${sample.image}`;
            imagePreview.style.display = 'block';
            document.getElementById('upload-text').style.display = 'none';
            
            // Convert base64 to File object for extraction pipeline
            const byteCharacters = atob(sample.image);
            const byteNumbers = new Array(byteCharacters.length);
            for (let i = 0; i < byteCharacters.length; i++) {
                byteNumbers[i] = byteCharacters.charCodeAt(i);
            }
            const byteArray = new Uint8Array(byteNumbers);
            const blob = new Blob([byteArray], {type: 'image/jpeg'});
            currentFile = new File([blob], `${sample.name}.jpg`, {type: 'image/jpeg'});
            
            log(`Sample loaded: ${sample.name}. Auto-extracting...`, 'success');
            setTimeout(() => extractBtn.click(), 500);
        }
    } catch (err) {
        log(`Load Sample Error: ${err.message}`, 'error');
    }
});

// Epsilon Slider
epsilonSlider.addEventListener('input', (e) => {
    const val = parseFloat(e.target.value).toFixed(1);
    epsilonValue.textContent = val;
    privacyIndicator.textContent = val < 0.5 ? "Mechanism: Laplace" : "Mechanism: Gaussian";
});

// Federated Simulation
federatedBtn.addEventListener('click', async () => {
    if (!currentEmbedding) return;
    try {
        const epsilon = isSecuraEnabled ? parseFloat(epsilonSlider.value) : 0.01;
        log(`Starting Secure Aggregation simulation (Masked)...`, 'info');
        const data = await Api.federated(currentEmbedding, epsilon);
        lastClientData = data.clients;
        document.getElementById('metric-global-sim').textContent = data.global_similarity.toFixed(4);
        
        const tableBody = document.getElementById('client-table-body');
        tableBody.innerHTML = '';
        data.clients.forEach(c => {
            const row = `<tr><td>${c.client_id}</td><td>${c.noise_epsilon}</td><td>${c.similarity}</td><td>${c.reputation}</td></tr>`;
            tableBody.innerHTML += row;
        });
        log("Masks canceled out. Global model updated successfully.", 'success');
    } catch (err) {
        log(`Federation Error: ${err.message}`, 'error');
    }
});

// Security Audit
auditBtn.addEventListener('click', async () => {
    if (!currentEmbedding) return;
    try {
        log("Initiating Security Audit (Model Inversion & Inference)...", 'info');
        const isProtected = isSecuraEnabled && inversionToggle.checked;
        const results = await Api.securityAudit(currentEmbedding, isProtected, lastClientData);
        
        document.getElementById('audit-results').style.display = 'block';
        document.getElementById('metric-rfs').textContent = results.inversion.rfs.toFixed(4);
        
        const riskBadge = document.getElementById('metric-risk');
        riskBadge.textContent = results.inversion.success;
        riskBadge.className = `security-badge ${results.inversion.rfs > 0.6 ? 'badge-safe' : 'badge-risk'}`;
        
        log(`Audit Complete. RFS: ${results.inversion.rfs}. Status: ${results.inversion.success}`, 'info');
        if (results.inference) {
            log(`MIA Risk: ${results.inference.risk_level} (Confidence: ${results.inference.confidence}%)`, 'info');
        }
    } catch (err) {
        log(`Audit Error: ${err.message}`, 'error');
    }
});

// Privacy Experiment
evaluateBtn.addEventListener('click', async () => {
    if (!currentEmbedding) return alert("Extract embedding first.");
    try {
        log("Running Privacy vs Utility Experiment...", 'info');
        const data = await Api.evaluate(currentEmbedding);
        
        accuracyGraph.src = `data:image/png;base64,${data.graph}`;
        accuracyGraph.style.display = 'block';
        
        const table = document.getElementById('experiment-table');
        const body = document.getElementById('experiment-body');
        table.style.display = 'table';
        body.innerHTML = '';
        data.experiments.forEach(ex => {
            const row = `<tr><td>${ex.epsilon}</td><td>${ex.accuracy}</td><td>${ex.far}</td><td>${ex.frr}</td></tr>`;
            body.innerHTML += row;
        });
        log("Experiment table and tradeoff curve updated.", 'success');
    } catch (err) {
        log(`Experiment Error: ${err.message}`, 'error');
    }
});

// Export Logic
async function exportModel(format) {
    try {
        log(`Preparing ${format.toUpperCase()} export...`, 'info');
        const data = await Api.export(format);
        log(`Success: ${data.path}`, 'success');
        alert(`${format.toUpperCase()} export ready at: ${data.path}`);
    } catch (err) {
        log(`Export Error: ${err.message}`, 'error');
    }
}

// Initial UI
fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        currentFile = file;
        const reader = new FileReader();
        reader.onload = (ev) => {
            imagePreview.src = ev.target.result;
            imagePreview.style.display = 'block';
            document.getElementById('upload-text').style.display = 'none';
        };
        reader.readAsDataURL(file);
    }
});
log("SECURA v2.0 Research Framework Initialized.", 'info');
