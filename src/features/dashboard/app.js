const API_BASE = 'http://localhost:8000/api/v1';

// Elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const loading = document.getElementById('loading');
const resultsSection = document.getElementById('resultsSection');

let selectedFile = null;

// Upload interactions
uploadArea.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        selectedFile = e.target.files[0];
        uploadArea.querySelector('p').textContent = `Selected: ${selectedFile.name}`;
        analyzeBtn.disabled = false;
    }
});

// Drag and drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragging');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragging');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragging');
    
    if (e.dataTransfer.files.length > 0) {
        selectedFile = e.dataTransfer.files[0];
        fileInput.files = e.dataTransfer.files;
        uploadArea.querySelector('p').textContent = `Selected: ${selectedFile.name}`;
        analyzeBtn.disabled = false;
    }
});

// Analyze
analyzeBtn.addEventListener('click', async () => {
    if (!selectedFile) return;
    
    const formData = new FormData();
    formData.append('file', selectedFile);
    
    const context = {
        hour: parseInt(document.getElementById('hour').value),
        location_type: document.getElementById('location').value,
        user_sensitivity: document.getElementById('sensitivity').value
    };
    
    formData.append('context', JSON.stringify(context));
    
    // Show loading
    analyzeBtn.disabled = true;
    loading.style.display = 'block';
    resultsSection.style.display = 'none';
    
    try {
        const response = await fetch(`${API_BASE}/analyze-file`, {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Analysis failed');
        }
        
        const result = await response.json();
        displayResults(result);
        
    } catch (error) {
        alert(`Error: ${error.message}\n\nMake sure the API server is running:\npython -m src.main`);
    } finally {
        loading.style.display = 'none';
        analyzeBtn.disabled = false;
    }
});

function displayResults(result) {
    // Score
    document.getElementById('scoreValue').textContent = result.cognitive_load_score.toFixed(1);
    document.getElementById('confidence').textContent = `±${result.confidence_interval.toFixed(1)}`;
    document.getElementById('anomaly').textContent = result.is_anomaly ? 
        `Yes (${result.anomaly_severity})` : 'No';
    document.getElementById('modelVersion').textContent = result.model_version;
    
    // Update score circle color
    const scoreCircle = document.querySelector('.score-circle');
    const score = result.cognitive_load_score;
    if (score < 4) {
        scoreCircle.style.background = 'linear-gradient(135deg, var(--success), hsl(140, 60%, 55%))';
    } else if (score < 7) {
        scoreCircle.style.background = 'linear-gradient(135deg, var(--warning), hsl(40, 90%, 65%))';
    } else {
        scoreCircle.style.background = 'linear-gradient(135deg, var(--danger), hsl(0, 70%, 65%))';
    }
    
    // Top factors
    const factorsList = document.getElementById('factorsList');
    factorsList.innerHTML = '';
    
    result.top_factors.forEach(factor => {
        const factorDiv = document.createElement('div');
        factorDiv.className = 'factor-bar';
        
        const percentage = (factor.impact * 100).toFixed(0);
        
        factorDiv.innerHTML = `
            <div class="factor-header">
                <span class="factor-name">${formatFeatureName(factor.feature)}</span>
                <span class="factor-impact">${percentage}%</span>
            </div>
            <div class="factor-progress">
                <div class="factor-fill" style="width: ${percentage}%"></div>
            </div>
        `;
        
        factorsList.appendChild(factorDiv);
    });
    
    // Interpretation
    const interpretation = generateInterpretation(result);
    document.getElementById('interpretationText').textContent = interpretation;
    
    // Show results
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth' });
}

function formatFeatureName(name) {
    // Convert snake_case to Title Case
    return name
        .split('_')
        .map(word => word.charAt(0).toUpperCase() + word.slice(1))
        .join(' ');
}

function generateInterpretation(result) {
    const score = result.cognitive_load_score;
    
    let interpretation = '';
    
    if (score < 3) {
        interpretation = 'This environment has a low cognitive load. ';
        interpretation += 'The soundscape is likely restorative and promotes mental wellbeing. ';
        interpretation += 'Ideal for relaxation, focus work, or stress recovery.';
    } else if (score < 5) {
        interpretation = 'This environment has a moderate-low cognitive load. ';
        interpretation += 'The sounds are generally manageable and should not significantly impact mental performance. ';
        interpretation += 'Suitable for most daily activities.';
    } else if (score < 7) {
        interpretation = 'This environment has a moderate-high cognitive load. ';
        interpretation += 'The soundscape may begin to cause distraction or mild stress, especially during prolonged exposure. ';
        interpretation += 'Consider noise-canceling headphones for focused tasks.';
    } else {
        interpretation = 'This environment has a high cognitive load. ';
        interpretation += 'The soundscape is likely to cause significant stress and mental fatigue. ';
        interpretation += 'Recommend finding quieter alternatives or taking regular breaks.';
    }
    
    if (result.is_anomaly) {
        interpretation += ` Note: An acoustic anomaly was detected (severity: ${result.anomaly_severity}), `;
        interpretation += 'indicating an unusual or disruptive sound event.';
    }
    
    return interpretation;
}
