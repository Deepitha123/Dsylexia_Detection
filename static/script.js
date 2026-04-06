const uploadZone = document.getElementById('uploadZone');
const fileInput = document.getElementById('fileInput');
const startBtn = document.getElementById('startBtn');
const readingPrompt = document.getElementById('readingPrompt');
const verdictRing = document.getElementById('verdictRing');
const featuresGrid = document.getElementById('featuresGrid');
const confidenceCircle = document.getElementById('confidenceCircle');
const confidenceText = document.getElementById('confidenceText');
const diagnosisText = document.getElementById('diagnosisText');
const printReportBtn = document.getElementById('printReportBtn');

const replayBtn = document.getElementById('replayBtn');
const replayModal = document.getElementById('replayModal');
const closeReplay = document.getElementById('closeReplay');
const replayDot = document.getElementById('replayDot');

let chartInstance = null;
let currentHistory = [];

// Handle Drag & Drop Upload (.pkl files)
uploadZone.addEventListener('click', () => fileInput.click());
uploadZone.addEventListener('dragover', (e) => { e.preventDefault(); uploadZone.style.borderColor = '#00F0FF'; });
uploadZone.addEventListener('dragleave', () => uploadZone.style.borderColor = '#9D00FF');
uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.style.borderColor = '#9D00FF';
    if(e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', (e) => {
    if(e.target.files.length) handleFile(e.target.files[0]);
});

function handleFile(file) {
    const formData = new FormData();
    formData.append('file', file);
    
    fetch('/api/upload_pkl', { method: 'POST', body: formData })
        .then(res => res.json())
        .then(data => {
            console.log("Uploaded successfully:", data);
            displayResults(data);
        })
        .catch(err => alert("Error uploading file."));
}

// Handle Record Button
startBtn.addEventListener('click', () => {
    fetch('/api/start_recording', {method: 'POST'})
        .then(() => {
            startBtn.innerText = "RECORDING (30s)...";
            startBtn.disabled = true;
            readingPrompt.classList.remove('hidden');
            
            let timeLeft = 30;
            const timer = setInterval(() => {
                startBtn.innerText = `RECORDING (${timeLeft}s)...`;
                timeLeft--;
                if(timeLeft < 0) {
                    clearInterval(timer);
                    startBtn.innerText = "ANALYZING...";
                    readingPrompt.classList.add('hidden');
                    // Give server 1.5s to finish encoding video
                    setTimeout(fetchResults, 1500); 
                }
            }, 1000);
        });
});

function fetchResults() {
    fetch('/api/get_results', {method: 'POST'})
        .then(res => res.json())
        .then(data => {
            startBtn.innerText = "START 30s TEST";
            startBtn.disabled = false;
            displayResults(data);
        });
}

function displayResults(data) {
    if(data.error) {
        alert("Error: " + data.error);
        return;
    }
    
    uploadZone.classList.add('hidden');
    verdictRing.classList.remove('hidden');
    featuresGrid.classList.remove('hidden');
    printReportBtn.classList.remove('hidden');
    
    currentHistory = data.history || [];
    
    // Only show replay if we have dense gaze coordinates
    if(currentHistory.length > 50) {
        replayBtn.classList.remove('hidden');
        drawChart(currentHistory);
    } else {
        replayBtn.classList.add('hidden');
    }

    const prob = data.confidence;
    const isDyslexic = data.prediction === 1;
    
    document.getElementById('f-fix').innerText = data.features.n_fix_trial.toFixed(0);
    document.getElementById('f-sac').innerText = data.features.n_sacc_trial.toFixed(0);
    // document.getElementById('f-reg').innerText = data.features.n_regress_trial.toFixed(0);
    document.getElementById('f-reg').innerText = data.features.n_within_line_regress_trial.toFixed(0);
    document.getElementById('f-dur').innerText = data.features.mean_fix_dur_trial.toFixed(0);
    
    const percentage = prob * 100;
    const displayColor = isDyslexic ? '#FF2E63' : '#00FF88';
    
    // If Dyslexia is detected, we show the likelihood as Dyslexia confidence, else Normal confidence
    const displayRingPerc = isDyslexic ? percentage : (100 - percentage);
    
    confidenceCircle.setAttribute('stroke', displayColor);
    confidenceCircle.setAttribute('stroke-dasharray', `${displayRingPerc}, 100`);
    confidenceText.textContent = `${displayRingPerc.toFixed(1)}%`;
    
    diagnosisText.innerText = isDyslexic ? "⚠ POSSIBLE DYSLEXIA" : "✓ NORMAL PATTERN";
    diagnosisText.style.color = displayColor;
}

function drawChart(history) {
    const ctx = document.getElementById('gazeChart').getContext('2d');
    if(chartInstance) chartInstance.destroy();
    
    const sampleRate = Math.max(1, Math.floor(history.length / 50));
    const dataPts = history.filter((_, i) => i % sampleRate === 0);
    
    chartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels: dataPts.map(d => (d.timestamp_ms/1000).toFixed(1) + 's'),
            datasets: [{
                label: 'Gaze X Velocity',
                data: dataPts.map(d => d.iris_x),
                borderColor: '#00F0FF',
                backgroundColor: 'rgba(0, 240, 255, 0.1)',
                borderWidth: 2,
                tension: 0.4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: {display: false} },
            scales: {
                x: { ticks: {color: '#8A9BB3'} },
                y: { ticks: {color: '#8A9BB3'}, reverse: true } // Reverse to map left-right screen naturally
            }
        }
    });
}

// Gaze Replay Logic
let replayInterval = null;

replayBtn.addEventListener('click', () => {
    replayModal.classList.remove('hidden');
    if(currentHistory.length === 0) return;
    
    let i = 0;
    const boxRect = document.querySelector('.replay-reading-box').getBoundingClientRect();
    
    replayInterval = setInterval(() => {
        if(i >= currentHistory.length || replayModal.classList.contains('hidden')) {
            clearInterval(replayInterval);
            return;
        }
        
        const point = currentHistory[i];
        
        // Ensure within bounds (margin 20px)
        const marginX = 40; 
        const marginY = 40;
        
        const xPerc = point.iris_ratio || (point.iris_x / 640);
        // Assuming iris_y average is ~240, let's clamp y to center for reading block layout
        // To make it look realistic over the text, we let X wander based on xPerc, 
        // and add slight noise to Y.
        
        const xPos = marginX + (xPerc * (boxRect.width - marginX * 2));
        const yPos = marginY + ( (boxRect.height * 0.4) + ((point.iris_y/480 - 0.5) * 60) );

        replayDot.style.left = `${Math.max(0, Math.min(xPos, boxRect.width-20))}px`;
        replayDot.style.top = `${Math.max(0, Math.min(yPos, boxRect.height-20))}px`;
        
        i += 1; 
    }, 33); // ~30 fps
});

closeReplay.addEventListener('click', () => {
    replayModal.classList.add('hidden');
    if(replayInterval) clearInterval(replayInterval);
});
