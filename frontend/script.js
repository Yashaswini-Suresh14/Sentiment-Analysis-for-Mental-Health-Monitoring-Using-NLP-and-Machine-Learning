// Frontend JavaScript for Mental Health Sentiment Analysis Application

document.addEventListener('DOMContentLoaded', () => {
    // API Endpoint Configuration
    const API_URL = 'http://127.0.0.1:8000/predict';

    // In-memory Session State
    let sessionHistory = [];

    // DOM Elements
    const btnStartAnalysis = document.getElementById('btn-start-analysis');
    const analysisSection = document.getElementById('analysis-section');
    const textInput = document.getElementById('text-input');
    const currentCount = document.getElementById('current-count');
    const btnAnalyze = document.getElementById('btn-analyze');
    const btnClear = document.getElementById('btn-clear');
    const pillBtns = document.querySelectorAll('.pill-btn');
    
    const alertBanner = document.getElementById('alert-banner');
    const alertMessage = document.getElementById('alert-message');
    const loadingState = document.getElementById('loading-state');
    
    const resultSection = document.getElementById('result-section');
    const categoryBadge = document.getElementById('category-badge');
    const confidenceBox = document.getElementById('confidence-box');
    const confidenceValue = document.getElementById('confidence-value');
    const detectedCategoryText = document.getElementById('detected-category-text');
    const probabilitiesSection = document.getElementById('probabilities-section');
    const probabilitiesList = document.getElementById('probabilities-list');

    const historyList = document.getElementById('history-list');
    const btnClearHistory = document.getElementById('btn-clear-history');

    const statTotal = document.getElementById('stat-total');
    const statMode = document.getElementById('stat-mode');
    const statAvgConf = document.getElementById('stat-avg-conf');

    // 1. Hero CTA Smooth Scroll
    if (btnStartAnalysis && analysisSection) {
        btnStartAnalysis.addEventListener('click', () => {
            analysisSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
            textInput.focus();
        });
    }

    // 2. Character Counter & Input Listener
    textInput.addEventListener('input', () => {
        const length = textInput.value.length;
        currentCount.textContent = length;
        if (length > 0) {
            hideAlert();
        }
    });

    // 3. Example Statement Pills Handler
    pillBtns.forEach(pill => {
        pill.addEventListener('click', () => {
            const statement = pill.getAttribute('data-text');
            if (statement) {
                textInput.value = statement;
                currentCount.textContent = statement.length;
                hideAlert();
                textInput.focus();
            }
        });
    });

    // 4. Clear Button Handler
    btnClear.addEventListener('click', () => {
        textInput.value = '';
        currentCount.textContent = '0';
        hideAlert();
        hideResult();
        textInput.focus();
    });

    // 5. Analyze Button Handler
    btnAnalyze.addEventListener('click', async () => {
        const rawText = textInput.value;
        const text = rawText.trim();

        // Validation Checks
        if (!text) {
            showAlert('Please enter a statement before analyzing.');
            textInput.focus();
            return;
        }

        if (rawText.length > 2000) {
            showAlert('Statement exceeds the maximum allowed limit of 2000 characters.');
            return;
        }

        // Reset UI State for Loading
        hideAlert();
        hideResult();
        showLoading();

        try {
            const response = await fetch(API_URL, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ text: text }),
            });

            if (!response.ok) {
                const errorData = await response.json().catch(() => null);
                const detail = errorData && errorData.detail ? errorData.detail : 'Server error occurred.';
                throw new Error(detail);
            }

            const data = await response.json();
            hideLoading();
            renderResult(data);
            recordSessionHistory(text, data);

        } catch (error) {
            hideLoading();
            console.error('Fetch Error:', error);
            
            if (error.name === 'TypeError' || error.message.includes('Failed to fetch')) {
                showAlert('Unable to connect to the analysis server. Please make sure the FastAPI backend is running on http://127.0.0.1:8000.');
            } else {
                showAlert(`Analysis error: ${error.message}`);
            }
        }
    });

    // 6. Clear History Handler
    btnClearHistory.addEventListener('click', () => {
        sessionHistory = [];
        renderHistory();
        renderStats();
    });

    // --- Helper Functions ---

    function showAlert(msg) {
        alertMessage.textContent = msg;
        alertBanner.classList.remove('hidden');
    }

    function hideAlert() {
        alertBanner.classList.add('hidden');
    }

    function showLoading() {
        loadingState.classList.remove('hidden');
        btnAnalyze.disabled = true;
        btnAnalyze.style.opacity = '0.7';
    }

    function hideLoading() {
        loadingState.classList.add('hidden');
        btnAnalyze.disabled = false;
        btnAnalyze.style.opacity = '1';
    }

    function hideResult() {
        resultSection.classList.add('hidden');
    }

    function getCategoryBadgeClass(category) {
        const catLower = category.toLowerCase();
        if (catLower.includes('normal')) return 'badge-normal';
        if (catLower.includes('stress')) return 'badge-stress';
        if (catLower.includes('anxiety')) return 'badge-anxiety';
        if (catLower.includes('depression')) return 'badge-depression';
        if (catLower.includes('suicidal')) return 'badge-suicidal';
        if (catLower.includes('bipolar')) return 'badge-bipolar';
        if (catLower.includes('personality')) return 'badge-personality';
        return 'badge-normal';
    }

    function renderResult(data) {
        const category = data.prediction || 'Unknown';
        
        // Update category text and badge
        detectedCategoryText.textContent = category;
        categoryBadge.textContent = category;
        
        // Set Badge Styling
        categoryBadge.className = 'category-badge ' + getCategoryBadgeClass(category);

        // Update Confidence Score
        if (data.confidence !== undefined && data.confidence !== null) {
            confidenceValue.textContent = `${data.confidence.toFixed(2)}%`;
            confidenceBox.classList.remove('hidden');
        } else {
            confidenceBox.classList.add('hidden');
        }

        // Render Probabilities Distribution (Sorted Descending)
        if (data.probabilities && Object.keys(data.probabilities).length > 0) {
            probabilitiesList.innerHTML = '';
            
            // Sort categories by probability descending
            const sorted = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);

            sorted.forEach(([catName, probVal]) => {
                const row = document.createElement('div');
                row.className = 'prob-row';
                
                const isPredicted = catName.toLowerCase() === category.toLowerCase();
                const fillWidth = Math.max(probVal, 1.5); // min 1.5% visible width
                const badgeClass = getCategoryBadgeClass(catName);

                row.innerHTML = `
                    <div class="prob-header">
                        <span class="prob-name" style="${isPredicted ? 'font-weight:700; color:var(--text-primary);' : ''}">
                            ${catName} ${isPredicted ? '✓' : ''}
                        </span>
                        <span class="prob-val">${probVal.toFixed(2)}%</span>
                    </div>
                    <div class="prob-bar-bg">
                        <div class="prob-bar-fill" style="width: ${fillWidth}%; ${isPredicted ? 'background: var(--accent-color);' : 'background: rgba(255,255,255,0.25);'}"></div>
                    </div>
                `;
                probabilitiesList.appendChild(row);
            });

            probabilitiesSection.classList.remove('hidden');
        } else {
            probabilitiesSection.classList.add('hidden');
        }

        // Unhide result section and scroll smoothly into view
        resultSection.classList.remove('hidden');
        resultSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    // --- History & Statistics Functions ---

    function recordSessionHistory(inputText, data) {
        const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        const snippet = inputText.length > 45 ? inputText.substring(0, 45) + '...' : inputText;
        
        sessionHistory.unshift({
            time: timeStr,
            snippet: snippet,
            category: data.prediction,
            confidence: data.confidence !== undefined && data.confidence !== null ? data.confidence : 0
        });

        renderHistory();
        renderStats();
    }

    function renderHistory() {
        if (sessionHistory.length === 0) {
            historyList.innerHTML = `
                <div class="empty-history">
                    <p>No analyses performed in this session yet. Submit a text statement above to start recording history.</p>
                </div>
            `;
            return;
        }

        historyList.innerHTML = '';
        sessionHistory.forEach(item => {
            const el = document.createElement('div');
            el.className = 'history-item';
            const badgeClass = getCategoryBadgeClass(item.category);

            el.innerHTML = `
                <div class="history-details">
                    <span class="history-time">${item.time}</span>
                    <span class="history-text">"${escapeHtml(item.snippet)}"</span>
                </div>
                <div class="history-meta">
                    <span class="history-badge ${badgeClass}">${item.category}</span>
                    <span class="history-conf">${item.confidence.toFixed(2)}%</span>
                </div>
            `;
            historyList.appendChild(el);
        });
    }

    function renderStats() {
        if (sessionHistory.length === 0) {
            statTotal.textContent = '0';
            statMode.textContent = '—';
            statAvgConf.textContent = '—';
            return;
        }

        // Total count
        statTotal.textContent = sessionHistory.length;

        // Calculate Most Frequent Category
        const counts = {};
        let maxCount = 0;
        let modeCat = '—';

        sessionHistory.forEach(item => {
            counts[item.category] = (counts[item.category] || 0) + 1;
            if (counts[item.category] > maxCount) {
                maxCount = counts[item.category];
                modeCat = item.category;
            }
        });
        statMode.textContent = modeCat;

        // Calculate Average Confidence
        const sumConf = sessionHistory.reduce((acc, curr) => acc + curr.confidence, 0);
        const avgConf = sumConf / sessionHistory.length;
        statAvgConf.textContent = `${avgConf.toFixed(2)}%`;
    }

    function escapeHtml(text) {
        return text
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }
});
