const textarea = document.getElementById('news-text');
const charCount = document.getElementById('char-count');
const predictBtn = document.getElementById('predict-btn');
const retrainBtn = document.getElementById('retrain-btn'); // New button
const resultSection = document.getElementById('result-section');
const errorMessage = document.getElementById('error-message');
const warningMessage = document.getElementById('warning-message');
const loading = document.getElementById('loading');
const predictedCategory = document.getElementById('predicted-category');
const predictedProbability = document.getElementById('predicted-probability');
const probabilityChart = document.getElementById('probability-chart');

// --- New elements for training status ---
const trainingStatusSection = document.getElementById('training-status-section');
const trainingStatusMessage = document.getElementById('training-status-message');
let statusInterval; // To hold the setInterval ID

textarea.addEventListener('input', updateCharCount);

function updateCharCount() {
    const count = textarea.value.length;
    charCount.textContent = count;
    
    if (count > 9500) {
        charCount.style.color = '#dc3545';
    } else if (count > 8000) {
        charCount.style.color = '#ffc107';
    } else {
        charCount.style.color = '#666';
    }
}

async function handlePredict() {
    const text = textarea.value.trim();
    
    if (!text) {
        showError('请输入新闻内容');
        return;
    }
    
    setLoading(true);
    hideError();
    hideResult();
    
    try {
        const response = await fetch('/api/predict', { // <-- Updated endpoint
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: text })
        });
        
        const result = await response.json();
        
        if (result.success) {
            showResult(result.data); // <-- Pass the nested data object
        } else {
            showError(result.error || '预测失败，请稍后重试');
        }
    } catch (error) {
        showError('网络错误：' + error.message);
    } finally {
        setLoading(false);
    }
}

// --- New Functions for Incremental Training ---

async function handleRetrain() {
    const text = textarea.value.trim();
    if (!text) {
        showError('请输入需要用于训练的文本内容');
        return;
    }

    if (statusInterval) {
        showError('当前已有训练任务在进行中，请勿重复点击');
        return;
    }

    setLoading(true, true); // Disable both buttons
    hideError();
    hideResult();
    
    showTrainingStatus('info', '正在启动增量训练任务...');

    try {
        const response = await fetch('/api/retrain', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ texts: [text] }) // Send as a list
        });

        const result = await response.json();

        if (result.success) {
            // Start polling for status
            statusInterval = setInterval(pollTrainStatus, 2000);
        } else {
            showError(result.error || '启动训练失败');
            setLoading(false, true);
            hideTrainingStatus();
        }
    } catch (error) {
        showError('网络错误：' + error.message);
        setLoading(false, true);
        hideTrainingStatus();
    }
}

async function pollTrainStatus() {
    try {
        const response = await fetch('/api/train-status');
        const result = await response.json();

        if (result.success) {
            const status = result.data.status;
            const message = result.data.message;
            
            showTrainingStatus('info', message);

            if (status === 'finished') {
                clearInterval(statusInterval);
                statusInterval = null;
                showTrainingStatus('success', message + ' 模型即将自动重新加载...');
                await reloadModel();
                setLoading(false, true);
            } else if (status === 'error') {
                clearInterval(statusInterval);
                statusInterval = null;
                showError('训练失败: ' + message);
                hideTrainingStatus();
                setLoading(false, true);
            }
            // If status is 'training', do nothing and wait for the next poll
        }
    } catch (error) {
        clearInterval(statusInterval);
        statusInterval = null;
        showError('轮询训练状态时发生网络错误');
        hideTrainingStatus();
        setLoading(false, true);
    }
}

async function reloadModel() {
    try {
        const response = await fetch('/api/reload-model', { method: 'POST' });
        const result = await response.json();
        if(result.success) {
            showTrainingStatus('success', '模型已更新！现在可以进行新的预测了。');
        } else {
            showError('自动重载模型失败，请手动刷新页面。');
        }
    } catch (error) {
        showError('重载模型时发生网络错误。');
    }
}


function setLoading(isLoading, allButtons = false) {
    predictBtn.disabled = isLoading;
    predictBtn.textContent = isLoading ? '处理中...' : '预测分类';
    
    if (allButtons) {
        retrainBtn.disabled = isLoading;
    }
    
    if (isLoading) {
        loading.classList.remove('hidden');
    } else {
        loading.classList.add('hidden');
    }
}

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.classList.remove('hidden');
}

function hideError() {
    errorMessage.classList.add('hidden');
}

function hideResult() {
    resultSection.classList.add('hidden');
    // Also hide training status when starting a new prediction
    hideTrainingStatus();
}

function showResult(data) {
    if (data.warning) {
        warningMessage.textContent = data.warning;
        warningMessage.classList.remove('hidden');
    } else {
        warningMessage.classList.add('hidden');
    }
    
    predictedCategory.textContent = data.predicted_category;
    predictedProbability.textContent = `置信度：${(data.confidence * 100).toFixed(2)}%`;
    
    probabilityChart.innerHTML = '';
    
    data.all_probabilities.forEach((item, index) => {
        const itemDiv = document.createElement('div');
        itemDiv.className = 'probability-item';
        if (index === 0) {
            itemDiv.classList.add('top-item');
        }
        
        const categoryName = document.createElement('div');
        categoryName.className = 'category-name';
        categoryName.textContent = item.category;
        
        const percent = document.createElement('div');
        percent.className = 'probability-percent';
        percent.textContent = (item.probability * 100).toFixed(2) + '%';
        
        itemDiv.appendChild(categoryName);
        itemDiv.appendChild(percent);
        
        probabilityChart.appendChild(itemDiv);
        
        // Set a CSS custom property for the progress width.
        // This allows CSS to handle the animation.
        const percentage = item.probability * 100;
        setTimeout(() => {
            itemDiv.style.setProperty('--progress-width', percentage + '%');
        }, index * 50); // Stagger the animation start
    });
    
    resultSection.classList.remove('hidden');
    
    resultSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function showTrainingStatus(type, message) {
    trainingStatusMessage.textContent = message;
    trainingStatusSection.classList.remove('hidden');
    // You can add different styles based on type (e.g., 'info', 'success', 'error')
}

function hideTrainingStatus() {
    trainingStatusSection.classList.add('hidden');
}

