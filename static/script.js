// Update Status every 500ms
setInterval(updateStatus, 500);

async function updateStatus() {
    try {
        const response = await fetch('/api/status');
        const data = await response.json();

        // Update UI Mode
        if (data.mode === 'letter') {
            document.getElementById('btn-mode-letter').className = 'pricing-tab-selected';
            document.getElementById('btn-mode-word').className = 'pricing-tab-default';
        } else {
            document.getElementById('btn-mode-letter').className = 'pricing-tab-default';
            document.getElementById('btn-mode-word').className = 'pricing-tab-selected';
        }

        // Update Prediction
        const predElement = document.getElementById('current-prediction');
        const overlayElement = document.getElementById('overlay-prediction');
        const overlayLabel = document.getElementById('overlay-label');
        const overlayConf = document.getElementById('overlay-conf');
        
        if (data.current_prediction) {
            predElement.textContent = data.current_prediction;
            overlayElement.style.display = 'flex';
            overlayLabel.textContent = data.current_prediction;
            
            const confPct = Math.round(data.confidence * 100);
            overlayConf.textContent = `${confPct}%`;
            
            document.getElementById('confidence-fill').style.width = `${confPct}%`;
            
            // Ubah warna bar jika confidence tinggi
            if (confPct >= 80) {
                document.getElementById('confidence-fill').style.backgroundColor = 'var(--color-semantic-success)';
            } else {
                document.getElementById('confidence-fill').style.backgroundColor = 'var(--color-fin-orange)';
            }
        } else {
            predElement.textContent = '-';
            overlayElement.style.display = 'none';
            document.getElementById('confidence-fill').style.width = '0%';
        }

        // Update Text Results
        document.getElementById('current-word').textContent = data.current_word || '-';
        document.getElementById('history').textContent = data.history || '-';
        
        // Update Auto-Confirm state & progress
        const toggleInput = document.getElementById('auto-confirm-toggle');
        if (toggleInput.checked !== data.auto_confirm) {
            toggleInput.checked = data.auto_confirm;
        }
        
        const dwellContainer = document.getElementById('dwell-progress-container');
        if (data.auto_confirm) {
            dwellContainer.style.display = 'block';
            const dwellFill = document.getElementById('dwell-fill');
            dwellFill.style.width = `${data.dwell_progress}%`;
            if (data.dwell_progress >= 100) {
                dwellFill.style.backgroundColor = 'var(--color-semantic-success)';
            } else {
                dwellFill.style.backgroundColor = 'var(--color-fin-orange)';
            }
        } else {
            dwellContainer.style.display = 'none';
        }

    } catch (error) {
        console.error("Error fetching status:", error);
    }
}

async function changeMode(targetMode) {
    await fetch('/api/control', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({
            action: 'change_mode',
            mode: targetMode
        })
    });
    // Force immediate update
    updateStatus();
}

async function sendAction(actionType) {
    await fetch('/api/control', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({
            action: actionType
        })
    });
    updateStatus();
}

async function toggleAutoConfirm() {
    await sendAction('toggle_auto');
}

// Add Keyboard Support mapping to the actions
document.addEventListener('keydown', (event) => {
    // Only trigger if not typing in an input (though we don't have inputs yet)
    if (event.target.tagName === 'INPUT' || event.target.tagName === 'TEXTAREA') return;

    switch(event.key.toLowerCase()) {
        case ' ': // Space
            event.preventDefault(); // Prevent scrolling
            sendAction('space');
            break;
        case 'enter':
            sendAction('confirm');
            break;
        case 'backspace':
            sendAction('backspace');
            break;
        case 'c':
            sendAction('clear');
            break;
        case '1':
            changeMode('letter');
            break;
        case '2':
            changeMode('word');
            break;
    }
});
