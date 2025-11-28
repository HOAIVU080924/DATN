// API base URL
const API_BASE_URL = 'http://localhost:8000';

// DOM elements
const uploadBox = document.getElementById('uploadBox');
const imageInput = document.getElementById('imageInput');
const predictBtn = document.getElementById('predictBtn');
const resultsSection = document.getElementById('resultsSection');
const loading = document.getElementById('loading');
const errorDiv = document.getElementById('error');
const clfModelSelect = document.getElementById('clfModel');
const segModelSelect = document.getElementById('segModel');

// Image preview elements
const originalImage = document.getElementById('originalImage');
const maskImage = document.getElementById('maskImage');
const depthImage = document.getElementById('depthImage');

// Prediction elements
const className = document.getElementById('className');
const confidence = document.getElementById('confidence');
const totalVolume = document.getElementById('totalVolume');
const totalCalories = document.getElementById('totalCalories');
const calPerCm3 = document.getElementById('calPerCm3');
const clfModelUsed = document.getElementById('clfModelUsed');
const segModelUsed = document.getElementById('segModelUsed');

// Debug elements
const pixelCount = document.getElementById('pixelCount');
const pixelAreaMin = document.getElementById('pixelAreaMin');
const pixelAreaMax = document.getElementById('pixelAreaMax');
const pixelVolumeMin = document.getElementById('pixelVolumeMin');
const pixelVolumeMax = document.getElementById('pixelVolumeMax');

let selectedFile = null;

// Upload box click handler
uploadBox.addEventListener('click', () => {
    imageInput.click();
});

// Drag and drop handlers
uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.classList.add('dragover');
});

uploadBox.addEventListener('dragleave', () => {
    uploadBox.classList.remove('dragover');
});

uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadBox.classList.remove('dragover');
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileSelect(files[0]);
    }
});

// File input change handler
imageInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelect(e.target.files[0]);
    }
});

// Handle file selection
function handleFileSelect(file) {
    if (!file.type.startsWith('image/')) {
        showError('Please select an image file');
        return;
    }

    selectedFile = file;
    predictBtn.disabled = false;

    // Preview image
    const reader = new FileReader();
    reader.onload = (e) => {
        originalImage.src = e.target.result;
        resultsSection.style.display = 'none';
    };
    reader.readAsDataURL(file);
}

// Predict button click handler
predictBtn.addEventListener('click', async () => {
    if (!selectedFile) {
        showError('Please select an image first');
        return;
    }

    await predict(selectedFile);
});

// Predict function
async function predict(file) {
    // Show loading
    loading.style.display = 'flex';
    errorDiv.style.display = 'none';
    resultsSection.style.display = 'none';
    predictBtn.disabled = true;

    try {
        // Create form data
        const formData = new FormData();
        formData.append('file', file);
        formData.append('clf_model', clfModelSelect.value);
        formData.append('seg_model', segModelSelect.value);

        // Call API
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Prediction failed');
        }

        const data = await response.json();

        // Display results
        displayResults(data);

    } catch (err) {
        showError(`Error: ${err.message}`);
    } finally {
        loading.style.display = 'none';
        predictBtn.disabled = false;
    }
}

// Display results
function displayResults(data) {
    // Update predictions
    className.textContent = data.class_name || '-';
    confidence.textContent = data.confidence ? `${(data.confidence * 100).toFixed(2)}%` : '-';
    totalVolume.textContent = data.total_volume ? `${data.total_volume.toFixed(2)} cm³` : '-';
    totalCalories.textContent = data.total_calories ? `${data.total_calories.toFixed(2)} kcal` : '-';
    calPerCm3.textContent = data.cal_per_cm3 ? `${data.cal_per_cm3.toFixed(2)} kcal/cm³` : '-';

    // Models used
    if (data.classification_model) {
        clfModelUsed.textContent = data.classification_model;
    } else {
        clfModelUsed.textContent = '-';
    }
    if (data.segmentation_model) {
        segModelUsed.textContent = data.segmentation_model;
    } else {
        segModelUsed.textContent = '-';
    }

    // Update debug info
    if (data.debug) {
        pixelCount.textContent = data.debug.pixel_count?.toLocaleString() || '-';
        pixelAreaMin.textContent = data.debug.pixel_area_min ? `${data.debug.pixel_area_min.toFixed(4)} cm²` : '-';
        pixelAreaMax.textContent = data.debug.pixel_area_max ? `${data.debug.pixel_area_max.toFixed(4)} cm²` : '-';
        pixelVolumeMin.textContent = data.debug.pixel_volume_min ? `${data.debug.pixel_volume_min.toFixed(4)} cm³` : '-';
        pixelVolumeMax.textContent = data.debug.pixel_volume_max ? `${data.debug.pixel_volume_max.toFixed(4)} cm³` : '-';
    }

    // Load mask and depth images
    if (data.mask_url) {
        maskImage.src = `${API_BASE_URL}${data.mask_url}`;
    }
    if (data.depth_url) {
        depthImage.src = `${API_BASE_URL}${data.depth_url}`;
    }

    // Show results
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// Show error
function showError(message) {
    errorDiv.textContent = message;
    errorDiv.style.display = 'block';
    setTimeout(() => {
        errorDiv.style.display = 'none';
    }, 5000);
}

