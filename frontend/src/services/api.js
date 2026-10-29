const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api';

/**
 * Upload an image of a plant leaf for disease detection.
 * @param {File} file 
 * @returns {Promise<Object>} Detection results
 */
export async function detectPlantDisease(file) {
  const formData = new FormData();
  formData.append('file', file);

  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    let errorMsg = 'Failed to analyze plant image.';
    try {
      const errorData = await response.json();
      if (errorData.detail) errorMsg = errorData.detail;
    } catch (_) {
      // ignore json parse failure
    }
    throw new Error(errorMsg);
  }

  return response.json();
}

/**
 * Ping backend health endpoint
 */
export async function checkBackendHealth() {
  try {
    const res = await fetch(`${API_BASE_URL}/health`);
    return res.ok;
  } catch (error) {
    return false;
  }
}

