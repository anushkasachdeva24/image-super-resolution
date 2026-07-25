import axios from "axios";

// Base URL for the FastAPI backend. Override via .env with VITE_API_URL
// when deploying to a different host.
const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
});

/**
 * Sends an image file to the backend /enhance endpoint and returns
 * the enhanced image plus quality metrics.
 *
 * @param {File} imageFile
 * @returns {Promise<{original_image: string, enhanced_image: string, psnr: number, ssim: number, processing_time_seconds: number}>}
 */
export async function enhanceImage(imageFile) {
  const formData = new FormData();
  formData.append("file", imageFile);

  try {
    const response = await apiClient.post("/enhance", formData, {
      headers: { "Content-Type": "multipart/form-data" },
    });
    return response.data;
  } catch (error) {
    // Surface a clean, user-friendly error message
    const backendMessage = error.response?.data?.detail;
    if (backendMessage) throw new Error(backendMessage);
    if (error.code === "ECONNABORTED") {
      throw new Error("The request timed out. Please try again.");
    }
    throw new Error(
      "Could not reach the server. Make sure the backend is running."
    );
  }
}
