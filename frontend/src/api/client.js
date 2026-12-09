import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "/api",
  timeout: 120000,
});

export const checkHealth = async () => {
  const res = await api.get("/health");
  return res.data;
};

export const uploadPdf = async (file, onProgress) => {
  const formData = new FormData();
  formData.append("file", file);
  const res = await api.post("/upload", formData, {
    headers: { "Content-Type": "multipart/form-data" },
    onUploadProgress: (evt) => {
      if (evt.total && onProgress) {
        onProgress(Math.round((evt.loaded * 100) / evt.total));
      }
    },
  });
  return res.data;
};

export const fetchDocuments = async () => {
  const res = await api.get("/documents");
  return res.data;
};

export const deleteDocument = async (filename) => {
  const res = await api.delete(`/documents/${encodeURIComponent(filename)}`);
  return res.data;
};

export const rebuildIndex = async () => {
  const res = await api.post("/documents/rebuild");
  return res.data;
};

export const askQuestion = async (question) => {
  const res = await api.post("/chat", { question });
  return res.data;
};

export const fetchHistory = async (limit = 50) => {
  const res = await api.get("/history", { params: { limit } });
  return res.data;
};

export default api;
