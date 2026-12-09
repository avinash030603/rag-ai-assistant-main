import { useRef, useState } from "react";
import { deleteDocument, rebuildIndex, uploadPdf } from "../api/client";

function Upload({ documentsInfo, onDocumentsChanged }) {
  const fileInputRef = useRef(null);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [statusMsg, setStatusMsg] = useState(null);
  const [errorMsg, setErrorMsg] = useState(null);
  const [busyAction, setBusyAction] = useState(false);

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setStatusMsg(null);
    setErrorMsg(null);

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setErrorMsg("Only PDF files (.pdf) are supported.");
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    setUploading(true);
    setProgress(0);

    try {
      const data = await uploadPdf(file, setProgress);
      setStatusMsg(
        `${data.filename}: ${data.status} (${data.num_pages} page${data.num_pages === 1 ? "" : "s"})`
      );
      if (onDocumentsChanged) {
        await onDocumentsChanged();
      }
    } catch (err) {
      const detail =
        err?.response?.data?.detail ||
        err?.message ||
        "Failed to upload PDF.";
      setErrorMsg(detail);
    } finally {
      setUploading(false);
      setProgress(0);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  const handleDelete = async (filename) => {
    setErrorMsg(null);
    setStatusMsg(null);
    setBusyAction(true);
    try {
      const data = await deleteDocument(filename);
      setStatusMsg(data.message);
      if (onDocumentsChanged) {
        await onDocumentsChanged();
      }
    } catch (err) {
      setErrorMsg(err?.response?.data?.detail || "Failed to delete document.");
    } finally {
      setBusyAction(false);
    }
  };

  const handleRebuild = async () => {
    setErrorMsg(null);
    setStatusMsg(null);
    setBusyAction(true);
    try {
      const data = await rebuildIndex();
      setStatusMsg(data.status);
      if (onDocumentsChanged) {
        await onDocumentsChanged();
      }
    } catch (err) {
      setErrorMsg(err?.response?.data?.detail || "Failed to rebuild FAISS index.");
    } finally {
      setBusyAction(false);
    }
  };

  const docs = documentsInfo?.documents || [];

  return (
    <div className="bg-white border border-slate-200 rounded-xl shadow-sm p-5">
      <div className="flex items-center justify-between mb-3">
        <h2 className="text-lg font-semibold text-slate-800">
          Knowledge Base (PDFs)
        </h2>
        <span className="text-xs font-medium px-2.5 py-1 rounded-full bg-slate-100 text-slate-700">
          {documentsInfo?.total_documents ?? 0} docs ·{" "}
          {documentsInfo?.total_vectors ?? 0} vectors
        </span>
      </div>

      <label className="block border-2 border-dashed border-slate-300 hover:border-blue-400 rounded-lg p-4 text-center cursor-pointer transition bg-slate-50">
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,application/pdf"
          onChange={handleUpload}
          disabled={uploading || busyAction}
          className="hidden"
        />
        <p className="text-sm font-medium text-slate-700">
          {uploading
            ? `Uploading & indexing in FAISS... ${progress}%`
            : "Click to select a PDF document"}
        </p>
        <p className="text-xs text-slate-500 mt-1">
          Text will be extracted, chunked, embedded, and stored in FAISS
        </p>
      </label>

      {uploading && (
        <div className="w-full bg-slate-200 rounded-full h-2 mt-3 overflow-hidden">
          <div
            className="bg-blue-600 h-2 transition-all duration-200"
            style={{ width: `${Math.max(progress, 15)}%` }}
          />
        </div>
      )}

      {statusMsg && (
        <div className="mt-3 p-2.5 text-xs rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-800">
          {statusMsg}
        </div>
      )}

      {errorMsg && (
        <div className="mt-3 p-2.5 text-xs rounded-lg bg-red-50 border border-red-200 text-red-700">
          {errorMsg}
        </div>
      )}

      <div className="mt-4">
        <div className="flex items-center justify-between mb-2">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Indexed Documents
          </h3>
          {docs.length > 0 && (
            <button
              type="button"
              onClick={handleRebuild}
              disabled={uploading || busyAction}
              className="text-xs text-blue-600 hover:text-blue-800 disabled:text-slate-400 font-medium"
            >
              Rebuild Index
            </button>
          )}
        </div>

        {docs.length === 0 ? (
          <p className="text-xs text-slate-400 italic">
            No PDFs indexed yet. Upload a PDF to begin.
          </p>
        ) : (
          <ul className="space-y-2 max-h-60 overflow-y-auto pr-1">
            {docs.map((doc) => (
              <li
                key={doc.filename}
                className="flex items-center justify-between gap-2 text-xs bg-slate-50 border border-slate-200 rounded-lg px-3 py-2"
              >
                <div className="min-w-0">
                  <p className="font-medium text-slate-800 truncate">
                    {doc.filename}
                  </p>
                  <p className="text-slate-500">
                    {doc.num_pages} page{doc.num_pages === 1 ? "" : "s"} ·{" "}
                    {doc.num_chunks} chunks
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => handleDelete(doc.filename)}
                  disabled={uploading || busyAction}
                  className="text-red-600 hover:text-red-800 disabled:text-slate-400 font-medium shrink-0"
                >
                  Remove
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

export default Upload;
