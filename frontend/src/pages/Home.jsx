import { useCallback, useEffect, useState } from "react";
import { checkHealth, fetchDocuments } from "../api/client";
import ChatBox from "../components/ChatBox";
import Upload from "../components/Upload";

function Home() {
  const [documentsInfo, setDocumentsInfo] = useState(null);
  const [backendStatus, setBackendStatus] = useState("checking");

  const refreshDocuments = useCallback(async () => {
    try {
      const [health, docs] = await Promise.all([
        checkHealth(),
        fetchDocuments(),
      ]);
      setBackendStatus(health.status === "healthy" ? "connected" : "error");
      setDocumentsInfo(docs);
    } catch (err) {
      console.error("Backend check failed:", err);
      setBackendStatus("disconnected");
    }
  }, []);

  useEffect(() => {
    let active = true;
    const init = async () => {
      try {
        const [health, docs] = await Promise.all([
          checkHealth(),
          fetchDocuments(),
        ]);
        if (!active) return;
        setBackendStatus(health.status === "healthy" ? "connected" : "error");
        setDocumentsInfo(docs);
      } catch (err) {
        if (!active) return;
        console.error("Backend check failed:", err);
        setBackendStatus("disconnected");
      }
    };
    init();
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="min-h-screen bg-slate-100 py-8 px-4">
      <div className="max-w-6xl mx-auto">
        <header className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-6">
          <div>
            <h1 className="text-2xl font-bold text-slate-900">
              RAG AI Assistant
            </h1>
            <p className="text-sm text-slate-600">
              Upload PDFs, search semantically with FAISS, and generate grounded answers with FLAN-T5
            </p>
          </div>
          <span
            className={`inline-flex items-center self-start sm:self-auto text-xs font-medium px-3 py-1.5 rounded-full ${
              backendStatus === "connected"
                ? "bg-emerald-100 text-emerald-800"
                : backendStatus === "checking"
                ? "bg-amber-100 text-amber-800"
                : "bg-red-100 text-red-800"
            }`}
          >
            Backend:{" "}
            {backendStatus === "connected"
              ? "Connected"
              : backendStatus === "checking"
              ? "Connecting..."
              : "Disconnected"}
          </span>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-4">
            <Upload
              documentsInfo={documentsInfo}
              onDocumentsChanged={refreshDocuments}
            />
          </div>
          <div className="lg:col-span-8">
            <ChatBox totalDocuments={documentsInfo?.total_documents ?? 0} />
          </div>
        </div>
      </div>
    </div>
  );
}

export default Home;
