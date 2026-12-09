import { useEffect, useRef, useState } from "react";
import { askQuestion, fetchHistory } from "../api/client";
import Message from "./Message";

function ChatBox({ totalDocuments }) {
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState(null);
  const bottomRef = useRef(null);

  useEffect(() => {
    let active = true;
    const loadHistory = async () => {
      try {
        const items = await fetchHistory(50);
        if (!active) return;
        // Backend returns newest first; reverse for chronological display
        const chronological = [...items].reverse().flatMap((item) => [
          {
            role: "user",
            text: item.question,
            timestamp: item.created_at,
          },
          {
            role: "assistant",
            text: item.answer,
            sourceText: item.source,
            timestamp: item.created_at,
          },
        ]);
        setMessages(chronological);
      } catch (err) {
        if (active) {
          console.error("Failed to load chat history:", err);
        }
      } finally {
        if (active) setHistoryLoading(false);
      }
    };
    loadHistory();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const sendQuestion = async (e) => {
    if (e) e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || loading) return;

    setErrorMsg(null);
    setQuestion("");
    setMessages((prev) => [
      ...prev,
      { role: "user", text: trimmed, timestamp: new Date().toISOString() },
    ]);
    setLoading(true);

    try {
      const data = await askQuestion(trimmed);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: data.answer,
          sources: data.sources || [],
          timestamp: new Date().toISOString(),
        },
      ]);
    } catch (error) {
      const detail =
        error?.response?.data?.detail ||
        error?.message ||
        "Something went wrong while generating an answer.";
      setErrorMsg(detail);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: `Error: ${detail}`,
          timestamp: new Date().toISOString(),
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="bg-white border border-slate-200 rounded-xl shadow-sm p-5 flex flex-col h-[540px]">
      <div className="flex items-center justify-between pb-3 border-b border-slate-200">
        <h2 className="text-lg font-semibold text-slate-800">
          Ask Your Documents
        </h2>
        <span className="text-xs text-slate-500">
          {totalDocuments > 0
            ? "FAISS + FLAN-T5 Ready"
            : "Upload a PDF to start"}
        </span>
      </div>

      <div className="flex-1 overflow-y-auto py-3 pr-1">
        {historyLoading ? (
          <p className="text-sm text-slate-400 text-center mt-10">
            Loading chat history...
          </p>
        ) : messages.length === 0 ? (
          <div className="text-center text-slate-400 text-sm mt-16 px-4">
            <p className="font-medium text-slate-500">No messages yet</p>
            <p className="mt-1">
              Upload a PDF on the left and ask a question grounded in your
              document.
            </p>
          </div>
        ) : (
          messages.map((msg, i) => (
            <Message
              key={i}
              role={msg.role}
              text={msg.text}
              sources={msg.sources}
              sourceText={msg.sourceText}
              timestamp={msg.timestamp}
            />
          ))
        )}

        {loading && (
          <Message
            role="assistant"
            text="Searching FAISS index and generating answer with FLAN-T5..."
          />
        )}
        <div ref={bottomRef} />
      </div>

      {errorMsg && (
        <div className="mb-2 p-2 text-xs rounded-lg bg-red-50 border border-red-200 text-red-700">
          {errorMsg}
        </div>
      )}

      <form onSubmit={sendQuestion} className="flex gap-2 pt-3 border-t border-slate-200">
        <input
          type="text"
          className="border border-slate-300 rounded-lg px-3 py-2 text-sm flex-1 focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:bg-slate-100"
          value={question}
          disabled={loading}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question about your uploaded PDFs..."
        />

        <button
          type="submit"
          disabled={!question.trim() || loading}
          className="bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 text-white text-sm font-medium px-4 py-2 rounded-lg transition"
        >
          {loading ? "Thinking..." : "Ask"}
        </button>
      </form>
    </div>
  );
}

export default ChatBox;
