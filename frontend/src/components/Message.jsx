function Message({ role, text, sources, sourceText, timestamp }) {
  const isUser = role === "user";

  return (
    <div className={`my-2.5 flex ${isUser ? "justify-end" : "justify-start"}`}>
      <div
        className={`max-w-[85%] rounded-2xl px-4 py-2.5 text-sm shadow-sm ${
          isUser
            ? "bg-blue-600 text-white rounded-br-sm"
            : "bg-slate-100 text-slate-800 border border-slate-200 rounded-bl-sm"
        }`}
      >
        <p className="whitespace-pre-wrap leading-relaxed">{text}</p>

        {!isUser && sources && sources.length > 0 && (
          <div className="mt-2 pt-2 border-t border-slate-200 flex flex-wrap gap-1.5">
            {sources.map((src, idx) => (
              <span
                key={`${src.filename}-${src.page}-${idx}`}
                className="inline-block text-[11px] px-2 py-0.5 rounded bg-white border border-slate-200 text-slate-600"
              >
                {src.filename} · p.{src.page} (score {src.score})
              </span>
            ))}
          </div>
        )}

        {!isUser && (!sources || sources.length === 0) && sourceText && (
          <div className="mt-1.5 pt-1.5 border-t border-slate-200 text-[11px] text-slate-500">
            Sources: {sourceText}
          </div>
        )}

        {timestamp && (
          <p
            className={`mt-1 text-[10px] ${
              isUser ? "text-blue-100 text-right" : "text-slate-400"
            }`}
          >
            {new Date(timestamp).toLocaleString()}
          </p>
        )}
      </div>
    </div>
  );
}

export default Message;
