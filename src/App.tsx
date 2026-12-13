import React, {useEffect, useRef, useState} from 'react';
import {
  AlertCircle,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Database,
  FileSpreadsheet,
  Loader2,
  MessageSquare,
  Play,
  Send,
  SlidersHorizontal,
  Trash2,
  Upload,
} from 'lucide-react';

interface CandidateRecord {
  rank: number;
  doc_index: number;
  row_id: string;
  original_row_number: number;
  source: string;
  score: number;
  text: string;
}

interface CitationItem {
  row_id: string;
  original_row_number: number;
  source: string;
  score: number;
}

interface StatusPayload {
  ok: boolean;
  loading?: boolean;
  error?: string;
  fallback_response?: string;
  available_models?: string[];
  llm?: {
    configured: boolean;
    model: string;
    message: string;
  };
  dataset?: {
    source_name: string;
    processed_rows: number;
    raw_rows: number;
    duplicates_removed: number;
    empty_rows_removed: number;
    is_demo: boolean;
  };
}

interface EvalRow {
  case_num: number;
  question: string;
  expected_in_dataset: boolean;
  expected_id: string;
  matched_ids: string;
  top_score: number;
  gate_correct: boolean;
  expected_id_hit: boolean | null;
  grounded_ok: boolean;
  used_llm: boolean;
  latency_ms: number;
  answer_preview: string;
}

interface EvalReport {
  total_cases: number;
  threshold: number;
  top_k: number;
  gate_accuracy: number;
  topk_id_hit_rate: number;
  avg_in_dataset_score: number;
  avg_out_dataset_score: number;
  recommended_threshold: number;
  threshold_sweep: Array<{
    threshold: number;
    correct: number;
    total: number;
    accuracy: number;
  }>;
  rows: EvalRow[];
}

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  errorMessage?: string | null;
  fallbackTriggered?: boolean;
  bestScore?: number;
  threshold?: number;
  matchedIds?: number[];
  candidates?: CandidateRecord[];
  citations?: CitationItem[];
}

const SAMPLE_QUESTIONS = [
  'Which engineering branches are offered at AIT?',
  'Where is AIT located?',
  'What is the KCET college code for AIT?',
  'Is the CSE programme NBA accredited?',
  'What are the course fees at AIT?',
];

export default function App() {
  const [status, setStatus] = useState<StatusPayload | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<'chat' | 'eval'>('chat');
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [inputValue, setInputValue] = useState('');
  const [topK, setTopK] = useState(3);
  const [threshold, setThreshold] = useState(0.35);
  const [selectedModel, setSelectedModel] = useState('openai/gpt-oss-20b');
  const [isAsking, setIsAsking] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [expandedMessages, setExpandedMessages] = useState<Record<string, boolean>>({});
  const [evalReport, setEvalReport] = useState<EvalReport | null>(null);
  const [includeLlmEval, setIncludeLlmEval] = useState(false);
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [evalError, setEvalError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    let timer: number | undefined;

    const loadStatus = async () => {
      try {
        const res = await fetch('/api/status');
        const data: StatusPayload = await res.json();
        if (!active) return;
        if (res.ok && data.ok) {
          setStatus(data);
          if (data.llm?.model) {
            setSelectedModel(data.llm.model);
          }
          setStatusError(null);
        } else {
          setStatusError(data.error || 'Initializing RAG engine...');
          timer = window.setTimeout(loadStatus, 1500);
        }
      } catch {
        if (!active) return;
        setStatusError('Connecting to RAG backend...');
        timer = window.setTimeout(loadStatus, 1500);
      }
    };

    loadStatus();
    return () => {
      active = false;
      if (timer) window.clearTimeout(timer);
    };
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({behavior: 'smooth'});
  }, [messages, isAsking]);

  const sendQuestion = async (rawQuestion: string) => {
    if (isAsking || !status?.ok) return;

    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: rawQuestion || '(empty)',
    };
    setMessages((prev) => [...prev, userMsg]);
    setInputValue('');
    setIsAsking(true);

    try {
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          question: rawQuestion,
          top_k: topK,
          threshold,
          model: selectedModel,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setMessages((prev) => [
          ...prev,
          {
            id: `err-${Date.now()}`,
            role: 'assistant',
            content: data.error || 'Request failed.',
            errorMessage: data.error || 'Request failed.',
          },
        ]);
      } else {
        setMessages((prev) => [
          ...prev,
          {
            id: `ast-${Date.now()}`,
            role: 'assistant',
            content: data.answer,
            errorMessage: data.error_message,
            fallbackTriggered: Boolean(data.fallback_triggered),
            bestScore: typeof data.best_score === 'number' ? data.best_score : undefined,
            threshold: typeof data.threshold === 'number' ? data.threshold : threshold,
            matchedIds: Array.isArray(data.matched_ids) ? data.matched_ids : [],
            candidates: Array.isArray(data.candidates) ? data.candidates : [],
            citations: Array.isArray(data.citations) ? data.citations : [],
          },
        ]);
      }
    } catch {
      setMessages((prev) => [
        ...prev,
        {
          id: `net-${Date.now()}`,
          role: 'assistant',
          content: 'Network error while contacting the RAG backend.',
          errorMessage: 'Network error while contacting the RAG backend.',
        },
      ]);
    } finally {
      setIsAsking(false);
    }
  };

  const runEvaluation = async () => {
    if (isEvaluating || !status?.ok) return;
    setIsEvaluating(true);
    setEvalError(null);
    try {
      const res = await fetch('/api/evaluate', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          top_k: topK,
          threshold,
          include_llm: includeLlmEval,
          model: selectedModel,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setEvalError(data.error || 'Evaluation failed.');
      } else {
        setEvalReport(data);
      }
    } catch {
      setEvalError('Failed to run evaluation benchmark.');
    } finally {
      setIsEvaluating(false);
    }
  };

  const handleFileUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    setUploadError(null);
    setIsUploading(true);

    try {
      const buffer = await file.arrayBuffer();
      const bytes = new Uint8Array(buffer);
      let binary = '';
      for (let i = 0; i < bytes.length; i += 1) {
        binary += String.fromCharCode(bytes[i]);
      }
      const contentBase64 = btoa(binary);

      const res = await fetch('/api/upload', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          filename: file.name,
          content_base64: contentBase64,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setUploadError(data.error || 'Failed to load uploaded dataset.');
      } else {
        setStatus(data);
        setMessages([]);
        setEvalReport(null);
      }
    } catch {
      setUploadError('Failed to upload dataset file.');
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  };

  const handleResetDemoDataset = async () => {
    setUploadError(null);
    setIsUploading(true);
    try {
      const res = await fetch('/api/reset-dataset', {method: 'POST'});
      const data = await res.json();
      if (res.ok) {
        setStatus(data);
        setMessages([]);
        setEvalReport(null);
      } else {
        setUploadError(data.error || 'Failed to restore demo dataset.');
      }
    } catch {
      setUploadError('Failed to restore demo dataset.');
    } finally {
      setIsUploading(false);
    }
  };

  const toggleExpand = (msgId: string) => {
    setExpandedMessages((prev) => ({...prev, [msgId]: !prev[msgId]}));
  };

  const modelList = status?.available_models ?? ['openai/gpt-oss-20b'];

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900 md:flex-row">
      {/* Sidebar */}
      <aside className="w-full shrink-0 border-b border-slate-200 bg-white p-5 md:w-80 md:border-r md:border-b-0">
        <div className="mb-5 flex items-center gap-2.5">
          <Database className="h-5 w-5 text-slate-700" />
          <h2 className="text-base font-semibold tracking-tight text-slate-900">
            Dataset &amp; Retrieval Settings
          </h2>
        </div>

        {/* Dataset Switcher / Upload */}
        <div className="mb-4 space-y-2.5 rounded-lg border border-slate-200 bg-slate-50 p-3.5">
          <div className="text-xs font-medium uppercase tracking-wide text-slate-500">
            Dataset Source
          </div>
          <div className="flex items-center gap-2 text-sm font-medium text-slate-800">
            <FileSpreadsheet className="h-4 w-4 text-slate-600" />
            <span className="truncate">
              {status?.dataset?.source_name || 'college_faq.csv'}
            </span>
          </div>

          <div className="flex flex-wrap gap-2 pt-1">
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100">
              <Upload className="h-3.5 w-3.5" />
              <span>{isUploading ? 'Indexing...' : 'Upload CSV / JSON'}</span>
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,.json"
                onChange={handleFileUpload}
                disabled={isUploading}
                className="hidden"
              />
            </label>

            {status?.dataset && !status.dataset.is_demo && (
              <button
                type="button"
                onClick={handleResetDemoDataset}
                disabled={isUploading}
                className="rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
              >
                Use Demo CSV
              </button>
            )}
          </div>

          {uploadError && (
            <p className="text-xs font-medium text-red-600">{uploadError}</p>
          )}
        </div>

        {/* Retrieval Parameters */}
        <div className="mb-4 space-y-3.5 rounded-lg border border-slate-200 bg-white p-3.5">
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-slate-500">
            <SlidersHorizontal className="h-3.5 w-3.5" />
            <span>Retrieval Parameters</span>
          </div>

          <div>
            <div className="mb-1 flex justify-between text-xs font-medium text-slate-700">
              <span>Top-K Records</span>
              <span className="font-mono">{topK}</span>
            </div>
            <input
              type="range"
              min={1}
              max={10}
              step={1}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-full accent-slate-800"
            />
          </div>

          <div>
            <div className="mb-1 flex justify-between text-xs font-medium text-slate-700">
              <span>Similarity Threshold</span>
              <span className="font-mono">{threshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={0.95}
              step={0.05}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-full accent-slate-800"
            />
            <p className="mt-1 text-[11px] leading-snug text-slate-500">
              Queries scoring below this threshold return the fallback response without calling the LLM.
            </p>
          </div>
        </div>

        {/* Groq Model Selector & Status */}
        <div className="mb-4 space-y-2.5 rounded-lg border border-slate-200 p-3 text-xs">
          <div className="font-medium uppercase tracking-wide text-slate-500">
            Groq LLM Configuration
          </div>
          <label className="block text-[11px] font-medium text-slate-600">
            Active Model
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-800 focus:border-slate-500 focus:outline-none"
            >
              {modelList.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </label>
          {status?.llm ? (
            status.llm.configured ? (
              <div className="flex items-start gap-2 text-emerald-700">
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
                <span>API Key Configured</span>
              </div>
            ) : (
              <div className="flex items-start gap-2 text-amber-700">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>Not Configured — Retrieval-Only Mode</span>
              </div>
            )
          ) : (
            <div className="flex items-center gap-2 text-slate-500">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              <span>Checking configuration...</span>
            </div>
          )}
        </div>

        {/* Dataset Info */}
        {status?.dataset && (
          <div className="mb-4 space-y-2 rounded-lg border border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-600">
            <div className="font-medium uppercase tracking-wide text-slate-500">
              Dataset Information
            </div>
            <div className="grid grid-cols-2 gap-2 pt-1">
              <div className="rounded border border-slate-200 bg-white p-2">
                <div className="text-[11px] text-slate-500">Indexed Rows</div>
                <div className="text-base font-semibold text-slate-900">
                  {status.dataset.processed_rows}
                </div>
              </div>
              <div className="rounded border border-slate-200 bg-white p-2">
                <div className="text-[11px] text-slate-500">Raw Rows</div>
                <div className="text-base font-semibold text-slate-900">
                  {status.dataset.raw_rows}
                </div>
              </div>
            </div>
            <div>Embedding: <code className="font-mono">all-MiniLM-L6-v2</code> (CPU)</div>
            {status.dataset.is_demo && (
              <p className="rounded border border-blue-200 bg-blue-50 p-2 text-[11px] leading-snug text-blue-900">
                Demonstration Notice: <code className="font-mono">college_faq.csv</code> is a sample
                dataset. Entries marked &apos;Not Verified&apos; or &apos;Verify&apos; should be confirmed
                against official institute sources.
              </p>
            )}
          </div>
        )}

        <button
          type="button"
          onClick={() => setMessages([])}
          className="flex w-full items-center justify-center gap-2 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-100"
        >
          <Trash2 className="h-3.5 w-3.5" />
          <span>Clear Conversation</span>
        </button>
      </aside>

      {/* Main Content */}
      <main className="flex flex-1 flex-col">
        <header className="border-b border-slate-200 bg-white px-6 pt-4">
          <h1 className="text-xl font-bold tracking-tight text-slate-900">
            RAG-Based Dataset Chatbot
          </h1>
          <p className="mt-0.5 text-sm text-slate-600">
            Answers are strictly grounded in the supplied dataset. Unavailable answers return:{' '}
            <span className="font-medium text-slate-800">
              &ldquo;I could not find this information in the provided dataset.&rdquo;
            </span>
          </p>

          <div className="mt-3 flex gap-4">
            <button
              type="button"
              onClick={() => setActiveTab('chat')}
              className={`inline-flex items-center gap-1.5 border-b-2 pb-2.5 text-sm font-medium ${
                activeTab === 'chat'
                  ? 'border-slate-900 text-slate-900'
                  : 'border-transparent text-slate-500 hover:text-slate-700'
              }`}
            >
              <MessageSquare className="h-4 w-4" />
              <span>Chatbot</span>
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('eval')}
              className={`inline-flex items-center gap-1.5 border-b-2 pb-2.5 text-sm font-medium ${
                activeTab === 'eval'
                  ? 'border-slate-900 text-slate-900'
                  : 'border-transparent text-slate-500 hover:text-slate-700'
              }`}
            >
              <BarChart3 className="h-4 w-4" />
              <span>Evaluation</span>
            </button>
          </div>
        </header>

        {activeTab === 'chat' ? (
          <>
            {status?.dataset?.is_demo && (
              <div className="border-b border-slate-200 bg-slate-50 px-6 py-2.5">
                <div className="mb-1.5 text-xs font-medium text-slate-500">Sample Questions</div>
                <div className="flex flex-wrap gap-2">
                  {SAMPLE_QUESTIONS.map((q) => (
                    <button
                      key={q}
                      type="button"
                      disabled={isAsking || !status?.ok}
                      onClick={() => sendQuestion(q)}
                      className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="flex-1 space-y-4 overflow-y-auto px-6 py-5">
              {statusError && !status?.ok && (
                <div className="flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>{statusError}</span>
                </div>
              )}

              {messages.length === 0 && status?.ok && (
                <div className="rounded-lg border border-dashed border-slate-300 bg-white p-6 text-center text-sm text-slate-500">
                  Ask a question below to search the indexed dataset with FAISS and generate a grounded answer.
                </div>
              )}

              {messages.map((msg) => (
                <div
                  key={msg.id}
                  className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
                >
                  <div
                    className={`max-w-3xl rounded-xl px-4 py-3 text-sm ${
                      msg.role === 'user'
                        ? 'bg-slate-900 text-white'
                        : 'w-full border border-slate-200 bg-white text-slate-900 shadow-xs'
                    }`}
                  >
                    {msg.role === 'assistant' && msg.errorMessage && !msg.fallbackTriggered && (
                      <div className="mb-2 rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                        {msg.errorMessage}
                      </div>
                    )}

                    <div className="whitespace-pre-wrap leading-relaxed">{msg.content}</div>

                    {msg.role === 'assistant' && msg.citations && msg.citations.length > 0 && (
                      <div className="mt-2 text-xs text-slate-600">
                        <span className="font-medium">Citations: </span>
                        {msg.citations
                          .map((c) => `${c.row_id} (Row ${c.original_row_number}, ${c.score.toFixed(3)})`)
                          .join(', ')}
                      </div>
                    )}

                    {msg.role === 'assistant' && msg.bestScore !== undefined && (
                      <div className="mt-1 text-xs text-slate-500">
                        Top similarity score:{' '}
                        <code className="font-mono text-slate-700">{msg.bestScore.toFixed(4)}</code>{' '}
                        (Threshold:{' '}
                        <code className="font-mono text-slate-700">
                          {(msg.threshold ?? threshold).toFixed(2)}
                        </code>
                        )
                      </div>
                    )}

                    {msg.role === 'assistant' && msg.candidates && msg.candidates.length > 0 && (
                      <div className="mt-3 border-t border-slate-100 pt-2">
                        <button
                          type="button"
                          onClick={() => toggleExpand(msg.id)}
                          className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-slate-900"
                        >
                          {expandedMessages[msg.id] ? (
                            <ChevronDown className="h-3.5 w-3.5" />
                          ) : (
                            <ChevronRight className="h-3.5 w-3.5" />
                          )}
                          <span>
                            Retrieved Source Records ({msg.matchedIds?.length ?? 0} matched /{' '}
                            {msg.candidates.length} inspected)
                          </span>
                        </button>

                        {expandedMessages[msg.id] && (
                          <div className="mt-2 space-y-2">
                            {msg.candidates.map((cand) => {
                              const isMatched = msg.matchedIds?.includes(cand.doc_index);
                              return (
                                <div
                                  key={`${msg.id}-${cand.doc_index}`}
                                  className="rounded-md border border-slate-200 bg-slate-50 p-2.5 text-xs"
                                >
                                  <div className="flex flex-wrap items-center justify-between gap-2 font-medium text-slate-800">
                                    <span>
                                      Rank {cand.rank} — {cand.row_id} (Row {cand.original_row_number})
                                    </span>
                                    <span
                                      className={`rounded px-1.5 py-0.5 font-mono text-[11px] ${
                                        isMatched
                                          ? 'bg-emerald-100 text-emerald-800'
                                          : 'bg-slate-200 text-slate-700'
                                      }`}
                                    >
                                      {cand.score.toFixed(4)} |{' '}
                                      {isMatched ? 'Above threshold' : 'Below threshold'}
                                    </span>
                                  </div>
                                  <div className="mt-0.5 text-[11px] text-slate-500">
                                    Source: {cand.source}
                                  </div>
                                  <div className="mt-1 whitespace-pre-wrap text-slate-700">
                                    {cand.text}
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              ))}

              {isAsking && (
                <div className="flex items-center gap-2 text-sm text-slate-500">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Searching dataset and generating response...</span>
                </div>
              )}
              <div ref={chatEndRef} />
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                sendQuestion(inputValue);
              }}
              className="border-t border-slate-200 bg-white px-6 py-3.5"
            >
              <div className="flex gap-2">
                <input
                  type="text"
                  value={inputValue}
                  onChange={(e) => setInputValue(e.target.value)}
                  placeholder="Ask a question about the dataset..."
                  disabled={isAsking || !status?.ok}
                  className="flex-1 rounded-lg border border-slate-300 px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-slate-500 focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={isAsking || !status?.ok || !inputValue.trim()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
                >
                  <Send className="h-4 w-4" />
                  <span>Ask</span>
                </button>
              </div>
            </form>
          </>
        ) : (
          <div className="flex-1 space-y-5 overflow-y-auto px-6 py-5">
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-lg border border-slate-200 bg-white p-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Retrieval &amp; Grounding Evaluation
                </h2>
                <p className="text-xs text-slate-600">
                  Compares FAISS retrieval accuracy, similarity separation, and threshold sweep across 10 benchmark questions.
                </p>
              </div>
              <div className="flex items-center gap-4">
                <label className="flex items-center gap-2 text-xs text-slate-700">
                  <input
                    type="checkbox"
                    checked={includeLlmEval}
                    disabled={!status?.llm?.configured}
                    onChange={(e) => setIncludeLlmEval(e.target.checked)}
                    className="rounded border-slate-300"
                  />
                  <span>Evaluate live Groq answers</span>
                </label>
                <button
                  type="button"
                  disabled={isEvaluating || !status?.ok}
                  onClick={runEvaluation}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
                >
                  {isEvaluating ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Play className="h-3.5 w-3.5" />
                  )}
                  <span>{isEvaluating ? 'Running...' : 'Run Benchmark Evaluation'}</span>
                </button>
              </div>
            </div>

            {evalError && (
              <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-700">
                {evalError}
              </div>
            )}

            {evalReport ? (
              <>
                <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
                  <div className="rounded-lg border border-slate-200 bg-white p-3.5">
                    <div className="text-xs text-slate-500">Threshold Gate Accuracy</div>
                    <div className="mt-1 text-xl font-bold text-slate-900">
                      {(evalReport.gate_accuracy * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-white p-3.5">
                    <div className="text-xs text-slate-500">Top-K Expected ID Hit Rate</div>
                    <div className="mt-1 text-xl font-bold text-slate-900">
                      {(evalReport.topk_id_hit_rate * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-white p-3.5">
                    <div className="text-xs text-slate-500">Avg In-Dataset Score</div>
                    <div className="mt-1 text-xl font-bold text-emerald-700">
                      {evalReport.avg_in_dataset_score.toFixed(3)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-white p-3.5">
                    <div className="text-xs text-slate-500">Avg Out-of-Dataset Score</div>
                    <div className="mt-1 text-xl font-bold text-slate-700">
                      {evalReport.avg_out_dataset_score.toFixed(3)}
                    </div>
                  </div>
                </div>

                <div className="overflow-hidden rounded-lg border border-slate-200 bg-white">
                  <div className="border-b border-slate-200 px-4 py-2.5 text-sm font-semibold text-slate-800">
                    Per-Question Benchmark Results
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 text-slate-600">
                        <tr>
                          <th className="px-3 py-2">#</th>
                          <th className="px-3 py-2">Question</th>
                          <th className="px-3 py-2">Expected ID</th>
                          <th className="px-3 py-2">Matched IDs</th>
                          <th className="px-3 py-2">Score</th>
                          <th className="px-3 py-2">Grounded</th>
                          <th className="px-3 py-2">Latency</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {evalReport.rows.map((row) => (
                          <tr key={row.case_num} className="hover:bg-slate-50">
                            <td className="px-3 py-2 font-mono">{row.case_num}</td>
                            <td className="px-3 py-2 text-slate-800">{row.question}</td>
                            <td className="px-3 py-2 font-mono">{row.expected_id}</td>
                            <td className="px-3 py-2 font-mono">{row.matched_ids}</td>
                            <td className="px-3 py-2 font-mono">{row.top_score.toFixed(4)}</td>
                            <td className="px-3 py-2">
                              <span
                                className={`rounded px-1.5 py-0.5 text-[11px] font-medium ${
                                  row.grounded_ok
                                    ? 'bg-emerald-100 text-emerald-800'
                                    : 'bg-red-100 text-red-700'
                                }`}
                              >
                                {row.grounded_ok ? 'Pass' : 'Fail'}
                              </span>
                            </td>
                            <td className="px-3 py-2 font-mono">{row.latency_ms} ms</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="overflow-hidden rounded-lg border border-slate-200 bg-white">
                  <div className="border-b border-slate-200 px-4 py-2.5 text-sm font-semibold text-slate-800">
                    Threshold Calibration Sweep (Recommended: {evalReport.recommended_threshold.toFixed(2)})
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 text-slate-600">
                        <tr>
                          <th className="px-3 py-2">Threshold</th>
                          <th className="px-3 py-2">Correct</th>
                          <th className="px-3 py-2">Total</th>
                          <th className="px-3 py-2">Accuracy</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {evalReport.threshold_sweep.map((item) => (
                          <tr key={item.threshold}>
                            <td className="px-3 py-2 font-mono">{item.threshold.toFixed(2)}</td>
                            <td className="px-3 py-2 font-mono">{item.correct}</td>
                            <td className="px-3 py-2 font-mono">{item.total}</td>
                            <td className="px-3 py-2 font-mono">
                              {(item.accuracy * 100).toFixed(1)}%
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            ) : (
              <div className="rounded-lg border border-dashed border-slate-300 bg-white p-8 text-center text-sm text-slate-500">
                Click <strong>Run Benchmark Evaluation</strong> above to compare retrieval accuracy, similarity scores, and threshold behavior across 10 test queries.
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
