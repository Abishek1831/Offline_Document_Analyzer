import { ArrowRight, FileStack, Lock, Sparkles, Zap } from 'lucide-react';

interface IntroPageProps {
  onEnter: () => void;
  ollamaOnline: boolean;
  docCount: number;
}

const FEATURES = [
  {
    Icon: Lock,
    title: '100% Local & Private',
    desc: 'Runs completely offline on your machine via Ollama and local ChromaDB.',
  },
  {
    Icon: FileStack,
    title: 'Multi-Doc @ Targeting',
    desc: 'Type @ to pick one or multiple PDFs, Word docs, CSVs, or Excel files together.',
  },
  {
    Icon: Sparkles,
    title: 'Smart Routing & Tables',
    desc: 'Automatic RAG search, summaries, cross-doc comparisons, and table analysis.',
  },
  {
    Icon: Zap,
    title: 'Live Token Streaming',
    desc: 'Instant SSE streaming responses with cited page references and export.',
  },
];

export default function IntroPage({ onEnter, ollamaOnline, docCount }: IntroPageProps) {
  return (
    <div className="relative flex min-h-screen flex-col items-center justify-center overflow-hidden bg-[#080A0F] px-6 py-12 text-slate-100">
      {/* Ambient background glow */}
      <div className="pointer-events-none absolute -top-40 left-1/2 h-[520px] w-[760px] -translate-x-1/2 rounded-full bg-indigo-600/18 blur-[120px]" />
      <div className="pointer-events-none absolute right-[-120px] bottom-[-120px] h-[420px] w-[420px] rounded-full bg-cyan-500/12 blur-[120px]" />

      {/* Subtle grid overlay */}
      <div
        className="pointer-events-none absolute inset-0 opacity-[0.04]"
        style={{
          backgroundImage:
            'linear-gradient(to right, #94a3b8 1px, transparent 1px), linear-gradient(to bottom, #94a3b8 1px, transparent 1px)',
          backgroundSize: '44px 44px',
        }}
      />

      <div className="relative z-10 flex w-full max-w-4xl flex-col items-center text-center">
        {/* Status Pill */}
        <div className="mb-7 inline-flex items-center gap-2 rounded-full border border-slate-700/80 bg-[#101521]/90 px-3.5 py-1.5 font-mono text-[11px] text-slate-300 backdrop-blur-md">
          <span
            className={`h-2 w-2 rounded-full ${
              ollamaOnline
                ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]'
                : 'bg-amber-400 shadow-[0_0_8px_#fbbf24]'
            }`}
          />
          <span>
            {ollamaOnline ? 'Ollama Connected' : 'Local Engine Ready'} · {docCount}{' '}
            {docCount === 1 ? 'document' : 'documents'} indexed
          </span>
        </div>

        {/* Custom Logo */}
        <div className="relative mb-6">
          <div className="absolute -inset-3 rounded-3xl bg-gradient-to-br from-indigo-500/35 to-cyan-400/30 blur-xl" />
          <img
            src="/logo.svg"
            alt="SecondBrain Logo"
            className="relative h-24 w-24 rounded-3xl object-contain shadow-2xl"
          />
        </div>

        {/* Brand Heading */}
        <h1 className="font-display text-5xl font-bold tracking-tight text-white sm:text-6xl">
          Second
          <span className="bg-gradient-to-r from-indigo-400 via-cyan-300 to-cyan-400 bg-clip-text text-transparent">
            Brain
          </span>
        </h1>

        <p className="mt-4 max-w-xl text-base leading-relaxed text-slate-400 sm:text-lg">
          Your private offline AI workspace for reading, comparing, and analyzing documents —
          powered by local LLMs with zero cloud dependency.
        </p>

        {/* Primary Enter Button */}
        <button
          onClick={onEnter}
          className="group mt-8 inline-flex items-center gap-2.5 rounded-2xl bg-gradient-to-r from-indigo-600 via-indigo-500 to-cyan-500 px-8 py-4 text-base font-semibold text-white shadow-xl shadow-indigo-500/25 transition duration-200 hover:scale-[1.03] hover:shadow-cyan-500/30 active:scale-[0.99]"
        >
          Enter Workspace
          <ArrowRight className="h-5 w-5 transition-transform duration-200 group-hover:translate-x-1" />
        </button>

        {/* Feature Cards */}
        <div className="mt-12 grid w-full gap-4 text-left sm:grid-cols-2 lg:grid-cols-4">
          {FEATURES.map(({ Icon, title, desc }) => (
            <div
              key={title}
              className="rounded-2xl border border-slate-800/90 bg-[#0E131E]/85 p-4 backdrop-blur-md transition hover:border-cyan-500/35 hover:bg-[#121928]"
            >
              <div className="mb-3 inline-flex h-9 w-9 items-center justify-center rounded-xl border border-indigo-500/25 bg-indigo-500/12 text-cyan-300">
                <Icon className="h-4 w-4" />
              </div>
              <div className="text-sm font-semibold text-white">{title}</div>
              <p className="mt-1 text-xs leading-relaxed text-slate-400">{desc}</p>
            </div>
          ))}
        </div>

        <div className="mt-10 font-mono text-[11px] uppercase tracking-[0.18em] text-slate-600">
          Obsidian Neural Edition · v4.0
        </div>
      </div>
    </div>
  );
}
