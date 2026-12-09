"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { captureLiveContext, previewContext, startTracking, type Tracker } from "./snapshot";

/**
 * "Ask the tutor": a right-side drawer on every algorithm page. Non-modal, so the playground
 * and videos stay usable while it is open. Each question goes to /api/tutor together with a
 * live snapshot of the page (components/tutor/snapshot.ts). Chat is kept per page for the
 * browser tab (sessionStorage).
 */

interface Message {
  role: "user" | "assistant";
  text: string;
  /** What the tutor could see when this question was asked (user turns). */
  seeing?: string[];
  error?: boolean;
}

const STARTERS = ["What am I looking at right now?", "What should I try in the playground to understand this better?", "Explain the video frame I paused on."];

const storeKey = (slug: string) => `inter_ai.tutor.${slug}`;
const IMAGES_KEY = "inter_ai.tutor.images";

export function TutorDrawer({ slug, title }: { slug: string; title: string }) {
  const [open, setOpen] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [withImages, setWithImages] = useState(true);
  const [seeing, setSeeing] = useState<string[]>([]);

  const tracker = useRef<Tracker | null>(null);
  const drawer = useRef<HTMLElement | null>(null);
  const textarea = useRef<HTMLTextAreaElement | null>(null);
  const launcher = useRef<HTMLButtonElement | null>(null);
  const scroller = useRef<HTMLDivElement | null>(null);
  const abort = useRef<AbortController | null>(null);
  const loaded = useRef(false);

  // Track last-used region and last-played video from page load, so the tutor knows even if the drawer opens later.
  useEffect(() => {
    tracker.current = startTracking(() => drawer.current);
    return () => tracker.current?.stop();
  }, []);

  // Restore this page's chat and the screenshot preference.
  useEffect(() => {
    try {
      const saved = sessionStorage.getItem(storeKey(slug));
      if (saved) setMessages(JSON.parse(saved));
      setWithImages(localStorage.getItem(IMAGES_KEY) !== "off");
    } catch {
      // storage unavailable: start fresh
    }
    loaded.current = true;
  }, [slug]);

  useEffect(() => {
    if (!loaded.current || busy) return;
    try {
      sessionStorage.setItem(storeKey(slug), JSON.stringify(messages.slice(-40)));
    } catch {
      // quota or privacy mode: chat just won't survive a reload
    }
  }, [messages, busy, slug]);

  // While open: refresh the "Seeing" chip as the learner scrolls and plays with things.
  useEffect(() => {
    if (!open) return;
    const update = () => setSeeing(previewContext(tracker.current, drawer.current));
    update();
    const id = window.setInterval(update, 1200);
    return () => window.clearInterval(id);
  }, [open]);

  useEffect(() => {
    if (open) textarea.current?.focus();
  }, [open]);

  useEffect(() => {
    scroller.current?.scrollTo({ top: scroller.current.scrollHeight });
  }, [messages]);

  const close = useCallback(() => {
    setOpen(false);
    launcher.current?.focus();
  }, []);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape" && drawer.current?.contains(document.activeElement)) close();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open, close]);

  const send = useCallback(
    async (question: string) => {
      const q = question.trim();
      if (!q || busy) return;
      setBusy(true);
      setInput("");

      const live = await captureLiveContext({ tracker: tracker.current, drawer: drawer.current, withImages });
      // Only complete exchanges: a question whose answer failed is left out, so turns alternate.
      const history: { role: "user" | "assistant"; text: string }[] = [];
      for (let i = 0; i + 1 < messages.length; i++) {
        const [u, a] = [messages[i], messages[i + 1]];
        if (u.role === "user" && a.role === "assistant" && !a.error && a.text) {
          history.push({ role: "user", text: u.text }, { role: "assistant", text: a.text });
          i++;
        }
      }
      setMessages((prev) => [...prev, { role: "user", text: q, seeing: live.seeing }, { role: "assistant", text: "" }]);

      const setAnswer = (fn: (prev: Message) => Message) =>
        setMessages((prev) => {
          const next = prev.slice();
          next[next.length - 1] = fn(next[next.length - 1]);
          return next;
        });

      const controller = new AbortController();
      abort.current = controller;
      try {
        const res = await fetch("/api/tutor", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ slug, question: q, history, snapshot: `Page: ${title}\n${live.text}`, images: live.images }),
          signal: controller.signal,
        });
        if (!res.ok || !res.body) {
          const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
          setAnswer(() => ({ role: "assistant", text: err.error ?? `HTTP ${res.status}`, error: true }));
          return;
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buf = "";
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          let nl: number;
          while ((nl = buf.indexOf("\n")) >= 0) {
            const lineText = buf.slice(0, nl).trim();
            buf = buf.slice(nl + 1);
            if (!lineText) continue;
            const ev = JSON.parse(lineText) as { type: string; text?: string; message?: string };
            if (ev.type === "text" && ev.text) setAnswer((m) => ({ ...m, text: m.text + ev.text }));
            else if (ev.type === "error") setAnswer((m) => ({ role: "assistant", text: m.text ? `${m.text}\n\n${ev.message}` : (ev.message ?? "Error"), error: true }));
          }
        }
      } catch (err) {
        if (controller.signal.aborted) setAnswer((m) => ({ ...m, text: m.text ? `${m.text} …(stopped)` : "(stopped)" }));
        else setAnswer(() => ({ role: "assistant", text: `Couldn't reach the tutor: ${err instanceof Error ? err.message : String(err)}`, error: true }));
      } finally {
        abort.current = null;
        setBusy(false);
      }
    },
    [busy, messages, slug, title, withImages],
  );

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    void send(input);
  };
  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void send(input);
    }
  };
  const toggleImages = (on: boolean) => {
    setWithImages(on);
    try {
      localStorage.setItem(IMAGES_KEY, on ? "on" : "off");
    } catch {}
  };

  return (
    <>
      {!open && (
        <button ref={launcher} type="button" className="tutor-launcher btn btn-primary" onClick={() => setOpen(true)} aria-expanded={false} aria-controls="tutor-drawer">
          <ChatIcon />
          Ask the tutor
        </button>
      )}

      <aside id="tutor-drawer" ref={drawer} className="tutor-drawer" aria-label="AI tutor" hidden={!open}>
        <header className="flex items-center justify-between gap-3 border-b border-rule px-4 py-3">
          <div className="min-w-0">
            <h2 className="text-base font-bold">Ask the tutor</h2>
            <p className="truncate text-xs text-ink-faint">Sees this page, the playground and videos</p>
          </div>
          <div className="flex shrink-0 gap-2">
            {messages.length > 0 && (
              <button type="button" className="btn" onClick={() => setMessages([])} disabled={busy}>
                Clear
              </button>
            )}
            <button type="button" className="btn" onClick={close} aria-label="Close tutor">
              ✕
            </button>
          </div>
        </header>

        <div ref={scroller} className="flex-1 space-y-4 overflow-y-auto px-4 py-4" aria-live="polite" aria-busy={busy}>
          {messages.length === 0 && (
            <div className="space-y-3 text-sm text-ink-soft">
              <p>
                Ask anything about <strong className="text-ink">{title}</strong>. The tutor reads this page and sees the playground settings, the widgets and the video you
                last played.
              </p>
              <ul className="space-y-2">
                {STARTERS.map((s) => (
                  <li key={s}>
                    <button type="button" className="tutor-starter" onClick={() => void send(s)} disabled={busy}>
                      {s}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {messages.map((m, i) =>
            m.role === "user" ? (
              <div key={i} className="tutor-user">
                <p className="whitespace-pre-wrap">{m.text}</p>
                {m.seeing && m.seeing.length > 0 && <p className="mt-1 text-xs text-ink-faint">Saw: {m.seeing.join(" · ")}</p>}
              </div>
            ) : (
              <div key={i} className={m.error ? "tutor-error" : "tutor-answer prose-ai"}>
                {m.text ? (
                  m.error ? (
                    <p>{m.text}</p>
                  ) : (
                    <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[[rehypeKatex, { strict: false, throwOnError: false }]]}>
                      {m.text}
                    </ReactMarkdown>
                  )
                ) : (
                  <p className="text-sm text-ink-faint">Looking at the page…</p>
                )}
              </div>
            ),
          )}
        </div>

        <form onSubmit={onSubmit} className="border-t border-rule px-4 py-3">
          <p className="mb-2 truncate text-xs text-ink-faint" title={seeing.join(" · ")}>
            <span className="font-semibold text-ink-soft">Seeing: </span>
            {seeing.length > 0 ? seeing.join(" · ") : "the page text"}
          </p>
          <label htmlFor="tutor-input" className="sr-only">
            Your question
          </label>
          <textarea
            id="tutor-input"
            ref={textarea}
            className="tutor-input"
            rows={3}
            value={input}
            placeholder="Why did the boundary move after that step?"
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
          />
          <div className="mt-2 flex items-center justify-between gap-3">
            <label className="flex items-center gap-2 text-xs font-semibold text-ink-soft">
              <input type="checkbox" checked={withImages} onChange={(e) => toggleImages(e.target.checked)} className="size-4 accent-[var(--ink)]" />
              Include screenshots
            </label>
            {busy ? (
              <button type="button" className="btn" onClick={() => abort.current?.abort()}>
                Stop
              </button>
            ) : (
              <button type="submit" className="btn btn-primary" disabled={!input.trim()}>
                Ask
              </button>
            )}
          </div>
        </form>
      </aside>
    </>
  );
}

function ChatIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path d="M2.5 3.5h11v7h-6l-3 2.5v-2.5h-2z" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
    </svg>
  );
}
