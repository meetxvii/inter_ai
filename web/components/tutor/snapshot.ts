/**
 * Live page context for the AI tutor. Every interactive on an algorithm page sits inside an
 * element with `data-tutor-region="<label>"` (playground, explain widgets, loss lab, videos).
 * When the learner asks a question we describe, as text, the regions that are in view, the one
 * last used, the playground and the last-played video; and we attach a screenshot of the
 * interactive most in view plus the current frame of the last-played video.
 *
 * Browser-only. Nothing here runs until the learner sends a question (or opens the drawer,
 * for the "Seeing: …" preview).
 */

import type { TutorImage } from "@/lib/tutor/providers";

const REGION = "[data-tutor-region]";
const MAX_REGION_TEXT = 2_400;
const MAX_IN_VIEW = 4;
const MAX_IMAGE_WIDTH = 1280;

/* ------------------------------------------------------------------ tracking */

/** What the learner last touched and last played. Fed by document-level listeners. */
export interface Tracker {
  lastInteracted: Element | null;
  lastVideo: HTMLVideoElement | null;
  stop: () => void;
}

export function startTracking(ignore: () => Element | null): Tracker {
  const t: Tracker = { lastInteracted: null, lastVideo: null, stop: () => {} };
  const onInteract = (e: Event) => {
    const target = e.target as Element | null;
    if (!target || !(target instanceof Element) || ignore()?.contains(target)) return;
    const region = target.closest(REGION);
    if (region) t.lastInteracted = region;
  };
  const onPlay = (e: Event) => {
    if (e.target instanceof HTMLVideoElement) {
      t.lastVideo = e.target;
      t.lastInteracted = e.target.closest(REGION) ?? t.lastInteracted;
    }
  };
  document.addEventListener("pointerdown", onInteract, true);
  document.addEventListener("input", onInteract, true);
  document.addEventListener("change", onInteract, true);
  document.addEventListener("play", onPlay, true);
  t.stop = () => {
    document.removeEventListener("pointerdown", onInteract, true);
    document.removeEventListener("input", onInteract, true);
    document.removeEventListener("change", onInteract, true);
    document.removeEventListener("play", onPlay, true);
  };
  return t;
}

/* ------------------------------------------------------------------ regions */

function isShown(el: Element): boolean {
  if (el.closest("[hidden]")) return false;
  const check = (el as HTMLElement).checkVisibility;
  return typeof check === "function" ? check.call(el) : true;
}

/** Visible area of an element in the viewport, in px² (0 when off-screen or hidden). */
function visibleArea(el: Element, viewportRight: number): number {
  if (!isShown(el)) return 0;
  const r = el.getBoundingClientRect();
  const w = Math.max(0, Math.min(r.right, viewportRight) - Math.max(r.left, 0));
  const h = Math.max(0, Math.min(r.bottom, window.innerHeight) - Math.max(r.top, 0));
  return w * h;
}

function regionLabel(el: Element): string {
  return el.getAttribute("data-tutor-region") ?? "Region";
}

interface RegionPick {
  /** Regions to describe, most relevant first. */
  regions: Element[];
  /** Best candidate for a screenshot (an interactive in view, not a video). */
  screenshot: Element | null;
  video: HTMLVideoElement | null;
  section: string | null;
}

function pickRegions(tracker: Tracker | null, drawer: Element | null): RegionPick {
  const all = [...document.querySelectorAll(REGION)].filter((el) => !drawer?.contains(el));
  // Don't count what's under the open drawer as "in view".
  const viewportRight = drawer && isShown(drawer) ? Math.min(window.innerWidth, drawer.getBoundingClientRect().left || window.innerWidth) : window.innerWidth;
  const scored = all
    .map((el) => ({ el, area: visibleArea(el, viewportRight) }))
    .filter((s) => s.area > 0)
    .sort((a, b) => b.area - a.area);
  const inView = scored.slice(0, MAX_IN_VIEW).map((s) => s.el);

  const video = tracker?.lastVideo && tracker.lastVideo.isConnected ? tracker.lastVideo : null;
  const videoRegion = video?.closest(REGION) ?? null;
  const last = tracker?.lastInteracted?.isConnected ? tracker.lastInteracted : null;
  const playground = all.find((el) => regionLabel(el) === "Playground") ?? null;

  const ordered: Element[] = [];
  for (const el of [last, ...inView, videoRegion, playground]) {
    if (el && !ordered.includes(el) && !ordered.some((o) => o.contains(el) || el.contains(o))) ordered.push(el);
  }

  const isVideoRegion = (el: Element) => el.querySelector("video") !== null;
  const shotCandidates = scored.filter((s) => !isVideoRegion(s.el));
  const lastInView = last && !isVideoRegion(last) && shotCandidates.some((s) => s.el === last) ? last : null;

  return { regions: ordered, screenshot: lastInView ?? shotCandidates[0]?.el ?? null, video, section: currentSection(viewportRight) };
}

/** The page section whose heading is nearest above the upper third of the viewport. */
function currentSection(viewportRight: number): string | null {
  const probe = window.innerHeight / 3;
  let best: string | null = null;
  for (const el of document.querySelectorAll("[data-tutor-section]")) {
    if (visibleArea(el, viewportRight) === 0) continue;
    const r = el.getBoundingClientRect();
    if (r.top <= probe && r.bottom >= probe) return el.getAttribute("data-tutor-section");
    if (!best && r.top > probe) best = el.getAttribute("data-tutor-section");
  }
  return best;
}

/* ------------------------------------------------------------------ text */

const fmtTime = (s: number) => (Number.isFinite(s) ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}` : "?");

function controlText(el: HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement): string | null {
  if (el instanceof HTMLSelectElement) return `[selected: ${el.selectedOptions[0]?.textContent?.trim() ?? el.value}]`;
  if (el instanceof HTMLTextAreaElement) return el.value ? `[text: ${el.value.slice(0, 200)}]` : null;
  switch (el.type) {
    case "range":
      return `[slider = ${el.value}, range ${el.min || 0}–${el.max || 100}]`;
    case "checkbox":
      return el.checked ? "[✓ on]" : "[off]";
    case "radio":
      return el.checked ? "[● chosen]" : null;
    case "hidden":
    case "button":
    case "submit":
      return null;
    default:
      return el.value ? `[value: ${el.value.slice(0, 120)}]` : null;
  }
}

/**
 * Readable text of a region: visible text in DOM order, with control values inline,
 * KaTeX as TeX, plots by their aria-label, and video playback state.
 */
export function describeElement(root: Element, max = MAX_REGION_TEXT): string {
  const out: string[] = [];
  let length = 0;
  const push = (s: string) => {
    const t = s.replace(/\s+/g, " ").trim();
    if (!t || length > max) return;
    out.push(t);
    length += t.length + 1;
  };

  const walk = (node: Node) => {
    if (length > max) return;
    if (node.nodeType === Node.TEXT_NODE) return push(node.textContent ?? "");
    if (!(node instanceof Element)) return;
    if (node.hasAttribute("hidden") || node.matches("script, style, template, noscript, option")) return;
    if (node.classList.contains("katex")) {
      const tex = node.querySelector('annotation[encoding="application/x-tex"]')?.textContent;
      if (tex) return push(`$${tex.trim()}$`);
    }
    if (node.getAttribute("aria-hidden") === "true") return;
    if (node instanceof HTMLVideoElement) {
      const state = node.paused ? (node.ended ? "ended" : node.currentTime > 0 ? "paused" : "not started") : "playing";
      return push(`[video ${state} at ${fmtTime(node.currentTime)} of ${fmtTime(node.duration)}]`);
    }
    if (node instanceof HTMLInputElement || node instanceof HTMLSelectElement || node instanceof HTMLTextAreaElement) {
      const c = controlText(node);
      if (c) push(c);
      return;
    }
    const label = node.getAttribute("aria-label");
    if (node instanceof SVGSVGElement || node instanceof HTMLCanvasElement || node.getAttribute("role") === "img") {
      // Plots: the aria-label is the summary; tick labels would be noise.
      return push(label ? `[plot: ${label}]` : "[plot]");
    }
    if (node.getAttribute("aria-pressed") === "true" || node.getAttribute("aria-selected") === "true") {
      push(`[selected: ${node.textContent ?? ""}]`);
      return;
    }
    if (node.matches("dt")) return push(`${node.textContent ?? ""}:`);
    for (const child of node.childNodes) walk(child);
    if (node.matches("p, li, dd, h1, h2, h3, h4, figcaption, tr, div")) out.push("\n");
  };
  walk(root);

  const text = out
    .join(" ")
    .replace(/ *\n[\n ]*/g, "\n")
    .replace(/[ \t]+/g, " ")
    .trim();
  return text.length > max ? text.slice(0, max) + " …" : text;
}

function readingMode(): string {
  try {
    return window.localStorage.getItem("inter_ai.readingMode") === "practitioner" ? "Practitioner notes" : "Explained simply";
  } catch {
    return "Explained simply";
  }
}

/* ------------------------------------------------------------------ images */

async function screenshot(el: Element): Promise<string | null> {
  try {
    const { domToJpeg } = await import("modern-screenshot");
    const rect = el.getBoundingClientRect();
    const scale = Math.min(window.devicePixelRatio || 1, MAX_IMAGE_WIDTH / Math.max(1, rect.width));
    const bg = getComputedStyle(document.body).getPropertyValue("--paper-raised").trim() || "#ffffff";
    const url = await domToJpeg(el, { scale, quality: 0.78, backgroundColor: bg, font: false, timeout: 4000 });
    return url.split(",", 2)[1] ?? null;
  } catch (err) {
    console.warn("[tutor] screenshot failed", err);
    return null;
  }
}

function videoFrame(video: HTMLVideoElement): string | null {
  if (video.readyState < 2 || !video.videoWidth) return null;
  try {
    const scale = Math.min(1, MAX_IMAGE_WIDTH / video.videoWidth);
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    canvas.getContext("2d")?.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.8).split(",", 2)[1] ?? null;
  } catch (err) {
    console.warn("[tutor] video frame failed", err);
    return null;
  }
}

/* ------------------------------------------------------------------ public */

export interface LiveContext {
  /** Text snapshot sent with the question. */
  text: string;
  images: TutorImage[];
  /** Short list for the drawer's "Seeing: …" chip. */
  seeing: string[];
}

function videoLabel(video: HTMLVideoElement): string {
  const region = video.closest(REGION);
  const name = region ? regionLabel(region).replace(/^Explainer video:\s*/, "") : "video";
  return `"${name}" @ ${fmtTime(video.currentTime)}`;
}

/** Cheap preview for the drawer chip (no text extraction, no images). */
export function previewContext(tracker: Tracker | null, drawer: Element | null): string[] {
  const pick = pickRegions(tracker, drawer);
  const seeing = pick.regions.filter((r) => r.querySelector("video") === null).map(regionLabel);
  if (pick.video) seeing.push(`Video ${videoLabel(pick.video)}`);
  return seeing.slice(0, 4);
}

export async function captureLiveContext(opts: { tracker: Tracker | null; drawer: Element | null; withImages: boolean }): Promise<LiveContext> {
  const pick = pickRegions(opts.tracker, opts.drawer);
  const lines: string[] = [];
  if (pick.section) lines.push(`Reading section: ${pick.section}${pick.section === "Intuition" ? ` (mode: ${readingMode()})` : ""}`);
  else lines.push(`Intuition reading mode: ${readingMode()}`);
  if (opts.tracker?.lastInteracted?.isConnected) lines.push(`Last used: ${regionLabel(opts.tracker.lastInteracted)}`);
  if (pick.video) lines.push(`Last played video: ${videoLabel(pick.video)}${pick.video.paused ? " (paused)" : " (playing)"}`);

  for (const el of pick.regions) {
    lines.push("", `## ${regionLabel(el)}`, describeElement(el));
  }

  const images: TutorImage[] = [];
  if (opts.withImages) {
    const [shot, frame] = await Promise.all([pick.screenshot ? screenshot(pick.screenshot) : null, pick.video ? videoFrame(pick.video) : null]);
    if (shot && pick.screenshot) images.push({ label: `Screenshot of "${regionLabel(pick.screenshot)}" as the learner sees it`, mediaType: "image/jpeg", data: shot });
    if (frame && pick.video) images.push({ label: `Current frame of video ${videoLabel(pick.video)}`, mediaType: "image/jpeg", data: frame });
  }

  const seeing = pick.regions.filter((r) => r.querySelector("video") === null).map(regionLabel);
  if (pick.video) seeing.push(`Video ${videoLabel(pick.video)}`);
  return { text: lines.join("\n"), images, seeing: seeing.slice(0, 4) };
}
