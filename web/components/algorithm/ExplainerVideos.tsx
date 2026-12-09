import { existsSync } from "node:fs";
import { join } from "node:path";
import type { SceneRef } from "@/lib/content/types";

/**
 * Pre-rendered Manim scenes from public/media/<slug>/. Missing renders show how to make them.
 * Each figure is a tutor region; the tutor grabs the current frame of the last-played video.
 */
export function ExplainerVideos({ slug, scenes }: { slug: string; scenes: SceneRef[] }) {
  if (scenes.length === 0) return null;
  const mediaDir = join(process.cwd(), "public", "media", slug);
  return (
    <div className="space-y-6">
      {scenes.map((scene) => {
        const rendered = existsSync(join(mediaDir, `${scene.id}.mp4`));
        const poster = existsSync(join(mediaDir, `${scene.id}.jpg`)) ? `/media/${slug}/${scene.id}.jpg` : undefined;
        return (
          <figure key={scene.id} data-tutor-region={`Explainer video: ${scene.title}`}>
            <div className="overflow-hidden rounded-md" style={{ background: "var(--screen)" }}>
              {rendered ? (
                <video
                  className="block aspect-video w-full"
                  src={`/media/${slug}/${scene.id}.mp4`}
                  data-scene-id={scene.id}
                  poster={poster}
                  controls
                  preload="metadata"
                  playsInline
                />
              ) : (
                <div className="flex aspect-video w-full flex-col items-center justify-center gap-2 p-6 text-center text-sm text-[#a9b2c1]">
                  <p className="font-semibold text-[#e4e8ee]">This animation hasn’t been rendered yet</p>
                  <p>
                    Run <code className="font-mono">cd python && uv run inter-ai-render {slug}</code>
                  </p>
                </div>
              )}
            </div>
            <figcaption className="mt-2 text-sm text-ink-soft">{scene.title}</figcaption>
          </figure>
        );
      })}
    </div>
  );
}
