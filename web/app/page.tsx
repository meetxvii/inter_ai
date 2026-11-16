import { getCatalog } from "@/lib/content";
import { CatalogBrowser } from "./CatalogBrowser";

export default function Home() {
  const catalog = getCatalog();
  const written = catalog.reduce((n, f) => n + f.items.filter((i) => i.status !== "planned").length, 0);
  const total = catalog.reduce((n, f) => n + f.items.length, 0);

  return (
    <div className="frame pb-24 pt-14 sm:pt-20">
      <h1 className="algo-title max-w-[18ch]">Learn AI algorithms by running them</h1>
      <p className="algo-summary mt-5">
        Every page pairs a live playground with an animated explainer, code from scratch and with libraries, a
        one-card cheat sheet, and the interview questions that actually come up.
      </p>
      <p className="mt-3 text-sm text-ink-faint num">
        {written} of {total} algorithms written so far
      </p>
      <CatalogBrowser catalog={catalog} />
    </div>
  );
}
