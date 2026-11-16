import Link from "next/link";

export default function NotFound() {
  return (
    <div className="frame py-24">
      <h1 className="algo-title">No algorithm here</h1>
      <p className="algo-summary mt-4">This page doesn’t exist yet. It may still be on the roadmap.</p>
      <Link href="/" className="btn btn-primary mt-8">
        Browse all algorithms
      </Link>
    </div>
  );
}
