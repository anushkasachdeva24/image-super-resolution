/**
 * Top navigation bar. Displays the project title and a small
 * badge indicating which model powers the enhancement.
 */
function Navbar() {
  return (
    <header className="border-b border-ink/10 bg-white/70 backdrop-blur-sm sticky top-0 z-10">
      <div className="max-w-5xl mx-auto px-6 py-4 flex items-center justify-between">
        <div className="flex items-baseline gap-3">
          <h1 className="font-display text-xl font-semibold tracking-tight text-ink">
            Image Super Resolution
          </h1>
          <span className="hidden sm:inline-flex items-center rounded-full border border-signal/30 bg-signal-light px-2.5 py-0.5 text-xs font-mono font-medium text-signal-dark">
            SRCNN
          </span>
        </div>

        <a
          href="https://github.com"
          target="_blank"
          rel="noopener noreferrer"
          className="text-sm text-slate hover:text-ink transition-colors"
        >
          View on GitHub
        </a>
      </div>
    </header>
  );
}

export default Navbar;
