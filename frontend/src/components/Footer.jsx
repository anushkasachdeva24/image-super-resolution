/**
 * Simple footer with project attribution and tech stack.
 */
function Footer() {
  return (
    <footer className="border-t border-ink/10 mt-16">
      <div className="max-w-5xl mx-auto px-6 py-6 flex flex-col sm:flex-row items-center justify-between gap-2 text-sm text-slate">
        <p>Image Super Resolution &mdash; built with SRCNN</p>
        <p className="font-mono text-xs text-slate/80">
          React &middot; FastAPI &middot; PyTorch
        </p>
      </div>
    </footer>
  );
}

export default Footer;
