/**
 * Displays the original vs. enhanced image side by side, along with
 * the quality metrics (PSNR, SSIM) and processing time returned by
 * the backend. Also provides a download button for the enhanced image.
 */
function ResultsDisplay({ result }) {
  const originalSrc = `data:image/png;base64,${result.original_image}`;
  const enhancedSrc = `data:image/png;base64,${result.enhanced_image}`;

  const handleDownload = () => {
    const link = document.createElement("a");
    link.href = enhancedSrc;
    link.download = "enhanced-image.png";
    link.click();
  };

  return (
    <section className="bg-white rounded-xl border border-ink/10 p-6 sm:p-8 mt-6">
      <h2 className="font-display text-lg font-semibold text-ink mb-6">
        2. Results
      </h2>

      {/* Side-by-side comparison */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
        <div>
          <p className="text-xs font-mono uppercase tracking-wide text-slate mb-2">
            Original
          </p>
          <img
            src={originalSrc}
            alt="Original"
            className="w-full rounded-lg border border-ink/10"
          />
        </div>
        <div>
          <p className="text-xs font-mono uppercase tracking-wide text-signal-dark mb-2">
            Enhanced
          </p>
          <img
            src={enhancedSrc}
            alt="Enhanced"
            className="w-full rounded-lg border border-signal/30"
          />
        </div>
      </div>

      {/* Metrics readout, styled like a lab instrument panel */}
      <div className="mt-8 grid grid-cols-3 divide-x divide-ink/10 rounded-lg border border-ink/10 bg-ink/[0.02]">
        <MetricReadout label="PSNR" value={result.psnr} unit="dB" />
        <MetricReadout label="SSIM" value={result.ssim} unit="" />
        <MetricReadout
          label="Time"
          value={result.processing_time_seconds}
          unit="s"
        />
      </div>

      <div className="mt-6 flex justify-end">
        <button
          onClick={handleDownload}
          className="inline-flex items-center gap-2 rounded-lg border border-signal text-signal-dark px-5 py-2.5 text-sm font-medium transition-colors hover:bg-signal-light"
        >
          Download Enhanced Image
        </button>
      </div>
    </section>
  );
}

function MetricReadout({ label, value, unit }) {
  return (
    <div className="px-4 py-4 text-center">
      <p className="text-xs font-mono uppercase tracking-wide text-slate">
        {label}
      </p>
      <p className="font-mono text-2xl font-semibold text-ink mt-1">
        {value}
        <span className="text-sm text-slate ml-1">{unit}</span>
      </p>
    </div>
  );
}

export default ResultsDisplay;
