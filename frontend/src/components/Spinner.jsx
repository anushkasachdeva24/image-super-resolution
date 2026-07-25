/**
 * Loading spinner shown while the backend is processing an image.
 */
function Spinner({ label = "Enhancing image..." }) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 py-10">
      <div className="h-8 w-8 rounded-full border-2 border-signal/25 border-t-signal animate-spin" />
      <p className="text-sm font-mono text-slate">{label}</p>
    </div>
  );
}

export default Spinner;
