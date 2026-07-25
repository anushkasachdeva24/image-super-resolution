import { useRef, useState } from "react";

/**
 * Handles image selection (via click or drag-and-drop), shows a preview,
 * and triggers the enhancement request when the user clicks "Enhance Image".
 */
function ImageUpload({ onEnhance, isLoading, error }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef(null);

  const handleFile = (file) => {
    if (!file || !file.type.startsWith("image/")) return;
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleInputChange = (event) => {
    handleFile(event.target.files[0]);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    handleFile(event.dataTransfer.files[0]);
  };

  const handleEnhanceClick = () => {
    if (selectedFile) onEnhance(selectedFile);
  };

  return (
    <section className="bg-white rounded-xl border border-ink/10 p-6 sm:p-8">
      <h2 className="font-display text-lg font-semibold text-ink mb-4">
        1. Upload an image
      </h2>

      {/* Drop zone / file picker */}
      <div
        onClick={() => fileInputRef.current.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={`cursor-pointer rounded-lg border-2 border-dashed transition-colors flex flex-col items-center justify-center text-center px-6 py-10
          ${isDragging ? "border-signal bg-signal-light/40" : "border-ink/15 hover:border-signal/50"}`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/jpeg,image/png"
          onChange={handleInputChange}
          className="hidden"
        />
        <p className="text-sm text-slate">
          <span className="text-signal-dark font-medium">Click to upload</span>{" "}
          or drag and drop
        </p>
        <p className="text-xs text-slate/70 mt-1">JPEG or PNG, up to 10 MB</p>
      </div>

      {/* Preview */}
      {previewUrl && (
        <div className="mt-6">
          <p className="text-xs font-mono uppercase tracking-wide text-slate mb-2">
            Preview
          </p>
          <img
            src={previewUrl}
            alt="Selected preview"
            className="max-h-72 w-auto rounded-lg border border-ink/10 mx-auto"
          />
        </div>
      )}

      {error && (
        <p className="mt-4 text-sm text-red-600 bg-red-50 border border-red-200 rounded-md px-3 py-2">
          {error}
        </p>
      )}

      <div className="mt-6 flex justify-end">
        <button
          onClick={handleEnhanceClick}
          disabled={!selectedFile || isLoading}
          className="inline-flex items-center gap-2 rounded-lg bg-signal px-5 py-2.5 text-sm font-medium text-white transition-colors hover:bg-signal-dark disabled:opacity-40 disabled:cursor-not-allowed"
        >
          {isLoading ? "Enhancing..." : "Enhance Image"}
        </button>
      </div>
    </section>
  );
}

export default ImageUpload;
