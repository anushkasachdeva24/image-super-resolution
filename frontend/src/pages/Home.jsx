import { useState } from "react";
import ImageUpload from "../components/ImageUpload";
import ResultsDisplay from "../components/ResultsDisplay";
import Spinner from "../components/Spinner";
import { enhanceImage } from "../services/api";

/**
 * Home page: owns the enhancement workflow state (loading, result, error)
 * and wires the ImageUpload and ResultsDisplay components together.
 */
function Home() {
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleEnhance = async (file) => {
    setIsLoading(true);
    setError(null);
    setResult(null);

    try {
      const data = await enhanceImage(file);
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <main className="max-w-5xl mx-auto px-6 py-10">
      <div className="mb-8">
        <h2 className="font-display text-2xl sm:text-3xl font-semibold text-ink">
          Enhance your images with SRCNN
        </h2>
        <p className="text-slate mt-2 max-w-2xl">
          Upload a low-quality image and let a convolutional neural network
          sharpen it. The result is measured against the original using
          PSNR and SSIM.
        </p>
      </div>

      <ImageUpload onEnhance={handleEnhance} isLoading={isLoading} error={error} />

      {isLoading && <Spinner />}

      {result && !isLoading && <ResultsDisplay result={result} />}
    </main>
  );
}

export default Home;
