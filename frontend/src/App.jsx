import { useState, useCallback } from 'react';
import axios from 'axios';
import { useDropzone } from 'react-dropzone';
import {
  UploadCloud,
  AlertCircle,
  Loader2,
  BrainCircuit,
  Activity,
  ShieldCheck,
  FileArchive,
} from 'lucide-react';

const API_URL = import.meta.env.VITE_API_URL || '/api';

function App() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const reset = () => {
    setResult(null);
    setError(null);
  };

  const onDrop = useCallback((accepted) => {
    const f = accepted[0];
    if (!f) return;
    setFile(f);
    reset();
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'application/zip': ['.zip'], 'application/x-zip-compressed': ['.zip'] },
    multiple: false,
  });

  const handlePredict = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);

    const fd = new FormData();
    fd.append('file', file);

    try {
      const { data } = await axios.post(`${API_URL}/predict`, fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      setResult(data);
    } catch (err) {
      setError(err.response?.data?.detail || 'Prediction failed. Is the backend running?');
    } finally {
      setLoading(false);
    }
  };

  const confidence = (prob) => {
    if (prob >= 0.9) return { text: 'High', color: 'text-emerald-400' };
    if (prob >= 0.7) return { text: 'Moderate', color: 'text-amber-400' };
    return { text: 'Low', color: 'text-red-400' };
  };

  const isSCLC = result?.prediction === 'SCLC';

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950 flex flex-col">
      {/* ─── Header ─── */}
      <header className="border-b border-slate-800/60 bg-slate-950/80 backdrop-blur-md sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center gap-3">
          <div className="bg-blue-600 p-2 rounded-xl">
            <BrainCircuit size={24} className="text-white" />
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight text-white">NeuroScan AI</h1>
            <p className="text-xs text-slate-500">Brain Metastasis Classifier &middot; SCLC vs NSCLC</p>
          </div>
          <div className="ml-auto flex items-center gap-2 text-xs text-slate-500">
            <ShieldCheck size={14} className="text-emerald-500" />
            <span>ResNet-18 + Grad-CAM</span>
          </div>
        </div>
      </header>

      {/* ─── Main ─── */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-10">
        <div className="grid grid-cols-1 lg:grid-cols-5 gap-8">

          {/* ── Left: Upload Panel (2 cols) ── */}
          <section className="lg:col-span-2 flex flex-col gap-6">
            <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-6 backdrop-blur-sm">
              <h2 className="text-sm font-semibold text-slate-400 uppercase tracking-wider mb-4 flex items-center gap-2">
                <UploadCloud size={16} />
                Upload MRI Data
              </h2>

              <div
                {...getRootProps()}
                className={`relative border-2 border-dashed rounded-xl flex flex-col items-center justify-center cursor-pointer transition-all min-h-[280px] ${
                  isDragActive
                    ? 'border-blue-500 bg-blue-500/10'
                    : 'border-slate-700 bg-slate-800/40 hover:border-slate-600 hover:bg-slate-800/60'
                }`}
              >
                <input {...getInputProps()} />
                {file ? (
                  <div className="text-center px-6">
                    <FileArchive size={48} className="mx-auto mb-3 text-blue-400" />
                    <p className="text-slate-300 font-medium text-sm truncate max-w-[250px]">{file.name}</p>
                    <p className="text-slate-500 text-xs mt-1">{(file.size / (1024 * 1024)).toFixed(1)} MB</p>
                    <p className="text-slate-600 text-xs mt-2">Click or drop to replace</p>
                  </div>
                ) : (
                  <div className="text-center px-6">
                    <FileArchive size={40} className="mx-auto mb-3 text-slate-600" />
                    <p className="text-slate-400 font-medium">
                      {isDragActive ? 'Drop ZIP here...' : 'Drag & drop patient MRI folder'}
                    </p>
                    <p className="text-slate-600 text-xs mt-1">ZIP file containing NIfTI (.nii / .nii.gz)</p>
                    <p className="text-slate-700 text-xs mt-1">Must include t1ce_img and core_seg files</p>
                  </div>
                )}
              </div>

              <button
                onClick={handlePredict}
                disabled={!file || loading}
                className={`mt-5 w-full flex items-center justify-center py-3.5 rounded-xl font-semibold text-sm transition-all ${
                  !file || loading
                    ? 'bg-slate-800 text-slate-600 cursor-not-allowed'
                    : 'bg-blue-600 text-white hover:bg-blue-500 shadow-lg shadow-blue-600/20 active:scale-[0.98]'
                }`}
              >
                {loading ? (
                  <>
                    <Loader2 className="animate-spin mr-2 h-4 w-4" />
                    Analyzing MRI volume...
                  </>
                ) : (
                  'Run Analysis'
                )}
              </button>

              {error && (
                <div className="mt-4 bg-red-500/10 border border-red-500/30 text-red-400 p-3 rounded-xl flex items-start text-xs">
                  <AlertCircle className="w-4 h-4 mr-2 mt-0.5 flex-shrink-0" />
                  <span>{error}</span>
                </div>
              )}
            </div>

            {/* Info card */}
            <div className="bg-slate-900/50 border border-slate-800 rounded-2xl p-5 text-xs text-slate-500 space-y-2">
              <p><span className="text-slate-400 font-medium">Input:</span> NIfTI volume (.nii/.nii.gz) in ZIP</p>
              <p><span className="text-slate-400 font-medium">Model:</span> ResNet-18 fine-tuned on T1CE MRI (2.5D)</p>
              <p><span className="text-slate-400 font-medium">Task:</span> Binary classification (SCLC vs NSCLC)</p>
              <p><span className="text-slate-400 font-medium">Explainability:</span> Grad-CAM on layer4 conv2</p>
              <p className="text-slate-600 pt-1 border-t border-slate-800">For research use only. Not a medical device.</p>
            </div>
          </section>

          {/* ── Right: Results Panel (3 cols) ── */}
          <section className="lg:col-span-3 flex flex-col gap-6">

            {!result ? (
              <div className="flex-1 bg-slate-900/40 border border-slate-800 rounded-2xl flex flex-col items-center justify-center min-h-[500px] text-slate-600">
                <div className="w-20 h-20 rounded-full bg-slate-800/60 border border-slate-700 flex items-center justify-center mb-4 pulse-ring">
                  <Activity size={28} className="text-slate-600" />
                </div>
                <p className="font-medium text-slate-500">Awaiting scan</p>
                <p className="text-xs mt-1">Upload a patient ZIP and run analysis</p>
              </div>
            ) : (
              <div className="animate-fade-up space-y-6">
                {/* Diagnosis cards */}
                <div className="grid grid-cols-2 gap-4">
                  <div className={`rounded-2xl p-5 border ${
                    isSCLC
                      ? 'bg-violet-500/10 border-violet-500/30'
                      : 'bg-orange-500/10 border-orange-500/30'
                  }`}>
                    <p className="text-xs font-medium text-slate-500 uppercase tracking-wider mb-1">Diagnosis</p>
                    <p className={`text-3xl font-extrabold ${isSCLC ? 'text-violet-400' : 'text-orange-400'}`}>
                      {result.prediction}
                    </p>
                    <p className="text-xs text-slate-500 mt-1">
                      {isSCLC ? 'Small Cell Lung Cancer' : 'Non-Small Cell Lung Cancer'}
                    </p>
                  </div>

                  <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-5">
                    <p className="text-xs font-medium text-slate-500 uppercase tracking-wider mb-1">Confidence</p>
                    <p className="text-3xl font-extrabold text-white">
                      {(result.probability * 100).toFixed(1)}%
                    </p>
                    <p className={`text-xs mt-1 font-medium ${confidence(result.probability).color}`}>
                      {confidence(result.probability).text}
                    </p>
                  </div>
                </div>

                {/* Analysis info */}
                <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-4 flex items-center gap-4">
                  <div className="flex-1 text-center">
                    <p className="text-2xl font-bold text-blue-400">{result.num_slices}</p>
                    <p className="text-xs text-slate-500">Slices Analyzed</p>
                  </div>
                  <div className="w-px h-10 bg-slate-700" />
                  <div className="flex-1 text-center">
                    <p className="text-2xl font-bold text-blue-400">z={result.best_slice_z}</p>
                    <p className="text-xs text-slate-500">Best Slice</p>
                  </div>
                  <div className="w-px h-10 bg-slate-700" />
                  <div className="flex-1 text-center">
                    <p className="text-2xl font-bold text-blue-400">2.5D</p>
                    <p className="text-xs text-slate-500">Strategy</p>
                  </div>
                </div>

                {/* Probability bar */}
                <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-5">
                  <div className="flex justify-between text-xs text-slate-500 mb-2">
                    <span>SCLC</span>
                    <span>NSCLC</span>
                  </div>
                  <div className="w-full h-3 bg-slate-800 rounded-full overflow-hidden relative">
                    <div
                      className={`h-full rounded-full transition-all duration-700 ${
                        isSCLC ? 'bg-violet-500' : 'bg-orange-500'
                      }`}
                      style={{
                        width: `${(isSCLC ? (1 - result.probability) : result.probability) * 100}%`,
                        marginLeft: isSCLC ? '0' : 'auto',
                        float: isSCLC ? 'left' : 'right',
                      }}
                    />
                  </div>
                </div>

                {/* Grad-CAM heatmap */}
                <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-5">
                  <h3 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-4">
                    Grad-CAM Activation Map (slice z={result.best_slice_z})
                  </h3>

                  <div className="grid grid-cols-2 gap-4">
                    <div>
                      <p className="text-[10px] text-slate-600 uppercase tracking-wider mb-2 text-center">Original MRI Slice</p>
                      <div className="bg-black rounded-xl overflow-hidden flex items-center justify-center aspect-square">
                        <img src={result.original_slice} alt="Original MRI slice" className="max-h-full max-w-full object-contain" />
                      </div>
                    </div>
                    <div>
                      <p className="text-[10px] text-slate-600 uppercase tracking-wider mb-2 text-center">Heatmap Overlay</p>
                      <div className="bg-black rounded-xl overflow-hidden flex items-center justify-center aspect-square">
                        <img src={result.heatmap} alt="Grad-CAM" className="max-h-full max-w-full object-contain" />
                      </div>
                    </div>
                  </div>

                  <p className="text-[10px] text-slate-600 mt-3 text-center leading-relaxed">
                    Red/yellow regions indicate high model attention &mdash; areas most influential to the classification decision.
                  </p>
                </div>
              </div>
            )}
          </section>
        </div>
      </main>

      {/* ─── Footer ─── */}
      <footer className="border-t border-slate-800/60 py-4 text-center text-xs text-slate-600">
        NeuroScan AI &middot; Deep Learning Brain Metastasis Classification &middot; Research Use Only
      </footer>
    </div>
  );
}

export default App;
