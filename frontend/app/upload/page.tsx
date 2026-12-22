"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Brain, FileArchive, FileImage, LoaderCircle, RotateCcw, ShieldCheck, UploadCloud } from "lucide-react";
import { AppLayout } from "@/components/layout/app-layout";
import { ScanResults } from "@/components/scan-results";
import { Button } from "@/components/ui";
import { SCAN_ACCEPT, fileExtension, useScanFile } from "@/hooks/use-scan-file";
import { terminalStatuses } from "@/lib/audit-status";
import { formatBytes } from "@/lib/utils";
import { authSession } from "@/services/auth-service";
import { uploadService } from "@/services/upload-service";
import type { AuditDetailResponse, SampleItem } from "@/types";

const formats = ["ZIP", "PNG", "JPG", "DICOM", "NIfTI", "HDF5", "TIFF"];
const steps = [
  { id: 1, label: "Authenticity" },
  { id: 2, label: "Tumor location" },
  { id: 3, label: "Tumor type" },
];
const sampleLabels: Record<string, string> = {
  glioma: "Glioma",
  meningioma: "Meningioma",
  notumor: "No tumor",
  pituitary: "Pituitary",
  "tampered-slice-a": "Tampered A",
  "tampered-slice-b": "Tampered B",
};

export default function UploadPage() {
  const picker = useScanFile();
  const resultsRef = useRef<HTMLElement | null>(null);
  const [preview, setPreview] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const [audit, setAudit] = useState<AuditDetailResponse | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const token = typeof window === "undefined" ? null : authSession.getToken();
  const isZip = picker.file ? fileExtension(picker.file.name) === ".zip" : false;
  const processing = uploading || audit?.status === "queued" || audit?.status === "processing";
  const finished = Boolean(audit && (audit.status === "completed" || audit.status === "validated"));
  const activeStep = processing ? (audit?.status === "processing" ? 2 : 1) : finished ? 3 : picker.file ? 1 : 0;

  useEffect(() => {
    const currentToken = authSession.getToken();
    if (!currentToken) return;
    uploadService.listAnalyzeSamples(currentToken)
      .then((data) => setSamples(data.samples || []))
      .catch(() => setSamples([]));
  }, []);

  useEffect(() => {
    if (!picker.file || isZip || !picker.file.type.startsWith("image/")) {
      setPreview("");
      return;
    }
    const url = URL.createObjectURL(picker.file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [picker.file, isZip]);

  useEffect(() => {
    if (!audit || terminalStatuses.has(audit.status) || !token) return;
    const timer = setTimeout(async () => {
      try {
        const next = await uploadService.getAudit(audit.audit_id, token);
        setAudit(next);
      } catch (error) {
        setUploadError(error instanceof Error ? error.message : "Could not refresh analysis status.");
      }
    }, 1500);
    return () => clearTimeout(timer);
  }, [audit, token]);

  useEffect(() => {
    if (finished || processing) resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [finished, processing, audit?.audit_id]);

  const realSamples = useMemo(() => samples.filter((item) => item.kind === "real"), [samples]);
  const fakeSamples = useMemo(() => samples.filter((item) => item.kind === "fake"), [samples]);

  function resetAll() {
    picker.clear();
    setAudit(null);
    setUploadError("");
    setUploading(false);
  }

  async function loadSample(sample: SampleItem) {
    const currentToken = authSession.getToken();
    if (!currentToken) { window.location.replace("/login"); return; }
    try {
      const blob = await uploadService.getAnalyzeSample(sample.url, currentToken);
      picker.accept(new File([blob], sample.filename, { type: blob.type || "image/jpeg" }));
      setAudit(null);
      setUploadError("");
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : "Could not load the sample.");
    }
  }

  async function submitUpload() {
    if (!picker.file || uploading) return;
    const currentToken = authSession.getToken();
    if (!currentToken) { window.location.replace("/login"); return; }
    setUploading(true);
    setUploadError("");
    setAudit(null);
    try {
      const result = await uploadService.uploadScan(picker.file, currentToken);
      sessionStorage.setItem("medshield_last_audit", JSON.stringify({ audit_id: result.audit_id, original_filename: picker.file.name, files_count: result.files_count }));
      const detail = await uploadService.getAudit(result.audit_id, currentToken);
      setAudit(detail);
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : "Upload failed. Please try again.");
    } finally {
      setUploading(false);
    }
  }

  return (
    <AppLayout>
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="med-kicker">MRI analysis</p>
          <h1 className="mt-2 text-3xl font-semibold tracking-tight text-white">Upload a scan</h1>
          <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-400">
            One upload checks authenticity, marks the tumor or tamper region, and returns the tumor type only if the scan is real.
          </p>
        </div>
        <Button type="button" onClick={resetAll} className="min-h-10 whitespace-nowrap rounded-xl border border-slate-700 bg-transparent px-4 text-sm text-slate-200 hover:bg-white/5">
          <RotateCcw size={16} />
          New scan
        </Button>
      </div>

      <ol className="mt-5 grid grid-cols-3 gap-2">
        {steps.map((step) => {
          const done = activeStep > step.id || finished;
          const current = activeStep === step.id || (processing && step.id === 1);
          return (
            <li key={step.id} className={`rounded-2xl border px-3 py-3 ${done ? "border-teal-300/25 bg-teal-300/10" : current ? "border-cyan-300/25 bg-cyan-300/5" : "border-white/5 bg-white/[0.03]"}`}>
              <p className="text-[11px] font-semibold uppercase tracking-[.14em] text-teal-300">0{step.id}</p>
              <p className="mt-1 text-sm font-medium text-white">{step.label}</p>
            </li>
          );
        })}
      </ol>

      {!finished && (
        <section className="med-panel mt-5 p-5 md:p-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-semibold text-white">Choose the MRI</h2>
              <p className="mt-1 text-sm text-slate-400">Drop a file, browse, or start from a sample. Maximum size is 80 MB.</p>
            </div>
            <div className="flex flex-wrap gap-2">
              {formats.map((format) => (
                <span key={format} className="rounded-full border border-white/10 bg-white/[0.03] px-2.5 py-1 text-[11px] font-medium text-slate-300">{format}</span>
              ))}
            </div>
          </div>

          <div
            onDragOver={picker.onDragOver}
            onDragLeave={picker.onDragLeave}
            onDrop={(event) => { picker.onDrop(event); setAudit(null); setUploadError(""); }}
            className={`med-dropzone mt-5 p-7 text-center transition-colors ${picker.dragging ? "is-dragging" : ""}`}
          >
            <input id="scan-file" type="file" accept={SCAN_ACCEPT} className="sr-only" onChange={(event) => { picker.onChange(event); setAudit(null); setUploadError(""); }} disabled={processing} />
            <label htmlFor="scan-file" className={`mx-auto flex max-w-lg flex-col items-center ${processing ? "cursor-not-allowed opacity-60" : "cursor-pointer"}`}>
              <span className="grid h-14 w-14 place-items-center rounded-2xl bg-teal-400/10 text-teal-200"><UploadCloud size={26} /></span>
              <span className="mt-4 font-semibold text-slate-100">Drop a scan or ZIP here</span>
              <span className="mt-1 text-sm text-slate-400">or <span className="font-semibold text-teal-200 underline underline-offset-2">browse files</span></span>
            </label>
          </div>

          {(preview || picker.file) && (
            <div className="mt-4 grid gap-4 md:grid-cols-[180px_minmax(0,1fr)]">
              {preview && (
                <div className="overflow-hidden rounded-2xl border border-white/10 bg-black">
                  <img src={preview} alt="Selected MRI preview" className="h-40 w-full object-contain md:h-full" />
                </div>
              )}
              {picker.file && (
                <div className="med-subpanel flex min-w-0 items-center gap-3 p-4">
                  <span className="grid h-11 w-11 shrink-0 place-items-center rounded-xl bg-teal-400/10 text-teal-200">{isZip ? <FileArchive size={19} /> : <FileImage size={19} />}</span>
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-sm font-semibold text-slate-100">{picker.file.name}</p>
                    <p className="mt-1 text-xs text-slate-400">{formatBytes(picker.file.size)} · Ready to analyze</p>
                  </div>
                </div>
              )}
            </div>
          )}

          <div className="mt-5 grid gap-4 md:grid-cols-2">
            <div>
              <p className="text-xs font-semibold uppercase tracking-[.14em] text-slate-500">Real samples</p>
              <div className="mt-2 flex flex-wrap gap-2">
                {realSamples.map((sample) => (
                  <button key={sample.id} type="button" disabled={processing} onClick={() => loadSample(sample)} className="rounded-full border border-emerald-300/20 bg-emerald-300/10 px-3 py-1.5 text-xs text-emerald-100 disabled:opacity-50">
                    {sampleLabels[sample.id] || sample.id}
                  </button>
                ))}
              </div>
            </div>
            <div>
              <p className="text-xs font-semibold uppercase tracking-[.14em] text-slate-500">Tamper checks</p>
              <div className="mt-2 flex flex-wrap gap-2">
                {fakeSamples.map((sample) => (
                  <button key={sample.id} type="button" disabled={processing} onClick={() => loadSample(sample)} className="rounded-full border border-amber-300/20 bg-amber-300/10 px-3 py-1.5 text-xs text-amber-100 disabled:opacity-50">
                    {sampleLabels[sample.id] || sample.id}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {picker.error && <p role="alert" className="mt-4 rounded-xl border border-red-300/20 bg-red-300/5 px-4 py-3 text-sm text-red-200">{picker.error}</p>}
          {uploadError && <p role="alert" className="mt-4 rounded-xl border border-red-300/20 bg-red-300/5 px-4 py-3 text-sm text-red-200">{uploadError}</p>}

          <Button disabled={!picker.file || processing} onClick={submitUpload} className="mt-5 min-h-12 w-full rounded-2xl text-sm font-semibold">
            {processing ? <LoaderCircle size={16} className="animate-spin" /> : <Brain size={16} />}
            {processing ? "Running all models…" : "Analyze scan"}
          </Button>
        </section>
      )}

      <section ref={resultsRef} className="mt-5">
        {processing && (
          <div role="status" className="med-panel flex min-h-[280px] flex-col items-center justify-center p-8 text-center">
            <LoaderCircle className="animate-spin text-teal-200" size={32} />
            <p className="mt-4 font-medium text-white">Checking authenticity, then location and tumor type</p>
            <p className="mt-2 max-w-md text-sm leading-6 text-slate-400">Fake or tampered scans stop before a tumor-type label is assigned.</p>
            <div className="mt-6 h-2 w-full max-w-sm overflow-hidden rounded-full bg-slate-800">
              <div className="h-full w-2/3 animate-pulse rounded-full bg-teal-300" />
            </div>
          </div>
        )}

        {!processing && audit?.status === "failed" && (
          <div role="alert" className="med-panel p-6 text-sm text-red-200">{audit.error_message || "Analysis failed."}</div>
        )}

        {!processing && finished && audit && token && (
          <div className="space-y-4">
            <div className="med-subpanel flex flex-wrap items-center justify-between gap-3 px-4 py-3">
              <div className="min-w-0">
                <p className="truncate text-sm font-semibold text-white">{audit.original_filename}</p>
                <p className="mt-1 text-xs text-slate-400">Audit #{audit.audit_id} · {audit.summary?.slices_count ?? audit.files_count} slice{(audit.summary?.slices_count ?? audit.files_count) === 1 ? "" : "s"}</p>
              </div>
              <Button type="button" onClick={resetAll} className="min-h-10 rounded-xl border border-slate-700 bg-transparent px-4 text-sm text-slate-200 hover:bg-white/5">
                Analyze another scan
              </Button>
            </div>
            <div className="med-panel p-5 md:p-6">
              <ScanResults audit={audit} token={token} />
            </div>
          </div>
        )}

        {!audit && !processing && (
          <div className="med-panel flex min-h-[180px] items-center gap-4 p-5 text-slate-400">
            <ShieldCheck size={28} className="shrink-0 text-slate-500" />
            <p className="text-sm leading-6">Results appear here after analysis. A fake or tampered scan never receives a tumor-type label.</p>
          </div>
        )}
      </section>
    </AppLayout>
  );
}
