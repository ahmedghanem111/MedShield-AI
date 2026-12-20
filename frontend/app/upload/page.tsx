"use client";

import Link from "next/link";
import { useState } from "react";
import { FileArchive, FileCheck2, FileImage, LockKeyhole, LoaderCircle, Trash2, UploadCloud } from "lucide-react";
import { AppLayout } from "@/components/layout/app-layout";
import { Button } from "@/components/ui";
import { SCAN_ACCEPT, fileExtension, useScanFile } from "@/hooks/use-scan-file";
import { formatBytes } from "@/lib/utils";
import { authSession } from "@/services/auth-service";
import { uploadService } from "@/services/upload-service";

const formats = ["ZIP", "PNG", "JPG", "DICOM", "NIfTI", "HDF5", "TIFF"];

export default function UploadPage() {
  const picker = useScanFile();
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const isZip = picker.file ? fileExtension(picker.file.name) === ".zip" : false;

  async function submitUpload() {
    if (!picker.file || uploading) return;
    const token = authSession.getToken();
    if (!token) { window.location.replace("/login"); return; }
    setUploading(true);
    setUploadError("");
    try {
      const result = await uploadService.uploadScan(picker.file, token);
      sessionStorage.setItem("medshield_last_audit", JSON.stringify({ audit_id: result.audit_id, original_filename: picker.file.name, files_count: result.files_count }));
      window.location.assign(`/results/${result.audit_id}`);
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : "Upload failed. Please try again.");
      setUploading(false);
    }
  }

  return <AppLayout>
    <div>
      <p className="text-xs font-semibold uppercase tracking-[.18em] text-cyan-300">New audit</p>
      <h1 className="mt-2 text-3xl font-semibold tracking-tight text-white">Upload MRI scan</h1>
      <p className="mt-2 text-sm leading-6 text-slate-400">Upload one MRI file or a ZIP of slices. The detector will check authenticity, tumor presence, and mark the suspicious region.</p>
    </div>

    <div className="mt-8 grid min-w-0 gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
      <section className="med-panel min-w-0 p-5 md:p-7">
        <h2 className="font-semibold text-white">Select a scan</h2>
        <p className="mt-1 text-sm text-slate-400">ZIP archives and medical MRI files up to 80 MB are supported.</p>
        <div className="mt-4 flex flex-wrap gap-2">{formats.map((format) => <span key={format} className="rounded-full border border-cyan-300/15 bg-cyan-300/5 px-3 py-1 text-xs font-medium text-cyan-100">{format}</span>)}</div>

        <div onDragOver={picker.onDragOver} onDragLeave={picker.onDragLeave} onDrop={picker.onDrop} className={`med-dropzone mt-6 p-8 text-center transition-colors md:p-12 ${picker.dragging ? "is-dragging" : ""}`}>
          <input id="scan-file" type="file" accept={SCAN_ACCEPT} className="sr-only" onChange={picker.onChange} disabled={uploading}/>
          <label htmlFor="scan-file" className={`mx-auto flex max-w-lg flex-col items-center ${uploading ? "cursor-not-allowed opacity-60" : "cursor-pointer"}`}>
            <span className="grid h-14 w-14 place-items-center rounded-2xl border border-cyan-300/10 bg-cyan-300/5 text-cyan-200"><UploadCloud size={27}/></span>
            <span className="mt-4 font-semibold text-slate-100">Drop a scan or ZIP here</span>
            <span className="mt-1 text-sm text-slate-400">or <span className="font-semibold text-cyan-200 underline underline-offset-2">browse files</span> from your device</span>
            <span className="mt-4 text-xs text-slate-500">PNG, JPG, DICOM, NIfTI, HDF5, TIFF, or ZIP · Maximum 80 MB</span>
          </label>
        </div>

        {picker.error && <p role="alert" className="mt-4 rounded-xl border border-red-300/20 bg-red-300/5 px-4 py-3 text-sm text-red-200">{picker.error}</p>}
        {uploadError && <p role="alert" className="mt-4 rounded-xl border border-red-300/20 bg-red-300/5 px-4 py-3 text-sm text-red-200">{uploadError}</p>}

        {picker.file && <div className="med-subpanel mt-4 flex min-w-0 items-center gap-3 p-4"><span className="grid h-10 w-10 shrink-0 place-items-center rounded-lg border border-cyan-300/10 bg-cyan-300/5 text-cyan-200">{isZip ? <FileArchive size={19}/> : <FileImage size={19}/>}</span><div className="min-w-0 flex-1"><p className="truncate text-sm font-semibold text-slate-100">{picker.file.name}</p><p className="mt-1 text-xs text-slate-400">{formatBytes(picker.file.size)} · Ready to analyze</p></div><FileCheck2 size={18} className="shrink-0 text-emerald-300"/><button disabled={uploading} onClick={picker.clear} aria-label="Remove selected file" className="rounded-lg p-2 text-slate-400 transition hover:bg-white/5 hover:text-red-200 disabled:opacity-40"><Trash2 size={17}/></button></div>}

        {uploading && <div role="status" className="mt-4"><div className="flex items-center gap-2 text-sm font-medium text-cyan-200"><LoaderCircle size={17} className="animate-spin"/>Uploading scan and starting analysis…</div><div className="mt-3 h-2 overflow-hidden rounded-full bg-slate-800"><div className="h-full w-1/3 animate-pulse rounded-full bg-cyan-300"/></div></div>}

        <div className="mt-6 flex flex-col-reverse justify-between gap-3 border-t border-slate-700/70 pt-5 sm:flex-row sm:items-center"><Link href="/dashboard" className="rounded-lg px-3 py-2 text-center text-sm font-medium text-slate-400 transition hover:bg-white/5 hover:text-slate-100">Cancel</Link><Button disabled={!picker.file || uploading} onClick={submitUpload} className="min-h-10 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-[#07111f] hover:bg-cyan-300">{uploading ? <><LoaderCircle size={16} className="animate-spin"/>Uploading…</> : <><LockKeyhole size={16}/>Analyze securely</>}</Button></div>
      </section>

      <aside className="med-panel h-fit p-5">
        <div className="grid h-10 w-10 place-items-center rounded-xl border border-cyan-300/10 bg-cyan-300/5 text-cyan-200"><LockKeyhole size={19}/></div>
        <h2 className="mt-4 font-semibold text-white">What the model returns</h2>
        <ul className="mt-3 space-y-3 text-sm leading-5 text-slate-400">
          <li>Real or fake decision for each slice.</li>
          <li>Tumor present or not, with a marked region.</li>
          <li>Heatmap, bounding boxes, and a short reason.</li>
          <li>3D NIfTI, DICOM, and HDF5 volumes are split into slices automatically.</li>
        </ul>
      </aside>
    </div>

    <div className="med-subpanel mt-6 flex items-start gap-3 p-4 text-xs leading-5 text-slate-400"><LockKeyhole size={16} className="mt-0.5 shrink-0 text-cyan-200"/>Your files can contain sensitive health information. Make sure you are authorized to submit them.</div>
  </AppLayout>;
}
