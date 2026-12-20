"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { useParams } from "next/navigation";
import { ArrowLeft, CircleAlert, Clock3, LoaderCircle, RefreshCw, ShieldAlert, ShieldCheck, XCircle } from "lucide-react";
import { AppLayout } from "@/components/layout/app-layout";
import { AuthImage } from "@/components/auth-image";
import { Button } from "@/components/ui";
import { ApiError } from "@/lib/api-client";
import { isFinished, statusLabels, statusStyles, terminalStatuses } from "@/lib/audit-status";
import { formatDate } from "@/lib/utils";
import { authSession } from "@/services/auth-service";
import { uploadService } from "@/services/upload-service";
import type { AuditDetailResponse, SliceResult } from "@/types";

function percent(value: number) {
  return `${Math.round(value * 100)}%`;
}

export default function AuditResultPage() {
  const params = useParams<{ audit_id: string }>();
  const auditId = Number(params.audit_id);
  const [audit, setAudit] = useState<AuditDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [retryKey, setRetryKey] = useState(0);
  const [filter, setFilter] = useState<"all" | "fake" | "tumor">("all");
  const [selected, setSelected] = useState(0);
  const token = typeof window === "undefined" ? null : authSession.getToken();

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    if (!Number.isSafeInteger(auditId) || auditId < 1) {
      setError("This audit ID is not valid.");
      setLoading(false);
      return;
    }
    const currentToken = authSession.getToken();
    if (!currentToken) { window.location.replace("/login"); return; }

    async function checkStatus() {
      try {
        const response = await uploadService.getAudit(auditId, currentToken!);
        if (!active) return;
        setAudit(response);
        setError("");
        setLoading(false);
        if (!terminalStatuses.has(response.status)) timer = setTimeout(checkStatus, 2500);
      } catch (reason) {
        if (!active) return;
        setLoading(false);
        if (reason instanceof ApiError && reason.status === 404) {
          setError("Audit session not found. It may have been removed or may not be available to this account.");
        } else if (reason instanceof ApiError && reason.status === 401) {
          // The API client clears an expired session and redirects to login.
        } else {
          setError(reason instanceof Error ? reason.message : "Could not load this audit session.");
        }
      }
    }
    void checkStatus();
    return () => { active = false; if (timer) clearTimeout(timer); };
  }, [auditId, retryKey]);

  const slices = audit?.slices ?? [];
  const visibleSlices = useMemo(() => slices.filter((slice) => {
    if (filter === "fake") return slice.is_fake;
    if (filter === "tumor") return slice.has_tumor;
    return true;
  }), [slices, filter]);
  const current: SliceResult | undefined = visibleSlices.find((slice) => slice.index === selected) ?? visibleSlices[0];
  const inProgress = audit?.status === "queued" || audit?.status === "processing";

  return <AppLayout>
    <Link href="/results" className="inline-flex items-center gap-2 rounded-lg text-sm font-medium text-slate-400 transition hover:text-cyan-200 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-300"><ArrowLeft size={16}/>All results</Link>
    <div className="mt-5"><p className="text-xs font-semibold uppercase tracking-[.18em] text-cyan-300">Audit session</p><h1 className="mt-2 break-all text-3xl font-semibold tracking-tight text-white">{audit?.original_filename ?? `Audit ${auditId || ""}`}</h1><p className="mt-2 text-sm leading-6 text-slate-400">Authenticity, tumor findings, and marked regions for this scan.</p></div>

    {loading && <section role="status" className="med-panel mt-8 p-8 text-center"><LoaderCircle className="mx-auto animate-spin text-cyan-200" size={28}/><p className="mt-4 text-sm text-slate-400">Loading audit status…</p></section>}

    {!loading && error && <section role="alert" className="med-panel mt-8 p-8 text-center"><CircleAlert className="mx-auto text-red-300" size={28}/><p className="mx-auto mt-4 max-w-lg text-sm leading-6 text-red-200">{error}</p>{!error.includes("not valid") && <Button className="mt-5 min-h-10 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-[#07111f] hover:bg-cyan-300" onClick={() => { setLoading(true); setError(""); setRetryKey((key) => key + 1); }}><RefreshCw size={16}/>Try again</Button>}</section>}

    {!loading && audit && <>
      <section className="med-panel mt-8 p-6 md:p-8">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex min-w-0 items-center gap-3">
            {audit.status === "failed" ? <XCircle className="shrink-0 text-red-300" size={24}/> : inProgress ? <Clock3 className="shrink-0 text-blue-200" size={24}/> : audit.summary?.overall_is_fake ? <ShieldAlert className="shrink-0 text-red-300" size={24}/> : <ShieldCheck className="shrink-0 text-emerald-300" size={24}/>}
            <div className="min-w-0">
              <h2 className="font-semibold text-white">{audit.summary?.overall_decision ?? "Audit status"}</h2>
              <p className="mt-1 text-sm leading-5 text-slate-400">{audit.status === "queued" ? "Your scan is waiting for analysis." : audit.status === "processing" ? "The model is reading the scan and marking suspicious regions." : isFinished(audit.status) ? "Analysis completed. Review the findings below." : (audit.error_message || "Background processing did not complete successfully.")}</p>
            </div>
          </div>
          <div className="flex shrink-0 items-center gap-3"><span role="status" aria-label={`Audit status: ${statusLabels[audit.status]}`} className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-sm font-semibold ${statusStyles[audit.status]}`}><span className="h-1.5 w-1.5 rounded-full bg-current"/>{statusLabels[audit.status]}</span>{inProgress && <span className="inline-flex items-center gap-2 text-xs font-medium text-blue-200"><LoaderCircle size={14} className="animate-spin"/>Updating</span>}</div>
        </div>
        {inProgress && <div className="mt-6 h-2 overflow-hidden rounded-full bg-slate-800" role="progressbar" aria-label="Audit processing in progress"><div className="h-full w-1/3 animate-pulse rounded-full bg-cyan-300"/></div>}
        <div className="mt-7 grid gap-4 border-t border-slate-700/70 pt-6 sm:grid-cols-2 xl:grid-cols-4">
          <div><p className="text-xs uppercase tracking-wide text-slate-500">Audit ID</p><p className="mt-1 font-medium text-slate-100">{audit.audit_id}</p></div>
          <div><p className="text-xs uppercase tracking-wide text-slate-500">Slices analyzed</p><p className="mt-1 font-medium text-slate-100">{audit.summary?.slices_count ?? audit.files_count}</p></div>
          <div><p className="text-xs uppercase tracking-wide text-slate-500">Fake slices</p><p className="mt-1 font-medium text-slate-100">{audit.summary?.fake_count ?? "—"}</p></div>
          <div><p className="text-xs uppercase tracking-wide text-slate-500">Created</p><p className="mt-1 font-medium text-slate-100">{formatDate(audit.created_at)}</p></div>
        </div>
      </section>

      {audit.summary && <section className="mt-5 grid gap-4 lg:grid-cols-3">
        <article className="med-panel min-w-0 p-5"><p className="text-xs uppercase tracking-wide text-slate-500">Authenticity</p><p className={`mt-2 text-2xl font-semibold ${audit.summary.overall_is_fake ? "text-red-200" : "text-emerald-200"}`}>{audit.summary.overall_is_fake ? "Fake / edited" : "Real"}</p><p className="mt-2 text-sm text-slate-400">Mean fake probability {percent(audit.summary.mean_fake_probability)}</p></article>
        <article className="med-panel min-w-0 p-5"><p className="text-xs uppercase tracking-wide text-slate-500">Tumor</p><p className={`mt-2 text-2xl font-semibold ${audit.summary.overall_has_tumor ? "text-amber-200" : "text-slate-100"}`}>{audit.summary.overall_has_tumor ? "Detected" : "Not detected"}</p><p className="mt-2 text-sm text-slate-400">{audit.summary.tumor_count} {audit.summary.tumor_count === 1 ? "slice" : "slices"} with a tumor finding</p></article>
        <article className="med-panel min-w-0 p-5"><p className="text-xs uppercase tracking-wide text-slate-500">Model</p><p className="mt-2 break-all text-lg font-semibold text-white">{audit.summary.model_name}</p><p className="mt-2 text-sm text-slate-400">Texture-aware MRI detector</p></article>
      </section>}

      {slices.length > 0 && token && <section className="mt-6 grid gap-6 xl:grid-cols-[280px_minmax(0,1fr)]">
        <aside className="med-panel p-4">
          <div className="flex gap-2">{(["all", "fake", "tumor"] as const).map((item) => <button key={item} onClick={() => setFilter(item)} className={`rounded-lg px-3 py-1.5 text-xs font-semibold capitalize ${filter === item ? "bg-cyan-400 text-[#07111f]" : "bg-white/5 text-slate-300"}`}>{item}</button>)}</div>
          <div className="mt-4 max-h-[640px] space-y-2 overflow-auto">
            {visibleSlices.map((slice) => <button key={slice.index} onClick={() => setSelected(slice.index)} className={`w-full rounded-xl border px-3 py-3 text-left ${current?.index === slice.index ? "border-cyan-300/40 bg-cyan-300/10" : "border-slate-700/70 bg-[#0d1728]"}`}>
              <p className="truncate text-sm font-medium text-slate-100">{slice.name}</p>
              <p className="mt-1 text-xs text-slate-400">{slice.is_fake ? "Fake" : "Real"} · {slice.has_tumor ? "Tumor" : "No tumor"} · fake {percent(slice.prob_fake)}</p>
            </button>)}
            {visibleSlices.length === 0 && <p className="px-1 py-6 text-center text-sm text-slate-500">No slices match this filter.</p>}
          </div>
        </aside>

        {current && <div className="space-y-5">
          <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
            <figure className="med-panel overflow-hidden"><AuthImage auditId={audit.audit_id} sliceIndex={current.index} kind="preview" token={token} alt={`${current.name} original`} className="aspect-square w-full object-cover"/><figcaption className="px-4 py-3 text-sm text-slate-300">Original slice</figcaption></figure>
            <figure className="med-panel overflow-hidden"><AuthImage auditId={audit.audit_id} sliceIndex={current.index} kind="overlay" token={token} alt={`${current.name} overlay`} className="aspect-square w-full object-cover"/><figcaption className="px-4 py-3 text-sm text-slate-300">Marked region</figcaption></figure>
            <figure className="med-panel overflow-hidden"><AuthImage auditId={audit.audit_id} sliceIndex={current.index} kind="heatmap" token={token} alt={`${current.name} heatmap`} className="aspect-square w-full object-cover"/><figcaption className="px-4 py-3 text-sm text-slate-300">Model heatmap</figcaption></figure>
          </section>
          <section className="med-panel p-5 md:p-6">
            <h3 className="font-semibold text-white">{current.decision}</h3>
            <p className="mt-2 text-sm leading-6 text-slate-400">{current.reason}</p>
            <div className="mt-5 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <div><p className="text-xs uppercase tracking-wide text-slate-500">Fake probability</p><p className="mt-1 font-medium text-slate-100">{percent(current.prob_fake)}</p></div>
              <div><p className="text-xs uppercase tracking-wide text-slate-500">Tumor probability</p><p className="mt-1 font-medium text-slate-100">{percent(current.prob_tumor)}</p></div>
              <div><p className="text-xs uppercase tracking-wide text-slate-500">Mask pixels</p><p className="mt-1 font-medium text-slate-100">{current.mask_pixels}</p></div>
              <div><p className="text-xs uppercase tracking-wide text-slate-500">Boxes</p><p className="mt-1 font-medium text-slate-100">{current.bboxes.length}</p></div>
            </div>
            {current.bboxes.length > 0 && <p className="mt-4 text-xs leading-5 text-slate-500">Bounding boxes: {current.bboxes.map((box) => `[${box.join(", ")}]`).join(" ")}</p>}
          </section>
        </div>}
      </section>}
    </>}
  </AppLayout>;
}
