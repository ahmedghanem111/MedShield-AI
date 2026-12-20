"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { useParams } from "next/navigation";
import { ArrowLeft, CircleAlert, Clock3, FileArchive, LoaderCircle, RefreshCw, ShieldCheck, XCircle } from "lucide-react";
import { AppLayout } from "@/components/layout/app-layout";
import { Button } from "@/components/ui";
import { ApiError } from "@/lib/api-client";
import { formatDate } from "@/lib/utils";
import { authSession } from "@/services/auth-service";
import { uploadService } from "@/services/upload-service";
import type { AuditStatusResponse } from "@/types";

const terminalStatuses = new Set(["validated", "failed"]);
const statusLabels: Record<AuditStatusResponse["status"], string> = {
  queued: "Queued",
  processing: "Processing",
  validated: "Validated",
  failed: "Failed",
};
const statusBadgeStyles: Record<AuditStatusResponse["status"], string> = {
  queued: "border-amber-300/15 bg-amber-300/10 text-amber-200",
  processing: "border-blue-300/15 bg-blue-300/10 text-blue-200",
  validated: "border-emerald-300/15 bg-emerald-300/10 text-emerald-200",
  failed: "border-red-300/15 bg-red-300/10 text-red-200",
};

export default function AuditResultPage() {
  const params = useParams<{ audit_id: string }>();
  const auditId = Number(params.audit_id);
  const [audit, setAudit] = useState<AuditStatusResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [retryKey, setRetryKey] = useState(0);

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    if (!Number.isSafeInteger(auditId) || auditId < 1) {
      setError("This audit ID is not valid.");
      setLoading(false);
      return;
    }
    const token = authSession.getToken();
    if (!token) { window.location.replace("/login"); return; }

    async function checkStatus() {
      try {
        const response = await uploadService.getAudit(auditId, token!);
        if (!active) return;
        setAudit(response);
        setError("");
        setLoading(false);
        if (!terminalStatuses.has(response.status)) timer = setTimeout(checkStatus, 3000);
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

  const inProgress = audit?.status === "queued" || audit?.status === "processing";
  return <AppLayout>
    <Link href="/results" className="inline-flex items-center gap-2 rounded-lg text-sm font-medium text-slate-400 transition hover:text-cyan-200 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-300"><ArrowLeft size={16}/>All results</Link>
    <div className="mt-5"><p className="text-xs font-semibold uppercase tracking-[.18em] text-cyan-300">Audit session</p><h1 className="mt-2 break-all text-3xl font-semibold tracking-tight text-white">{audit?.original_filename ?? `Audit ${auditId || ""}`}</h1><p className="mt-2 text-sm leading-6 text-slate-400">Status and ZIP processing information for this session.</p></div>

    {loading && <section role="status" className="med-panel mt-8 p-8 text-center"><LoaderCircle className="mx-auto animate-spin text-cyan-200" size={28}/><p className="mt-4 text-sm text-slate-400">Loading audit status…</p></section>}

    {!loading && error && <section role="alert" className="med-panel mt-8 p-8 text-center"><CircleAlert className="mx-auto text-red-300" size={28}/><p className="mx-auto mt-4 max-w-lg text-sm leading-6 text-red-200">{error}</p>{!error.includes("not valid") && <Button className="mt-5 min-h-10 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-[#07111f] hover:bg-cyan-300" onClick={() => { setLoading(true); setError(""); setRetryKey((key) => key + 1); }}><RefreshCw size={16}/>Try again</Button>}</section>}

    {!loading && audit && <>
      <section className="med-panel mt-8 p-6 md:p-8">
        <div className="flex flex-wrap items-center justify-between gap-4"><div className="flex min-w-0 items-center gap-3">{audit.status === "failed" ? <XCircle className="shrink-0 text-red-300" size={24}/> : inProgress ? <Clock3 className="shrink-0 text-blue-200" size={24}/> : <ShieldCheck className="shrink-0 text-emerald-300" size={24}/>}<div className="min-w-0"><h2 className="font-semibold text-white">Audit status</h2><p className="mt-1 text-sm leading-5 text-slate-400">{audit.status === "queued" ? "Your archive is waiting for background processing." : audit.status === "processing" ? "The archive is being processed." : audit.status === "validated" ? "ZIP validation and background processing completed successfully." : "Background processing did not complete successfully."}</p></div></div><div className="flex shrink-0 items-center gap-3"><span role="status" aria-label={`Audit status: ${statusLabels[audit.status]}`} className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-sm font-semibold ${statusBadgeStyles[audit.status]}`}><span className="h-1.5 w-1.5 rounded-full bg-current"/>{statusLabels[audit.status]}</span>{inProgress && <span className="inline-flex items-center gap-2 text-xs font-medium text-blue-200"><LoaderCircle size={14} className="animate-spin"/>Updating</span>}</div></div>

        {inProgress && <div className="mt-6 h-2 overflow-hidden rounded-full bg-slate-800" role="progressbar" aria-label="Audit processing in progress"><div className="h-full w-1/3 animate-pulse rounded-full bg-cyan-300"/></div>}

        <div className="mt-7 grid gap-4 border-t border-slate-700/70 pt-6 sm:grid-cols-3"><div><p className="text-xs uppercase tracking-wide text-slate-500">Audit ID</p><p className="mt-1 font-medium text-slate-100">{audit.audit_id}</p></div><div><p className="text-xs uppercase tracking-wide text-slate-500">Files accepted</p><p className="mt-1 inline-flex items-center gap-2 font-medium text-slate-100"><FileArchive size={16} className="text-cyan-200"/>{audit.files_count}</p></div><div><p className="text-xs uppercase tracking-wide text-slate-500">Created</p><p className="mt-1 font-medium text-slate-100">{formatDate(audit.created_at)}</p></div></div>
      </section>
      <p className="med-subpanel mt-5 p-4 text-sm leading-6 text-slate-400">This page reports ZIP validation and background processing status only. It does not contain AI analysis or medical findings.</p>
    </>}
  </AppLayout>;
}
