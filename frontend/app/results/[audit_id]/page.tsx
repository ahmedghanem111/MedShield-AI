"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { useParams } from "next/navigation";
import { ArrowLeft, CircleAlert, Clock3, LoaderCircle, RefreshCw, ShieldAlert, ShieldCheck, XCircle } from "lucide-react";
import { AppLayout } from "@/components/layout/app-layout";
import { ScanResults } from "@/components/scan-results";
import { Button } from "@/components/ui";
import { ApiError } from "@/lib/api-client";
import { isFinished, statusLabels, statusStyles, terminalStatuses } from "@/lib/audit-status";
import { formatDate } from "@/lib/utils";
import { authSession } from "@/services/auth-service";
import { uploadService } from "@/services/upload-service";
import type { AuditDetailResponse } from "@/types";

export default function AuditResultPage() {
  const params = useParams<{ audit_id: string }>();
  const auditId = Number(params.audit_id);
  const [audit, setAudit] = useState<AuditDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [retryKey, setRetryKey] = useState(0);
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

  const inProgress = audit?.status === "queued" || audit?.status === "processing";

  return (
    <AppLayout>
      <Link href="/results" className="inline-flex items-center gap-2 rounded-lg text-sm font-medium text-slate-400 transition hover:text-cyan-200">
        <ArrowLeft size={16} />
        All results
      </Link>
      <div className="mt-5">
        <p className="med-kicker">Audit session</p>
        <h1 className="mt-2 break-all text-3xl font-semibold tracking-tight text-white">{audit?.original_filename ?? `Audit ${auditId || ""}`}</h1>
        <p className="mt-2 text-sm leading-6 text-slate-400">Authenticity, tumor location, and tumor type for this scan.</p>
      </div>

      {loading && <section role="status" className="med-panel mt-8 p-8 text-center"><LoaderCircle className="mx-auto animate-spin text-cyan-200" size={28} /><p className="mt-4 text-sm text-slate-400">Loading audit status…</p></section>}

      {!loading && error && <section role="alert" className="med-panel mt-8 p-8 text-center"><CircleAlert className="mx-auto text-red-300" size={28} /><p className="mx-auto mt-4 max-w-lg text-sm leading-6 text-red-200">{error}</p>{!error.includes("not valid") && <Button className="mt-5 min-h-10 rounded-xl px-4 text-sm font-semibold" onClick={() => { setLoading(true); setError(""); setRetryKey((key) => key + 1); }}><RefreshCw size={16} />Try again</Button>}</section>}

      {!loading && audit && (
        <>
          <section className="med-panel mt-8 p-6">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex min-w-0 items-center gap-3">
                {audit.status === "failed" ? <XCircle className="shrink-0 text-red-300" size={24} /> : inProgress ? <Clock3 className="shrink-0 text-blue-200" size={24} /> : audit.summary?.overall_is_fake ? <ShieldAlert className="shrink-0 text-red-300" size={24} /> : <ShieldCheck className="shrink-0 text-emerald-300" size={24} />}
                <div className="min-w-0">
                  <h2 className="font-semibold text-white">{audit.summary?.overall_decision ?? "Audit status"}</h2>
                  <p className="mt-1 text-sm leading-5 text-slate-400">{inProgress ? "The models are checking authenticity, tumor location, and tumor type." : isFinished(audit.status) ? "Analysis completed." : (audit.error_message || "Background processing did not complete successfully.")}</p>
                </div>
              </div>
              <span role="status" className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-sm font-semibold ${statusStyles[audit.status]}`}>{statusLabels[audit.status]}</span>
            </div>
            <div className="mt-6 grid gap-4 border-t border-slate-700/70 pt-5 sm:grid-cols-3">
              <div><p className="text-xs uppercase tracking-wide text-slate-500">Audit ID</p><p className="mt-1 font-medium text-slate-100">{audit.audit_id}</p></div>
              <div><p className="text-xs uppercase tracking-wide text-slate-500">Slices analyzed</p><p className="mt-1 font-medium text-slate-100">{audit.summary?.slices_count ?? audit.files_count}</p></div>
              <div><p className="text-xs uppercase tracking-wide text-slate-500">Created</p><p className="mt-1 font-medium text-slate-100">{formatDate(audit.created_at)}</p></div>
            </div>
          </section>
          {inProgress && <section className="med-panel mt-5 p-8 text-center"><LoaderCircle className="mx-auto animate-spin text-cyan-200" size={28} /><p className="mt-4 text-sm text-slate-400">Running all models…</p></section>}
          {!inProgress && token && (audit.status === "completed" || audit.status === "validated") && (
            <section className="med-panel mt-5 p-5 md:p-6">
              <ScanResults audit={audit} token={token} />
            </section>
          )}
        </>
      )}
    </AppLayout>
  );
}
