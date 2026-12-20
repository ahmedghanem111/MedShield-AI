"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { ArrowRight, FileSearch, ShieldAlert, ShieldCheck } from "lucide-react";
import { AppLayout } from "@/components/layout/app-layout";
import { Button } from "@/components/ui";
import { statusLabels, statusStyles } from "@/lib/audit-status";
import { formatDate } from "@/lib/utils";
import { authSession } from "@/services/auth-service";
import { uploadService } from "@/services/upload-service";
import type { AuditStatusResponse } from "@/types";

export default function ResultsPage() {
  const [audits, setAudits] = useState<AuditStatusResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    const token = authSession.getToken();
    if (!token) { window.location.replace("/login"); return; }
    uploadService.listAudits(token, 50, 0)
      .then((response) => setAudits(response.items))
      .catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "Could not load results."))
      .finally(() => setLoading(false));
  }, []);

  return <AppLayout>
    <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
      <div><p className="text-xs font-semibold uppercase tracking-[.18em] text-cyan-300">Audit history</p><h1 className="mt-2 text-3xl font-semibold tracking-tight text-white">Results</h1><p className="mt-2 text-sm leading-6 text-slate-400">Open a completed scan to review authenticity, tumor findings, and marked regions.</p></div>
      <Link href="/upload"><Button className="min-h-10 whitespace-nowrap rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-[#07111f] hover:bg-cyan-300">New scan</Button></Link>
    </div>

    {loading && <section className="med-panel mt-8 p-8 text-center text-sm text-slate-400">Loading results…</section>}
    {error && <section role="alert" className="med-panel mt-8 p-8 text-center text-sm text-red-200">{error}</section>}

    {!loading && !error && audits.length === 0 && <section className="med-panel mt-8 flex min-h-[440px] flex-col items-center justify-center px-6 text-center">
      <div className="grid h-16 w-16 place-items-center rounded-2xl border border-cyan-300/10 bg-cyan-300/5 text-cyan-200"><FileSearch size={29}/></div>
      <h2 className="mt-5 text-xl font-semibold text-white">No results yet</h2>
      <p className="mt-2 max-w-md text-sm leading-6 text-slate-400">Upload an MRI slice, volume, or ZIP archive to create the first analysis.</p>
      <Link href="/upload" className="mt-6"><Button className="min-h-10 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-[#07111f] hover:bg-cyan-300">Start an audit <ArrowRight size={17}/></Button></Link>
    </section>}

    {!loading && audits.length > 0 && <section className="mt-8 grid gap-4">
      {audits.map((audit) => <Link key={audit.audit_id} href={`/results/${audit.audit_id}`} className="med-panel block p-5 transition hover:border-cyan-300/30">
        <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div className="min-w-0">
            <p className="truncate font-semibold text-white">{audit.original_filename}</p>
            <p className="mt-1 text-sm text-slate-400">Audit #{audit.audit_id} · {formatDate(audit.created_at)} · {audit.slices_count ?? audit.files_count} {(audit.slices_count ?? audit.files_count) === 1 ? "slice" : "slices"}</p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {audit.overall_is_fake === true && <span className="inline-flex items-center gap-1 rounded-full border border-red-300/15 bg-red-300/10 px-3 py-1 text-xs font-medium text-red-200"><ShieldAlert size={13}/>Fake</span>}
            {audit.overall_is_fake === false && <span className="inline-flex items-center gap-1 rounded-full border border-emerald-300/15 bg-emerald-300/10 px-3 py-1 text-xs font-medium text-emerald-200"><ShieldCheck size={13}/>Real</span>}
            {audit.overall_has_tumor === true && <span className="rounded-full border border-amber-300/15 bg-amber-300/10 px-3 py-1 text-xs font-medium text-amber-200">Tumor</span>}
            <span className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium ${statusStyles[audit.status]}`}><span className="h-1.5 w-1.5 rounded-full bg-current"/>{statusLabels[audit.status]}</span>
          </div>
        </div>
      </Link>)}
    </section>}
  </AppLayout>;
}
