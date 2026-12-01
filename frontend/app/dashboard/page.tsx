"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { Activity, ArrowRight, ArrowUpRight, BadgeCheck, ChevronLeft, ChevronRight, CircleX, FileArchive, RefreshCw, ShieldCheck, Upload } from "lucide-react";
import { AppLayout } from "@/components/layout/app-layout";
import { Button } from "@/components/ui";
import { formatDate } from "@/lib/utils";
import { authSession } from "@/services/auth-service";
import { uploadService } from "@/services/upload-service";
import type { AuditStatus, AuditStatusResponse } from "@/types";

const PAGE_SIZE = 20;
const statusLabels: Record<AuditStatus, string> = {
  queued: "Queued",
  processing: "Processing",
  validated: "Validated",
  failed: "Failed",
};
const statusStyles: Record<AuditStatus, string> = {
  queued: "border-amber-300/15 bg-amber-300/10 text-amber-200",
  processing: "border-blue-300/15 bg-blue-300/10 text-blue-200",
  validated: "border-emerald-300/15 bg-emerald-300/10 text-emerald-200",
  failed: "border-red-300/15 bg-red-300/10 text-red-200",
};

export default function DashboardPage() {
  const [audits, setAudits] = useState<AuditStatusResponse[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [hasLoadedHistory, setHasLoadedHistory] = useState(false);
  const [error, setError] = useState("");
  const [refreshKey, setRefreshKey] = useState(0);

  const refresh = useCallback(() => setRefreshKey((current) => current + 1), []);

  useEffect(() => {
    let active = true;
    const token = authSession.getToken();
    if (!token) return () => { active = false; };

    setLoading(true);
    setError("");
    uploadService.listAudits(token, PAGE_SIZE, offset)
      .then((response) => {
        if (!active) return;
        setAudits(response.items);
        setTotal(response.total);
        setHasLoadedHistory(true);
      })
      .catch((reason: unknown) => {
        if (!active) return;
        setError(reason instanceof Error ? reason.message : "Could not load audit history.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => { active = false; };
  }, [offset, refreshKey]);

  const validatedCount = audits.filter((audit) => audit.status === "validated").length;
  const processingCount = audits.filter((audit) => audit.status === "processing").length;
  const failedCount = audits.filter((audit) => audit.status === "failed").length;
  const partialHistory = total > audits.length;
  const countsNote = !hasLoadedHistory
    ? "Counts appear when audit history loads"
    : partialHistory
      ? `Current page only · ${audits.length} of ${total} records`
      : "Across all audit records";

  const stats = [
    { label: "Total Audits", value: total, note: "Across your account", icon: FileArchive, accent: "text-cyan-200", iconBg: "bg-cyan-300/10" },
    { label: "Validated", value: validatedCount, note: countsNote, icon: BadgeCheck, accent: "text-emerald-200", iconBg: "bg-emerald-300/10" },
    { label: "Processing", value: processingCount, note: countsNote, icon: Activity, accent: "text-blue-200", iconBg: "bg-blue-300/10" },
    { label: "Failed", value: failedCount, note: countsNote, icon: CircleX, accent: "text-red-200", iconBg: "bg-red-300/10" },
  ];

  return <AppLayout>
    <div className="flex flex-col justify-between gap-5 xl:flex-row xl:items-end">
      <div><p className="text-xs font-semibold uppercase tracking-[.18em] text-cyan-300">Medical scan security</p><h1 className="mt-2 text-3xl font-semibold tracking-tight text-white md:text-[34px]">Dashboard</h1><p className="mt-2 max-w-xl text-sm leading-6 text-slate-400">Monitor your medical scan audits and processing activity.</p></div>
      <div className="flex flex-wrap gap-3"><Button type="button" onClick={refresh} disabled={loading} className="min-h-10 rounded-xl border border-slate-700 bg-[#111e32] px-4 text-sm text-slate-200 hover:bg-slate-800"><RefreshCw size={16} className={loading ? "animate-spin" : ""}/>Refresh</Button><Link href="/upload"><Button className="min-h-10 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-[#07111f] hover:bg-cyan-300"><Upload size={16}/>Upload Scan</Button></Link></div>
    </div>

    <section aria-label="Audit statistics" className="mt-8 grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
      {stats.map(({ label, value, note, icon: Icon, accent, iconBg }) => <article key={label} className="rounded-2xl border border-slate-700/70 bg-[#111e32] p-5 shadow-[0_14px_32px_rgba(0,0,0,.12)]"><div className="flex items-start justify-between gap-3"><div><p className="text-sm font-medium text-slate-400">{label}</p><p className="mt-4 text-3xl font-semibold tracking-tight text-white">{hasLoadedHistory ? value : "—"}</p></div><span className={`grid h-10 w-10 place-items-center rounded-xl ${iconBg} ${accent}`}><Icon size={19}/></span></div><p className="mt-3 text-[11px] leading-4 text-slate-500">{label === "Total Audits" ? note : countsNote}</p></article>)}
    </section>

    <section className="mt-8 overflow-hidden rounded-2xl border border-slate-700/70 bg-[#111e32] shadow-[0_18px_45px_rgba(0,0,0,.16)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-700/70 px-5 py-5 md:px-6"><div><div className="flex items-center gap-2"><h2 className="font-semibold text-white">Recent audits</h2><span className="rounded-md border border-slate-700 bg-slate-800/70 px-2 py-0.5 text-[11px] font-medium text-slate-400">{hasLoadedHistory ? total : "—"}</span></div><p className="mt-1 text-sm text-slate-400">Your latest medical scan audit sessions</p></div><span className="hidden items-center gap-2 text-xs text-slate-500 sm:inline-flex"><span className="h-1.5 w-1.5 rounded-full bg-cyan-300"/>Live account data</span></div>

      {error && <div className="m-5 rounded-xl border border-red-400/20 bg-red-400/5 p-4 text-sm text-red-200" role="alert"><p>{error}</p><button type="button" onClick={refresh} className="mt-2 font-semibold text-red-100 underline underline-offset-2">Try again</button></div>}

      {loading && audits.length === 0 && !error && <div className="flex min-h-60 flex-col items-center justify-center px-6 text-sm text-slate-400" role="status"><RefreshCw size={20} className="mb-3 animate-spin text-cyan-300"/>Loading your audit history…</div>}

      {!loading && !error && total === 0 && <div className="flex min-h-72 flex-col items-center justify-center px-6 text-center"><div className="grid h-14 w-14 place-items-center rounded-2xl border border-cyan-300/10 bg-cyan-300/5 text-cyan-200"><ShieldCheck size={24}/></div><h3 className="mt-4 font-semibold text-white">No audits yet</h3><p className="mt-1 max-w-sm text-sm leading-6 text-slate-400">Submitted ZIP archives will appear here with their processing status.</p><Link href="/upload" className="mt-5 inline-flex items-center gap-2 rounded-xl bg-cyan-400 px-4 py-2.5 text-sm font-semibold text-[#07111f] transition hover:bg-cyan-300">Upload a scan <ArrowUpRight size={16}/></Link></div>}

      {audits.length > 0 && <>
        <div className="overflow-x-auto focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-300" tabIndex={0} aria-label="Audit history table; scroll horizontally to see all columns">
          <table className="w-full min-w-[850px] text-left text-sm">
            <thead className="bg-[#0d1728]/75 text-[11px] uppercase tracking-[.12em] text-slate-500"><tr><th scope="col" className="px-6 py-4 font-semibold">File name</th><th scope="col" className="px-5 py-4 font-semibold">Audit ID</th><th scope="col" className="px-5 py-4 font-semibold">Upload date</th><th scope="col" className="px-5 py-4 font-semibold">Files</th><th scope="col" className="px-5 py-4 font-semibold">Status</th><th scope="col" className="px-5 py-4 text-right font-semibold">Action</th></tr></thead>
            <tbody className="divide-y divide-slate-700/60">{audits.map((audit) => <tr key={audit.audit_id} className="transition-colors hover:bg-cyan-300/[0.035] focus-within:bg-cyan-300/[0.035]">
              <td className="max-w-[300px] px-6 py-4"><Link href={`/results/${audit.audit_id}`} className="group inline-flex max-w-full items-center gap-3 rounded focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-300"><span className="grid h-9 w-9 shrink-0 place-items-center rounded-lg border border-slate-700 bg-[#0d1728] text-slate-400 transition group-hover:border-cyan-300/20 group-hover:text-cyan-200"><FileArchive size={16}/></span><span className="truncate font-medium text-slate-200 group-hover:text-cyan-100">{audit.original_filename}</span></Link></td>
              <td className="whitespace-nowrap px-5 py-4 font-mono text-xs text-slate-400">#{audit.audit_id}</td>
              <td className="whitespace-nowrap px-5 py-4 text-slate-400">{formatDate(audit.created_at)}</td>
              <td className="px-5 py-4 text-slate-300">{audit.files_count}</td>
              <td className="px-5 py-4"><span className={`inline-flex items-center gap-2 whitespace-nowrap rounded-full border px-3 py-1.5 text-xs font-medium ${statusStyles[audit.status]}`}><span className="h-1.5 w-1.5 rounded-full bg-current"/>{statusLabels[audit.status]}</span></td>
              <td className="px-5 py-4 text-right"><Link href={`/results/${audit.audit_id}`} aria-label={`View details for audit ${audit.audit_id}`} className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-sm font-medium text-cyan-200 transition hover:bg-cyan-300/10 hover:text-cyan-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-300">View details <ArrowRight size={15}/></Link></td>
            </tr>)}</tbody>
          </table>
        </div>
        <div className="flex flex-col gap-3 border-t border-slate-700/70 px-5 py-4 sm:flex-row sm:items-center sm:justify-between md:px-6"><p className="text-xs text-slate-500">Showing <span className="font-medium text-slate-300">{offset + 1}–{Math.min(offset + audits.length, total)}</span> of <span className="font-medium text-slate-300">{total}</span> audits</p><div className="flex gap-2"><Button type="button" disabled={loading || offset === 0} onClick={() => setOffset((value) => Math.max(0, value - PAGE_SIZE))} className="min-h-9 rounded-lg border border-slate-700 bg-transparent px-3 text-xs text-slate-300 hover:bg-slate-800"><ChevronLeft size={15}/>Previous</Button><Button type="button" disabled={loading || offset + PAGE_SIZE >= total} onClick={() => setOffset((value) => value + PAGE_SIZE)} className="min-h-9 rounded-lg border border-slate-700 bg-transparent px-3 text-xs text-slate-300 hover:bg-slate-800">Next<ChevronRight size={15}/></Button></div></div>
      </>}
    </section>

    <section className="mt-6 flex flex-col items-start justify-between gap-4 rounded-2xl border border-cyan-300/10 bg-[#0d1728] p-6 sm:flex-row sm:items-center md:p-7"><div><div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-[.12em] text-cyan-200"><Upload size={15}/> Ready for review</div><h2 className="mt-2 text-lg font-semibold text-white">Start a document audit</h2><p className="mt-1 text-sm text-slate-400">Select a ZIP archive to begin a secure review workflow.</p></div><Link href="/upload"><Button className="min-h-10 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-[#07111f] hover:bg-cyan-300">Upload archive <ArrowRight size={16}/></Button></Link></section>
  </AppLayout>;
}
