"use client";

import { useEffect, useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, ShieldAlert, ShieldCheck } from "lucide-react";
import { AuthImage } from "@/components/auth-image";
import type { AuditDetailResponse, SliceResult } from "@/types";

const CLASS_LABELS: Record<string, string> = {
  glioma: "Glioma",
  meningioma: "Meningioma",
  pituitary: "Pituitary",
  notumor: "No Tumor",
};

function percent(value: number | null | undefined) {
  if (value == null) return "—";
  return `${Math.round(value * 1000) / 10}%`;
}

type ImageKind = "preview" | "overlay" | "heatmap" | "gradcam";

export function ScanResults({
  audit,
  token,
}: {
  audit: AuditDetailResponse;
  token: string;
}) {
  const slices = audit.slices ?? [];
  const [selected, setSelected] = useState(slices[0]?.index ?? 0);
  const [view, setView] = useState<ImageKind>("overlay");
  const current: SliceResult | undefined = slices.find((slice) => slice.index === selected) ?? slices[0];
  const withheld = Boolean(current?.diagnosis_withheld || current?.is_fake);
  const views = useMemo(() => {
    const items: { id: ImageKind; label: string }[] = [
      { id: "preview", label: "Original" },
      { id: "overlay", label: withheld ? "Tamper map" : "Tumor location" },
      { id: "heatmap", label: "Heatmap" },
    ];
    if (!withheld && current?.tumor_type) items.push({ id: "gradcam", label: "Grad-CAM" });
    return items;
  }, [current?.tumor_type, withheld]);

  useEffect(() => {
    const first = audit.slices[0];
    setSelected(first?.index ?? 0);
    const firstWithheld = Boolean(first?.diagnosis_withheld || first?.is_fake);
    setView(!firstWithheld && first?.tumor_type && first.bboxes.length === 0 ? "gradcam" : "overlay");
  }, [audit.audit_id]);

  useEffect(() => {
    if (!views.some((item) => item.id === view)) setView("overlay");
  }, [view, views]);

  if (!audit.summary || !current) return null;

  const rightKind: ImageKind = view === "preview" ? "overlay" : view;
  const rightLabel = views.find((item) => item.id === rightKind)?.label || "Marked region";
  const fake = Boolean(audit.summary.overall_is_fake || audit.summary.diagnosis_withheld);

  return (
    <div className="space-y-5">
      <div className={`rounded-2xl border p-4 ${fake ? "border-amber-400/30 bg-amber-400/10" : "border-emerald-300/25 bg-emerald-300/10"}`}>
        <div className="flex items-start gap-3">
          {fake ? <ShieldAlert className="mt-0.5 text-amber-300" /> : <CheckCircle2 className="mt-0.5 text-emerald-300" />}
          <div>
            <p className={`font-semibold ${fake ? "text-amber-100" : "text-emerald-100"}`}>
              {fake ? "Fake or tampered MRI detected" : "Verified real scan"}
            </p>
            <p className={`mt-1 text-sm leading-6 ${fake ? "text-amber-50/80" : "text-emerald-50/80"}`}>
              {audit.summary.overall_decision}
            </p>
          </div>
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-3">
        <article className="rounded-2xl border border-white/5 bg-[#0b1626] p-4">
          <p className="text-xs uppercase tracking-wide text-slate-500">Authenticity</p>
          <p className={`mt-2 text-2xl font-semibold ${fake ? "text-amber-200" : "text-emerald-200"}`}>
            {fake ? "Fake / edited" : "Real"}
          </p>
          <p className="mt-1 text-xs text-slate-400">Fake probability {percent(audit.summary.mean_fake_probability)}</p>
        </article>
        <article className="rounded-2xl border border-white/5 bg-[#0b1626] p-4">
          <p className="text-xs uppercase tracking-wide text-slate-500">Tumor type</p>
          <p className={`mt-2 text-2xl font-semibold ${withheld ? "text-amber-100" : "text-white"}`}>
            {audit.summary.diagnosis_withheld ? "Withheld" : current.tumor_type_label || (audit.summary.overall_has_tumor ? "Tumor detected" : "No Tumor")}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            {audit.summary.diagnosis_withheld
              ? "Blocked until authenticity passes"
              : current.tumor_type_confidence != null
                ? `Confidence ${percent(current.tumor_type_confidence)}`
                : `${audit.summary.tumor_count} slice${audit.summary.tumor_count === 1 ? "" : "s"} with a tumor finding`}
          </p>
        </article>
        <article className="rounded-2xl border border-white/5 bg-[#0b1626] p-4">
          <p className="text-xs uppercase tracking-wide text-slate-500">Location</p>
          <p className="mt-2 text-2xl font-semibold text-white">
            {current.bboxes.length > 0
              ? `${current.bboxes.length} region${current.bboxes.length === 1 ? "" : "s"}`
              : withheld
                ? "Tamper map"
                : current.tumor_type
                  ? "Grad-CAM"
                  : "None"}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            {current.bboxes.length > 0
              ? `${current.mask_pixels} mask pixels on this slice`
              : withheld
                ? "Edited areas are marked on the overlay"
                : current.tumor_type
                  ? "Classifier attention shows the likely tumor area"
                  : "No detector box on this slice"}
          </p>
        </article>
      </div>

      {slices.length > 1 && (
        <div className="flex gap-2 overflow-auto pb-1">
          {slices.map((slice) => (
            <button
              key={slice.index}
              type="button"
              onClick={() => {
                setSelected(slice.index);
                const sliceWithheld = Boolean(slice.diagnosis_withheld || slice.is_fake);
                setView(!sliceWithheld && slice.tumor_type && slice.bboxes.length === 0 ? "gradcam" : "overlay");
              }}
              className={`shrink-0 rounded-xl border px-3 py-2 text-left ${current.index === slice.index ? "border-teal-300/40 bg-teal-300/10" : "border-white/5 bg-[#0b1626]"}`}
            >
              <p className="max-w-[140px] truncate text-xs font-medium text-slate-100">{slice.name}</p>
              <p className="mt-1 text-[11px] text-slate-400">{slice.diagnosis_withheld || slice.is_fake ? "Fake" : slice.tumor_type_label || "Real"}</p>
            </button>
          ))}
        </div>
      )}

      <div className="flex flex-wrap gap-2">
        {views.map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setView(item.id)}
            className={`rounded-full px-3 py-1.5 text-xs font-semibold ${view === item.id ? "bg-teal-400 text-[#04211c]" : "bg-white/5 text-slate-300"}`}
          >
            {item.label}
          </button>
        ))}
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <figure className="overflow-hidden rounded-2xl border border-white/10 bg-black">
          <AuthImage auditId={audit.audit_id} sliceIndex={current.index} kind="preview" token={token} alt={`${current.name} original`} className="h-72 w-full object-contain md:h-80" />
          <figcaption className="px-4 py-3 text-sm text-slate-300">Original slice</figcaption>
        </figure>
        <figure className="overflow-hidden rounded-2xl border border-white/10 bg-black">
          <AuthImage auditId={audit.audit_id} sliceIndex={current.index} kind={rightKind} token={token} alt={`${current.name} ${rightKind}`} className="h-72 w-full object-contain md:h-80" />
          <figcaption className="px-4 py-3 text-sm text-slate-300">{rightLabel}</figcaption>
        </figure>
      </div>

      <section className="rounded-2xl border border-white/5 bg-[#0b1626] p-5">
        {withheld ? (
          <>
            <div className="inline-flex items-center gap-2 rounded-full border border-amber-300/30 bg-amber-300/10 px-3 py-1 text-xs font-semibold uppercase tracking-wide text-amber-100">
              <AlertTriangle size={14} />
              Diagnosis withheld
            </div>
            <p className="mt-3 text-sm leading-6 text-slate-300">{current.reason}</p>
            <p className="mt-3 text-sm font-medium text-amber-100">No tumor type was assigned.</p>
          </>
        ) : (
          <>
            <div className="flex items-center gap-2 text-emerald-200">
              <ShieldCheck size={16} />
              <h3 className="font-semibold text-white">{current.tumor_type_label || current.decision}</h3>
            </div>
            <p className="mt-2 text-sm leading-6 text-slate-400">{current.reason}</p>
            {current.tumor_type_probabilities && (
              <div className="mt-5 space-y-3">
                {Object.entries(current.tumor_type_probabilities).map(([name, value]) => (
                  <div key={name}>
                    <div className="mb-1 flex justify-between text-xs text-slate-300">
                      <span>{CLASS_LABELS[name] || name}</span>
                      <span className="font-mono">{percent(value)}</span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                      <div className="h-full rounded-full bg-teal-400" style={{ width: `${Math.max(2, value * 100)}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </>
        )}
        <div className="mt-5 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <div><p className="text-xs uppercase tracking-wide text-slate-500">Fake probability</p><p className="mt-1 font-medium text-slate-100">{percent(current.prob_fake)}</p></div>
          <div><p className="text-xs uppercase tracking-wide text-slate-500">Authenticity score</p><p className="mt-1 font-medium text-slate-100">{percent(current.authenticity_score ?? 1 - current.prob_fake)}</p></div>
          <div><p className="text-xs uppercase tracking-wide text-slate-500">Detector tumor score</p><p className="mt-1 font-medium text-slate-100">{withheld ? "—" : percent(current.prob_tumor)}</p></div>
          <div><p className="text-xs uppercase tracking-wide text-slate-500">Boxes</p><p className="mt-1 font-medium text-slate-100">{current.bboxes.length}</p></div>
        </div>
      </section>
      <p className="text-xs leading-5 text-slate-500">Research prototype only. This output is not a clinical diagnosis and must not be used for patient care. Tumor-type labels are withheld whenever authenticity checks fail.</p>
    </div>
  );
}
