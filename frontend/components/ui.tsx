import type { ButtonHTMLAttributes, InputHTMLAttributes, ReactNode } from "react";
import { ShieldCheck } from "lucide-react";

export function Brand({ compact = false, inverse = false }: { compact?: boolean; inverse?: boolean }) {
  return <div className="flex items-center gap-3"><div className="grid h-10 w-10 place-items-center rounded-xl bg-teal text-white"><ShieldCheck size={22} strokeWidth={2.2} /></div><div><div className={`font-semibold tracking-tight ${inverse ? "text-white" : "text-ink"}`}>MedShield<span className="text-teal"> AI</span></div>{!compact && <div className={`text-[11px] tracking-wide ${inverse ? "text-slate-400" : "text-muted"}`}>SECURE AUDIT WORKSPACE</div>}</div></div>;
}
export function Button({ className = "", ...props }: ButtonHTMLAttributes<HTMLButtonElement>) {
  return <button className={`inline-flex min-h-11 items-center justify-center gap-2 rounded-xl bg-teal px-5 font-medium text-white transition hover:bg-teal/90 focus:outline-none focus:ring-4 focus:ring-teal/15 disabled:cursor-not-allowed disabled:opacity-60 ${className}`} {...props} />;
}
export function Field({ label, id, hint, ...props }: InputHTMLAttributes<HTMLInputElement> & { label: string; id: string; hint?: ReactNode }) {
  return <div className="space-y-2"><label htmlFor={id} className="block text-sm font-medium text-ink">{label}</label><input id={id} className="h-12 w-full rounded-xl border border-line bg-white px-4 text-sm outline-none transition placeholder:text-slate-400 focus:border-teal focus:ring-4 focus:ring-teal/10" {...props} />{hint}</div>;
}
