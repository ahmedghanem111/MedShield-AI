import type { ButtonHTMLAttributes, InputHTMLAttributes, ReactNode } from "react";
import { ShieldCheck } from "lucide-react";

export function Brand({ compact = false, inverse = false }: { compact?: boolean; inverse?: boolean }) {
  return (
    <div className="flex items-center gap-3">
      <div className="grid h-10 w-10 place-items-center rounded-2xl bg-teal-400 text-[#042f2e] shadow-[0_0_24px_rgba(45,212,191,0.28)]">
        <ShieldCheck size={22} strokeWidth={2.2} />
      </div>
      <div>
        <div className={`font-semibold tracking-tight ${inverse ? "text-white" : "text-ink"}`}>
          MedShield<span className="text-teal-300"> AI</span>
        </div>
        {!compact && (
          <div className={`text-[11px] tracking-wide ${inverse ? "text-slate-400" : "text-muted"}`}>
            MRI integrity workspace
          </div>
        )}
      </div>
    </div>
  );
}

export function Button({ className = "", ...props }: ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      className={`inline-flex min-h-11 items-center justify-center gap-2 rounded-xl bg-teal-400 px-5 font-medium text-[#04211c] transition hover:bg-teal-300 focus:outline-none focus:ring-4 focus:ring-teal-400/20 disabled:cursor-not-allowed disabled:opacity-60 ${className}`}
      {...props}
    />
  );
}

export function Field({
  label,
  id,
  hint,
  tone = "light",
  ...props
}: InputHTMLAttributes<HTMLInputElement> & { label: string; id: string; hint?: ReactNode; tone?: "light" | "dark" }) {
  const dark = tone === "dark";
  return (
    <div className="space-y-2">
      <label htmlFor={id} className={`block text-sm font-medium ${dark ? "text-slate-200" : "text-ink"}`}>
        {label}
      </label>
      <input
        id={id}
        className={`h-12 w-full rounded-xl border px-4 text-sm outline-none transition ${
          dark
            ? "border-slate-700 bg-[#0b1626] text-slate-100 placeholder:text-slate-500 focus:border-teal-300 focus:ring-4 focus:ring-teal-400/10"
            : "border-line bg-white text-ink placeholder:text-slate-400 focus:border-teal-500 focus:ring-4 focus:ring-teal-500/10"
        }`}
        {...props}
      />
      {hint}
    </div>
  );
}
