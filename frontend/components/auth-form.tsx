"use client";
import Link from "next/link";
import { useState } from "react";
import { Eye, EyeOff, LockKeyhole, ShieldCheck } from "lucide-react";
import { Brand, Button, Field } from "@/components/ui";
import { authService, authSession } from "@/services/auth-service";

export function AuthForm({ mode }: { mode: "login" | "register" }) {
  const register = mode === "register";
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault(); setError("");
    const data = new FormData(event.currentTarget);
    const name = String(data.get("name") ?? "").trim(); const email = String(data.get("email") ?? "").trim();
    const password = String(data.get("password") ?? ""); const confirm = String(data.get("confirm") ?? "");
    if (register && name.length < 2) return setError("Name must be at least 2 characters.");
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) return setError("Enter a valid email address.");
    if (password.length < (register ? 8 : 1)) return setError(register ? "Password must be at least 8 characters." : "Enter your password.");
    if (register && password !== confirm) return setError("Passwords do not match.");
    setBusy(true);
    try {
      if (register) { await authService.register({ name, email, password }); window.location.assign("/login?registered=1"); }
      else { const token = await authService.login(email, password); authSession.saveToken(token.access_token); window.location.assign("/dashboard"); }
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Something went wrong. Please try again."); }
    finally { setBusy(false); }
  }
  return <div className="min-h-screen bg-white lg:grid lg:grid-cols-[1fr_1fr]">
    <aside className="relative hidden overflow-hidden bg-[#102b42] p-12 text-white lg:flex lg:flex-col lg:justify-between"><div className="absolute -right-24 -top-20 h-96 w-96 rounded-full border border-white/10"/><div className="absolute -right-10 -top-6 h-64 w-64 rounded-full border border-white/10"/><Brand/><div className="relative max-w-lg"><div className="mb-6 inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/5 px-3 py-2 text-xs text-teal-100"><ShieldCheck size={15}/> BUILT FOR TRUSTED REVIEW</div><h1 className="text-4xl font-semibold leading-tight tracking-tight">Protecting the integrity of medical records.</h1><p className="mt-5 max-w-md leading-7 text-slate-300">A secure workspace for reviewing medical documents and managing audit workflows.</p><div className="mt-10 flex items-center gap-3 text-sm text-slate-300"><LockKeyhole size={17} className="text-teal-300"/> Secure access to your workspace</div></div><p className="text-xs text-slate-400">© 2025 MedShield AI · Secure medical document review</p></aside>
    <main className="flex min-h-screen items-center justify-center px-6 py-12"><div className="w-full max-w-[420px]"><div className="mb-10 lg:hidden"><Brand/></div><div className="mb-8"><div className="mb-3 text-sm font-semibold text-teal">{register ? "CREATE ACCOUNT" : "WELCOME BACK"}</div><h2 className="text-3xl font-semibold tracking-tight text-ink">{register ? "Create your account" : "Sign in to MedShield"}</h2><p className="mt-2 text-sm leading-6 text-muted">{register ? "Set up a secure workspace for your audits." : "Enter your credentials to access your workspace."}</p></div>
    <form onSubmit={submit} className="space-y-5" noValidate>{register && <Field id="name" name="name" label="Full name" placeholder="Your name" autoComplete="name" required/>}<Field id="email" name="email" label="Email address" type="email" placeholder="you@organization.com" autoComplete="email" required/><div className="relative"><Field id="password" name="password" label="Password" type={showPassword ? "text" : "password"} placeholder={register ? "At least 8 characters" : "Enter your password"} autoComplete={register ? "new-password" : "current-password"} required minLength={register ? 8 : undefined}/><button type="button" onClick={() => setShowPassword(!showPassword)} aria-label={showPassword ? "Hide password" : "Show password"} className="absolute right-3 top-[37px] rounded-lg p-2 text-slate-400 hover:text-ink">{showPassword ? <EyeOff size={18}/> : <Eye size={18}/>}</button></div>{register && <Field id="confirm" name="confirm" label="Confirm password" type={showPassword ? "text" : "password"} placeholder="Enter your password again" autoComplete="new-password" required/>}
    {error && <p role="alert" className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">{error}</p>}<Button type="submit" disabled={busy} className="w-full">{busy ? "Please wait…" : register ? "Create account" : "Sign in"}</Button></form>
    <p className="mt-7 text-center text-sm text-muted">{register ? "Already have an account?" : "New to MedShield?"} <Link className="font-semibold text-teal hover:underline" href={register ? "/login" : "/register"}>{register ? "Sign in" : "Create an account"}</Link></p><p className="mt-9 text-center text-xs leading-5 text-slate-400">By continuing, you agree to use this workspace responsibly and protect all sensitive information.</p></div></main>
  </div>;
}
