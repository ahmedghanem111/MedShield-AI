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
    event.preventDefault();
    setError("");
    const data = new FormData(event.currentTarget);
    const name = String(data.get("name") ?? "").trim();
    const email = String(data.get("email") ?? "").trim();
    const password = String(data.get("password") ?? "");
    const confirm = String(data.get("confirm") ?? "");
    if (register && name.length < 2) return setError("Name must be at least 2 characters.");
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) return setError("Enter a valid email address.");
    if (password.length < (register ? 8 : 1)) return setError(register ? "Password must be at least 8 characters." : "Enter your password.");
    if (register && password !== confirm) return setError("Passwords do not match.");
    setBusy(true);
    try {
      if (register) {
        await authService.register({ name, email, password });
        window.location.assign("/login?registered=1");
      } else {
        const token = await authService.login(email, password);
        authSession.saveToken(token.access_token);
        window.location.assign("/dashboard");
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Something went wrong. Please try again.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="med-workspace min-h-screen lg:grid lg:grid-cols-[1.05fr_0.95fr]">
      <aside className="relative hidden overflow-hidden border-r border-white/5 p-12 lg:flex lg:flex-col lg:justify-between">
        <Brand inverse />
        <div className="relative max-w-lg">
          <div className="mb-6 inline-flex items-center gap-2 rounded-full border border-teal-300/15 bg-teal-300/10 px-3 py-2 text-xs text-teal-100">
            <ShieldCheck size={15} />
            Authenticity first, then tumor type
          </div>
          <h1 className="text-4xl font-semibold leading-tight tracking-tight text-white">One upload. Fake check, tumor location, and type.</h1>
          <p className="mt-5 max-w-md leading-7 text-slate-300">
            Upload an MRI slice or archive. MedShield checks if the scan is real, marks the suspicious or tumor region, and returns a tumor type only when authenticity passes.
          </p>
          <div className="mt-10 flex items-center gap-3 text-sm text-slate-300">
            <LockKeyhole size={17} className="text-teal-300" />
            Secure access to your analysis workspace
          </div>
        </div>
        <p className="text-xs text-slate-500">Research prototype · Not for clinical diagnosis</p>
      </aside>
      <main className="flex min-h-screen items-center justify-center px-6 py-12">
        <div className="med-panel w-full max-w-[440px] p-7 md:p-8">
          <div className="mb-8 lg:hidden"><Brand inverse /></div>
          <p className="med-kicker">{register ? "Create account" : "Welcome back"}</p>
          <h2 className="mt-2 text-3xl font-semibold tracking-tight text-white">{register ? "Create your account" : "Sign in to MedShield"}</h2>
          <p className="mt-2 text-sm leading-6 text-slate-400">{register ? "Set up a secure workspace for MRI analysis." : "Enter your credentials to open the upload workspace."}</p>
          <form onSubmit={submit} className="mt-8 space-y-5" noValidate>
            {register && <Field tone="dark" id="name" name="name" label="Full name" placeholder="Your name" autoComplete="name" required />}
            <Field tone="dark" id="email" name="email" label="Email address" type="email" placeholder="you@organization.com" autoComplete="email" required />
            <div className="relative">
              <Field tone="dark" id="password" name="password" label="Password" type={showPassword ? "text" : "password"} placeholder={register ? "At least 8 characters" : "Enter your password"} autoComplete={register ? "new-password" : "current-password"} required minLength={register ? 8 : undefined} />
              <button type="button" onClick={() => setShowPassword(!showPassword)} aria-label={showPassword ? "Hide password" : "Show password"} className="absolute right-3 top-[37px] rounded-lg p-2 text-slate-400 hover:text-white">
                {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
              </button>
            </div>
            {register && <Field tone="dark" id="confirm" name="confirm" label="Confirm password" type={showPassword ? "text" : "password"} placeholder="Enter your password again" autoComplete="new-password" required />}
            {error && <p role="alert" className="rounded-xl border border-red-300/20 bg-red-300/5 px-4 py-3 text-sm text-red-200">{error}</p>}
            <Button type="submit" disabled={busy} className="w-full">{busy ? "Please wait…" : register ? "Create account" : "Sign in"}</Button>
          </form>
          <p className="mt-7 text-center text-sm text-slate-400">
            {register ? "Already have an account?" : "New to MedShield?"}{" "}
            <Link className="font-semibold text-teal-300 hover:underline" href={register ? "/login" : "/register"}>
              {register ? "Sign in" : "Create an account"}
            </Link>
          </p>
        </div>
      </main>
    </div>
  );
}
