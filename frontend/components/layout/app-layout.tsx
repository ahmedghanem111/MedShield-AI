"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, Bell, FileSearch, LayoutDashboard, LogOut, Menu, ShieldCheck, Upload, X } from "lucide-react";
import { useEffect, useState } from "react";
import { Brand, Button } from "@/components/ui";
import { ApiError } from "@/lib/api-client";
import { authService, authSession } from "@/services/auth-service";

const nav = [
  { href: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { href: "/upload", label: "Upload Scan", icon: Upload },
  { href: "/results", label: "Results", icon: FileSearch },
];

export function AppLayout({ children }: { children: React.ReactNode }) {
  const path = usePathname();
  const [open, setOpen] = useState(false);
  const [session, setSession] = useState<"checking" | "ready" | "error">("checking");
  const [sessionError, setSessionError] = useState("");
  const [userId, setUserId] = useState<number | null>(null);
  const isDashboard = path === "/dashboard";

  useEffect(() => {
    let active = true;
    const token = authSession.getToken();
    if (!token) {
      window.location.replace("/login");
      return () => { active = false; };
    }
    authService.me(token).then((user) => {
      if (active) { setUserId(user.user_id); setSession("ready"); }
    }).catch((error: unknown) => {
      if (!active) return;
      if (error instanceof ApiError && error.status === 401) return;
      setSessionError(error instanceof Error ? error.message : "Could not validate your session.");
      setSession("error");
    });
    return () => { active = false; };
  }, []);

  if (session !== "ready") return <main className="med-workspace grid place-items-center p-6"><div className="med-panel w-full max-w-md p-7 text-center"><Brand inverse/><p className="mt-6 text-sm text-slate-400">{session === "checking" ? "Validating your secure session…" : sessionError}</p>{session === "error" && <Button className="mt-5 w-full bg-cyan-400 text-[#07111f] hover:bg-cyan-300" onClick={() => window.location.reload()}>Try again</Button>}</div></main>;

  function logout() {
    authSession.clear();
    window.location.replace("/login");
  }

  return <div className="med-workspace md:flex">
    {open && <button aria-label="Close navigation" className="fixed inset-0 z-30 bg-black/60 md:hidden" onClick={() => setOpen(false)} />}
    <aside className={`fixed inset-y-0 left-0 z-40 flex w-[260px] flex-col border-r border-slate-700/60 bg-[#0d1728] px-5 py-6 transition-transform md:sticky md:top-0 md:h-screen md:translate-x-0 ${open ? "translate-x-0" : "-translate-x-full"}`}>
      <div className="flex items-center justify-between"><Brand inverse/><button onClick={() => setOpen(false)} className="rounded-lg p-2 text-slate-400 hover:bg-white/5 hover:text-white md:hidden" aria-label="Close menu"><X size={20}/></button></div>
      <div className="mt-12 px-3 text-[11px] font-semibold uppercase tracking-[.14em] text-slate-500">Workspace</div>
      <nav className="mt-3 space-y-1" aria-label="Main navigation">{nav.map(({ href, label, icon: Icon }) => {
        const active = href === "/dashboard" ? path === href : path === href || path.startsWith(`${href}/`);
        return <Link key={href} href={href} onClick={() => setOpen(false)} aria-current={active ? "page" : undefined} className={`flex items-center gap-3 rounded-xl px-3 py-3 text-sm font-medium transition ${active ? "bg-cyan-400/10 text-cyan-300 ring-1 ring-inset ring-cyan-300/10" : "text-slate-400 hover:bg-white/5 hover:text-slate-100"}`}><Icon size={18}/>{label}</Link>;
      })}</nav>
      <div className="mt-auto rounded-2xl border border-slate-700/70 bg-white/[0.03] p-4"><div className="flex items-center gap-3"><div className="grid h-10 w-10 shrink-0 place-items-center rounded-full bg-cyan-400/10 text-sm font-semibold text-cyan-200"><ShieldCheck size={18}/></div><div className="min-w-0"><p className="text-sm font-semibold text-slate-100">Account</p><p className="truncate text-xs text-slate-500">{userId === null ? "Secure workspace" : `User ID ${userId}`}</p></div></div><Button onClick={logout} className="mt-4 min-h-10 w-full justify-start rounded-lg border border-slate-700 bg-transparent px-3 text-sm text-slate-300 hover:bg-white/5 hover:text-white"><LogOut size={16}/>Log out</Button></div>
    </aside>

    <div className="min-w-0 flex-1"><header className="sticky top-0 z-20 flex h-[72px] items-center justify-between border-b border-slate-700/60 bg-[#0d1728]/95 px-5 backdrop-blur md:px-9"><button className="rounded-lg p-2 text-slate-400 hover:bg-white/5 hover:text-white md:hidden" aria-label="Open menu" onClick={() => setOpen(true)}><Menu size={20}/></button><div className="hidden items-center gap-2 text-sm text-slate-400 md:flex"><Activity size={16} className="text-cyan-300"/>{isDashboard ? "AUDIT OVERVIEW" : "MEDICAL DOCUMENT SECURITY"}</div><div className="flex items-center gap-3"><span className="hidden text-xs text-slate-500 sm:block">SECURE WORKSPACE</span><button className="rounded-lg p-2 text-slate-400 hover:bg-white/5 hover:text-white" aria-label="Notifications"><Bell size={18}/></button><div className="grid h-9 w-9 place-items-center rounded-full border border-cyan-300/20 bg-cyan-300/10 text-xs font-semibold text-cyan-100" aria-label="User profile">MS</div></div></header><main className="mx-auto w-full max-w-[1440px] p-5 text-slate-100 md:p-9">{children}</main></div>
  </div>;
}
