import Link from "next/link";
import { ArrowRight, FileSearch } from "lucide-react";
import { AppLayout } from "@/components/layout/app-layout";
import { Button } from "@/components/ui";

export default function ResultsPage() {
  return <AppLayout>
    <div><p className="text-xs font-semibold uppercase tracking-[.18em] text-cyan-300">Audit history</p><h1 className="mt-2 text-3xl font-semibold tracking-tight text-white">Results</h1><p className="mt-2 text-sm leading-6 text-slate-400">Review the status of your document audit sessions.</p></div>
    <section className="med-panel mt-8 flex min-h-[440px] flex-col items-center justify-center px-6 text-center">
      <div className="grid h-16 w-16 place-items-center rounded-2xl border border-cyan-300/10 bg-cyan-300/5 text-cyan-200"><FileSearch size={29}/></div>
      <h2 className="mt-5 text-xl font-semibold text-white">Results will appear here</h2>
      <p className="mt-2 max-w-md text-sm leading-6 text-slate-400">There are no audit results to display. Start an audit to create a session. No document findings are shown until processing is available.</p>
      <Link href="/upload" className="mt-6"><Button className="min-h-10 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-[#07111f] hover:bg-cyan-300">Start an audit <ArrowRight size={17}/></Button></Link>
    </section>
  </AppLayout>;
}
