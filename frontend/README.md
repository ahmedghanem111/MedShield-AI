# MedShield AI frontend

Next.js App Router frontend for the MedShield AI workspace.

## Run locally

1. Install Node.js 20.9 or newer.
2. In `frontend/`, run `npm install`.
3. Start the FastAPI backend at `http://localhost:8000`.
4. Run `npm run dev` and open `http://localhost:3000`.

The Next.js server proxies `/api/*` requests to `BACKEND_API_URL` (default `http://localhost:8000`). Create `.env.local` from `.env.example` and set that variable when the backend runs elsewhere. Restart Next.js after changing it. JWTs are stored in `sessionStorage`. ZIP submission and individual audit status polling are connected; audit listing and AI results are not available in this checkpoint.

Run `npm run typecheck` and `npm run build` to check the frontend.
