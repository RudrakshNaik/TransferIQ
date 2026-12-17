# TransferIQ frontend 0.2 — visual redesign
Extract the `frontend` folder into the TransferIQ project root. Keep the existing backend and models unchanged.

1. Run `python -m backend.services_api` from the project root in a terminal; enter the reader password privately.
2. In a second terminal `cd frontend`, `npm install`, `npm run dev` (Windows: `npm.cmd` if script execution is restricted). Use supported Node.js LTS; Vite 7 requires 20.19+ or 22.12+.
3. Open http://127.0.0.1:5173. Vite proxies `/api` requests to the local backend on port 8000; no backend CORS changes or frontend database secrets are needed.
4. Smoke test Overview, Player explorer (search Haaland, open profile), and Evaluation lab. Run `npm run build` to check types and bundle locally.

No mock values: all displayed statistics use the existing APIs. The player explorer searches the retrospective archive (not all 1,601 player identities). Profiles use the latest retrospective snapshot as the cutoff for associated historical performance, valuations and fee. Contract audit is separately dated. Missing xG/xA and uncomputed SHAP remain unavailable. No live inference or public deployment. Compare/scouting/standalone contract search and full charts are later milestones. This first pass uses plain CSS and native charts to minimise dependencies; Tailwind/Recharts are deferred.

Version 0.2: refined charcoal/lime styling, responsive navigation, initials avatars, API-backed featured players, chronological valuation line chart, and signed SHAP bars. No new dependencies, no player photographs or remote image calls. Existing API paths and data semantics unchanged. Back up the old frontend before replacing it.
