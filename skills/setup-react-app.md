# setup-react-app
> scaffold and run a new react project on the pc (when boss says "set up a react project / app")

steps (do them in order, with run_shell, and CHECK each step's output before the next):

1. pick the folder. if boss gave a path/name use it, else use `~/projects/<name>`.
   `run_shell: mkdir -p "~/projects"`
2. scaffold with VITE (fast, modern — preferred over create-react-app):
   `run_shell: cd "~/projects"` then
   `run_shell: npm create vite@latest <name> -- --template react`  (timeout: 600)
   - this is the reliable non-interactive form; the `--` passes the template through.
3. install deps (this is the slow step — WAIT for it):
   `run_shell: cd "~/projects/<name>"` then
   `run_shell: npm install`  (timeout: 900)
   - read the output; if it errors (network, peer deps) try `npm install --legacy-peer-deps`.
4. verify it built: check that `node_modules` exists:
   `run_shell: ls node_modules`  → if missing, the install failed, retry step 3.
5. start the dev server in the BACKGROUND so it keeps running:
   `run_shell: npm run dev` with background: true
6. tell boss in ONE line: where it is and that the dev server is up (vite serves on
   http://localhost:5173 by default). offer to open it.


notes:
- `create-react-app` is deprecated/slow — only use it if boss explicitly asks for it:
  `npx create-react-app <name>` (timeout: 1800).
- never leave the task half-done after `npm init`; that only makes a package.json.
