import { cp, mkdir, writeFile } from "node:fs/promises";

const backend = process.env.VERIPIXEL_BACKEND_URL?.trim();
const source = "^/api(?:/(.*))?$";
let apiRoute;
if (backend) {
  const origin = new URL(backend);
  if (origin.protocol !== "https:" || origin.pathname !== "/" ||
      origin.username || origin.password || origin.search || origin.hash) {
    throw new Error("VERIPIXEL_BACKEND_URL must be an HTTPS origin such as https://your-service.onrender.com.");
  }
  apiRoute = { src: source, dest: `${origin.origin}/api/$1` };
} else {
  console.warn("Deploying the dashboard. Set VERIPIXEL_BACKEND_URL and redeploy to enable analysis and reports.");
  apiRoute = {
    src: source,
    status: 503,
    headers: { "X-VeriPixel-Backend": "unconfigured", "Cache-Control": "no-store" },
  };
}

const output = new URL("../.vercel/output/", import.meta.url);
const dist = new URL("../frontend/dist/", import.meta.url);
const config = {
  version: 3,
  routes: [apiRoute, { handle: "filesystem" }],
};

await mkdir(output, { recursive: true });
await cp(dist, new URL("static/", output), { recursive: true });
await writeFile(new URL("config.json", output), JSON.stringify(config, null, 2) + "\n");
