const backend = process.env.VERIPIXEL_BACKEND_URL;
if (!backend) {
  throw new Error("Set VERIPIXEL_BACKEND_URL to the hosted FastAPI origin.");
}

const origin = new URL(backend);
if (origin.protocol !== "https:" || origin.pathname !== "/" ||
    origin.username || origin.password || origin.search || origin.hash) {
  throw new Error("VERIPIXEL_BACKEND_URL must be an HTTPS origin such as https://veripixel-api.onrender.com.");
}

export const config = {
  framework: "vite",
  installCommand: "npm ci --prefix frontend",
  buildCommand: "npm run build --prefix frontend",
  outputDirectory: "frontend/dist",
  rewrites: [{ source: "/api/:path*", destination: `${origin.origin}/api/:path*` }],
};
