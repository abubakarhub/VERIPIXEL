export const routes = {
  overview: "Overview",
  analyze: "Analyze Image",
  copy: "Copy-Move Lab",
  forensic: "Forensic Analysis",
  simulator: "Manipulation Simulator",
  benchmark: "Benchmark",
  reports: "Reports",
} as const;

export type Route = keyof typeof routes;

export function routeFromLocation(): Route {
  const path = window.location.hash.slice(1).split("?")[0];
  return Object.prototype.hasOwnProperty.call(routes, path) ? path as Route : "overview";
}
