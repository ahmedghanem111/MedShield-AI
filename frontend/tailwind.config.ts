import type { Config } from "tailwindcss";
const config: Config = { content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"], theme: { extend: { colors: { ink: "#12243a", muted: "#66758a", line: "#e5ebf1", canvas: "#07111c" }, boxShadow: { soft: "0 12px 36px rgba(20, 42, 66, .06)" } } }, plugins: [] };
export default config;
