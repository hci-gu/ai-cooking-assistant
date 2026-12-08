import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Everything is proxied to the assistant so the UI uses same-origin URLs
// (/stream.mjpg, /ws, ...) in dev and when served behind the assistant later.
const assistant = process.env.ASSISTANT_URL ?? "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    proxy: {
      "/api": assistant,
      "/stream.mjpg": assistant,
      "/annotated.mjpg": assistant,
      "/snapshot.jpg": assistant,
      "/frames": assistant,
      "/ws": { target: assistant.replace(/^http/, "ws"), ws: true },
    },
  },
});
