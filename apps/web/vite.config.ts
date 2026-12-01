import { defineConfig } from "vite";

// Bundles the terminal into dist/dashboard.js (index.html loads it as a module). Heavy views
// (the agents view with three.js and GSAP) are split into lazy chunks loaded on demand.
export default defineConfig({
  base: "./",
  publicDir: false,
  build: {
    outDir: "dist",
    emptyOutDir: true,
    target: "es2022",
    sourcemap: false,
    // three.js is ~600 kB and lives in the lazily loaded agents chunk on purpose.
    chunkSizeWarningLimit: 700,
    rollupOptions: {
      input: "src/dashboard.ts",
      output: {
        format: "es",
        entryFileNames: "dashboard.js",
        chunkFileNames: "chunks/[name]-[hash].js"
      }
    }
  }
});
