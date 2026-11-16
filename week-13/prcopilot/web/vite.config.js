import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Builds into ../dist (sibling to app/), which app/main.py serves as the UI.
// The dev server proxies API calls to the real FastAPI backend on :8000, so
// `npm run dev` gives hot reload against the real /chat/stream endpoint.
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: '../dist',
    emptyOutDir: true,
  },
  server: {
    proxy: {
      '/health': 'http://localhost:8000',
      '/readme': 'http://localhost:8000',
      '/chat/stream': 'http://localhost:8000',
      '/approve': 'http://localhost:8000',
      '/feedback': 'http://localhost:8000',
      '/eval': 'http://localhost:8000',
      '/metrics': 'http://localhost:8000',
    },
  },
})
