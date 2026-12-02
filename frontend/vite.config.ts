// helper that gives type hints for the config
import { defineConfig } from 'vite'
// React support (JSX and fast refresh)
import react from '@vitejs/plugin-react'

// export the Vite settings
export default defineConfig({
  // turn on React support
  plugins: [react()],
  // Development server: requests to /api/... are forwarded to the FastAPI backend on port 8000,
  // with the "/api" prefix removed (e.g. /api/health -> http://127.0.0.1:8000/health).
  // This avoids cross-origin (CORS) problems while developing.
  server: {
    // forward some requests to another server
    proxy: {
      // only requests starting with /api
      '/api': {
        // backend address (can be changed with an env var)
        target: process.env.ROADSENSE_DEV_API || 'http://127.0.0.1:8000',
        // remove /api before forwarding
        rewrite: path => path.replace(/^\/api/, ''),
      },
    },
  },
})
