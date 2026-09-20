import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // Everything the API owns is proxied so the dev server and the built
      // bundle talk to the same relative paths.
      //
      // `/tasks` needs `ws: true`: the live browser view connects to
      // /tasks/{id}/browser/stream over a WebSocket, and without this the dev
      // server answers the upgrade request as ordinary HTTP. The handshake
      // then fails, the socket closes 1006 with no reason, and the panel sits
      // on "Connecting to the browser…" forever. SSE (/tasks/{id}/stream) is
      // plain HTTP and worked throughout, which is why the activity feed was
      // live while the browser panel was not.
      '/tasks': { target: 'http://localhost:8000', ws: true },
      '/documents': 'http://localhost:8000',
      '/evaluation': 'http://localhost:8000',
      '/tools': 'http://localhost:8000',
      '/permissions': 'http://localhost:8000',
      '/health': 'http://localhost:8000',
      '/config': 'http://localhost:8000',
    },
  },
})
