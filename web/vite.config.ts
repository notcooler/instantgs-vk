// npm run build: dist/, a folder that works on any static web server, below any path. Build the C++ first.
import { readFileSync } from 'node:fs';
import { defineConfig } from 'vite';

const read = (path: string) => readFileSync(new URL(path, import.meta.url), 'utf8');

export default defineConfig({
  base: './',
  worker: { format: 'es' },
  build: { target: 'es2024', assetsInlineLimit: 0, modulePreload: false },
  plugins: [{
    name: 'licenses',
    apply: 'build',
    generateBundle() {
      this.emitFile({ type: 'asset', fileName: 'LICENSE.txt', source: read('../LICENSE') });
      this.emitFile({ type: 'asset', fileName: 'THIRD_PARTY_NOTICES.txt',
        source: read('build/THIRD_PARTY_NOTICES.txt') });
    },
  }],
});
