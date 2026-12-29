// npm run build:package: dist-package/, ready for `npm pack` or `npm publish`. Build the C++ first.
import { readFileSync } from 'node:fs';
import { defineConfig } from 'vite';

const read = (path: string) => readFileSync(new URL(path, import.meta.url), 'utf8');
const version = /"([^"]+)"/.exec(read('build/version.cpp').split('kVersion')[1])![1];

export default defineConfig({
  base: './',
  worker: { format: 'es', rolldownOptions: { output: { entryFileNames: '[name].js', assetFileNames: '[name][extname]' } } },
  build: {
    outDir: 'dist-package', target: 'es2024', assetsInlineLimit: 0, modulePreload: false,
    rolldownOptions: {
      input: { index: 'package/index.ts' }, preserveEntrySignatures: 'strict',
      output: { entryFileNames: '[name].js', assetFileNames: '[name][extname]' },
    },
  },
  plugins: [{
    name: 'package',
    apply: 'build',
    generateBundle() {
      const add = (fileName: string, source: string) => this.emitFile({ type: 'asset', fileName, source });
      add('README.md', read('package/README.md'));
      add('LICENSE.txt', read('../LICENSE'));
      add('THIRD_PARTY_NOTICES.txt', read('build/THIRD_PARTY_NOTICES.txt'));
      add('package.json', JSON.stringify({
        name: 'instantgs-web', version,
        description: 'Trains 3D Gaussian splats from photos in the browser, on WebGPU. A port of InstantGS.',
        keywords: ['gaussian-splatting', '3dgs', 'webgpu', 'colmap', 'photogrammetry'],
        license: 'Apache-2.0', repository: { type: 'git', url: 'git+https://github.com/notcooler/instantgs-vk.git', directory: 'web' },
        type: 'module', main: './index.js', types: './types/package/index.d.ts',
        exports: { '.': { types: './types/package/index.d.ts', default: './index.js' }, './package.json': './package.json' },
      }, null, 2) + '\n');
    },
  }],
});
