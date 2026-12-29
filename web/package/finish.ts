// Last step of npm run build:package. Other bundlers find workers and .wasm files only when they are written as
// new URL("file", import.meta.url), and Vite's output nests that; and type files must not import .ts files.
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const folder = join(dirname(fileURLToPath(import.meta.url)), '../dist-package');
const uses: Record<string, string[]> = { 'index.js': ['worker.js'], 'worker.js': ['app.wasm', 'decode-worker.js'],
  'decode-worker.js': ['decode.wasm'] };
for (const [file, assets] of Object.entries(uses)) {
  // Vite marks what it has bundled, and the user's Vite would skip that.
  let text = readFileSync(join(folder, file), 'utf8').replace(/\s*\/\* @vite-ignore \*\/\s*/g, '');
  for (const asset of assets) {
    const name = asset.replace('.', '\\.'), url = `new URL\\(\\s*[\`"']${name}[\`"'],\\s*import\\.meta\\.url\\)`;
    text = text.replace(new RegExp(`new URL\\(\\s*${url}\\.href,\\s*(?:\`\`|""|'')\\s*\\+\\s*import\\.meta\\.url\\)`, 'g'),
      `new URL("${asset}",import.meta.url)`)
      .replace(new RegExp(`new Worker\\(\\s*${url}\\.href`, 'g'), `new Worker(new URL("${asset}",import.meta.url)`);
    const wanted = asset.endsWith('.js') ? `new Worker(new URL("${asset}",import.meta.url)` : `new URL("${asset}",import.meta.url)`;
    text = text.replace(/new Worker\(\s+/g, 'new Worker(');
    if (!text.includes(wanted)) throw new Error(`${file} refers to ${asset} in an unknown way`);
    if (!existsSync(join(folder, asset))) throw new Error(`${asset} is missing`);
  }
  writeFileSync(join(folder, file), text);
}
for (const file of readdirSync(join(folder, 'types'), { recursive: true, encoding: 'utf8' }).filter(f => f.endsWith('.d.ts'))) {
  const path = join(folder, 'types', file);
  writeFileSync(path, readFileSync(path, 'utf8').replace(/(from '\.[^']*)\.ts'/g, "$1.js'"));
}
