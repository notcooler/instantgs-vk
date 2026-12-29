// Every compute shader has a WGSL twin in web/shaders, or is listed here with the reason:  node web/tests/twins.ts
import { existsSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const WITHOUT: Record<string, string> = {
  'eval/lpips_tap': 'LPIPS is not in the web version',
  'eval/vgg_conv': 'LPIPS',
  'eval/vgg_input': 'LPIPS',
  'eval/vgg_pool': 'LPIPS',
  'raster/backward_subgroup': 'a faster variant of raster/backward for subgroups, which the web version does not use',
  'viewer/adjust_scale': 'the viewer window is native only',
  'viewer/resolve': 'the viewer window is native only',
};

const web = dirname(dirname(fileURLToPath(import.meta.url))), native = join(web, '../shaders');
const names = readdirSync(native, { recursive: true, encoding: 'utf8' }).filter(f => f.endsWith('.comp'))
  .map(f => f.replaceAll('\\', '/').slice(0, -5));
const hasTwin = (name: string) => existsSync(join(web, 'shaders', `${name}.wgsl`));
const problems = [
  ...names.filter(n => !hasTwin(n) && !(n in WITHOUT)).map(n => `shaders/${n}.comp has no web/shaders/${n}.wgsl`),
  ...Object.keys(WITHOUT).filter(n => !names.includes(n)).map(n => `exception ${n}: there is no such shader`),
  ...Object.keys(WITHOUT).filter(hasTwin).map(n => `exception ${n}: it has a twin now`),
];
if (!names.length) problems.push('no shaders found');
for (const p of problems) console.log(`FAIL ${p}`);
console.log(`${names.length} compute shaders, ${Object.keys(WITHOUT).length} of them native only`);
process.exit(problems.length ? 1 : 0);
