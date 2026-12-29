import { runProgram } from './harness.ts';
const files = import.meta.glob('../shaders/**/*.wgsl', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const sources = new Map(Object.entries(files).map(([path, text]) => [path.replace('../shaders/', ''), text]));

self.onmessage = async ({ data: { name, folder, args, env, scene } }) => {
  const { default: factory } = await import(/* @vite-ignore */ `/${folder}/${name}.js`);
  const result = await runProgram(factory, sources, args, env, scene, line => self.postMessage({ line }));
  self.postMessage({ result });
};
