import type { FromWorker, SceneCamera, SceneFile, ToWorker } from './protocol.ts';

const element = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = element<HTMLCanvasElement>('view'), status = element('status');
const buttons = { train: element<HTMLButtonElement>('train'), stop: element<HTMLButtonElement>('stop'),
  save: element<HTMLButtonElement>('save') };
const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
const send = (message: ToWorker, transfer: Transferable[] = []) => worker.postMessage(message, transfer);
const options = () => element<HTMLInputElement>('options').value.split(/\s+/).filter(Boolean);
const width = canvas.width, height = canvas.height, offscreen = canvas.transferControlToOffscreen();
send({ type: 'canvas', canvas: offscreen }, [offscreen]);

function show(c: SceneCamera) {
  const v = c.view, centre = [0, 1, 2].map(k => -(v[4 * k] * v[12] + v[4 * k + 1] * v[13] + v[4 * k + 2] * v[14]));
  send({ type: 'view', view: { view: v, centre: centre as [number, number, number], tanX: c.tanX, tanY: c.tanY, width, height } });
}

/** The scene is the folder that holds "sparse"; the user may have chosen one above it. */
function sceneFiles(list: File[]): SceneFile[] {
  const marker = list.map(f => /^(.*?)sparse\/0\/images\.bin$/.exec(f.webkitRelativePath)).find(Boolean);
  const root = marker?.[1] ?? '';
  return list.filter(f => f.webkitRelativePath.startsWith(root))
    .map(file => ({ path: file.webkitRelativePath.slice(root.length), file }));
}

element<HTMLInputElement>('folder').onchange = e =>
  send({ type: 'scene', files: sceneFiles([...(e.target as HTMLInputElement).files!]), options: options() });
buttons.train.onclick = () => { send({ type: 'train', options: options() }); buttons.stop.disabled = false; };
buttons.stop.onclick = () => send({ type: 'stop' });
buttons.save.onclick = () => send({ type: 'save', format: 'standard' });

worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
  switch (data.type) {
    case 'ready': status.textContent = `${data.gpu}, version ${data.version}`; break;
    case 'scene':
      status.textContent = `${data.photos} photos, ${data.points} points`;
      buttons.train.disabled = false;
      show(data.cameras[0]);
      break;
    case 'progress': status.textContent = `${data.phase} ${data.done} / ${data.total}, ${data.gaussians} Gaussians`; break;
    case 'trained':
      status.textContent = `Trained in ${data.seconds.toFixed(1)} s, ${data.gaussians} Gaussians${data.stopped ? ', stopped' : ''}`;
      buttons.stop.disabled = true;
      buttons.save.disabled = false;
      break;
    case 'saved': {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(data.data);
      a.download = data.name;
      a.click();
      break;
    }
    case 'error': status.textContent = `Error: ${data.message}`; break;
    case 'log': console.log(data.line);
  }
};
