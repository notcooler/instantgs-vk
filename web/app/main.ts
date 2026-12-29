import { Controls } from './controls.ts';
import { add, centreOf, depthAt, dot, poseOf, sub, unit, upOf } from './geometry.ts';
import type { V3 } from './geometry.ts';
import { pictureSize } from './liveview.ts';
import { droppedFiles, pickedFiles, sceneFiles } from './loading.ts';
import type { ChosenFile, Scene } from './loading.ts';
import type { FromWorker, SceneCamera, SceneFile, ToWorker } from './protocol.ts';
import { optionsOf, photoFolder, presets, validSteps } from './settings.ts';
import type { PresetName, Settings } from './settings.ts';
import { duration, explain, gigabytes, number } from './text.ts';

type State = 'unsupported' | 'starting' | 'empty' | 'choosing' | 'reading' | 'ready' | 'photos' | 'training' | 'done';
type Of<T extends FromWorker['type']> = FromWorker & { type: T };

const element = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const button = (id: string) => element<HTMLButtonElement>(id);
const field = (id: string) => element<HTMLInputElement>(id);
const canvas = element<HTMLCanvasElement>('view'), photo = element('photo'), stage = element('stage');

let state: State = 'starting', worker: Worker | undefined, scene: Of<'scene'> | undefined;
let chosen: ChosenFile[] = [], found: Scene[] = [], folder = 'images';  // what the user gave, the scenes in it
let files: SceneFile[] = [], cameras: SceneCamera[] = [], photos = new Map<string, File>();
let current = 0, atCamera = true, comparing = false;  // the camera shown last, whether the view is still there
let centre: V3 | undefined, began = 0, share = 0, saved = true, scoring = false;

const send = (message: ToWorker, transfer: Transferable[] = []) => worker?.postMessage(message, transfer);
const busy = () => state === 'photos' || state === 'training';
const live = () => state === 'training' || state === 'done';

// ---- state and messages ----

function setState(next: State) {
  state = document.body.dataset.state = next;
  for (const e of document.querySelectorAll<HTMLElement>('[data-in]'))
    e.hidden = !e.dataset.in!.split(' ').includes(next);
  button('train').disabled = next !== 'ready' && next !== 'done';
  button('train').textContent = next === 'done' ? 'Train again' : 'Train';
  button('train').classList.toggle('primary', next !== 'done');  // the download is the next step then
  field('folder').disabled = busy() || next === 'unsupported';
  field('settings').disabled = next === 'unsupported';
  button('others').hidden = found.length < 2 || (next !== 'ready' && next !== 'done');
  element('choose').lastElementChild!.textContent =
    scene || next === 'choosing' ? 'Choose another folder' : 'Choose folder';
  controls.enabled = live();
  describeSizes();
  if (!busy()) document.title = 'InstantGS';
  showPhoto();
}

const say = (text: string) => { element('status').textContent = text; element('status').hidden = false; };
const announce = (text: string) => { element('announce').textContent = text; };

function showError(message: string, plain = explain(message)) {
  element('error').hidden = false;
  element('error-text').textContent = plain;
  element('error-details').textContent = message;
  element('error-details').parentElement!.hidden = message === plain;
  element('status').textContent = `Error: ${message}`;
  element('status').hidden = true;  // the box says it
}
const clearError = () => { element('error').hidden = true; element('status').hidden = false; };

function unsupported(what: string, technical: string, works = 'It runs in a current Chrome or Edge on a computer.') {
  element('unsupported').textContent = what;
  element('works').textContent = works;
  element('unsupported-details').textContent = technical;
  setState('unsupported');
  say('Not available in this browser');
}

/** What the browser lacks, if anything. */
function missing() {
  if (!isSecureContext) return 'secure context';
  if (!('gpu' in navigator) || !navigator.gpu) return 'WebGPU (navigator.gpu)';
  if (!('Suspending' in WebAssembly)) return 'WebAssembly JavaScript Promise Integration';
  if (!HTMLCanvasElement.prototype.transferControlToOffscreen) return 'OffscreenCanvas';
}

function receive(message: FromWorker) {
  switch (message.type) {
    case 'ready':
      setState('empty');
      say(`Ready: ${message.gpu}, version ${message.version}`);
      break;
    case 'points': controls.points = message.xyz; break;
    case 'scene': showScene(message); break;
    case 'progress': showProgress(message); break;
    case 'trained': showResult(message); break;
    case 'scores':
      scoring = false;
      if (state !== 'done') break;
      element('psnr').textContent = `${message.psnr.toFixed(2)} dB`;
      element('ssim').textContent = message.ssim.toFixed(3);
      for (const e of document.querySelectorAll<HTMLElement>('.score')) e.hidden = false;
      say(`${element('status').dataset.trained}, scored on ${number(message.photos)} photos held back`);
      break;
    case 'saved': {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(message.data);
      a.download = message.name;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 60000);
      saved = true;
      break;
    }
    case 'error':
      if (state === 'starting') { unsupported('This browser cannot train here', message.message); break; }
      if (busy()) setState('ready');
      else if (state === 'reading') { if (found.length > 1) findScenes(); else setState('empty'); }
      showError(message.message);
      break;
    case 'log': console.log(message.line);
  }
}

// ---- scene ----

/** Opens what the user has chosen or dropped. */
async function open(find: () => ChosenFile[] | Promise<ChosenFile[]>) {
  if (busy() || !worker) return;
  clearError();
  say('Reading the folder');
  let list: ChosenFile[];
  try { list = await find(); } catch (e) { return showError(String(e), 'The folder could not be read.'); }
  if (busy()) return;  // training was started meanwhile
  chosen = list;
  findScenes();
}

function findScenes() {
  folder = photoFolder(optionsOf(settings()));
  const { scenes, problem } = sceneFiles(chosen, folder);
  found = scenes;
  if (scenes.length === 1) return openScene(scenes[0]);
  scene = undefined;
  files = [];
  if (!scenes.length) {
    setState('empty');
    return showError(problem!, problem);
  }
  element('scenes').replaceChildren(...scenes.map(s => {
    const b = document.createElement('button'), count = document.createElement('span');
    count.textContent = `${number(s.photos)} ${s.photos === 1 ? 'photo' : 'photos'}`;
    b.append(s.name, count);
    b.onclick = () => openScene(s);
    return b;
  }));
  setState('choosing');
  say(`${scenes.length} scenes in this folder`);
  announce(element('status').textContent!);
}

function openScene({ name, files: its }: Scene) {
  clearError();
  files = its;
  scene = undefined;
  element('name').textContent = element('name').title = name;
  setState('reading');
  say('Reading the scene');
  sendScene();
}
const sendScene = () => send({ type: 'scene', files, options: optionsOf({ ...settings(), resolution: '-1' }) });

function showScene(message: Of<'scene'>) {
  const known = scene !== undefined;
  scene = message;
  element('photos').textContent = number(message.photos);
  element('points').textContent = number(message.points);
  describeSizes();
  if (known) return;  // only the settings changed
  cameras = [...message.cameras].sort((a, b) => a.name < b.name ? -1 : 1);
  const prefix = `${folder}/`;
  photos = new Map(files.filter(f => f.path.startsWith(prefix)).flatMap(({ path, file }) => {
    const name = path.slice(prefix.length);
    return [[name, file], [name.replace(/\.[^./]+$/, ''), file]] as [string, File][];
  }));
  controls.up = upOf(cameras);
  controls.speed = message.radius * 0.4;
  centre = centreOf(cameras);
  goTo(0);
  setState('ready');
  say(`Ready to train: ${number(message.photos)} photos`);
  announce(element('status').textContent!);
}

function bytesFor(r: string) {
  const bytes = r === '-1' ? scene?.estimateBytes : scene?.estimates?.find(e => String(e.resolution) === r)?.bytes;
  return bytes && bytes * presets[settings().preset].memory;
}
const budget = () => Number(field('budget').value) * 2 ** 30;

/**
 * -r for "Automatic": like `instantgs train` at most 1600 pixels across, and smaller if that needs more memory than the
 * budget. Browsers do not tell how much memory a graphics card has. The usual budget of 4 GB leaves a card with 6 GB
 * room for the live view, the browser and the desktop; the person can change it under "Advanced".
 */
function automatic(): string {
  if (!((bytesFor('-1') ?? 0) > budget())) return '-1';
  const fits = (r: string) => photoSize(r).width <= 1600 && (bytesFor(r) ?? 0) <= budget();
  return ['1', '2', '4', '8'].find(fits) ?? '8';
}
const resolution = () => field('size').value === 'auto' ? automatic() : field('size').value;

/** Pixels of the largest photo as trained. */
function photoSize(r: string = resolution()) {
  const { width, height } = scene?.estimates?.find(e => String(e.resolution) === (r === '-1' ? '1' : r)) ??
    { width: 0, height: 0 };
  const shrink = r === '-1' ? Math.max(1, width / 1600) : 1;
  return { width: Math.round(width / shrink), height: Math.round(height / shrink) };
}

/** Puts the sizes in pixels into the list, and says how much memory the chosen one needs. */
function describeSizes() {
  const names = ['Automatic', 'Full', 'Half', 'Quarter', 'Eighth'];
  [...element<HTMLSelectElement>('size').options].forEach((o, k) => {
    const { width, height } = photoSize(o.value === 'auto' ? automatic() : o.value);
    o.textContent = width ? `${names[k]}, ${width} × ${height}` : names[k];
  });
  const bytes = bytesFor(resolution()), much = (bytes ?? 0) > budget(), note = element('memory');
  note.hidden = !bytes;
  note.classList.toggle('warn', much);
  note.textContent = !bytes ? '' : `Needs about ${gigabytes(bytes)} of graphics memory.` + (much ?
    ` That is more than the ${field('budget').value} GB set under Advanced, so training may fail.` : '');
  const other = automatic(), better = much && (bytesFor(other) ?? Infinity) <= budget();
  button('smaller').hidden = !better;
  if (better) button('smaller').textContent = `Use ${photoSize(other).width} × ${photoSize(other).height} instead`;
}

// ---- settings ----

const settings = (): Settings => ({
  resolution: field('size').value, preset: field('preset').value as PresetName,
  steps: Number(field('iterations').value),
  white: field('background').value === 'white', holdBack: field('eval').checked, extra: field('options').value,
});

let rescan: ReturnType<typeof setTimeout> | undefined;
/** Sends the scene again, which checks the options and estimates the memory. */
function settingsChanged(e: Event) {
  if (['size', 'budget', 'background'].includes((e.target as Element).id)) return describeSizes();
  clearTimeout(rescan);
  if (!chosen.length || busy()) return;
  rescan = setTimeout(() => {
    clearError();
    if (photoFolder(optionsOf(settings())) !== folder) return findScenes();
    if (!files.length || state === 'choosing') return;
    if (!scene) setState('reading');
    sendScene();
  }, 250);
}
field('preset').addEventListener('change', () => {
  const { steps, grain } = presets[field('preset').value as PresetName];
  field('iterations').step = String(grain);
  field('iterations').min = String(validSteps(field('preset').value as PresetName, 0));
  field('iterations').value = String(steps);
});
field('iterations').addEventListener('change', () => {
  const input = field('iterations');
  input.value = String(validSteps(field('preset').value as PresetName, input.value ? Number(input.value) : NaN));
});
field('settings').addEventListener('change', settingsChanged);
button('smaller').onclick = () => { field('size').value = 'auto'; describeSizes(); };
button('others').onclick = findScenes;

// ---- training ----

/** The part of the work that is done after a part p of the steps: the first ones are quicker. */
function workDone(p: number) {
  const { work } = presets[settings().preset], at = Math.min(9, Math.floor(p * 10));
  return work[at] + (work[at + 1] - work[at]) * (p * 10 - at);
}

function train() {
  clearTimeout(rescan);
  clearError();
  comparing = false;
  share = 0;
  began = performance.now();
  for (const e of document.querySelectorAll<HTMLElement>('.score')) e.hidden = true;
  element('gaussians').textContent = '0';
  element('progress').removeAttribute('value');
  setState('photos');
  button('stop').disabled = false;
  button('stop').textContent = 'Stop';
  say('Reading photos');
  announce('Training started');
  showTimes();
  sendView();
  if (scoring) send({ type: 'stop' });  // the last result is not needed any more
  scoring = false;
  send({ type: 'train', options: optionsOf({ ...settings(), resolution: resolution() }) });
  button('stop').focus();
}

function stop() {
  send({ type: 'stop' });
  button('stop').disabled = true;
  button('stop').textContent = 'Stopping';
}

function showProgress({ phase, done, total, gaussians }: Of<'progress'>) {
  if (phase === 'scoring') {
    if (state !== 'done') return;
    scoring = true;
    say(`${element('status').dataset.trained}, scoring photo ${done + 1} of ${total}`);
    return;
  }
  if (!busy()) return;
  if (phase === 'photos') // after the last one the shaders are compiled
    say(done < total ? `Reading photos ${number(done)} / ${number(total)}` : 'Preparing');
  else {
    if (state === 'photos') {
      setState('training');
      began = performance.now();
      announce('Training');
    }
    share = workDone(done / total);
    say(`Training ${number(done)} / ${number(total)}`);
    element('gaussians').textContent = number(gaussians);
    document.title = `${Math.floor(share * 100)}% InstantGS`;
  }
  const value = phase === 'photos' ? done / total : share;
  if (value > 0 && (phase === 'training' || value < 1)) field('progress').value = String(value);
  else element('progress').removeAttribute('value');  // moves without telling how far
}

function showTimes() {
  if (!busy()) return;
  const seconds = (performance.now() - began) / 1000;
  element('elapsed').textContent = duration(seconds);
  element('remaining').textContent = state === 'training' && share > 0.03 && seconds > 1
    ? `about ${duration(seconds * (1 - share) / share)}` : 'estimating';
}
setInterval(showTimes, 500);

function showResult(message: Of<'trained'>) {
  if (!message.gaussians) {  // stopped before there was a model
    saved = true;
    setState('ready');
    say('Stopped while reading photos');
    announce('Stopped');
    return;
  }
  saved = false;
  setState('done');
  element('seconds').textContent = `${message.seconds.toFixed(1)} s${message.stopped ? ', stopped early' : ''}`;
  element('count').textContent = number(message.gaussians);
  element('peak').textContent = gigabytes(message.peakBytes);
  const text = `Trained in ${message.seconds.toFixed(1)} s${message.stopped ? ', stopped early' : ''}`;
  element('status').dataset.trained = text;
  say(text);
  announce(text);
  element('result').scrollIntoView({ block: 'nearest' });
  sendView();  // at full size now
  if (document.activeElement === document.body || document.activeElement === button('stop')) button('save').focus();
}

// ---- view ----

const controls = new Controls(canvas, () => { atCamera = false; comparing = false; viewChanged(); }, () => {
  const { x, y } = controls.pivotOnScreen(), mark = element('pivot');
  mark.style.translate = `${x}px ${y}px`;
  mark.classList.remove('show');
  void mark.offsetWidth;  // restarts the animation
  mark.classList.add('show');
});

let asked = false;
/** Sends the camera at most once per frame of the screen. */
function viewChanged() {
  if (asked) return;
  asked = true;
  requestAnimationFrame(() => { asked = false; sendView(); showPhoto(); });
}

function sendView() {
  const width = stage.clientWidth, height = stage.clientHeight;
  if (!(busy() || live()) || !width || !height) return;
  const trained = photoSize();
  const size = pictureSize(width, height, devicePixelRatio, busy(), trained.width * trained.height);
  const { tanY, pose: { position: centre } } = controls, tanX = tanY * width / height;
  send({ type: 'view', view: { view: controls.matrix(), centre, tanX, tanY, ...size } });
}

/** To a training camera. It turns around what the cameras look at, or else around what this one sees. */
function goTo(index: number) {
  current = (index + cameras.length) % cameras.length;
  const c = cameras[current], pose = controls.pose = poseOf(c.view);
  controls.tanY = c.tanY;
  const seen = centre && dot(unit(sub(centre, pose.position)), pose.forward) > 0.5;
  const depth = depthAt(controls.points, pose, 0, 0, c.tanY) ?? controls.speed * 2;
  controls.pivot = seen ? centre! : add(pose.position, pose.forward, depth);
  atCamera = true;
  viewChanged();
  showPhoto();
}

let shown: File | undefined;
/** Before there is a model the photo stands in for it; later it can be laid over the view for comparison. */
function showPhoto() {
  const file = photos.get(cameras[current]?.name);
  comparing &&= atCamera;
  photo.hidden = !file || !((state === 'ready' || state === 'photos') || (live() && comparing));
  if (!photo.hidden && file !== shown) {
    const image = photo.firstElementChild as HTMLImageElement;
    URL.revokeObjectURL(image.src);
    image.src = URL.createObjectURL(file!);
    shown = file;
  }
  const name = cameras[current]?.name.split('/').pop() ?? '';
  element('camera').textContent = atCamera || !live() ? `${current + 1} of ${cameras.length}` : 'Free view';
  element('camera').title = name;
  button('compare').disabled = !atCamera || !file;
  button('compare').setAttribute('aria-pressed', String(comparing));
}

const actions: Record<string, () => void> = {
  KeyP: () => goTo(current - 1),
  KeyN: () => goTo(current + 1),
  KeyR: () => { if (live()) goTo(current); },
  KeyV: () => { if (live() && atCamera) { comparing = !comparing; showPhoto(); } },
};
button('previous').onclick = actions.KeyP;
button('next').onclick = actions.KeyN;
button('reset').onclick = actions.KeyR;
button('compare').onclick = actions.KeyV;
addEventListener('keydown', e => {
  if (!cameras.length || e.ctrlKey || e.metaKey || e.altKey || !(e.code in actions) || element('bar').hidden) return;
  if (!(e.target as Element).matches?.('input:not([type=checkbox]), select, textarea')) actions[e.code]();
});
canvas.addEventListener('pointerdown', () => element('help').removeAttribute('open'));
new ResizeObserver(viewChanged).observe(stage);

// ---- buttons, dropping, leaving ----

field('folder').onclick = () => { field('folder').value = ''; };  // so that the same folder can be chosen again
field('folder').onchange = () => {
  const list = field('folder').files!;
  if (list.length) void open(() => pickedFiles(list));
};
button('train').onclick = train;
button('stop').onclick = stop;
button('save').onclick = () => send({ type: 'save', format: 'standard' });
button('save-own').onclick = () => send({ type: 'save', format: 'instantgs' });

const carriesFiles = (e: DragEvent) => e.dataTransfer?.types.includes('Files');
const canOpen = () => !!worker && !busy() && state !== 'unsupported';
addEventListener('dragover', e => {
  if (!carriesFiles(e)) return;
  e.preventDefault();  // also keeps the browser from opening a dropped file in place of the page
  e.dataTransfer!.dropEffect = canOpen() ? 'copy' : 'none';
  element('drop').hidden = !canOpen();
});
addEventListener('dragleave', e => { if (!e.relatedTarget) element('drop').hidden = true; });
addEventListener('drop', e => {
  element('drop').hidden = true;
  if (!carriesFiles(e)) return;
  e.preventDefault();
  if (canOpen()) void open(() => droppedFiles(e.dataTransfer!));
});
addEventListener('beforeunload', e => { if (busy() || (state === 'done' && !saved)) e.preventDefault(); });

// ---- start ----

function start() {
  const lacking = missing();
  if (lacking === 'secure context')
    return unsupported('Open this page over https', 'not a secure context', 'Browsers allow access to the graphics ' +
      'card only on https pages and on localhost.');
  if (lacking) return unsupported('This browser cannot use the graphics card for this', `missing: ${lacking}`);
  setState('starting');
  worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
  worker.onmessage = ({ data }: MessageEvent<FromWorker>) => receive(data);
  worker.onerror = e => receive({ type: 'error', message: e.message || 'the worker could not be loaded' });
  const offscreen = canvas.transferControlToOffscreen();
  send({ type: 'canvas', canvas: offscreen }, [offscreen]);
}
start();
