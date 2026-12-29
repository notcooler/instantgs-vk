// From a chosen or dropped folder to the files of a scene. Nothing is read here except folder listings.
//
//   input.onchange = () => use(sceneFiles(pickedFiles(input.files!)));
//   page.ondrop = async e => { e.preventDefault(); use(sceneFiles(await droppedFiles(e.dataTransfer!))); };
//   function use({ scenes, problem }: Found) {
//     if (!scenes.length) show(problem);
//     else if (scenes.length > 1) let the person choose, by name and photos;
//     else worker.postMessage({ type: 'scene', files: scenes[0].files, options });
//   }
import type { SceneFile } from './protocol.ts';

/** path starts at the chosen folder, whose name comes first: "truck/images/a.jpg". */
export interface ChosenFile { path: string; file: File }

export interface Scene {
  name: string;        // to show: the path of its folder, "tandt/truck"
  photos: number;      // image files in its image folder
  files: SceneFile[];  // for the worker's 'scene' message
}

/** Every complete scene in the folder, sorted by name. If there is none, problem says in plain English why. */
export interface Found { scenes: Scene[]; problem?: string }

const PHOTO = /\.(jpe?g|png)$/i;
const HELP = 'Choose a folder that COLMAP has processed: it holds "images" with the photos, and "sparse/0".';
const ONLY_SPARSE =
  'This is only the "sparse" part of a scene. Choose the folder above it, which also holds the photos.';

/** The files of an <input type="file" webkitdirectory>. */
export function pickedFiles(list: Iterable<File>): ChosenFile[] {
  return [...list].map(file => ({ path: file.webkitRelativePath || file.name, file }));
}

/** Everything in the dropped files and folders. Call it directly in the drop handler, before any await. */
export async function droppedFiles(data: DataTransfer): Promise<ChosenFile[]> {
  const entries = [...data.items].map(item => item.kind === 'file' ? item.webkitGetAsEntry() : null);
  const found: ChosenFile[] = [];
  const visit = async (entry: FileSystemEntry, path: string): Promise<void> => {
    if (entry.isFile) {
      const file = await new Promise<File>((resolve, reject) => (entry as FileSystemFileEntry).file(resolve, reject));
      found.push({ path, file });
      return;
    }
    const reader = (entry as FileSystemDirectoryEntry).createReader();
    for (;;) {  // a listing comes in parts of at most 100 entries
      const part = await new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject));
      if (!part.length) return;
      await Promise.all(part.map(e => visit(e, `${path}/${e.name}`)));
    }
  };
  await Promise.all(entries.map(e => e && visit(e, e.name)));
  return found;
}

/** Finds the scenes in the chosen files. images: the option --images, the name of the folder with the photos. */
export function sceneFiles(chosen: Iterable<ChosenFile>, images = 'images'): Found {
  const all = [...chosen], paths = new Set(all.map(f => f.path));
  if (!all.length) return { scenes: [], problem: `This folder is empty. ${HELP}` };

  // "" or a path that ends in "/"; the reconstruction is in sparse/0 or directly in sparse.
  const roots = new Map<string, string>();
  for (const path of [...paths].sort()) {
    const m = /^(.*\/|)sparse\/(0\/)?images\.bin$/.exec(path);
    if (m && (m[2] || !roots.has(m[1]))) roots.set(m[1], `sparse/${m[2] ?? ''}`);
  }
  if (!roots.size) return { scenes: [], problem: withoutScene([...paths]) };

  const scenes: Scene[] = [], problems: string[] = [];
  for (const [root, sparse] of roots) {
    const name = root.slice(0, -1) || 'scene', prefix = `${images.replace(/^\.\/|\/+$/g, '')}/`;
    const has = (file: string) => paths.has(root + sparse + file);
    const files = all.filter(f => f.path.startsWith(root)).map(f => ({ path: f.path.slice(root.length), file: f.file }))
      .filter(f => f.path.startsWith(sparse) || PHOTO.test(f.path));
    const photos = files.filter(f => f.path.startsWith(prefix) && PHOTO.test(f.path)).length;
    const missing = [
      !has('cameras.bin') && `${sparse}cameras.bin`,
      !has('points3D.bin') && !has('points3D.ply') && `${sparse}points3D.bin`,
    ].filter(Boolean);
    if (missing.length && (root || photos)) problems.push(`"${name}" is incomplete: ${missing.join(' and ')} is missing.`);
    else if (!photos && !root) problems.push(ONLY_SPARSE);
    else if (!photos) problems.push(withoutPhotos(name, prefix.slice(0, -1), files));
    else scenes.push({ name, photos, files });
  }
  scenes.sort((a, b) => a.name < b.name ? -1 : 1);
  return scenes.length ? { scenes } : { scenes, problem: problems[0] };
}

function withoutPhotos(name: string, images: string, files: SceneFile[]): string {
  const others = [...new Set(files.filter(f => PHOTO.test(f.path) && f.path.includes('/'))
    .map(f => f.path.slice(0, f.path.indexOf('/'))))];
  const hint = !others.length ? '' :
    ` There are photos in "${others.join('", "')}": the option --images takes another name.`;
  return `"${name}" has no JPEG or PNG photos in its folder "${images}".${hint}`;
}

function withoutScene(paths: string[]): string {
  const some = (pattern: RegExp) => paths.some(p => pattern.test(p));
  if (some(/^(sparse\/)?(0\/)?images\.bin$/) || some(/^[^/]+\/images\.bin$/))
    return ONLY_SPARSE;
  if (some(/(^|\/)sparse\/(0\/)?images\.txt$/))
    return 'This scene has COLMAP\'s text files. Convert them first: ' +
      'colmap model_converter --input_path sparse/0 --output_path sparse/0 --output_type BIN';
  if (some(/(^|\/)sparse\//)) return `The folder "sparse/0" has no file images.bin. ${HELP}`;
  if (some(PHOTO)) return `This folder has photos, but no camera positions ("sparse/0"). ${HELP}`;
  return `There is no scene in this folder. ${HELP}`;
}
