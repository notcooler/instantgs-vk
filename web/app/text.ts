// Words and numbers for people.
export const number = (n: number) => Math.round(n).toLocaleString('en');
export const gigabytes = (bytes: number) => `${(bytes / 2 ** 30).toFixed(1)} GB`;
export function duration(seconds: number) {
  const s = Math.max(0, Math.round(seconds)), m = Math.floor(s / 60);
  return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : m ? `${m} min ${s % 60} s` : `${s} s`;
}

const KNOWN: [RegExp, string][] = [
  [/GPU was lost|device.*lost/i,
    'The graphics card stopped responding. Train again, with a smaller photo size if it happens repeatedly.'],
  [/cannot allocate|larger than this GPU|out of memory|bad_alloc|allocation failed/i,
    'There is not enough memory. Choose a smaller photo size and train again.'],
  [/--prune_iterations|--res_downscale_until_iter|--batch_size_until_iter|--sh_degree_iterations/,
    'The extra options do not fit the number of steps.'],
  [/^argument |unrecognized arguments|arguments are required/, 'One of the extra options is not valid.'],
  [/^\d+ of the \d+ photos/, 'Some photos of this scene are missing. Choose the folder with all of them.'],
  [/camera model must be/, 'The photos have a lens type that is not supported. Undistort them with COLMAP first.'],
  [/lens distortion is too strong/, 'The lens distortion is too strong. Undistort the photos with COLMAP first.'],
  [/file is truncated/, 'A COLMAP file is incomplete. Copy the folder again or run COLMAP again.'],
  [/no training cameras|must be at least 2/, 'The folder needs at least two photos that COLMAP could place.'],
  [/cannot open|no such file|not found/i, 'A file is missing from the folder.'],
];
/** What went wrong in plain words; the message itself is shown as well. */
export function explain(message: string) {
  const photo = /^(.+): cannot decode/.exec(message)?.[1];
  if (photo) return `The photo ${photo} is damaged or not a JPEG or PNG.`;
  return KNOWN.find(([pattern]) => pattern.test(message))?.[1] ??
  'Something went wrong.';
}
