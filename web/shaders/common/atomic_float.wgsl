// Adds to a float stored in an atomic<u32>. Call: atomicAddF(&grads[i], value)
fn atomicAddF(cell: ptr<storage, atomic<u32>, read_write>, value: f32) {
  if (value == 0.0) { return; }
  var old = atomicLoad(cell);
  loop {
    let r = atomicCompareExchangeWeak(cell, old, bitcast<u32>(bitcast<f32>(old) + value));
    if (r.exchanged) { break; }
    old = r.old_value;
  }
}
