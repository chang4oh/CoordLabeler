/* global createCoordEngine */
let modulePromise;
async function engine() {
  if (!modulePromise) {
    importScripts('engine.js');
    modulePromise = createCoordEngine();
  }
  return modulePromise;
}

self.onmessage = async ({data}) => {
  try {
    const m = await engine();
    if (data.type === 'init') { self.postMessage({type:'ready'}); return; }
    if (data.type !== 'run') return;
    m._cl_reset();
    for (const f of data.frames) {
      const bytes = new Uint8Array(f.pixels);
      const ptr = m._malloc(bytes.length);
      if (!ptr) throw new Error('Not enough WebAssembly memory.');
      try {
        m.HEAPU8.set(bytes, ptr);
        if (m._cl_add_frame(ptr, f.width, f.height) < 0) throw new Error('Invalid frame.');
      } finally { m._free(ptr); }
    }
    const c = data.config;
    if (m._cl_begin(c.drones,c.edge,c.background,c.minRegion,c.epsilon,c.spacing,c.smoothing,data.perceptionOnly?1:0) < 0)
      throw new Error('Unable to initialize the processing pipeline.');
    let progress;
    do {
      progress = m._cl_step();
      if (progress < 0) throw new Error('Pipeline processing failed.');
      self.postMessage({type:'progress', progress});
    } while (progress < 100);
    const results = data.frames.map((f,i) => {
      const n = m._cl_drone_count(i), r = m._cl_region_count(i);
      let ptr = m._cl_drones(i);
      const drones = n ? m.HEAPF32.slice(ptr/4,ptr/4+n*8) : new Float32Array();
      ptr = m._cl_regions(i);
      const regions = r ? m.HEAPF32.slice(ptr/4,ptr/4+r*8) : new Float32Array();
      ptr = m._cl_edges(i);
      const edges = ptr ? m.HEAPU8.slice(ptr,ptr+f.width*f.height) : new Uint8Array();
      return {drones,regions,edges};
    });
    m._cl_reset();
    self.postMessage({type:'result',results},results.flatMap(r=>[r.drones.buffer,r.regions.buffer,r.edges.buffer]));
  } catch (error) {
    self.postMessage({type:'error', message:String(error?.message || error)});
  }
};
