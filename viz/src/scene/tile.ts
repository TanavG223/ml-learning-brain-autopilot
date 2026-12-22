import * as THREE from 'three';

/**
 * Whole-city maps: buildMap merges each static layer (road, sidewalks, paint, curbs, buildings…) into one
 * mesh per material, which is ideal for a 1 km downtown but means a 5 km city is drawn in full every frame —
 * five times over with the camera strip. This splits every big static mesh (and instanced street furniture)
 * into square tiles with their own bounding spheres, so three.js frustum culling and the camera far plane
 * skip everything out of view. Same materials, same look.
 */
export interface Tile {
  obj: THREE.Object3D;
  x: number;
  z: number;
  r: number;
}

/** Hide tiles whose bounding sphere lies entirely beyond `lim` metres of (x, z) — past the fog, invisible anyway. */
export function cullTiles(tiles: Tile[], x: number, z: number, lim: number): void {
  for (const t of tiles) {
    const dx = t.x - x;
    const dz = t.z - z;
    const L = lim + t.r;
    t.obj.visible = dx * dx + dz * dz < L * L;
  }
}

export function tileGroup(group: THREE.Group, size: number): { before: number; after: number; tiles: Tile[] } {
  const kids = [...group.children];
  const tiles: Tile[] = [];
  const reg = (o: THREE.Mesh | THREE.InstancedMesh) => {
    const bs = o.geometry.boundingSphere ?? (o.geometry.computeBoundingSphere(), o.geometry.boundingSphere!);
    const s = (o as THREE.InstancedMesh).isInstancedMesh ? (o as THREE.InstancedMesh).boundingSphere : null;
    const c = s ? s.center : bs.center;
    tiles.push({ obj: o, x: c.x, z: c.z, r: s ? s.radius : bs.radius });
  };
  let before = 0;
  let after = 0;
  for (const obj of kids) {
    if ((obj as THREE.InstancedMesh).isInstancedMesh) {
      const im = obj as THREE.InstancedMesh;
      before++;
      const parts = splitInstanced(im, size);
      if (!parts) {
        after++;
        continue;
      }
      group.remove(im);
      for (const p of parts) {
        group.add(p);
        reg(p);
      }
      after += parts.length;
      continue;
    }
    if (!(obj as THREE.Mesh).isMesh) continue;
    const mesh = obj as THREE.Mesh;
    const pos = mesh.geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
    if (!pos || pos.count < 3000) continue;
    before++;
    const parts = splitMesh(mesh, size);
    if (!parts) {
      after++;
      continue;
    }
    group.remove(mesh);
    mesh.geometry.dispose();
    // (the map still lists this geometry for clean-up: empty it, or the untiled city stays in memory)
    for (const n of Object.keys(mesh.geometry.attributes)) mesh.geometry.deleteAttribute(n);
    mesh.geometry.setIndex(null);
    for (const p of parts) {
      group.add(p);
      reg(p);
    }
    after += parts.length;
  }
  return { before, after, tiles };
}

function key(x: number, z: number, size: number): string {
  return `${Math.floor(x / size)},${Math.floor(z / size)}`;
}

/** static geometry is drawn, never read again: let go of the CPU copy once the graphics chip has its own */
function releaseAfterUpload(a: THREE.BufferAttribute): void {
  a.onUpload(function (this: THREE.BufferAttribute) {
    (this as unknown as { array: unknown }).array = null;
  });
}

const NORMAL_SCALE = 127;

/**
 * One mesh -> one indexed mesh per tile. The builders emit triangle soup (every corner stored once per
 * triangle that touches it); here corners with the same position, normal, uv… are stored once, and unit
 * normals take 4 bytes instead of 12. A 5 km city goes from ~240 MB of vertices to a small part of that.
 */
function splitMesh(mesh: THREE.Mesh, size: number): THREE.Mesh[] | null {
  mesh.updateMatrix();
  const src = mesh.geometry;
  const pos = src.getAttribute('position') as THREE.BufferAttribute;
  const ix = src.index;
  const at = ix ? (i: number) => ix.getX(i) : (i: number) => i;
  const nTri = Math.floor((ix ? ix.count : pos.count) / 3);
  const buckets = new Map<string, number[]>();
  for (let t = 0; t < nTri; t++) {
    const a = at(t * 3);
    const b = at(t * 3 + 1);
    const c = at(t * 3 + 2);
    const k = key((pos.getX(a) + pos.getX(b) + pos.getX(c)) / 3, (pos.getZ(a) + pos.getZ(b) + pos.getZ(c)) / 3, size);
    let l = buckets.get(k);
    if (!l) buckets.set(k, (l = []));
    l.push(t);
  }
  if (buckets.size <= 1) return null;
  const attrs = Object.keys(src.attributes).map((n) => ({ n, a: src.getAttribute(n) as THREE.BufferAttribute }));
  // per corner: position, normal (rounded to what is stored), the rest
  const width = attrs.reduce((w, { a }) => w + a.itemSize, 0);
  const out: THREE.Mesh[] = [];
  for (const [k, tris] of buckets) {
    const n = tris.length * 3;
    const rec = new Float32Array(n * width); // unique corners, packed
    const bits = new Int32Array(rec.buffer);
    const index = n < 65536 ? new Uint16Array(n) : new Uint32Array(n);
    let cap = 16;
    while (cap < n * 2) cap *= 2;
    const table = new Int32Array(cap).fill(-1);
    let count = 0;
    let o = 0;
    for (const t of tris) {
      for (let c = 0; c < 3; c++) {
        const v = at(t * 3 + c);
        const base = count * width;
        let w = base;
        for (const { n: name, a } of attrs) {
          const it = a.itemSize;
          for (let q = 0; q < it; q++) {
            const x = a.array[v * it + q] as number;
            rec[w++] = (name === 'normal' ? Math.round(x * NORMAL_SCALE) : x) + 0; // (+0: no negative zero)
          }
        }
        let h = 0;
        for (let q = base; q < w; q++) h = Math.imul(h ^ bits[q], 0x01000193) ^ (h >>> 15);
        let slot = h & (cap - 1);
        let found = -1;
        while (table[slot] >= 0) {
          const other = table[slot] * width;
          let same = true;
          for (let q = 0; q < width; q++) {
            if (bits[other + q] !== bits[base + q]) {
              same = false;
              break;
            }
          }
          if (same) {
            found = table[slot];
            break;
          }
          slot = (slot + 1) & (cap - 1);
        }
        if (found < 0) {
          found = count++;
          table[slot] = found;
        }
        index[o++] = found;
      }
    }
    const g = new THREE.BufferGeometry();
    let off = 0;
    for (const { n: name, a } of attrs) {
      const it = a.itemSize;
      let na: THREE.BufferAttribute;
      if (name === 'normal') {
        const arr = new Int8Array(count * 4); // (4 wide: the graphics chip wants 4-byte steps)
        for (let i = 0; i < count; i++) for (let q = 0; q < 3; q++) arr[i * 4 + q] = rec[i * width + off + q];
        na = new THREE.BufferAttribute(arr, 4, true);
      } else {
        const arr = new (a.array.constructor as Float32ArrayConstructor)(count * it);
        for (let i = 0; i < count; i++) for (let q = 0; q < it; q++) arr[i * it + q] = rec[i * width + off + q];
        na = new THREE.BufferAttribute(arr, it, a.normalized);
      }
      g.setAttribute(name, na);
      off += it;
    }
    g.setIndex(new THREE.BufferAttribute(index, 1));
    g.computeBoundingSphere();
    g.computeBoundingBox();
    for (const name of Object.keys(g.attributes)) releaseAfterUpload(g.getAttribute(name) as THREE.BufferAttribute);
    releaseAfterUpload(g.index!);
    const m = new THREE.Mesh(g, mesh.material);
    m.name = `${mesh.name}@${k}`;
    m.renderOrder = mesh.renderOrder;
    m.layers.mask = mesh.layers.mask;
    m.matrix.copy(mesh.matrix);
    m.matrixAutoUpdate = false;
    m.castShadow = mesh.castShadow;
    m.receiveShadow = mesh.receiveShadow;
    out.push(m);
  }
  return out;
}

function splitInstanced(im: THREE.InstancedMesh, size: number): THREE.InstancedMesh[] | null {
  if (im.count < 64) return null;
  const m = new THREE.Matrix4();
  const p = new THREE.Vector3();
  const buckets = new Map<string, number[]>();
  for (let i = 0; i < im.count; i++) {
    im.getMatrixAt(i, m);
    p.setFromMatrixPosition(m);
    const k = key(p.x, p.z, size);
    let b = buckets.get(k);
    if (!b) buckets.set(k, (b = []));
    b.push(i);
  }
  if (buckets.size <= 1) return null;
  const out: THREE.InstancedMesh[] = [];
  const c = new THREE.Color();
  for (const [k, ids] of buckets) {
    const t = new THREE.InstancedMesh(im.geometry, im.material, ids.length);
    ids.forEach((src, j) => {
      im.getMatrixAt(src, m);
      t.setMatrixAt(j, m);
      if (im.instanceColor) {
        im.getColorAt(src, c);
        t.setColorAt(j, c);
      }
    });
    t.instanceMatrix.needsUpdate = true;
    if (t.instanceColor) t.instanceColor.needsUpdate = true;
    t.computeBoundingSphere();
    t.name = `${im.name}@${k}`;
    t.renderOrder = im.renderOrder;
    t.layers.mask = im.layers.mask;
    t.frustumCulled = im.frustumCulled;
    t.matrix.copy(im.matrix);
    t.matrixAutoUpdate = false;
    out.push(t);
  }
  return out;
}
