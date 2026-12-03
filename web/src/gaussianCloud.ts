/** Anisotropic 3D Gaussians in a centred frame that fits the camera. */

export type Colormap = 'ultrasound' | 'structure'

export type GaussianCloud = {
  id: number
  name: string
  note: string
  /** Total Gaussians before the on-screen budget, when this cloud is a subset. */
  sourceCount: number
  count: number
  positions: Float32Array
  /** Principal-axis standard deviations, xyz in the quaternion frame. */
  scales: Float32Array
  /** xyzw, maps local axes onto the principal axes. */
  quaternions: Float32Array
  intensity: Float32Array
  opacity: Float32Array
  /** Review layers of a finished run (export_run.py), in the same centred frame as the Gaussians. */
  run?: RunLayers
}

export type Surface = {
  key: string
  name: string
  color: string
  positions: Float32Array
  indices: Uint32Array
}

export type WithheldFrame = {
  id: string
  index: number
  /** Four corners, xyz each: row 0 col 0, row 0 last col, last row last col, last row col 0. */
  corners: Float32Array
  measured: string
  reconstructed: string
  error: string
  psnr: number | null
  ssim: number | null
  dice: number | null
}

export type FramePicks = { total: number; source: string; worst?: number; median?: number; best?: number }

export type RunLayers = {
  subject: string
  method: string
  segmenter: string | null
  notice: string | null
  surfaces: Surface[]
  frames: WithheldFrame[]
  picks: FramePicks | null
  scores: { label: string; value: number }[]
  overlayDice: number | null
  citation: string[]
}

type Vec3 = [number, number, number]
type Quat = [number, number, number, number]

let nextCloudId = 1

function cloudId(): number {
  nextCloudId += 1
  return nextCloudId
}

export function intensityRgb(t: number, mode: Colormap): [number, number, number] {
  const x = clamp(t, 0, 1)
  if (mode === 'ultrasound') {
    const g = Math.pow(x, 0.8)
    return [
      0.03 + 0.9 * g,
      0.045 + 0.92 * g,
      0.05 + 0.89 * g,
    ]
  }
  if (x < 0.45) return mix3([0.03, 0.05, 0.1], [0.05, 0.38, 0.5], x / 0.45)
  if (x < 0.8) return mix3([0.05, 0.38, 0.5], [0.95, 0.7, 0.26], (x - 0.45) / 0.35)
  return mix3([0.95, 0.7, 0.26], [1, 0.97, 0.92], (x - 0.8) / 0.2)
}

export function limitCloud(cloud: GaussianCloud, budget: number): GaussianCloud {
  if (cloud.count <= budget) return cloud
  const score = (i: number) => cloud.opacity[i] * (0.2 + cloud.intensity[i])
  const order = Array.from({ length: cloud.count }, (_, i) => i)
  order.sort((a, b) => score(b) - score(a))
  const keep = order.slice(0, budget)
  return {
    ...pick(cloud, keep),
    id: cloud.id,
    name: cloud.name,
    note: cloud.note,
    sourceCount: cloud.sourceCount,
    run: cloud.run,
  }
}

export function parseGaussianJson(data: unknown, name: string): GaussianCloud {
  if (!data || typeof data !== 'object') throw new Error('JSON root must be an object')
  const record = data as Record<string, unknown>
  const positions = readFlat(record, ['positions', 'mu', 'means'], 3)
  const count = positions.length / 3
  if (count < 1) throw new Error('No Gaussians in this file')
  const scalesRaw = readFlat(record, ['scales', 'scale', 'sigma'], 0, true)
  const scales = expandScales(scalesRaw, count)
  const quatRaw = readFlat(record, ['quaternions', 'quaternion', 'rotations'], 0, true)
  const quaternions = expandQuaternions(quatRaw, count)
  const intensity = readOptionalFlat(record, ['intensity', 'colour', 'color', 'c'], count, 0.6)
  const opacity = readOptionalFlat(record, ['opacity', 'alpha', 'a'], count, 0.8)
  const label = typeof record.name === 'string' && record.name.trim() ? record.name.trim() : name
  const fit = fitOf(positions, count)
  const cloud = fitCloud(
    {
      id: cloudId(),
      name: label,
      note: '',
      sourceCount: count,
      count,
      positions,
      scales,
      quaternions,
      intensity,
      opacity,
    },
    fit,
  )
  cloud.run = parseRunLayers(record, fit)
  return cloud
}

type Fit = { cx: number; cy: number; cz: number; s: number }

function parseRunLayers(record: Record<string, unknown>, fit: Fit): RunLayers | undefined {
  const surfacesRaw = Array.isArray(record.surfaces) ? record.surfaces : []
  const framesRaw = Array.isArray(record.frames) ? record.frames : []
  if (!surfacesRaw.length && !framesRaw.length && !Array.isArray(record.scores)) return undefined
  const source = (record.source ?? {}) as Record<string, unknown>
  const surfaces: Surface[] = surfacesRaw.map((item, i) => {
    const entry = item as Record<string, unknown>
    const positions = applyFit(readFlat(entry, ['positions'], 3), fit)
    const indices = Uint32Array.from(readFlat(entry, ['indices'], 3))
    if (indices.some((v) => v >= positions.length / 3)) throw new Error(`surface ${i} has an index out of range`)
    return {
      key: String(entry.key ?? `surface-${i}`),
      name: String(entry.name ?? `Surface ${i + 1}`),
      color: String(entry.color ?? '#e2b15a'),
      positions,
      indices,
    }
  })
  const frames: WithheldFrame[] = framesRaw.map((item, i) => {
    const entry = item as Record<string, unknown>
    const corners = applyFit(readFlat(entry, ['corners'], 3), fit)
    if (corners.length !== 12) throw new Error(`frame ${i} needs four corners`)
    return {
      id: String(entry.id ?? i),
      index: Number(entry.index ?? i),
      corners,
      measured: imageUrl(entry.measured),
      reconstructed: imageUrl(entry.reconstructed),
      error: imageUrl(entry.error),
      psnr: numberOrNull(entry.psnr),
      ssim: numberOrNull(entry.ssim),
      dice: numberOrNull(entry.dice),
    }
  })
  const picksRaw = record.framePicks as Record<string, unknown> | undefined
  const picks: FramePicks | null = picksRaw
    ? {
        total: Number(picksRaw.total ?? frames.length),
        source: String(picksRaw.source ?? ''),
        worst: pickIndex(picksRaw.worst, frames.length),
        median: pickIndex(picksRaw.median, frames.length),
        best: pickIndex(picksRaw.best, frames.length),
      }
    : null
  const scores = (Array.isArray(record.scores) ? record.scores : [])
    .map((row) => row as Record<string, unknown>)
    .filter((row) => typeof row.label === 'string' && typeof row.value === 'number')
    .map((row) => ({ label: row.label as string, value: row.value as number }))
  const citation = (Array.isArray(record.citation) ? record.citation : []).filter(
    (c): c is string => typeof c === 'string',
  )
  return {
    subject: String(source.subject ?? ''),
    method: String(source.method ?? ''),
    segmenter: typeof source.segmenter === 'string' ? source.segmenter : null,
    notice: typeof source.notice === 'string' ? source.notice : null,
    surfaces,
    frames,
    picks,
    scores,
    overlayDice: numberOrNull(record.overlayDice),
    citation,
  }
}

function imageUrl(value: unknown): string {
  // Only inline PNGs: a loaded file must not make the page fetch anything.
  return typeof value === 'string' && value.startsWith('data:image/png;base64,') ? value : ''
}

function numberOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function pickIndex(value: unknown, length: number): number | undefined {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 && value < length ? value : undefined
}

function applyFit(values: Float32Array, fit: Fit): Float32Array {
  const out = new Float32Array(values.length)
  for (let i = 0; i < values.length; i += 3) {
    out[i] = (values[i] - fit.cx) * fit.s
    out[i + 1] = (values[i + 1] - fit.cy) * fit.s
    out[i + 2] = (values[i + 2] - fit.cz) * fit.s
  }
  return out
}

/** Kidney-shaped stand-in so the page renders before a checkpoint is exported. */
export function makeKidneyPhantom(): GaussianCloud {
  const rng = mulberry32(429)
  const positions: number[] = []
  const scales: number[] = []
  const quaternions: number[] = []
  const intensity: number[] = []
  const opacity: number[] = []

  const push = (p: Vec3, s: Vec3, q: Quat, c: number, a: number) => {
    positions.push(p[0], p[1], p[2])
    scales.push(s[0], s[1], s[2])
    quaternions.push(q[0], q[1], q[2], q[3])
    intensity.push(clamp(c, 0, 1))
    opacity.push(clamp(a, 0.02, 1))
  }

  let guard = 0
  let body = 0
  while (body < 520 && guard < 20000) {
    guard += 1
    const p = randomInKidney(rng)
    const r = kidneyRadius(p)
    push(
      p,
      [0.07, 0.09, 0.05].map((v) => v * (0.85 + rng() * 0.3)) as Vec3,
      randomQuat(rng),
      0.16 + 0.18 * (1 - r) + 0.08 * (rng() - 0.5),
      0.22,
    )
    body += 1
  }

  guard = 0
  let parenchyma = 0
  while (parenchyma < 6400 && guard < 80000) {
    guard += 1
    const p = randomInKidney(rng)
    const r = kidneyRadius(p)
    const speckle = hash01(parenchyma * 17 + 3)
    const cortex = smoothstep(0.62, 0.96, r)
    const medulla = medullaDark(p)
    const c = 0.14 + 0.2 * (1 - r) + 0.34 * cortex - 0.16 * medulla + 0.1 * (speckle - 0.5)
    const jitter = 0.82 + rng() * 0.36
    push(
      p,
      [0.02 * jitter, 0.027 * jitter, 0.016 * jitter],
      randomQuat(rng),
      c,
      0.42 + 0.2 * cortex,
    )
    parenchyma += 1
  }

  let capsule = 0
  guard = 0
  while (capsule < 1100 && guard < 20000) {
    guard += 1
    const p = randomSurface(rng)
    if (!insideKidney(p[0], p[1], p[2])) continue
    const n = kidneyNormal(p)
    push(p, [0.009, 0.032, 0.032], basisFromX(n), 0.72 + 0.2 * rng(), 0.7)
    capsule += 1
  }

  const poles = [-1, -0.55, -0.15, 0.2, 0.55, 1]
  const spreads = [-0.18, 0.12, -0.05, 0.16, -0.1, 0.08]
  for (let b = 0; b < poles.length; b += 1) {
    const samples = 90
    for (let i = 0; i < samples; i += 1) {
      const t = (i + 0.5) / samples
      const p = vesselPoint(t, poles[b], spreads[b])
      if (!insideKidney(p[0], p[1], p[2])) continue
      const next = vesselPoint(Math.min(t + 0.02, 1), poles[b], spreads[b])
      const tangent: Vec3 = [next[0] - p[0], next[1] - p[1], next[2] - p[2]]
      if (tangent[0] ** 2 + tangent[1] ** 2 + tangent[2] ** 2 < 1e-8) continue
      const wobble: Vec3 = [p[0] + (rng() - 0.5) * 0.01, p[1] + (rng() - 0.5) * 0.01, p[2] + (rng() - 0.5) * 0.008]
      push(wobble, [0.011, 0.05, 0.011], basisFromY(tangent), 0.78 + 0.18 * rng(), 0.85)
    }
  }

  guard = 0
  let sinus = 0
  while (sinus < 480 && guard < 20000) {
    guard += 1
    const p: Vec3 = [0.05 + rng() * 0.32, (rng() - 0.5) * 0.5, (rng() - 0.5) * 0.28]
    if (!insideKidney(p[0], p[1], p[2])) continue
    push(p, [0.04, 0.045, 0.03], randomQuat(rng), 0.04 + 0.05 * rng(), 0.35)
    sinus += 1
  }

  const count = intensity.length
  return fitCloud({
    id: 1,
    name: 'Synthetic kidney phantom',
    note: 'Synthetic kidney phantom. Not a patient scan and not a trained checkpoint.',
    sourceCount: count,
    count,
    positions: Float32Array.from(positions),
    scales: Float32Array.from(scales),
    quaternions: Float32Array.from(quaternions),
    intensity: Float32Array.from(intensity),
    opacity: Float32Array.from(opacity),
  })
}

function fitOf(positions: Float32Array, count: number): Fit {
  let minX = Infinity
  let minY = Infinity
  let minZ = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  let maxZ = -Infinity
  for (let i = 0; i < count; i += 1) {
    const x = positions[i * 3]
    const y = positions[i * 3 + 1]
    const z = positions[i * 3 + 2]
    minX = Math.min(minX, x)
    minY = Math.min(minY, y)
    minZ = Math.min(minZ, z)
    maxX = Math.max(maxX, x)
    maxY = Math.max(maxY, y)
    maxZ = Math.max(maxZ, z)
  }
  const extent = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-6)
  return { cx: (minX + maxX) / 2, cy: (minY + maxY) / 2, cz: (minZ + maxZ) / 2, s: 2 / extent }
}

function fitCloud(cloud: GaussianCloud, fit: Fit = fitOf(cloud.positions, cloud.count)): GaussianCloud {
  const positions = applyFit(cloud.positions, fit)
  const scales = new Float32Array(cloud.count * 3)
  for (let i = 0; i < cloud.count * 3; i += 1) scales[i] = cloud.scales[i] * fit.s
  return { ...cloud, positions, scales }
}

function pick(cloud: GaussianCloud, indices: number[]): GaussianCloud {
  const count = indices.length
  const positions = new Float32Array(count * 3)
  const scales = new Float32Array(count * 3)
  const quaternions = new Float32Array(count * 4)
  const intensity = new Float32Array(count)
  const opacity = new Float32Array(count)
  for (let i = 0; i < count; i += 1) {
    const j = indices[i]
    positions.set(cloud.positions.subarray(j * 3, j * 3 + 3), i * 3)
    scales.set(cloud.scales.subarray(j * 3, j * 3 + 3), i * 3)
    quaternions.set(cloud.quaternions.subarray(j * 4, j * 4 + 4), i * 4)
    intensity[i] = cloud.intensity[j]
    opacity[i] = cloud.opacity[j]
  }
  return {
    id: cloud.id,
    name: cloud.name,
    note: cloud.note,
    sourceCount: cloud.sourceCount,
    run: cloud.run,
    count,
    positions,
    scales,
    quaternions,
    intensity,
    opacity,
  }
}

function readFlat(record: Record<string, unknown>, keys: string[], width: number, optional = false): Float32Array {
  const value = keys.map((key) => record[key]).find((item) => item !== undefined)
  if (value === undefined) {
    if (optional) return new Float32Array()
    throw new Error(`Missing ${keys[0]}`)
  }
  const flat = flattenNumbers(value, keys[0])
  if (width > 0 && flat.length % width !== 0) {
    throw new Error(`${keys[0]} length ${flat.length} is not a multiple of ${width}`)
  }
  return flat
}

function readOptionalFlat(record: Record<string, unknown>, keys: string[], count: number, fill: number): Float32Array {
  const value = keys.map((key) => record[key]).find((item) => item !== undefined)
  if (value === undefined) return new Float32Array(count).fill(fill)
  const flat = flattenNumbers(value, keys[0])
  if (flat.length === count) return flat
  if (flat.length === 1) return new Float32Array(count).fill(flat[0])
  throw new Error(`${keys[0]} must have ${count} values or one value`)
}

function flattenNumbers(value: unknown, label: string): Float32Array {
  if (!Array.isArray(value)) throw new Error(`${label} must be an array`)
  const out: number[] = []
  const walk = (item: unknown) => {
    if (typeof item === 'number') {
      if (!Number.isFinite(item)) throw new Error(`${label} contains a non-finite number`)
      out.push(item)
      return
    }
    if (Array.isArray(item)) {
      item.forEach(walk)
      return
    }
    throw new Error(`${label} must contain only numbers`)
  }
  value.forEach(walk)
  return Float32Array.from(out)
}

function expandScales(raw: Float32Array, count: number): Float32Array {
  if (raw.length === 0) return new Float32Array(count * 3).fill(0.02)
  if (raw.length === count) {
    const out = new Float32Array(count * 3)
    for (let i = 0; i < count; i += 1) out.set([raw[i], raw[i], raw[i]], i * 3)
    return out
  }
  if (raw.length === count * 3) return raw
  throw new Error(`scales must have ${count} or ${count * 3} numbers`)
}

function expandQuaternions(raw: Float32Array, count: number): Float32Array {
  if (raw.length === 0) {
    const out = new Float32Array(count * 4)
    for (let i = 0; i < count; i += 1) out[i * 4 + 3] = 1
    return out
  }
  if (raw.length !== count * 4) throw new Error(`quaternions must have ${count * 4} numbers (xyzw)`)
  return raw
}

function insideKidney(x: number, y: number, z: number): boolean {
  const ex = x / 0.92
  const ey = (y + 0.05) / 1.28
  const ez = z / 0.56
  if (ex * ex + ey * ey + ez * ez > 1) return false
  const nx = (x - 0.66) / 0.34
  const ny = (y - 0.02) / 0.42
  const nz = z / 0.3
  return nx * nx + ny * ny + nz * nz > 1
}

function kidneyRadius(p: Vec3): number {
  const ex = p[0] / 0.92
  const ey = (p[1] + 0.05) / 1.28
  const ez = p[2] / 0.56
  return Math.sqrt(ex * ex + ey * ey + ez * ez)
}

function kidneyNormal(p: Vec3): Vec3 {
  return norm([p[0] / (0.92 * 0.92), (p[1] + 0.05) / (1.28 * 1.28), p[2] / (0.56 * 0.56)])
}

function medullaDark(p: Vec3): number {
  const pyramids: Vec3[] = [
    [-0.15, 0.7, 0.05],
    [-0.2, 0.25, -0.08],
    [-0.1, -0.2, 0.1],
    [-0.25, -0.65, -0.02],
    [0.05, 0.45, 0.12],
    [0.0, -0.45, -0.1],
  ]
  let dark = 0
  for (const c of pyramids) {
    const d = Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2])
    dark = Math.max(dark, smoothstep(0.28, 0.08, d))
  }
  return dark
}

function randomInKidney(rng: () => number): Vec3 {
  for (let i = 0; i < 40; i += 1) {
    const p: Vec3 = [(rng() - 0.5) * 1.9, (rng() - 0.5) * 2.7, (rng() - 0.5) * 1.2]
    if (insideKidney(p[0], p[1], p[2])) return p
  }
  return [0, 0, 0]
}

function randomSurface(rng: () => number): Vec3 {
  let x = 0
  let y = 0
  let z = 0
  let l = 2
  while (l > 1 || l < 1e-6) {
    x = rng() * 2 - 1
    y = rng() * 2 - 1
    z = rng() * 2 - 1
    l = x * x + y * y + z * z
  }
  l = Math.sqrt(l)
  return [(x / l) * 0.9, (y / l) * 1.24 - 0.05, (z / l) * 0.54]
}

function vesselPoint(t: number, pole: number, spread: number): Vec3 {
  const x = 0.28 - t * 1.05
  const y = pole * (0.12 + t * 0.95) + Math.sin(t * Math.PI) * spread
  const z = Math.sin(t * Math.PI * 1.3) * spread * 0.45
  return [x, y, z]
}

function basisFromX(dir: Vec3): Quat {
  const x = norm(dir)
  const up: Vec3 = Math.abs(x[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]
  const y = norm(cross(up, x))
  const z = cross(x, y)
  return quatFromBasis(x, y, z)
}

function basisFromY(dir: Vec3): Quat {
  const y = norm(dir)
  const up: Vec3 = Math.abs(y[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]
  const x = norm(cross(up, y))
  const z = cross(x, y)
  return quatFromBasis(x, y, z)
}

function quatFromBasis(x: Vec3, y: Vec3, z: Vec3): Quat {
  const m00 = x[0]
  const m11 = y[1]
  const m22 = z[2]
  const tr = m00 + m11 + m22
  let qx: number
  let qy: number
  let qz: number
  let qw: number
  if (tr > 0) {
    const s = Math.sqrt(tr + 1) * 2
    qw = 0.25 * s
    qx = (z[1] - y[2]) / s
    qy = (z[0] - x[2]) / s
    qz = (x[1] - y[0]) / s
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2
    qw = (z[1] - y[2]) / s
    qx = 0.25 * s
    qy = (x[1] + y[0]) / s
    qz = (z[0] + x[2]) / s
  } else if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2
    qw = (z[0] - x[2]) / s
    qx = (x[1] + y[0]) / s
    qy = 0.25 * s
    qz = (y[2] + z[1]) / s
  } else {
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2
    qw = (x[1] - y[0]) / s
    qx = (z[0] + x[2]) / s
    qy = (y[2] + z[1]) / s
    qz = 0.25 * s
  }
  const n = Math.hypot(qx, qy, qz, qw) || 1
  return [qx / n, qy / n, qz / n, qw / n]
}

function randomQuat(rng: () => number): Quat {
  const u1 = rng()
  const u2 = rng() * Math.PI * 2
  const u3 = rng() * Math.PI * 2
  const s1 = Math.sqrt(1 - u1)
  const s2 = Math.sqrt(u1)
  return [s1 * Math.sin(u2), s1 * Math.cos(u2), s2 * Math.sin(u3), s2 * Math.cos(u3)]
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

function norm(v: Vec3): Vec3 {
  const n = Math.hypot(v[0], v[1], v[2]) || 1
  return [v[0] / n, v[1] / n, v[2] / n]
}

function mix3(a: [number, number, number], b: [number, number, number], t: number): [number, number, number] {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v))
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1)
  return t * t * (3 - 2 * t)
}

function hash01(n: number): number {
  const x = Math.sin(n * 127.1) * 43758.5453
  return x - Math.floor(x)
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
