import { OrbitControls } from '@react-three/drei'
import { useFrame, useThree } from '@react-three/fiber'
import { useEffect, useLayoutEffect, useMemo, useRef, type MutableRefObject } from 'react'
import * as THREE from 'three'
import type { Colormap, GaussianCloud, Surface, WithheldFrame } from './gaussianCloud'
import { intensityRgb } from './gaussianCloud'
import { splatFragmentShader, splatVertexShader } from './shaders'

export type ClipAxis = 'x' | 'y' | 'z'
export type RenderMode = 'splats' | 'ellipsoids'

export type SurfaceStyle = Record<string, { on: boolean; opacity: number }>

export type ClipSettings = {
  enabled: boolean
  axis: ClipAxis
  offset: number
  flip: boolean
}

const CAMERA_HOME = new THREE.Vector3(2.55, 0.95, 2.45)

export function Scene({
  cloud,
  mode,
  clip,
  opacity,
  scale,
  colormap,
  rotate,
  resetToken,
  showCloud = true,
  surfaceStyle = {},
  frame = null,
}: {
  cloud: GaussianCloud
  mode: RenderMode
  clip: ClipSettings
  opacity: number
  scale: number
  colormap: Colormap
  rotate: boolean
  resetToken: number
  showCloud?: boolean
  surfaceStyle?: SurfaceStyle
  frame?: WithheldFrame | null
}) {
  const plane = useMemo(() => new THREE.Plane(new THREE.Vector3(1, 0, 0), 0), [])
  const clipRef = useRef(clip)
  clipRef.current = clip

  useLayoutEffect(() => {
    const { normal, constant } = planeOf(clip)
    plane.normal.set(normal[0], normal[1], normal[2])
    plane.constant = constant
  }, [clip, plane])

  return (
    <>
      <color attach="background" args={['#07080c']} />
      <ambientLight intensity={0.7} />
      <directionalLight position={[4, 5, 3]} intensity={1.15} />
      <directionalLight position={[-3, -2, -4]} intensity={0.35} />
      {(cloud.run?.surfaces ?? []).map((surface) => {
        const style = surfaceStyle[surface.key]
        return style?.on ? (
          <SurfaceMesh
            key={`${cloud.id}:${surface.key}`}
            surface={surface}
            opacity={style.opacity}
            plane={plane}
            clipEnabled={clip.enabled}
          />
        ) : null
      })}
      {frame ? <FramePlane key={`${cloud.id}:${frame.index}`} frame={frame} /> : null}
      {!showCloud ? null : mode === 'splats' ? (
        <SplatField
          key={`${cloud.id}:${cloud.count}`}
          cloud={cloud}
          opacity={opacity}
          scale={scale}
          colormap={colormap}
          plane={plane}
          clipRef={clipRef}
        />
      ) : (
        <EllipsoidField
          key={`${cloud.id}:${cloud.count}`}
          cloud={cloud}
          opacity={opacity}
          scale={scale}
          colormap={colormap}
          plane={plane}
          clipEnabled={clip.enabled}
        />
      )}
      {clip.enabled ? <ClipFrame axis={clip.axis} offset={clip.offset} flip={clip.flip} /> : null}
      <CameraRig rotate={rotate} resetToken={resetToken} />
    </>
  )
}

function SurfaceMesh({
  surface,
  opacity,
  plane,
  clipEnabled,
}: {
  surface: Surface
  opacity: number
  plane: THREE.Plane
  clipEnabled: boolean
}) {
  const geometry = useMemo(() => {
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(surface.positions, 3))
    g.setIndex(new THREE.BufferAttribute(surface.indices, 1))
    g.computeVertexNormals()
    return g
  }, [surface])
  useEffect(() => () => geometry.dispose(), [geometry])
  const planes = useMemo(() => [plane], [plane])
  const solid = opacity >= 0.99
  return (
    <mesh geometry={geometry} renderOrder={solid ? 0 : 1}>
      <meshStandardMaterial
        color={surface.color}
        roughness={0.55}
        metalness={0.05}
        transparent={!solid}
        opacity={opacity}
        depthWrite={solid}
        side={THREE.DoubleSide}
        clippingPlanes={clipEnabled ? planes : []}
        clipShadows
      />
    </mesh>
  )
}

function FramePlane({ frame }: { frame: WithheldFrame }) {
  const geometry = useMemo(() => {
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(frame.corners, 3))
    // PNG row 0 is the image top, which is v = 1 with the loader's default flipY.
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]), 2))
    g.setIndex([0, 1, 2, 0, 2, 3])
    return g
  }, [frame])
  const outline = useMemo(() => {
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(frame.corners, 3))
    return g
  }, [frame])
  const texture = useMemo(() => {
    if (!frame.measured) return null
    const t = new THREE.TextureLoader().load(frame.measured)
    t.colorSpace = THREE.SRGBColorSpace
    return t
  }, [frame])
  useEffect(
    () => () => {
      geometry.dispose()
      outline.dispose()
      texture?.dispose()
    },
    [geometry, outline, texture],
  )
  return (
    <group renderOrder={2}>
      <mesh geometry={geometry}>
        <meshBasicMaterial
          map={texture}
          color={texture ? '#ffffff' : '#333333'}
          side={THREE.DoubleSide}
          transparent
          opacity={0.88}
          depthWrite={false}
          toneMapped={false}
        />
      </mesh>
      <lineLoop geometry={outline}>
        <lineBasicMaterial color="#ffd84d" />
      </lineLoop>
    </group>
  )
}

function CameraRig({ rotate, resetToken }: { rotate: boolean; resetToken: number }) {
  const camera = useThree((s) => s.camera)
  const controls = useThree((s) => s.controls) as { target: THREE.Vector3; update: () => void } | null

  useEffect(() => {
    if (resetToken === 0) return
    camera.position.copy(CAMERA_HOME)
    camera.lookAt(0, 0, 0)
    if (controls) {
      controls.target.set(0, 0, 0)
      controls.update()
    }
  }, [resetToken, camera, controls])

  return (
    <OrbitControls
      makeDefault
      autoRotate={rotate}
      autoRotateSpeed={0.55}
      enableDamping
      dampingFactor={0.08}
      minDistance={1.15}
      maxDistance={9}
      target={[0, 0, 0]}
    />
  )
}

function SplatField({
  cloud,
  opacity,
  scale,
  colormap,
  plane,
  clipRef,
}: {
  cloud: GaussianCloud
  opacity: number
  scale: number
  colormap: Colormap
  plane: THREE.Plane
  clipRef: MutableRefObject<ClipSettings>
}) {
  const geometry = useMemo(() => createSplatGeometry(cloud), [cloud])
  const material = useMemo(() => {
    const mat = new THREE.ShaderMaterial({
      uniforms: {
        splatScale: { value: scale },
        opacityGain: { value: opacity },
        clipNormal: { value: new THREE.Vector3(1, 0, 0) },
        clipConstant: { value: 0 },
        clipEnabled: { value: 1 },
        clipFeather: { value: 0.02 },
        colormapMode: { value: 0 },
        viewport: { value: new THREE.Vector2(1, 1) },
      },
      vertexShader: splatVertexShader,
      fragmentShader: splatFragmentShader,
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.CustomBlending,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneMinusSrcAlphaFactor,
      blendSrcAlpha: THREE.OneFactor,
      blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
      side: THREE.DoubleSide,
    })
    mat.toneMapped = false
    return mat
  }, [])

  const order = useRef<Uint32Array>(new Uint32Array(cloud.count))
  const depths = useRef<Float32Array>(new Float32Array(cloud.count))
  const lastCam = useRef(new THREE.Vector3(NaN, NaN, NaN))

  useLayoutEffect(() => {
    for (let i = 0; i < cloud.count; i += 1) order.current[i] = i
    writeSorted(geometry, cloud, order.current)
    lastCam.current.set(NaN, NaN, NaN)
  }, [cloud, geometry])

  useFrame(({ camera, gl }) => {
    const cam = camera.position
    if (cam.distanceToSquared(lastCam.current) > 1e-6) {
      sortFarToNear(cloud, cam, order.current, depths.current)
      writeSorted(geometry, cloud, order.current)
      lastCam.current.copy(cam)
    }
    gl.getDrawingBufferSize(material.uniforms.viewport.value as THREE.Vector2)
    material.uniforms.splatScale.value = scale
    material.uniforms.opacityGain.value = opacity
    material.uniforms.colormapMode.value = colormap === 'ultrasound' ? 0 : 1
    material.uniforms.clipEnabled.value = clipRef.current.enabled ? 1 : 0
    ;(material.uniforms.clipNormal.value as THREE.Vector3).copy(plane.normal)
    material.uniforms.clipConstant.value = plane.constant
  })

  const mesh = useMemo(() => {
    const object = new THREE.Mesh(geometry, material)
    object.frustumCulled = false
    return object
  }, [geometry, material])

  return <primitive object={mesh} />
}

function EllipsoidField({
  cloud,
  opacity,
  scale,
  colormap,
  plane,
  clipEnabled,
}: {
  cloud: GaussianCloud
  opacity: number
  scale: number
  colormap: Colormap
  plane: THREE.Plane
  clipEnabled: boolean
}) {
  const mesh = useRef<THREE.InstancedMesh>(null)
  const geometry = useMemo(() => new THREE.SphereGeometry(1, 12, 8), [])
  const planes = useMemo(() => [plane], [plane])

  useLayoutEffect(() => {
    const instanced = mesh.current
    if (!instanced) return
    const dummy = new THREE.Object3D()
    const color = new THREE.Color()
    for (let i = 0; i < cloud.count; i += 1) {
      dummy.position.fromArray(cloud.positions, i * 3)
      dummy.quaternion.fromArray(cloud.quaternions, i * 4)
      const k = 2.1 * scale
      dummy.scale.set(cloud.scales[i * 3] * k, cloud.scales[i * 3 + 1] * k, cloud.scales[i * 3 + 2] * k)
      dummy.updateMatrix()
      instanced.setMatrixAt(i, dummy.matrix)
      const [r, g, b] = intensityRgb(cloud.intensity[i], colormap)
      color.setRGB(r, g, b)
      instanced.setColorAt(i, color)
    }
    instanced.instanceMatrix.needsUpdate = true
    if (instanced.instanceColor) instanced.instanceColor.needsUpdate = true
    instanced.count = cloud.count
  }, [cloud, scale, colormap])

  return (
    <instancedMesh ref={mesh} args={[geometry, undefined, cloud.count]} dispose={null} frustumCulled={false}>
      <meshBasicMaterial
        vertexColors
        transparent
        opacity={Math.min(opacity, 1)}
        depthWrite={false}
        toneMapped={false}
        clippingPlanes={clipEnabled ? planes : []}
      />
    </instancedMesh>
  )
}

function ClipFrame({ axis, offset, flip }: { axis: ClipAxis; offset: number; flip: boolean }) {
  const group = useRef<THREE.Group>(null)
  const geometry = useMemo(() => {
    const s = 1.15
    const points = [
      new THREE.Vector3(-s, -s, 0),
      new THREE.Vector3(s, -s, 0),
      new THREE.Vector3(s, s, 0),
      new THREE.Vector3(-s, s, 0),
    ]
    return new THREE.BufferGeometry().setFromPoints(points)
  }, [])

  useLayoutEffect(() => {
    const g = group.current
    if (!g) return
    const { normal } = planeOf({ enabled: true, axis, offset, flip })
    g.position.set(0, 0, 0)
    g.position.setComponent(axis === 'x' ? 0 : axis === 'y' ? 1 : 2, offset)
    g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(normal[0], normal[1], normal[2]))
  }, [axis, offset, flip])

  return (
    <group ref={group}>
      <lineLoop geometry={geometry} dispose={null}>
        <lineBasicMaterial color="#f3efe4" transparent opacity={0.9} />
      </lineLoop>
    </group>
  )
}

function createSplatGeometry(cloud: GaussianCloud): THREE.InstancedBufferGeometry {
  const geometry = new THREE.InstancedBufferGeometry()
  geometry.setAttribute(
    'position',
    new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3),
  )
  geometry.setIndex([0, 1, 2, 0, 2, 3])
  geometry.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(12).fill(0).map((_, i) => (i % 3 === 2 ? 1 : 0)), 3))
  geometry.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]), 2))
  const n = cloud.count
  geometry.setAttribute('instancePosition', new THREE.InstancedBufferAttribute(new Float32Array(n * 3), 3))
  geometry.setAttribute('instanceScale', new THREE.InstancedBufferAttribute(new Float32Array(n * 3), 3))
  geometry.setAttribute('instanceQuaternion', new THREE.InstancedBufferAttribute(new Float32Array(n * 4), 4))
  geometry.setAttribute('instanceIntensity', new THREE.InstancedBufferAttribute(new Float32Array(n), 1))
  geometry.setAttribute('instanceOpacity', new THREE.InstancedBufferAttribute(new Float32Array(n), 1))
  geometry.instanceCount = n
  geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 3)
  return geometry
}

function writeSorted(geometry: THREE.InstancedBufferGeometry, cloud: GaussianCloud, order: Uint32Array) {
  const pos = geometry.getAttribute('instancePosition') as THREE.InstancedBufferAttribute
  const sc = geometry.getAttribute('instanceScale') as THREE.InstancedBufferAttribute
  const quat = geometry.getAttribute('instanceQuaternion') as THREE.InstancedBufferAttribute
  const inten = geometry.getAttribute('instanceIntensity') as THREE.InstancedBufferAttribute
  const op = geometry.getAttribute('instanceOpacity') as THREE.InstancedBufferAttribute
  const pa = pos.array as Float32Array
  const sa = sc.array as Float32Array
  const qa = quat.array as Float32Array
  const ia = inten.array as Float32Array
  const oa = op.array as Float32Array
  for (let i = 0; i < order.length; i += 1) {
    const j = order[i]
    pa[i * 3] = cloud.positions[j * 3]
    pa[i * 3 + 1] = cloud.positions[j * 3 + 1]
    pa[i * 3 + 2] = cloud.positions[j * 3 + 2]
    sa[i * 3] = cloud.scales[j * 3]
    sa[i * 3 + 1] = cloud.scales[j * 3 + 1]
    sa[i * 3 + 2] = cloud.scales[j * 3 + 2]
    qa[i * 4] = cloud.quaternions[j * 4]
    qa[i * 4 + 1] = cloud.quaternions[j * 4 + 1]
    qa[i * 4 + 2] = cloud.quaternions[j * 4 + 2]
    qa[i * 4 + 3] = cloud.quaternions[j * 4 + 3]
    ia[i] = cloud.intensity[j]
    oa[i] = cloud.opacity[j]
  }
  pos.needsUpdate = true
  sc.needsUpdate = true
  quat.needsUpdate = true
  inten.needsUpdate = true
  op.needsUpdate = true
}

function sortFarToNear(cloud: GaussianCloud, camera: THREE.Vector3, order: Uint32Array, depths: Float32Array) {
  const n = cloud.count
  const p = cloud.positions
  for (let i = 0; i < n; i += 1) {
    const dx = p[i * 3] - camera.x
    const dy = p[i * 3 + 1] - camera.y
    const dz = p[i * 3 + 2] - camera.z
    depths[i] = dx * dx + dy * dy + dz * dz
    order[i] = i
  }
  order.sort((a, b) => depths[b] - depths[a])
}

function planeOf(clip: ClipSettings): { normal: [number, number, number]; constant: number } {
  const sign = clip.flip ? -1 : 1
  const normal: [number, number, number] = [0, 0, 0]
  normal[clip.axis === 'x' ? 0 : clip.axis === 'y' ? 1 : 2] = sign
  return { normal, constant: -sign * clip.offset }
}
