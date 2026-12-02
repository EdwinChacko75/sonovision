/** Screen-space 2D covariance splats (Kerbl et al.), clipped by a world plane. */

export const splatVertexShader = /* glsl */ `
attribute vec3 instancePosition;
attribute vec3 instanceScale;
attribute vec4 instanceQuaternion;
attribute float instanceIntensity;
attribute float instanceOpacity;

uniform float splatScale;
uniform vec2 viewport;

varying vec2 vNdcDelta;
varying vec3 vConic;
varying float vIntensity;
varying float vOpacity;
varying vec3 vCenter;

mat3 quatToMat3(vec4 q) {
  float x = q.x, y = q.y, z = q.z, w = q.w;
  float x2 = x + x, y2 = y + y, z2 = z + z;
  float xx = x * x2, xy = x * y2, xz = x * z2;
  float yy = y * y2, yz = y * z2, zz = z * z2;
  float wx = w * x2, wy = w * y2, wz = w * z2;
  return mat3(
    vec3(1.0 - (yy + zz), xy + wz, xz - wy),
    vec3(xy - wz, 1.0 - (xx + zz), yz + wx),
    vec3(xz + wy, yz - wx, 1.0 - (xx + yy))
  );
}

void reject() {
  vNdcDelta = vec2(0.0);
  vConic = vec3(1.0, 0.0, 1.0);
  vOpacity = 0.0;
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}

void main() {
  vCenter = instancePosition;
  vIntensity = instanceIntensity;
  vOpacity = instanceOpacity;
  vNdcDelta = vec2(0.0);
  vConic = vec3(1.0, 0.0, 1.0);

  vec4 viewCenter = viewMatrix * vec4(instancePosition, 1.0);
  if (viewCenter.z > -1e-3) {
    reject();
    return;
  }

  vec3 stdv = max(instanceScale * splatScale, vec3(1e-5));
  vec3 varv = stdv * stdv;
  mat3 R = quatToMat3(normalize(instanceQuaternion));
  mat3 M = mat3(R[0] * varv.x, R[1] * varv.y, R[2] * varv.z);
  mat3 cov = M * transpose(R);
  mat3 V = mat3(viewMatrix);
  mat3 covView = V * cov * transpose(V);

  float vx = viewCenter.x;
  float vy = viewCenter.y;
  float vz = viewCenter.z;
  float fx = projectionMatrix[0][0];
  float fy = projectionMatrix[1][1];
  vec3 j0 = vec3(-fx / vz, 0.0, fx * vx / (vz * vz));
  vec3 j1 = vec3(0.0, -fy / vz, fy * vy / (vz * vz));
  float a = dot(j0, covView * j0);
  float b = dot(j0, covView * j1);
  float c = dot(j1, covView * j1);
  a += pow(2.0 / max(viewport.x, 1.0), 2.0) * 0.35;
  c += pow(2.0 / max(viewport.y, 1.0), 2.0) * 0.35;
  float det = a * c - b * b;
  if (det < 1e-14) {
    reject();
    return;
  }

  float mid = 0.5 * (a + c);
  float disc = sqrt(max(mid * mid - det, 0.0));
  float l1 = max(mid + disc, 1e-12);
  float l2 = max(mid - disc, 1e-12);
  vec2 e1 = abs(b) < 1e-8
    ? vec2(a >= c ? 1.0 : 0.0, a >= c ? 0.0 : 1.0)
    : normalize(vec2(b, l1 - a));
  vec2 e2 = vec2(-e1.y, e1.x);
  float r1 = clamp(3.0 * sqrt(l1), 0.0, 8.0);
  float r2 = clamp(3.0 * sqrt(l2), 0.0, 8.0);
  vec2 offset = position.x * e1 * r1 + position.y * e2 * r2;

  vec4 clipCenter = projectionMatrix * viewCenter;
  vec2 ndc = clipCenter.xy / clipCenter.w + offset;
  gl_Position = vec4(ndc * clipCenter.w, clipCenter.z, clipCenter.w);
  vNdcDelta = offset;
  float invDet = 1.0 / det;
  vConic = vec3(c * invDet, -b * invDet, a * invDet);
}
`

export const splatFragmentShader = /* glsl */ `
uniform float opacityGain;
uniform vec3 clipNormal;
uniform float clipConstant;
uniform float clipEnabled;
uniform float clipFeather;
uniform float colormapMode;

varying vec2 vNdcDelta;
varying vec3 vConic;
varying float vIntensity;
varying float vOpacity;
varying vec3 vCenter;

vec3 ultrasound(float t) {
  float g = pow(clamp(t, 0.0, 1.0), 0.8);
  return vec3(0.03 + 0.90 * g, 0.045 + 0.92 * g, 0.05 + 0.89 * g);
}

vec3 structure(float t) {
  float x = clamp(t, 0.0, 1.0);
  vec3 c0 = vec3(0.03, 0.05, 0.10);
  vec3 c1 = vec3(0.05, 0.38, 0.50);
  vec3 c2 = vec3(0.95, 0.70, 0.26);
  vec3 c3 = vec3(1.0, 0.97, 0.92);
  if (x < 0.45) return mix(c0, c1, x / 0.45);
  if (x < 0.80) return mix(c1, c2, (x - 0.45) / 0.35);
  return mix(c2, c3, (x - 0.80) / 0.20);
}

void main() {
  float power = -0.5 * (
    vConic.x * vNdcDelta.x * vNdcDelta.x +
    2.0 * vConic.y * vNdcDelta.x * vNdcDelta.y +
    vConic.z * vNdcDelta.y * vNdcDelta.y
  );
  if (power < -8.0) discard;
  float alpha = vOpacity * opacityGain * exp(power);
  if (clipEnabled > 0.5) {
    float signedDist = dot(clipNormal, vCenter) + clipConstant;
    if (signedDist > clipFeather) discard;
    alpha *= 1.0 - smoothstep(-clipFeather, clipFeather, signedDist);
  }
  if (alpha < 0.004) discard;
  vec3 rgb = colormapMode < 0.5 ? ultrasound(vIntensity) : structure(vIntensity);
  gl_FragColor = vec4(rgb * alpha, alpha);
}
`
