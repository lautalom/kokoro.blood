import React, { useLayoutEffect, useRef } from "react";
import { AbsoluteFill, useVideoConfig } from "remotion";

const VERTEX = `#version 300 es
in vec2 corner;
void main() { gl_Position = vec4(corner, 0.0, 1.0); }`;

const FRAGMENT = `#version 300 es
precision highp float;
uniform vec2 size;
uniform float time, voice, tear, pulse, zoom, glow;
uniform vec2 shift;
out vec4 color;

float blend(float a, float b, float k) {
  float h = max(k - abs(a - b), 0.0) / k;
  return min(a, b) - h * h * h * k / 6.0;
}

float roundCone(vec3 p, float bottom, float top, float height) {
  float slope = (bottom - top) / height;
  float side = sqrt(1.0 - slope * slope);
  vec2 q = vec2(length(p.xz), p.y);
  float k = dot(q, vec2(-slope, side));
  if (k < 0.0) return length(q) - bottom;
  if (k > side * height) return length(q - vec2(0.0, height)) - top;
  return dot(q, vec2(side, slope)) - bottom;
}

float scene(vec3 p) {
  vec3 q = p;
  q.y += 0.32 * tear;
  float swell = 1.0 + 0.045 * pulse;
  float orb = length(q) - swell;
  float neck = roundCone(q - vec3(0.0, 0.42 * tear, 0.0), mix(0.9, 0.66, tear), mix(0.86, 0.02, tear), mix(0.1, 1.72, tear));
  float d = blend(orb, neck, 0.42);
  d += 0.035 * sin(q.x * 3.1 + time * 1.7) * sin(q.y * 2.7 - time * 1.3) * sin(q.z * 3.3 + time * 2.1);
  float ring = length(q.xy - vec2(0.12, 0.05));
  d += voice * 0.052 * sin(ring * 13.0 - time * 21.0) * smoothstep(1.25, 0.1, ring);
  d += voice * 0.03 * sin(q.x * 7.0 + time * 9.0) * sin(q.y * 8.0 - time * 11.0);
  for (int i = 0; i < 6; i++) {
    float n = float(i);
    float angle = n * 2.4 + time * (0.35 + 0.06 * n);
    float reach = 1.42 + 0.34 * sin(n * 5.1 + time * 0.8) + 0.1 * pulse;
    vec3 at = reach * vec3(cos(angle), sin(angle) * 0.92, 0.55 * sin(angle * 0.7 + n));
    float drop = length(q - at) - (0.055 + 0.022 * mod(n * 1.7, 3.0));
    d = blend(d, drop, 0.34);
  }
  return d;
}

vec3 normalAt(vec3 p) {
  vec2 e = vec2(0.0015, -0.0015);
  return normalize(e.xyy * scene(p + e.xyy) + e.yyx * scene(p + e.yyx) + e.yxy * scene(p + e.yxy) + e.xxx * scene(p + e.xxx));
}

float panel(vec3 d, vec3 to, vec3 up, vec2 half_, float soft) {
  vec3 w = normalize(to);
  vec3 u = normalize(cross(up, w));
  vec3 v = cross(w, u);
  float front = dot(d, w);
  if (front <= 0.0) return 0.0;
  vec2 q = abs(vec2(dot(d, u), dot(d, v)) / front) - half_;
  return (1.0 - smoothstep(-soft, soft, q.x)) * (1.0 - smoothstep(-soft, soft, q.y));
}

vec3 studio(vec3 d) {
  vec3 c = mix(vec3(0.012, 0.0, 0.004), vec3(0.10, 0.008, 0.02), smoothstep(-0.4, 1.0, d.y));
  c += vec3(6.2, 5.4, 4.9) * panel(d, vec3(-0.95, 0.95, 0.75), vec3(0.0, 1.0, 0.0), vec2(0.22, 0.52), 0.05);
  c += vec3(3.4, 1.0, 1.1) * panel(d, vec3(1.35, 0.25, 0.25), vec3(0.0, 1.0, 0.0), vec2(0.10, 0.95), 0.05);
  c += vec3(1.5, 0.05, 0.12) * panel(d, vec3(0.1, -1.0, 0.35), vec3(0.0, 0.0, 1.0), vec2(0.9, 0.35), 0.35);
  c += vec3(1.7, 1.2, 1.0) * panel(d, vec3(0.35, 1.2, 0.6), vec3(0.0, 0.0, 1.0), vec2(0.5, 0.05), 0.03);
  return c;
}

vec3 shade(vec3 p, vec3 ray) {
  vec3 n = normalAt(p);
  float facing = clamp(dot(n, -ray), 0.0, 1.0);
  float fresnel = 0.035 + 0.965 * pow(1.0 - facing, 5.0);
  float key = clamp(dot(n, normalize(vec3(-0.7, 0.8, 0.6))) * 0.6 + 0.4, 0.0, 1.0);
  vec3 body = mix(vec3(0.50, 0.006, 0.030), vec3(0.17, 0.0, 0.010), pow(facing, 1.4));
  body *= 0.25 + 1.25 * key * key;
  body += vec3(0.65, 0.02, 0.05) * pow(1.0 - facing, 2.2) * (0.30 + 0.5 * voice + 0.35 * pulse);
  return body + studio(reflect(ray, n)) * fresnel * 1.15 + studio(reflect(ray, n)) * 0.035;
}

float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }

void main() {
  vec3 total = vec3(0.0);
  for (int sample_ = 0; sample_ < 4; sample_++) {
    vec2 jitter = vec2(sample_ % 2, sample_ / 2) * 0.5 - 0.25;
    vec2 uv = ((gl_FragCoord.xy + jitter - 0.5 * size) / size.y * 2.0 - shift) / zoom;
    float halo = length(uv);
    vec3 c = vec3(0.0034, 0.0010, 0.0016);
    c += glow * vec3(0.105, 0.004, 0.014) * exp(-halo * halo * 0.42) * (0.75 + 0.5 * voice + 0.45 * pulse);
    vec3 eye = vec3(0.0, 0.0, 6.0);
    vec3 ray = normalize(vec3(uv * 0.74, -4.44));
    float t = 3.0;
    for (int i = 0; i < 90; i++) {
      float d = scene(eye + ray * t);
      if (d < 0.0008) { c = shade(eye + ray * t, ray); break; }
      t += d * 0.72;
      if (t > 9.0) break;
    }
    total += c;
  }
  vec3 c = total / 4.0;
  c = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14);
  c = pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
  color = vec4(c + (hash(gl_FragCoord.xy + time) - 0.5) / 90.0, 1.0);
}`;

type Uniforms = { time: number; voice: number; tear: number; pulse: number; zoom: number; glow: number; shift: [number, number] };

const compile = (gl: WebGL2RenderingContext, kind: number, source: string) => {
  const shader = gl.createShader(kind)!;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) ?? "the shader did not compile");
  return shader;
};

const start = (canvas: HTMLCanvasElement) => {
  const gl = canvas.getContext("webgl2", { preserveDrawingBuffer: true, antialias: false });
  if (!gl) throw new Error("WebGL 2 is not available: render with --gl=angle");
  const program = gl.createProgram()!;
  gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX));
  gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT));
  gl.linkProgram(program);
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const corner = gl.getAttribLocation(program, "corner");
  gl.enableVertexAttribArray(corner);
  gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
  return { gl, program };
};

export const Blood: React.FC<Uniforms> = ({ shift, ...scalars }) => {
  const { width, height } = useVideoConfig();
  const canvas = useRef<HTMLCanvasElement>(null);
  const context = useRef<ReturnType<typeof start> | null>(null);
  useLayoutEffect(() => {
    context.current ??= start(canvas.current!);
    const { gl, program } = context.current;
    gl.uniform2f(gl.getUniformLocation(program, "size"), width, height);
    gl.uniform2f(gl.getUniformLocation(program, "shift"), ...shift);
    for (const [name, value] of Object.entries(scalars)) gl.uniform1f(gl.getUniformLocation(program, name), value);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.finish();
  });
  return (
    <AbsoluteFill>
      <canvas ref={canvas} width={width} height={height} />
    </AbsoluteFill>
  );
};
