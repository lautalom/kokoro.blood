import React from "react";
import { AbsoluteFill, Easing, interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { CREAM, DISPLAY, MONO } from "./theme";
import { BEAT, FPS, SCENES, peakAt } from "./timeline";

export const ease = Easing.bezier(0.16, 1, 0.3, 1);

export const ramp = (frame: number, from: number, frames: number, easing = ease) =>
  interpolate(frame, [from, from + frames], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp", easing });

export const pop = (frame: number, from: number, damping = 14) =>
  spring({ frame: frame - from, fps: FPS, config: { damping, stiffness: 190, mass: 0.7 } });

export const pulse = (frame: number, everyBeats = 1) => {
  const since = frame % (BEAT * everyBeats);
  return Math.exp(-since / 9) * Math.min(1, since / 2 + 0.4);
};

export const heartbeat = (frame: number) => {
  const since = frame % (BEAT * 2);
  const dub = since - 0.26 * FPS;
  return Math.exp(-since / 8) + (dub > 0 ? 0.65 * Math.exp(-dub / 9) : 0);
};

export const Words: React.FC<{
  text: string;
  from: number;
  frames?: number;
  size: number;
  color: string;
  accent?: Record<string, string>;
  align?: "left" | "center";
  weight?: number;
  leading?: number;
}> = ({ text, from, frames = 30, size, color, accent = {}, align = "left", weight = 800, leading = 1.02 }) => {
  const frame = useCurrentFrame();
  const words = text.split(" ");
  let before = 0;
  return (
    <div style={{ fontFamily: DISPLAY, fontWeight: weight, fontSize: size, lineHeight: leading, letterSpacing: "-0.035em", color, textAlign: align }}>
      {words.map((word, i) => {
        const at = from + (before / text.length) * frames;
        before += word.length + 1;
        const rise = pop(frame, at, 18);
        return (
          <React.Fragment key={i}>
            <span style={{ display: "inline-block", overflow: "hidden", padding: "0.12em 0.05em 0.16em", margin: "-0.12em -0.05em -0.16em", verticalAlign: "top" }}>
              <span style={{ display: "inline-block", transform: `translateY(${(1 - rise) * 118}%) rotate(${(1 - rise) * 5}deg)`, transformOrigin: "0 100%", color: accent[word] ?? color, opacity: frame < at ? 0 : 1 }}>{word}</span>
            </span>
            {i < words.length - 1 ? " " : ""}
          </React.Fragment>
        );
      })}
    </div>
  );
};

export const Label: React.FC<{ children: React.ReactNode; color: string; size?: number; style?: React.CSSProperties }> = ({ children, color, size = 28, style }) => (
  <div style={{ fontFamily: MONO, fontWeight: 600, fontSize: size, color, letterSpacing: "0.01em", whiteSpace: "pre", ...style }}>{children}</div>
);

export const Header: React.FC<{ left: string; right: string; color: string }> = ({ left, right, color }) => {
  const shown = ramp(useCurrentFrame(), 8, 30);
  return (
    <div style={{ position: "absolute", top: 56, left: 96, right: 96, display: "flex", alignItems: "center", gap: 32, opacity: shown }}>
      <Label color={color}>{left}</Label>
      <div style={{ flex: 1, height: 3, background: color, opacity: 0.35, transform: `scaleX(${shown})`, transformOrigin: "0 50%" }} />
      <Label color={color}>{right}</Label>
    </div>
  );
};

export const Drop: React.FC<{ height: number; fill: string; line: string; drawn?: number; beat?: number }> = ({ height, fill, line, drawn = 1, beat = 0 }) => (
  <svg viewBox="0 0 100 128" height={height} width={(height * 100) / 128} style={{ display: "block", overflow: "visible", transform: `scale(${1 + 0.06 * beat})` }}>
    <path d="M50 3 C57 30 89 55 89 85 A39 39 0 1 1 11 85 C11 55 43 30 50 3 Z" fill={fill} />
    <path d="M22 88 H37 L45 68 L56 108 L63 88 H78" fill="none" stroke={line} strokeWidth={6.5} strokeLinecap="round" strokeLinejoin="round" pathLength={1} strokeDasharray={1} strokeDashoffset={1 - drawn} />
  </svg>
);

export const Wave: React.FC<{ filmFrame: number; width: number; height: number; bars: number; color: string; gain?: number; framesPerBar?: number }> = ({ filmFrame, width, height, bars, color, gain = 1, framesPerBar = 1.5 }) => {
  const pitch = width / bars;
  return (
    <svg width={width} height={height} style={{ display: "block" }}>
      {Array.from({ length: bars }, (_, i) => {
        const fromEdge = Math.min(i, bars - 1 - i) / (bars * 0.12);
        const tall = Math.max(pitch * 0.55, peakAt(filmFrame - (bars - 1 - i) * framesPerBar) * height * gain * Math.min(1, fromEdge));
        return <rect key={i} x={i * pitch + pitch * 0.225} y={(height - tall) / 2} width={pitch * 0.55} height={tall} rx={pitch * 0.275} fill={color} />;
      })}
    </svg>
  );
};

const REVEAL_FRAMES = 30;
const FALL_FRAMES = 17;

const blob = (frame: number, radius: number, cx: number, cy: number) => {
  const points = Array.from({ length: 90 }, (_, i) => {
    const angle = (i / 90) * Math.PI * 2;
    const wobble = 1 + 0.05 * Math.sin(angle * 5 + frame * 0.22) + 0.035 * Math.sin(angle * 8 - frame * 0.31);
    return `${(cx + Math.cos(angle) * radius * wobble).toFixed(1)}px ${(cy + Math.sin(angle) * radius * wobble).toFixed(1)}px`;
  });
  return `polygon(${points.join(",")})`;
};

export const Splash: React.FC<{ background: string; first?: boolean; children: React.ReactNode }> = ({ background, first = false, children }) => {
  const frame = useCurrentFrame();
  const { width, height } = useVideoConfig();
  const grown = interpolate(frame, [0, REVEAL_FRAMES], [0.03, 1.25], { extrapolateRight: "clamp", easing: Easing.bezier(0.6, 0.02, 0.25, 1) });
  const hidden = !first && frame < REVEAL_FRAMES;
  return (
    <AbsoluteFill style={{ background, overflow: "hidden", clipPath: hidden ? blob(frame, grown * Math.hypot(width, height) * 0.5, width / 2, height / 2) : undefined }}>
      {children}
    </AbsoluteFill>
  );
};

export const FallingDrops: React.FC<{ colors: Record<string, string> }> = ({ colors }) => {
  const frame = useCurrentFrame();
  const { width, height } = useVideoConfig();
  const next = SCENES.slice(1).find(({ from }) => frame >= from - FALL_FRAMES && frame < from + 3);
  if (!next) return null;
  const fallen = Math.min(1, (frame - next.from + FALL_FRAMES) / FALL_FRAMES);
  const y = interpolate(fallen * fallen, [0, 1], [-160, height / 2 - 40]);
  return (
    <div style={{ position: "absolute", left: width / 2 - 39, top: y - 62, transform: `scaleY(${1 + 0.35 * fallen}) scaleX(${1 - 0.12 * fallen})` }}>
      <svg viewBox="0 0 100 128" width={78} height={100} style={{ display: "block", filter: "drop-shadow(0 0 1px rgba(0,0,0,.35))" }}>
        <path d="M50 3 C57 30 89 55 89 85 A39 39 0 1 1 11 85 C11 55 43 30 50 3 Z" fill={colors[next.id]} />
      </svg>
    </div>
  );
};

export const Footnote: React.FC<{ children: string; color?: string }> = ({ children, color = CREAM }) => (
  <Label color={color} size={26} style={{ position: "absolute", bottom: 56, left: 96, opacity: 0.72 * ramp(useCurrentFrame(), 24, 30) }}>
    {children}
  </Label>
);

