import React from "react";
import { AbsoluteFill, interpolate, useCurrentFrame } from "remotion";
import { Blood } from "./Blood";
import { Drop, Footnote, Header, Label, Splash, Wave, Words, ease, heartbeat, pop, pulse, ramp } from "./parts";
import { BLUSH, CREAM, CRIMSON, DISPLAY, HOT, INK, MINCHO, MONO } from "./theme";
import { BEAT, FPS, RACE, SCENES, linesOf, loudnessAt, useFilmFrame } from "./timeline";

export const BACKGROUND = { voice: INK, title: CREAM, size: CRIMSON, first: INK, race: CREAM, network: INK, voices: CRIMSON, end: INK };

const framesOf = (id: string) => SCENES.find((scene) => scene.id === id)!.frames;

export const VoiceScene: React.FC = () => {
  const frame = useCurrentFrame();
  const film = useFilmFrame("voice");
  const [listen, claim] = linesOf("voice");
  const loud = loudnessAt(film);
  const arrive = ramp(frame, 0, 80);
  const leave = ramp(frame, framesOf("voice") - 26, 26);
  return (
    <Splash background={BACKGROUND.voice} first>
      <Blood time={frame / FPS + 3} voice={loud} tear={0} pulse={heartbeat(frame)} zoom={interpolate(arrive, [0, 1], [2.6, 0.62]) * (1 + 0.1 * leave)} glow={arrive} shift={[0, 0.2]} />
      <AbsoluteFill style={{ opacity: 1 - ramp(frame, 0, 24) }} />
      <div style={{ position: "absolute", bottom: 92, width: "100%", height: 132, display: "flex", justifyContent: "center", alignItems: "center" }}>
        {frame < claim.from - 6 ? (
          <Words text={listen.show} from={listen.from} frames={listen.frames} size={120} color={CREAM} align="center" />
        ) : (
          <Words text={claim.show} from={claim.from} frames={claim.frames * 0.86} size={96} color={CREAM} accent={{ "503": HOT, kilobyte: HOT }} align="center" />
        )}
      </div>
    </Splash>
  );
};

export const TitleScene: React.FC = () => {
  const frame = useCurrentFrame();
  const film = useFilmFrame("title");
  const [name, what] = linesOf("title");
  return (
    <Splash background={BACKGROUND.title}>
      <div style={{ position: "absolute", right: -40, top: -190, fontFamily: MINCHO, fontWeight: 800, fontSize: 1220, lineHeight: 1.2, color: CRIMSON, opacity: 0.09 * ramp(frame, 10, 50), transform: `translateY(${interpolate(frame, [0, 324], [30, -30])}px)` }}>心</div>
      <Header left="Kokoro-82M" right="v0.3.0" color={INK} />
      <div style={{ position: "absolute", left: 96, top: 270, display: "flex", alignItems: "flex-end", gap: 40 }}>
        <div style={{ transform: `translateY(${(1 - pop(frame, 14, 11)) * -500}px)` }}>
          <Drop height={212} fill={CRIMSON} line={CREAM} drawn={ramp(frame, 40, 40)} beat={pulse(frame)} />
        </div>
        <div style={{ fontFamily: DISPLAY, fontWeight: 800, fontSize: 238, letterSpacing: "-0.055em", lineHeight: 0.92, display: "flex" }}>
          {[...name.show].map((letter, i) => (
            <span key={i} style={{ color: i < 6 ? INK : CRIMSON, display: "inline-block", transform: `translateY(${(1 - pop(frame, name.from - 8 + i * 2.4, 13)) * 330}px)`, opacity: ramp(frame, name.from - 8 + i * 2.4, 6) }}>{letter}</span>
          ))}
        </div>
      </div>
      <div style={{ position: "absolute", left: 100, top: 584 }}>
        <Words text={what.show} from={what.from - 4} frames={what.frames * 0.8} size={92} color={INK} weight={700} />
      </div>
      <div style={{ position: "absolute", left: 96, bottom: 88 }}>
        <Wave filmFrame={film} width={1728} height={210} bars={108} color={CRIMSON} gain={0.95} />
      </div>
    </Splash>
  );
};

const PYTORCH_MB = 826.9;
const OURS_MB = 0.503;
const SQUARE = 832;
const OURS_SQUARE = SQUARE * Math.sqrt(OURS_MB / PYTORCH_MB);
const PACKAGE_ROWS: [string, number][][] = [
  [["transformers", 55.8], ["babel", 33.5]],
  [["sympy", 26.8], ["numpy", 24.1], ["spacy", 20.3]],
  [["espeakng", 19.9], ["en_core", 15.3], ["misaki", 15.1]],
  [["everything else", 93.3]],
];
const TORCH_MB = 522.8;

export const SizeScene: React.FC = () => {
  const frame = useCurrentFrame();
  const [theirs, ours] = linesOf("size");
  const torchWidth = (SQUARE * TORCH_MB) / PYTORCH_MB;
  const restWidth = SQUARE - torchWidth;
  const restMb = PYTORCH_MB - TORCH_MB;
  const dim = 1 - 0.55 * ramp(frame, ours.from - 10, 24);
  let index = 0;
  const tile = (name: string, mb: number, width: number, height: number) => {
    const shown = pop(frame, 20 + index++ * 5, 16);
    const label = name === "torch" ? 72 : name === "everything else" ? 30 : Math.min(28, width / (name.length * 0.76));
    return (
      <div key={name} style={{ width, height, padding: 3, boxSizing: "border-box" }}>
        <div style={{ width: "100%", height: "100%", background: name === "torch" ? INK : "#2A0D14", transform: `scale(${shown})`, color: CREAM, display: "flex", flexDirection: "column", justifyContent: "center", alignItems: "center", overflow: "hidden", fontFamily: name === "torch" ? DISPLAY : MONO, fontWeight: name === "torch" ? 800 : 600, fontSize: label, letterSpacing: name === "torch" ? "-0.03em" : 0 }}>
          {name}
          {name === "torch" ? <Label color={BLUSH} size={32}>{mb.toFixed(0)} MB</Label> : null}
        </div>
      </div>
    );
  };
  const land = pop(frame, ours.from - 8, 10);
  return (
    <Splash background={BACKGROUND.size}>
      <div style={{ position: "absolute", left: 96, top: 124, width: SQUARE, height: SQUARE, display: "flex", opacity: dim, transform: `scale(${1 + 0.006 * pulse(frame)})` }}>
        {tile("torch", TORCH_MB, torchWidth, SQUARE)}
        <div style={{ width: restWidth }}>
          {PACKAGE_ROWS.map((row, i) => {
            const mb = row.reduce((sum, [, size]) => sum + size, 0);
            return (
              <div key={i} style={{ display: "flex", height: (SQUARE * mb) / restMb }}>
                {row.map(([name, size]) => tile(name, size, (restWidth * size) / mb, (SQUARE * mb) / restMb))}
              </div>
            );
          })}
        </div>
      </div>
      <div style={{ position: "absolute", left: 1010, top: 160, whiteSpace: "nowrap", opacity: dim }}>
        <Words text="PyTorch" from={theirs.from} size={76} color={BLUSH} weight={700} />
        <Words text={`${Math.round(ramp(frame, theirs.from + 20, 110) * 827)} MB`} from={theirs.from + 14} size={204} color={CREAM} leading={1} />
      </div>
      <div style={{ position: "absolute", left: 1010, top: 540, whiteSpace: "nowrap" }}>
        <Words text="kokoro.blood" from={ours.from - 6} size={76} color={BLUSH} weight={700} />
        <Words text="0.50 MB" from={ours.from + 2} size={204} color={CREAM} leading={1} />
      </div>
      <div style={{ position: "absolute", left: 1016, top: 866, display: "flex", alignItems: "center", gap: 26, opacity: ramp(frame, ours.from - 8, 4) }}>
        <div style={{ width: OURS_SQUARE, height: OURS_SQUARE, background: CREAM, transform: `translateY(${(1 - land) * -900}px)`, boxShadow: `0 0 0 ${10 * pulse(frame)}px rgba(250,241,223,.25)` }} />
        <Label color={CREAM} size={32} style={{ opacity: ramp(frame, ours.from + 14, 20) }}>the same scale. On Linux, 0.79 MB.</Label>
      </div>
      <Footnote>Install size, by area. The model weights are a separate download for both.</Footnote>
    </Splash>
  );
};

const COMMAND = "kokoro.blood --model weights.bin --voice af_heart --in chapter.txt --out chapter.wav --stream";
const ENTER = 2.25 * BEAT;
const FIRST_AUDIO: [string, number][] = [["kokoro.blood, Linux", 87], ["kokoro.blood, Mac", 104], ["ONNX, CPU", 1293], ["PyTorch, CPU", 3012]];
const AXIS_MS = 3300;
const FIRST_WORD_ON_THE_MAC = ENTER + (104 / 1000) * FPS;

export const FirstAudioScene: React.FC = () => {
  const frame = useCurrentFrame();
  const film = useFilmFrame("first");
  const typed = COMMAND.slice(0, Math.floor(interpolate(frame, [16, ENTER - 8], [0, COMMAND.length], { extrapolateLeft: "clamp", extrapolateRight: "clamp" })));
  const elapsedMs = Math.max(0, ((frame - ENTER) / FPS) * 1000);
  const slam = pop(frame, FIRST_WORD_ON_THE_MAC, 11);
  return (
    <Splash background={BACKGROUND.first}>
      <Header left="launch to first audio" right="true speed" color={CREAM} />
      <Label color={CREAM} size={29} style={{ position: "absolute", left: 96, top: 142 }}>
        <span style={{ color: HOT }}>$ </span>{typed}<span style={{ background: CREAM, opacity: frame % 30 < 16 && frame < ENTER ? 1 : 0 }}> </span>
      </Label>
      <div style={{ position: "absolute", left: 80, top: 218, display: "flex", alignItems: "center", gap: 64, opacity: frame >= FIRST_WORD_ON_THE_MAC ? 1 : 0 }}>
        <div style={{ fontFamily: DISPLAY, fontWeight: 800, fontSize: 380, letterSpacing: "-0.06em", lineHeight: 0.95, color: HOT, transform: `scale(${0.7 + 0.3 * slam})`, transformOrigin: "0 60%", whiteSpace: "nowrap" }}>0.1 s</div>
        <Wave filmFrame={film} width={620} height={300} bars={36} color={CREAM} gain={1} />
      </div>
      <div style={{ position: "absolute", left: 96, right: 96, top: 634, display: "flex", flexDirection: "column", gap: 14 }}>
        {FIRST_AUDIO.map(([name, ms], i) => {
          const waiting = elapsedMs < ms;
          const color = i < 2 ? HOT : CREAM;
          return (
            <div key={name} style={{ display: "flex", alignItems: "center", height: 66, opacity: ramp(frame, 20 + i * 5, 20) }}>
              <Label color={color} size={34} style={{ width: 430 }}>{name}</Label>
              <div style={{ width: Math.max(4, (Math.min(elapsedMs, ms) / AXIS_MS) * 1080), height: 50, background: color, opacity: waiting ? 0.55 : 1, borderRadius: 6 }} />
              <Label color={color} size={38} style={{ marginLeft: 22, opacity: elapsedMs > 0 ? 1 : 0 }}>{Math.round(Math.min(elapsedMs, ms)).toLocaleString("en-US")} ms</Label>
            </div>
          );
        })}
      </div>
      <Footnote>Medians. Linux on a Radeon 890M, the rest on an Apple M6. The first launch ever takes up to 0.3 s.</Footnote>
    </Splash>
  );
};

const RACERS: [string, number][] = [["kokoro.blood, Mac", RACE.macSeconds], ["kokoro.blood, Linux", RACE.linuxSeconds], ["PyTorch, GPU", 12.11], ["PyTorch, CPU", 24.11], ["ONNX, CPU", 36.22]];

export const RaceScene: React.FC = () => {
  const frame = useCurrentFrame();
  const [title, , done, linux, linuxDone, others] = linesOf("race");
  const go = RACE.startBeat * BEAT;
  const forward = 18 * BEAT;
  const crossedAt = (seconds: number) => go + seconds * FPS;
  const raced = Math.max(0, (Math.min(frame, forward) - go) / FPS);
  const skipped = ramp(frame, forward, 60, ease);
  const clock = raced + skipped * (38 - raced);
  const axis = interpolate(skipped, [0, 1], [7.4, 45]);
  const finished = frame >= crossedAt(RACE.macSeconds);
  const verdict = 19.75 * BEAT;
  return (
    <Splash background={BACKGROUND.race}>
      <Header left="launch to last word" right={frame < forward ? "real time" : "fast-forward"} color={INK} />
      <div style={{ position: "absolute", left: 92, top: 122, right: 92, height: 150, display: "flex", justifyContent: "space-between", alignItems: "center", whiteSpace: "nowrap" }}>
        {frame < done.from - 4 ? <Words text={title.show} from={title.from} frames={title.frames * 0.85} size={86} color={INK} /> : frame < linux.from - 4 ? <Words text={done.show} from={done.from - 4} size={150} color={CRIMSON} /> : frame < linuxDone.from - 4 ? <Words text={linux.show} from={linux.from} frames={linux.frames * 0.8} size={96} color={INK} accent={{ "Linux.": CRIMSON }} /> : frame < others.from - 4 ? <Words text={linuxDone.show} from={linuxDone.from - 4} size={150} color={CRIMSON} /> : frame < verdict ? <Words text={others.show} from={others.from} frames={others.frames * 0.8} size={96} color={INK} /> : <Words text={`280 seconds of speech in ${RACE.macSeconds}.`} from={verdict} frames={36} size={112} color={INK} accent={{ [`${RACE.macSeconds}.`]: CRIMSON }} />}
        <div style={{ fontFamily: MONO, fontWeight: 700, fontSize: 84, color: finished && frame < forward ? CRIMSON : INK, opacity: ramp(frame, go - 10, 10) * (1 - ramp(frame, verdict - 8, 8)) }}>{clock.toFixed(1)} s</div>
      </div>
      <div style={{ position: "absolute", left: 96, top: 316, display: "flex", flexDirection: "column", gap: 20 }}>
        {RACERS.map(([name, seconds], i) => {
          const at = Math.min(clock, seconds);
          const crossed = clock >= seconds;
          const isOurs = i < 2;
          const color = isOurs ? CRIMSON : INK;
          const splash = crossedAt(seconds);
          return (
            <div key={name} style={{ display: "flex", alignItems: "center", height: 112, transform: `translateX(${(1 - pop(frame, 24 + i * 6, 16)) * -700}px)` }}>
              <Label color={color} size={36} style={{ width: 440 }}>{name}</Label>
              <div style={{ width: Math.max(8, (at / axis) * 1270), height: 88, borderRadius: 8, background: color, opacity: crossed || isOurs ? 1 : 0.82, boxShadow: isOurs && crossed ? `0 0 0 ${interpolate(frame, [splash, splash + 28], [22, 0], { extrapolateLeft: "clamp", extrapolateRight: "clamp" })}px rgba(190,17,48,.25)` : undefined }} />
              <Label color={color} size={42} style={{ marginLeft: 22, opacity: crossed ? 1 : 0 }}>{seconds.toFixed(seconds < 10 ? 2 : 1)} s</Label>
            </div>
          );
        })}
      </div>
      <Footnote color={INK}>Same chapter. Medians. Linux on a Radeon 890M, the rest on an Apple M6. Baselines use FP32 weights.</Footnote>
    </Splash>
  );
};

const Card: React.FC<{ title: string; from: number; children: React.ReactNode; style: React.CSSProperties }> = ({ title, from, children, style }) => {
  const shown = pop(useCurrentFrame(), from, 17);
  return (
    <div style={{ position: "absolute", background: "#1B0D11", border: "2px solid #4A1C27", borderRadius: 20, padding: "26px 36px 32px", transform: `translateY(${(1 - shown) * 260}px)`, opacity: Math.min(1, shown * 1.5), ...style }}>
      <Label color={BLUSH} size={26} style={{ marginBottom: 18, opacity: 0.8 }}>{title}</Label>
      {children}
    </div>
  );
};

export const NetworkScene: React.FC = () => {
  const frame = useCurrentFrame();
  const [line] = linesOf("network");
  const [promise, proof] = line.show.split(/(?<=\.) /);
  const compiler = line.from + line.frames * 0.62;
  const refused = compiler + 26;
  const glow = ramp(frame, 74, 20);
  return (
    <Splash background={BACKGROUND.network}>
      <Header left="no network" right="offline by construction" color={CREAM} />
      <div style={{ position: "absolute", left: 92, top: 148 }}>
        <Words text={promise} from={line.from} frames={line.frames * 0.45} size={124} color={CREAM} />
        <Words text={proof} from={compiler} frames={line.frames * 0.3} size={124} color={HOT} />
      </div>
      <Card title="app/package.blood" from={30} style={{ left: 96, top: 484, width: 800, height: 400, boxSizing: "border-box" }}>
        <Label color={CREAM} size={36} style={{ lineHeight: 1.62 }}>
          {"Package {\n    name: \"kokoro\"\n    "}
          <span style={{ background: `rgba(255,59,82,${0.32 * glow})`, borderRadius: 8, padding: "4px 10px", margin: "0 -10px" }}>caps: [.Fs, .Stdio, .Env]</span>
          {"\n}"}
        </Label>
      </Card>
      <Card title="a package that tries anyway" from={compiler - 20} style={{ left: 936, top: 484, width: 888, height: 400, boxSizing: "border-box" }}>
        <Label color={CREAM} size={32} style={{ lineHeight: 1.62 }}>
          {"pub fn main() needs { std.sys.Net } {"}
        </Label>
        <div style={{ opacity: ramp(frame, refused, 8) }}>
          <Label color={HOT} size={32} style={{ lineHeight: 1.5, marginTop: 16 }}>
            {"[check] rejected service_wiring: cannot\nprovide `std.sys.Net`: package does not\ndeclare capability `.Net`"}
          </Label>
        </div>
      </Card>
      <Footnote>The finished binary is checked too: no socket, DNS, TLS or URL symbols. The server is a separate program.</Footnote>
    </Splash>
  );
};

const VOICES = ["alloy", "aoede", "bella", "heart", "jessica", "kore", "nicole", "nova", "river", "sarah", "sky", "adam", "echo", "eric", "fenrir", "liam", "michael", "onyx", "puck", "santa"];
const SPEAKERS = ["michael", "bella", "fenrir", "nicole"];

export const VoicesScene: React.FC = () => {
  const frame = useCurrentFrame();
  const film = useFilmFrame("voices");
  const lines = linesOf("voices");
  const current = lines.reduce((latest, line, i) => (frame >= line.from - 6 ? i : latest), 0);
  const loud = loudnessAt(film);
  return (
    <Splash background={BACKGROUND.voices}>
      <Header left="--voice" right="American English" color={CREAM} />
      <div style={{ position: "absolute", left: 92, top: 138, height: 200 }}>
        <Words key={current} text={lines[current].show} from={lines[current].from - 4} frames={lines[current].frames * 0.7} size={196} color={CREAM} />
      </div>
      <div style={{ position: "absolute", left: 96, top: 404, width: 1728, display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 20 }}>
        {VOICES.map((name, i) => {
          const speaking = SPEAKERS[current] === name && frame < lines[current].from + lines[current].frames + 10 && frame >= lines[current].from - 6;
          const shown = pop(frame, 14 + ((i % 5) + Math.floor(i / 5)) * 4, 13);
          return (
            <div key={name} style={{ height: 128, borderRadius: 18, background: speaking ? CREAM : "rgba(13,7,9,.24)", color: speaking ? CRIMSON : CREAM, display: "flex", alignItems: "center", justifyContent: "space-between", padding: "0 28px", transform: `scale(${shown * (speaking ? 1.05 + 0.05 * loud : 1)})`, fontFamily: DISPLAY, fontWeight: 700, fontSize: 46, letterSpacing: "-0.02em" }}>
              {name}
              {speaking ? <Wave filmFrame={film} width={110} height={72} bars={9} color={CRIMSON} gain={1.1} framesPerBar={2.2} /> : null}
            </div>
          );
        })}
      </div>
    </Splash>
  );
};

export const EndScene: React.FC = () => {
  const frame = useCurrentFrame();
  const film = useFilmFrame("end");
  const [heart, blood] = linesOf("end");
  const card = 8.25 * BEAT;
  const settle = ramp(frame, card, 50);
  const tear = ramp(frame, blood.from - 24, 70);
  const glyph = ramp(frame, heart.from - 6, 20) * (1 - ramp(frame, blood.from - 26, 16));
  const beat = heartbeat(frame);
  const total = framesOf("end");
  return (
    <Splash background={BACKGROUND.end}>
      <Blood time={frame / FPS + 20} voice={loudnessAt(film)} tear={tear} pulse={beat} zoom={interpolate(settle, [0, 1], [interpolate(tear, [0, 1], [0.6, 0.47]), 0.25])} glow={1} shift={[0, interpolate(settle, [0, 1], [interpolate(tear, [0, 1], [0.22, 0.08]), 0.46])]} />
      <div style={{ position: "absolute", width: "100%", top: 58, textAlign: "center", fontFamily: MINCHO, fontWeight: 800, fontSize: 480, lineHeight: 1.48, color: CREAM, opacity: glyph, transform: `scale(${1 + 0.04 * beat})` }}>心</div>
      <div style={{ position: "absolute", bottom: 104, width: "100%", opacity: 1 - ramp(frame, card - 6, 14) }}>
        {frame < blood.from - 6 ? <Words text={heart.show} from={heart.from} frames={heart.frames * 0.8} size={120} color={CREAM} align="center" /> : <Words text={blood.show} from={blood.from} frames={blood.frames * 0.8} size={120} color={CREAM} accent={{ "blood.": HOT }} align="center" />}
      </div>
      <div style={{ position: "absolute", top: 520, width: "100%", display: "flex", flexDirection: "column", alignItems: "center" }}>
        <div style={{ fontFamily: DISPLAY, fontWeight: 800, fontSize: 230, letterSpacing: "-0.055em", lineHeight: 1, display: "flex" }}>
          {[..."kokoro.blood"].map((letter, i) => (
            <span key={i} style={{ color: i < 6 ? CREAM : HOT, display: "inline-block", transform: `translateY(${(1 - pop(frame, card + 8 + i * 2, 14)) * 120}px)`, opacity: ramp(frame, card + 8 + i * 2, 8) }}>{letter}</span>
          ))}
        </div>
        <Label color={CREAM} size={44} style={{ marginTop: 44, opacity: ramp(frame, card + 44, 24) }}>github.com/lautalom/kokoro.blood</Label>
        <Label color={BLUSH} size={30} style={{ marginTop: 40, opacity: 0.85 * ramp(frame, card + 72, 24) }}>Mac and Linux. Every word in this video was spoken by it.</Label>
      </div>
      <AbsoluteFill style={{ background: INK, opacity: ramp(frame, total - 30, 28) }} />
    </Splash>
  );
};
