import React from "react";
import { AbsoluteFill, Audio, Composition, Sequence, staticFile } from "remotion";
import { FallingDrops } from "./parts";
import { BACKGROUND, EndScene, FirstAudioScene, NetworkScene, RaceScene, SizeScene, TitleScene, VoiceScene, VoicesScene } from "./scenes";
import { FPS, SCENES, SceneId, TOTAL_FRAMES } from "./timeline";

const COMPONENTS: Record<SceneId, React.FC> = { voice: VoiceScene, title: TitleScene, size: SizeScene, first: FirstAudioScene, race: RaceScene, network: NetworkScene, voices: VoicesScene, end: EndScene };
const OVERLAP_WHILE_THE_NEXT_SCENE_SPREADS = 30;

const Launch: React.FC = () => (
  <AbsoluteFill>
    {SCENES.map(({ id, from, frames }) => {
      const Scene = COMPONENTS[id];
      return (
        <Sequence key={id} from={from} durationInFrames={frames + OVERLAP_WHILE_THE_NEXT_SCENE_SPREADS} name={id}>
          <Scene />
        </Sequence>
      );
    })}
    <FallingDrops colors={BACKGROUND} />
    <Audio src={staticFile("generated/mix.wav")} />
  </AbsoluteFill>
);

export const Root: React.FC = () => <Composition id="Launch" component={Launch} width={1920} height={1080} fps={FPS} durationInFrames={TOTAL_FRAMES} />;
