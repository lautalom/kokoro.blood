import "@fontsource-variable/bricolage-grotesque";
import "@fontsource-variable/jetbrains-mono";
import "@fontsource/shippori-mincho-b1/japanese-800.css";
import { continueRender, delayRender } from "remotion";

export const INK = "#0D0709";
export const CRIMSON = "#BE1130";
export const HOT = "#FF3B52";
export const CREAM = "#FAF1DF";
export const BLUSH = "#FFB9B4";

export const DISPLAY = "'Bricolage Grotesque Variable'";
export const MONO = "'JetBrains Mono Variable'";
export const MINCHO = "'Shippori Mincho B1'";

const fonts = delayRender("loading fonts");
Promise.all([
  document.fonts.load(`800 100px ${DISPLAY}`, "kokoro.blood"),
  document.fonts.load(`600 40px ${MONO}`, "$ kokoro.blood"),
  document.fonts.load(`800 400px ${MINCHO}`, "心"),
]).then((loaded) => {
  if (loaded.some((faces) => faces.length === 0)) throw new Error("a font did not load");
  continueRender(fonts);
});
