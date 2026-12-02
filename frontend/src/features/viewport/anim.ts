import { create } from "zustand";

/** Playback controls of the clip in the viewer (low-frequency state, drives React). */
type AnimState = {
  playing: boolean;
  speed: number;
  loop: boolean;
  setPlaying: (v: boolean) => void;
  setSpeed: (v: number) => void;
  setLoop: (v: boolean) => void;
};

export const useAnim = create<AnimState>((set) => ({
  playing: true,
  speed: 1,
  loop: true,
  setPlaying: (v) => set({ playing: v }),
  setSpeed: (v) => set({ speed: v }),
  setLoop: (v) => set({ loop: v }),
}));

/** The live playhead. The canvas writes it every frame and the timeline reads it every frame,
 *  so it stays out of React. `seek` is set by the model that owns the animation mixer. */
export const playhead: { time: number; duration: number; seek: ((t: number) => void) | null } = {
  time: 0,
  duration: 0,
  seek: null,
};

export const FPS = 30; // the rig worker keys its clips at 30 fps
