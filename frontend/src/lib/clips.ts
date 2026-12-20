import type { MeshMetrics } from "./types";

export type ClipGroup = "move" | "gesture" | "action" | "test";
export type ClipInfo = { name: string; group: ClipGroup; loop: boolean; frames?: number };

export const CLIP_LABEL: Record<string, string> = {
  Idle: "Parado",
  Walk: "Andando",
  Run: "Correndo",
  Sidewinding: "Rastejo lateral",
  Concertina: "Sanfona (concertina)",
  Fly: "Voando",
  Jump: "Pulando",
  Crouch: "Agachando",
  Wave: "Acenando",
  Point: "Apontando",
  Cheer: "Comemorando",
  Nod: "Sim com a cabeça",
  HeadShake: "Não com a cabeça",
  LookAround: "Olhando em volta",
  Dance: "Dançando",
  Attack: "Soco",
  Kick: "Chute",
  Hit: "Levando golpe",
  Fall: "Caindo",
  Die: "Morrendo",
  StrafeLeft: "Lateral esq.",
  StrafeRight: "Lateral dir.",
  Carry: "Carregando",
  Swim: "Nadando",
  Block: "Defendendo",
  Interact: "Interagindo",
  Hover: "Flutuando",
  Sway: "Balançando",
  RangeOfMotion: "Teste de articulações",
};

export const GROUPS: { id: ClipGroup; label: string; hint?: string }[] = [
  { id: "move", label: "Movimento" },
  { id: "gesture", label: "Gestos e cabeça" },
  { id: "action", label: "Ação" },
  { id: "test", label: "Teste", hint: "Mexe cada articulação, uma por vez: bom para achar o que estica ou rasga" },
];

/** Older rigs only list the names; their group comes from here. */
const GROUP_OF: Record<string, ClipGroup> = {
  Idle: "move", Walk: "move", Run: "move", Sidewinding: "move", Concertina: "move", Fly: "move", Jump: "move", Crouch: "move",
  StrafeLeft: "move", StrafeRight: "move", Carry: "move", Swim: "move",
  Attack: "action", Kick: "action", Hit: "action", Fall: "action", Die: "action", Block: "action", Interact: "action", RangeOfMotion: "test",
};
const ONE_SHOT = new Set(["Fall", "Die", "Interact"]);

export function clipsOf(m: MeshMetrics | undefined): ClipInfo[] {
  if (m?.clips?.length) {
    return m.clips.map((c) => ({ ...c, group: (GROUPS.some((g) => g.id === c.group) ? c.group : "gesture") as ClipGroup }));
  }
  return (m?.animations ?? []).map((name) => ({ name, group: GROUP_OF[name] ?? "gesture", loop: !ONE_SHOT.has(name) }));
}

export const clipLabel = (name: string) => CLIP_LABEL[name] ?? name;

/** Rigs made before the bigger clip set had 6 clips: worth redoing to get the rest. */
export const isOldClipSet = (clips: ClipInfo[]) => clips.length > 0 && !clips.some((c) => c.name === "RangeOfMotion");
