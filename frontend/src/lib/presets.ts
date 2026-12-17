import type { Paint, TextureStyle } from "./types";

export const EXPORTS = [
  { fmt: "glb", label: "GLB", hint: "Blender, web, qualquer programa" },
  { fmt: "roblox", label: "Roblox Studio (.glb)", hint: "Em studs, até 20 mil triângulos, textura 1024" },
  { fmt: "godot", label: "Godot 4 (.glb)", hint: "Com colisão automática na importação" },
  { fmt: "fbx", label: "FBX", hint: "Unity, Unreal, Maya" },
  { fmt: "fbx_lod", label: "Unity (.fbx + LODs)", hint: "Ossos Unity Humanoid + LOD0..LOD2 + colisão" },
  { fmt: "unreal", label: "Unreal Engine (.fbx)", hint: "Ossos UE Mannequin (pelvis/spine_01/upperarm_l) + LODs + UCX_" },
  { fmt: "obj", label: "OBJ (.zip)", hint: "Programas 3D em geral" },
  { fmt: "gltf", label: "glTF (.zip)", hint: "Arquivos separados (editáveis)" },
  { fmt: "usdz", label: "USDZ", hint: "iPhone / iPad (AR)" },
  { fmt: "stl", label: "STL", hint: "Impressão 3D (sem cor)" },
  { fmt: "ply", label: "PLY", hint: "Nuvem de pontos / scans" },
] as const;

/** Where a project's models will be used. Picking one sets sensible defaults (all editable). */
export const TARGETS = [
  { id: "roblox", label: "Roblox", hint: "Até 10 mil triângulos, textura 1K, exporta em studs (R15)" },
  { id: "godot", label: "Godot", hint: "GLB com SkeletonProfileHumanoid e colisão automática" },
  { id: "unity", label: "Unity", hint: "FBX com ossos Humanoid, níveis de detalhe e colisão" },
  { id: "unreal", label: "Unreal Engine", hint: "FBX com ossos UE Mannequin, LODs e colisão UCX_" },
  { id: "print3d", label: "Impressão 3D", hint: "Só a forma, malha densa, sai em STL" },
  { id: "free", label: "Livre", hint: "GLB para Blender, web ou qualquer programa" },
] as const;

export const TARGET_LABEL: Record<string, string> = Object.fromEntries(TARGETS.map((t) => [t.id, t.label]));

/** What the model is. Characters and creatures get a skeleton by default. */
export const KINDS = [
  { id: "", label: "Automático", rig: null },
  { id: "character", label: "Personagem", rig: true },
  { id: "creature", label: "Criatura", rig: true },
  { id: "object", label: "Objeto", rig: false },
] as const;

/** The fields one visual choice decides together (mirrors backend/app/projects.py LOOKS). */
export interface LookFields {
  texture_size: 0 | 1024 | 2048;
  texture_style: TextureStyle;
  target_tris: number;
  flat: boolean;
  octree_resolution: number;
  paint: Paint;
  candidates?: number;
}

/** One choice for how the model looks: texture, retro style, weight, faceting and shape detail. */
export const LOOKS: readonly { id: string; label: string; hint: string; set: LookFields; needsImageAI?: boolean }[] = [
  { id: "realista", label: "Realista", hint: "Textura 2K, forma detalhada",
    set: { texture_size: 2048, texture_style: "", target_tris: 20000, flat: false, octree_resolution: 380, paint: "", candidates: 1 } },
  { id: "jogo", label: "Jogo", hint: "Textura 1K, 10 mil triângulos",
    set: { texture_size: 1024, texture_style: "", target_tris: 10000, flat: false, octree_resolution: 256, paint: "", candidates: 1 } },
  { id: "psx", label: "PSX", hint: "PS1: pixelado, poucas cores",
    set: { texture_size: 1024, texture_style: "psx", target_tris: 3000, flat: false, octree_resolution: 256, paint: "", candidates: 1 } },
  { id: "lowpoly", label: "Low poly", hint: "Faces planas, detalhe na textura",
    set: { texture_size: 1024, texture_style: "", target_tris: 3000, flat: true, octree_resolution: 256, paint: "", candidates: 1 } },
  { id: "geometrico", label: "Geométrico", hint: "Quinas retas, cada lado pintado nítido pela IA de imagem", needsImageAI: true,
    set: { texture_size: 1024, texture_style: "", target_tris: 2000, flat: true, octree_resolution: 256, paint: "faces", candidates: 3 } },
  { id: "pixel", label: "Pixel art", hint: "Pixels grandes, cores chapadas",
    set: { texture_size: 1024, texture_style: "pixel", target_tris: 3000, flat: false, octree_resolution: 256, paint: "", candidates: 1 } },
  { id: "forma", label: "Só a forma", hint: "Sem cor, malha densa",
    set: { texture_size: 0, texture_style: "", target_tris: 0, flat: false, octree_resolution: 380, paint: "", candidates: 1 } },
];

/** The look these fields match (the weight may differ); "" = a mix no look makes. */
type LookKey = Pick<LookFields, "texture_size" | "texture_style" | "flat"> & { paint?: Paint };

export const lookOf = (f: LookKey): string =>
  LOOKS.find((l) => l.set.texture_size === f.texture_size && l.set.texture_style === (f.texture_style ?? "") &&
    l.set.flat === f.flat && l.set.paint === (f.paint ?? ""))?.id ?? "";

export const lookLabel = (f: LookKey) =>
  LOOKS.find((l) => l.id === lookOf(f))?.label ?? "Personalizado";

export const ENGINES = [
  { value: "auto", label: "Auto" },
  { value: "hunyuan", label: "Padrão" },
  { value: "pixal3d", label: "Pixal3D" },
] as const;

export const ENGINE_HINT: Record<string, string> = {
  auto: "Pixal3D para personagem e criatura com textura; o resto no motor padrão.",
  hunyuan: "Mais rápido (2–3 min). Melhor em objeto chapado, embalagem, texto e rótulo.",
  pixal3d: "Melhor em rosto, cabelo, lados e costas. Leva 3–8 min e pinta a frente com a sua imagem.",
};

export const WEIGHTS = [
  { value: 3000, label: "3 mil" },
  { value: 10000, label: "10 mil" },
  { value: 20000, label: "20 mil" },
  { value: 50000, label: "50 mil" },
  { value: 0, label: "Sem limite" },
] as const;

export const fmtTris = (n: number) => (n === 0 ? "sem limite" : n >= 1000 ? `${Math.round(n / 1000)} mil tri` : `${n} tri`);
