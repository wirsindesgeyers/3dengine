import * as THREE from "three";

export type PbrChannel = "albedo" | "ao" | "roughness" | "metallic";

/** Extract a single glTF ORM channel (R=AO, G=Roughness, B=Metallic) into a greyscale CanvasTexture.
 *  Using MeshBasicMaterial + CanvasTexture works seamlessly on static AND SkinnedMesh rigs without custom GLSL. */
function channelTexture(src: THREE.Texture, chIndex: 0 | 1 | 2): THREE.CanvasTexture | null {
  const img = src.image as HTMLImageElement | ImageBitmap | HTMLCanvasElement | undefined;
  if (!img) return null;
  const w = Math.min("width" in img ? img.width : 0, 1024);
  const h = Math.min("height" in img ? img.height : 0, 1024);
  if (!w || !h) return null;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.drawImage(img as CanvasImageSource, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h);
  const px = data.data;
  for (let i = 0; i < px.length; i += 4) {
    const v = px[i + chIndex];
    px[i] = px[i + 1] = px[i + 2] = v;
    px[i + 3] = 255;
  }
  ctx.putImageData(data, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.flipY = src.flipY;
  tex.wrapS = src.wrapS;
  tex.wrapT = src.wrapT;
  tex.offset.copy(src.offset);
  tex.repeat.copy(src.repeat);
  tex.rotation = src.rotation;
  tex.center.copy(src.center);
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export function buildPbrInspectorMaterial(
  original: THREE.Material,
  channel: PbrChannel,
): { material: THREE.Material; extraTextures: THREE.Texture[] } {
  const std = original as THREE.MeshStandardMaterial;
  const extraTextures: THREE.Texture[] = [];

  if (channel === "albedo") {
    return {
      material: new THREE.MeshBasicMaterial({
        map: std.map ?? null,
        color: std.map ? 0xffffff : std.color?.clone() ?? new THREE.Color("#b8bcc6"),
        vertexColors: std.vertexColors,
        side: std.side,
        toneMapped: false,
      }),
      extraTextures,
    };
  }

  const map =
    channel === "ao"
      ? std.aoMap ?? std.roughnessMap ?? std.metalnessMap ?? null
      : channel === "roughness"
        ? std.roughnessMap ?? null
        : std.metalnessMap ?? null;
  const chIndex: 0 | 1 | 2 = channel === "ao" ? 0 : channel === "roughness" ? 1 : 2;
  const scalar =
    channel === "ao"
      ? std.aoMapIntensity ?? 1
      : channel === "roughness"
        ? std.roughness ?? 1
        : std.metalness ?? 0;

  if (map) {
    const tex = channelTexture(map, chIndex);
    if (tex) {
      extraTextures.push(tex);
      return {
        material: new THREE.MeshBasicMaterial({
          map: tex,
          color: 0xffffff,
          side: std.side,
          toneMapped: false,
        }),
        extraTextures,
      };
    }
  }

  const g = Math.max(0, Math.min(255, Math.round(scalar * 255)));
  return {
    material: new THREE.MeshBasicMaterial({
      color: new THREE.Color(g / 255, g / 255, g / 255),
      side: std.side,
      toneMapped: false,
    }),
    extraTextures,
  };
}
