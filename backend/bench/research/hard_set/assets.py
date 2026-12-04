"""The hard set: real, freely licensed game assets and scans used as ground truth.

Sources are pinned to a commit (GitHub) or are immutable ids (Poly Haven). `fetch_assets.py` checks the
license text of every pack before downloading from it.

cat   what the asset stresses
rig   skeleton type a human would pick (None = no obvious answer or not a character)
drop  regex of object names to leave out (KayKit ships every weapon variant on top of each other)
"""

JAR = ("series-ai/jam-ready-assets", "b50113cda2521c27054ed9d174c0211f88b16409")
KK_ADV = ("KayKit-Game-Assets/KayKit-Character-Pack-Adventures-1.0", "672074b73ba276876a19e8816ecdc5241817ab47")
KK_SKL = ("KayKit-Game-Assets/KayKit-Character-Pack-Skeletons-1.0", "15b62b9bad122f72926c10fb14d622c73819fa54")
KK_FUR = ("KayKit-Game-Assets/KayKit-Furniture-Bits-1.0", "96d5930a8dbdb363409bbc2d3341718b00e17c9c")
KK_HAL = ("KayKit-Game-Assets/KayKit-Halloween-Bits-1.0", "6dc69bf6b2fa766a985754f35ec6a0324090e6c6")
KHR = ("KhronosGroup/glTF-Sample-Assets", "e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea")

PACKS = {  # pack id -> (repo, license file)
    "animals": (JAR, "quaternius-animated-animals/3D/characters/License.txt"),
    "monsters": (JAR, "quaternius-ultimate-monsters/3D/monster/License.txt"),
    "cubepets": (JAR, "kenney-cube-pets/3D/characters/License.txt"),
    "kk_adv": (KK_ADV, "LICENSE.txt"),
    "kk_skl": (KK_SKL, "LICENSE.txt"),
    "kk_fur": (KK_FUR, "LICENSE.txt"),
    "kk_hal": (KK_HAL, "LICENSE.txt"),
}

_ANIMALS = "quaternius-animated-animals/3D/characters/"
_MONSTERS = "quaternius-ultimate-monsters/3D/monster/"
_PETS = "kenney-cube-pets/3D/characters/Models/GLB format/"
_ADV = "addons/kaykit_character_pack_adventures/Characters/gltf/"
_SKL = "addons/kaykit_character_pack_skeletons/Characters/gltf/"
_FUR = "addons/kaykit_furniture_bits/Assets/gltf/"
_HAL = "addons/kaykit_halloween_bits/Assets/gltf/"
_HANDHELD = r"(?i)sword|axe|shield|crossbow|bow|knife|dagger|staff|wand|spellbook|mug|throwable|quiver|arrow|blade"


def _a(id_, pack, path, cat, rig=None, drop=None):
    return {"id": id_, "pack": pack, "path": path, "cat": cat, "rig": rig, "drop": drop}


def _ph(id_, cat, rig=None):
    return {"id": f"ph_{id_}", "pack": "polyhaven", "path": id_, "cat": cat, "rig": rig, "drop": None}


def _khr(name, cat):
    return {"id": f"khr_{name.lower()}", "pack": "khronos", "path": f"Models/{name}/glTF-Binary/{name}.glb",
            "cat": cat, "rig": None, "drop": None}


ASSETS = [
    # rigged game animals (artist skeletons and animations to compare against)
    *[_a(f"animal_{n.lower()}", "animals", f"{_ANIMALS}{n}.gltf", "game_quadruped", "quadruped")
      for n in ("Fox", "Husky", "Cow", "Deer", "Stag", "Horse", "Wolf", "Alpaca")],
    # stylized monsters
    _a("monster_chicken", "monsters", _MONSTERS + "Blob/glTF/Chicken.gltf", "game_creature"),
    _a("monster_pigeon", "monsters", _MONSTERS + "Blob/glTF/Pigeon.gltf", "game_creature"),
    _a("monster_dino", "monsters", _MONSTERS + "Big/glTF/Dino.gltf", "game_creature", "humanoid"),
    _a("monster_frog", "monsters", _MONSTERS + "Big/glTF/Frog.gltf", "game_creature", "humanoid"),
    _a("monster_mushroom", "monsters", _MONSTERS + "Big/glTF/MushroomKing.gltf", "game_creature", "humanoid"),
    _a("monster_dragon", "monsters", _MONSTERS + "Flying/glTF/Dragon.gltf", "game_creature"),
    # blocky low-poly pets
    _a("pet_chick", "cubepets", _PETS + "animal-chick.glb", "game_blocky", "bird"),
    _a("pet_penguin", "cubepets", _PETS + "animal-penguin.glb", "game_blocky", "bird"),
    _a("pet_elephant", "cubepets", _PETS + "animal-elephant.glb", "game_blocky", "quadruped"),
    _a("pet_caterpillar", "cubepets", _PETS + "animal-caterpillar.glb", "game_blocky"),
    _a("pet_crab", "cubepets", _PETS + "animal-crab.glb", "game_blocky"),
    # humanoid game characters
    _a("hero_knight", "kk_adv", _ADV + "Knight.glb", "game_humanoid", "humanoid", _HANDHELD),
    _a("hero_mage", "kk_adv", _ADV + "Mage.glb", "game_humanoid", "humanoid", _HANDHELD),
    _a("hero_skeleton", "kk_skl", _SKL + "Skeleton_Minion.glb", "game_humanoid", "humanoid", _HANDHELD),
    # low-poly game props with thin parts
    _a("prop_chair", "kk_fur", _FUR + "chair_A.gltf", "game_prop"),
    _a("prop_lamp", "kk_fur", _FUR + "lamp_standing.gltf", "game_prop"),
    _a("prop_fence", "kk_hal", _HAL + "fence.gltf", "game_prop"),
    _a("prop_candles", "kk_hal", _HAL + "candle_triple.gltf", "game_prop"),
    # photoreal organics
    _ph("street_rat", "scan_organic", "quadruped"),
    _ph("carved_wooden_elephant", "scan_organic", "quadruped"),
    _ph("horse_statue_01", "scan_organic", "quadruped"),
    _ph("marble_bust_01", "scan_organic"),
    _ph("garden_gnome", "scan_organic", "humanoid"),
    _ph("rubber_duck_toy", "scan_organic"),
    # photoreal thin / holed structures
    _ph("potted_plant_04", "scan_thin"),
    _ph("wooden_ladder", "scan_thin"),
    _ph("painted_wooden_chair_01", "scan_thin"),
    _ph("desk_lamp_arm_01", "scan_thin"),
    # Khronos samples (model files CC0)
    _khr("Avocado", "scan_organic"),
    _khr("BarramundiFish", "scan_organic"),
    _khr("Lantern", "scan_thin"),
]

CHARACTER_CATS = ("game_quadruped", "game_creature", "game_blocky", "game_humanoid")
