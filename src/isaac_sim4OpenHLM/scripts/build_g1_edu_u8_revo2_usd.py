#!/usr/bin/env python3
"""Convert G1 EDU U8 (silver-gray) + BrainCo Revo2 tactile hand MJCF to a layered USD asset
for Isaac Sim 6.0.1 / Isaac Lab 6.1.17, and verify/enhance:
  1. 10 underactuated distal finger joints (PhysxMimicJointAPI)
  2. 3 calibrated cameras (head_camera, inward left/right_wrist_camera)
  3. 10 fingertip tactile links (*_touch_link) with PhysxContactReportAPI
  4. Silver-gray metallic PBR material polish
"""

import math
import os
import shutil
from pathlib import Path

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import omni.kit.app
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig

MJCF_PATH = (
    "/home/daji/users/xuyan/my_project/G1/GR00T-WholeBodyControl/"
    "gear_sonic/data/robot_model/model_data/g1/g1_29dof_rev_1_0_revo2.xml"
)
USD_ROOT_DIR = "/home/daji/users/xuyan/my_project/G1/OpenHLM/src/isaac_sim4OpenHLM/assets"

# Exact mimic joint ratios from g1_29dof_rev_1_0_revo2.xml <equality>
MIMIC_JOINTS = {
    "left_thumb_distal_joint": ("left_thumb_proximal_joint", 1.0945),
    "left_index_distal_joint": ("left_index_proximal_joint", 1.131),
    "left_middle_distal_joint": ("left_middle_proximal_joint", 1.267),
    "left_ring_distal_joint": ("left_ring_proximal_joint", 1.252),
    "left_pinky_distal_joint": ("left_pinky_proximal_joint", 1.271),
    "right_thumb_distal_joint": ("right_thumb_proximal_joint", 1.0945),
    "right_index_distal_joint": ("right_index_proximal_joint", 1.131),
    "right_middle_distal_joint": ("right_middle_proximal_joint", 1.267),
    "right_ring_distal_joint": ("right_ring_proximal_joint", 1.252),
    "right_pinky_distal_joint": ("right_pinky_proximal_joint", 1.271),
}

# Exact MuJoCo MjModel camera extrinsics & fovy (OpenGL convention: +X right, +Y up, -Z forward)
# Identical frame convention to UsdGeom.Camera!
CAMERA_SPECS = {
    "head_camera": {
        # Orbbec Gemini 335 on 35-deg 3D-printed head mount (16:9 RGB: 86x55 deg, upright: label down)
        "parent_link": "torso_link",
        "pos": (0.101633, 0.0, 0.402900),
        "quat_wxyz": (0.62721138, 0.32650558, -0.32650558, -0.62721138),
        "fovy_deg": 55.0,
        "v_aperture_mm": 24.0,
        "h_aperture_mm": 42.666667,  # 16:9 sensor -> HFOV ~85.6 deg (official Gemini 335: 86 +/- 3 deg)
        "clip": (0.02, 100.0),
    },
    "left_wrist_camera": {
        "parent_link": "left_wrist_yaw_link",
        "pos": (0.022, -0.044, 0.0),
        "quat_wxyz": (0.7064337686664897, -0.030843645823095095, -0.7064337686664898, -0.030843645823095095),
        "fovy_deg": 72.0,
        "clip": (0.008, 50.0),
    },
    "right_wrist_camera": {
        "parent_link": "right_wrist_yaw_link",
        "pos": (0.022, 0.044, 0.0),
        "quat_wxyz": (-0.030843645823095095, -0.7064337686664898, -0.030843645823095095, 0.7064337686664897),
        "fovy_deg": 72.0,
        "clip": (0.008, 50.0),
    },
}

TOUCH_LINKS = [
    "left_thumb_touch_link",
    "left_index_touch_link",
    "left_middle_touch_link",
    "left_ring_touch_link",
    "left_pinky_touch_link",
    "right_thumb_touch_link",
    "right_index_touch_link",
    "right_middle_touch_link",
    "right_ring_touch_link",
    "right_pinky_touch_link",
]


def main():
    ext_mgr = omni.kit.app.get_app().get_extension_manager()
    ext_mgr.set_extension_enabled_immediate("isaacsim.asset.importer.mjcf", True)

    out_model_dir = Path(USD_ROOT_DIR) / "g1_29dof_rev_1_0_revo2"
    if out_model_dir.exists():
        shutil.rmtree(out_model_dir)

    print(f"=== Step 1: Converting MJCF -> USD ===\n  MJCF: {MJCF_PATH}\n  OUT:  {USD_ROOT_DIR}")
    cfg = MJCFImporterConfig(
        mjcf_path=MJCF_PATH,
        usd_path=USD_ROOT_DIR,
        import_scene=False,
        merge_mesh=False,
        collision_from_visuals=False,
        collision_type="Convex Hull",
        allow_self_collision=False,
        robot_type="Humanoid",
        fix_base=False,
        run_asset_transformer=True,
        run_multi_physics_conversion=True,
        debug_mode=False,
    )
    usd_path = MJCFImporter(cfg).import_mjcf()
    print(f"Generated USD entry: {usd_path}")

    # Inspect the generated stage thoroughly
    stage = Usd.Stage.Open(usd_path)
    default_prim = stage.GetDefaultPrim()
    print(f"Default prim: {default_prim.GetPath()} (type={default_prim.GetTypeName()})")

    joints_by_name = {}
    links_by_name = {}
    cameras_found = []
    articulation_roots = []
    existing_mimics = []
    materials_found = []

    for prim in stage.Traverse():
        name = prim.GetName()
        if prim.IsA(UsdPhysics.Joint):
            joints_by_name[name] = prim
            for schema in prim.GetAppliedSchemas():
                if "Mimic" in schema:
                    existing_mimics.append((str(prim.GetPath()), schema))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            links_by_name[name] = prim
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation_roots.append(str(prim.GetPath()))
        if prim.IsA(UsdGeom.Camera):
            cameras_found.append(str(prim.GetPath()))
        if prim.IsA(UsdShade.Material):
            materials_found.append(str(prim.GetPath()))

    print(f"ArticulationRootAPI prims: {articulation_roots}")
    print(f"RigidBody links ({len(links_by_name)}): sample={list(links_by_name.keys())[:10]}")
    print(f"Joints ({len(joints_by_name)}): sample={list(joints_by_name.keys())[:10]}")
    print(f"Existing MimicJointAPI prims ({len(existing_mimics)}): {existing_mimics[:5]}")
    print(f"Existing Camera prims ({len(cameras_found)}): {cameras_found}")
    print(f"Materials ({len(materials_found)}): {materials_found}")

    # Check touch links presence
    missing_touch = [t for t in TOUCH_LINKS if t not in links_by_name]
    print(f"Touch links found: {len(TOUCH_LINKS) - len(missing_touch)}/{len(TOUCH_LINKS)}, missing={missing_touch}")
    for t in TOUCH_LINKS:
        if t in links_by_name:
            p = links_by_name[t]
            col_children = [c.GetPath() for c in Usd.PrimRange(p) if c.HasAPI(UsdPhysics.CollisionAPI)]
            print(f"  Touch link {p.GetPath()}: colliders={len(col_children)}, hasContactReport={p.HasAPI(PhysxSchema.PhysxContactReportAPI)}")

    # Print PhysxMimicJointAPI doc/tokens to verify exact schema in Isaac Sim 6.0.1
    print("=== Inspecting PhysxMimicJointAPI attributes ===")
    for attr_name in dir(PhysxSchema.PhysxMimicJointAPI):
        if "Attr" in attr_name or "Rel" in attr_name or "Apply" in attr_name:
            print(" ", attr_name)

    # Check sublayers of usd_path
    root_layer = stage.GetRootLayer()
    print("Root sublayers:", list(root_layer.subLayerPaths))

    # Inspect camera prims if imported
    for cpath in cameras_found:
        cp = stage.GetPrimAtPath(cpath)
        cam = UsdGeom.Camera(cp)
        print(f"  Imported cam {cpath}: focal={cam.GetFocalLengthAttr().Get()}, vAp={cam.GetVerticalApertureAttr().Get()}, hAp={cam.GetHorizontalApertureAttr().Get()}, clip={cam.GetClippingRangeAttr().Get()}")
        xf = UsdGeom.Xformable(cp)
        for op in xf.GetOrderedXformOps():
            print(f"    op {op.GetOpName()} = {op.Get()}")

    # Create a clean overlay USDA file: g1_29dof_rev_1_0_revo2_edu_u8.usda
    # Sublayers our enhancements cleanly on top of the imported layered USD!
    overlay_path = str(out_model_dir / "g1_edu_u8_revo2.usda")
    overlay_stage = Usd.Stage.CreateNew(overlay_path)
    UsdGeom.SetStageUpAxis(overlay_stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(overlay_stage, 1.0)
    overlay_stage.GetRootLayer().subLayerPaths.append("./g1_29dof_rev_1_0_revo2.usda")
    overlay_stage.SetDefaultPrim(overlay_stage.GetPrimAtPath(default_prim.GetPath()))

        # 0. Zero pelvis local translate so ArticulationCfg.init_state.pos=(0,0,0.793) does not double-offset Z
    pelvis_prim = overlay_stage.GetPrimAtPath(links_by_name["pelvis"].GetPath())
    if pelvis_prim.IsValid() and pelvis_prim.HasAttribute("xformOp:translate"):
        pelvis_prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0.0, 0.0, 0.0))
        print("  Zeroed pelvis local xformOp:translate -> (0, 0, 0) for exact Isaac Lab init_state.pos spawning")

    # 1. Apply/verify PhysxMimicJointAPI on all 10 distal mimic joints
    print("=== Step 2: Patching PhysxMimicJointAPI on 10 distal finger joints ===")
    axis_token_map = {"X": UsdPhysics.Tokens.rotX, "Y": UsdPhysics.Tokens.rotY, "Z": UsdPhysics.Tokens.rotZ}
    for distal_name, (prox_name, ratio) in MIMIC_JOINTS.items():
        if distal_name not in joints_by_name or prox_name not in joints_by_name:
            raise RuntimeError(f"Missing mimic pair: {distal_name} -> {prox_name}")
        distal_path = joints_by_name[distal_name].GetPath()
        prox_path = joints_by_name[prox_name].GetPath()
        distal_prim = overlay_stage.GetPrimAtPath(distal_path)
        rev = UsdPhysics.RevoluteJoint(distal_prim)
        axis_str = rev.GetAxisAttr().Get() or "Y"
        axis_tok = axis_token_map[axis_str]

        # Check if already applied in sublayer
        has_mimic = any("Mimic" in s for s in distal_prim.GetAppliedSchemas())
        mimic_api = PhysxSchema.PhysxMimicJointAPI.Apply(distal_prim, axis_tok)
        mimic_api.CreateReferenceJointRel().SetTargets([prox_path])
        # PhysX MimicJoint constraint: q_joint + gearing * q_ref + offset = 0
        # => q_joint = -gearing * q_ref  => gearing = -ratio
        mimic_api.CreateGearingAttr().Set(-float(ratio))
        mimic_api.CreateOffsetAttr().Set(0.0)
        mimic_api.CreateNaturalFrequencyAttr().Set(0.0)
        mimic_api.CreateDampingRatioAttr().Set(0.0)
        # Ensure distal mimic joint has no conflicting strong drive overriding mimic constraint
        drive = UsdPhysics.DriveAPI.Get(distal_prim, "angular")
        if drive:
            drive.CreateStiffnessAttr().Set(0.0)
            drive.CreateDampingAttr().Set(0.05)
        print(f"  Mimic {distal_name} (axis={axis_str}, existed={has_mimic}) -> {prox_name} * +{ratio} (gearing={-ratio})")

    # 2. Configure exact 3 calibrated cameras matching MuJoCo MjModel
    print("=== Step 3: Configuring 3 calibrated cameras (head + inward wrists) ===")
    default_v_ap = 24.0
    default_h_ap = 32.0  # 4:3 aspect ratio for wrist cameras
    for cname, spec in CAMERA_SPECS.items():
        parent_name = spec["parent_link"]
        if parent_name not in links_by_name:
            raise RuntimeError(f"Camera parent link missing: {parent_name}")
        parent_path = links_by_name[parent_name].GetPath()
        cam_path = parent_path.AppendChild(cname)
        cam_prim = overlay_stage.DefinePrim(cam_path, "Camera")
        cam = UsdGeom.Camera(cam_prim)
        v_aperture_mm = float(spec.get("v_aperture_mm", default_v_ap))
        h_aperture_mm = float(spec.get("h_aperture_mm", default_h_ap))
        fovy_rad = math.radians(spec["fovy_deg"])
        focal_mm = v_aperture_mm / (2.0 * math.tan(fovy_rad / 2.0))
        cam.CreateProjectionAttr().Set(UsdGeom.Tokens.perspective)
        cam.CreateVerticalApertureAttr().Set(v_aperture_mm)
        cam.CreateHorizontalApertureAttr().Set(h_aperture_mm)
        cam.CreateFocalLengthAttr().Set(focal_mm)
        cam.CreateClippingRangeAttr().Set(Gf.Vec2f(*spec["clip"]))

        xf = UsdGeom.Xformable(cam_prim)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*spec["pos"]))
        w, x, y, z = spec["quat_wxyz"]
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
        print(f"  Camera {cam_path}: fovy={spec['fovy_deg']} deg -> focal={focal_mm:.3f}mm, clip={spec['clip']}")

    # 3. Enable PhysxContactReportAPI on all 10 fingertip tactile links
    print("=== Step 4: Enabling PhysxContactReportAPI on 10 fingertip touch links ===")
    for tname in TOUCH_LINKS:
        tpath = links_by_name[tname].GetPath()
        tprim = overlay_stage.GetPrimAtPath(tpath)
        cr_api = PhysxSchema.PhysxContactReportAPI.Apply(tprim)
        cr_api.CreateThresholdAttr().Set(0.0)
        print(f"  ContactReportAPI enabled on {tpath}")

    # 4. Enhance PBR metallic look on g1_silver_metal material if present
    print("=== Step 5: Polishing silver-gray PBR material ===")
    for mpath in materials_found:
        if "g1_silver_metal" in mpath:
            mprim = overlay_stage.GetPrimAtPath(mpath)
            for child in mprim.GetChildren():
                if child.IsA(UsdShade.Shader):
                    shader = UsdShade.Shader(child)
                    for inp in shader.GetInputs():
                        print(f"    {child.GetPath()}.{inp.GetFullName()} = {inp.Get()}")
                    # Tune metallic & roughness for crisp silver-gray look under RTX
                    inp_met = shader.GetInput("metallic")
                    if inp_met:
                        inp_met.Set(0.55)
                    inp_rough = shader.GetInput("roughness")
                    if inp_rough:
                        inp_rough.Set(0.32)

    mat_usd = out_model_dir / "payloads" / "materials.usda"
    if mat_usd.exists():
        ms = Usd.Stage.Open(str(mat_usd))
        sp = ms.GetPrimAtPath("/Materials/g1_silver_metal")
        if sp.IsValid():
            sp.GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(0.45, 0.47, 0.51))
            sp.GetAttribute("inputs:metallic").Set(0.55)
            sp.GetAttribute("inputs:roughness").Set(0.28)
        gp = ms.GetPrimAtPath("/Materials/gemini335_glass")
        if gp.IsValid():
            gp.GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(0.03, 0.06, 0.11))
            gp.GetAttribute("inputs:metallic").Set(0.20)
            gp.GetAttribute("inputs:roughness").Set(0.08)
        mp = ms.GetPrimAtPath("/Materials/gemini335_mount_dark")
        if mp.IsValid():
            mp.GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(0.15, 0.16, 0.18))
            mp.GetAttribute("inputs:metallic").Set(0.05)
            mp.GetAttribute("inputs:roughness").Set(0.55)
        ms.GetRootLayer().Save()
        print("  Enhanced g1_silver_metal + Gemini 335 mount/glass PBR in payloads/materials.usda")
    overlay_stage.GetRootLayer().Save()
    print(f"=== Saved layered USD asset: {overlay_path} ===")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
