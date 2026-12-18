"""USD stage built from a scene directory exported by cooke/runtime/isaac_mirror_viewer.export_scene.

Used by the optional offline episode renderer (render_episode_isaac.py: body poses, dynamic geoms and cameras per
recorded frame; started by ``scripts/tools/render_episode.py --renderer isaac``, off by default). Runs under Isaac
Sim's Python and must be imported after SimulationApp has started (it imports omni/pxr modules).

The episode look (``load_record_stage``, ``apply_look``: MuJoCo colours as sRGB, dome 600, template sun off, one
distant light per MuJoCo light, DLAA, the studio look's HDRI/surfaces/RTX features, the robodojo look's RoboDojo room,
ground, table material and RTX preset) lives here.

Quirks: prims are defined and attributes set outside Sdf.ChangeBlock (inside one, Kit's renderer misses them).
"""

import json
import os
import time

import numpy as np
import omni.usd
import isaacsim.core.experimental.utils.stage as stage_utils
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

SUPPORTED_VERSIONS = (1, 2, 3)
OPENCV_TO_USD = np.diag([1.0, -1.0, -1.0])


def srgb_to_linear(values) -> np.ndarray:
    """MuJoCo colours are display (sRGB-encoded) values; UsdPreviewSurface colours are linear."""
    c = np.clip(np.asarray(values, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


class Scene:
    """USD stage built from an exported scene directory; body prims are posed in world coordinates.

    ``mujoco_look`` (the episode renderer) reads flat MuJoCo colours and texture tints as sRGB (converted to linear,
    so a dark MuJoCo rgba renders dark as in MuJoCo) and draws MuJoCo alpha < 1 as RTX translucency with the default
    ior 1.5 (ior 1 turns tinted overlays such as the HRI zone markers into saturated colour filters). ``mirror_look``
    keeps the classic direct colours with ior 1.

    ``surfaces`` (the episode renderer's studio look, isaac_look.surface_overrides): per geom id (str) a roughness,
    metallic and optional absolute normal-map path that replace the exported material values.

    ``backdrop`` (the robodojo look's ``look["stage"]``, isaac_look.robodojo_stage): ``hide_geoms`` are left out of
    the stage (the MuJoCo room) and ``mdl_geoms`` (geom id (str) -> {mdl, material}) are bound to that MDL material
    instead of their exported one (RoboDojo's table); add_backdrop adds its room and ground.
    """

    def __init__(
        self,
        scene_dir: str,
        scene_hash: str,
        app,
        mujoco_look: bool = False,
        surfaces: dict | None = None,
        backdrop: dict | None = None,
    ) -> None:
        started = time.perf_counter()
        with open(os.path.join(scene_dir, "scene.json")) as f:
            meta = json.load(f)
        if meta.get("version") not in SUPPORTED_VERSIONS:
            raise ValueError(f"unsupported scene format version {meta.get('version')}")
        meshes = np.load(os.path.join(scene_dir, "meshes.npz"))
        self.app = app
        self.mujoco_look = bool(mujoco_look)
        self.meta = meta
        self.hash = scene_hash
        self.tag = scene_hash[:16].encode()
        self._materials = {}
        self._dynamic = {}
        self._dyn_order = None
        self._cameras = {}
        self._surfaces = surfaces or {}
        backdrop = backdrop or {}
        self._hidden = {int(g) for g in backdrop.get("hide_geoms") or ()}
        self._mdl_geoms = dict(backdrop.get("mdl_geoms") or {})

        stage_utils.create_new_stage(template="sunlight")
        app.update()
        stage = self.stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdLux.DomeLight.Define(stage, "/World/mirror_dome").CreateIntensityAttr(600.0)

        body_ops = {}
        for body in meta["bodies"]:
            xform = UsdGeom.Xform.Define(stage, f"/World/scene/b{body['id']}")
            body_ops[body["id"]] = (xform.AddTranslateOp(), xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble))
            w, x, y, z = body["quat"]
            body_ops[body["id"]][0].Set(Gf.Vec3d(*body["pos"]))
            body_ops[body["id"]][1].Set(Gf.Quatd(w, x, y, z))
        self.body_ids = set(body_ops)
        for geom in meta["geoms"]:
            self._add_geom(geom, meshes, scene_dir)
        self._ops = [body_ops[b] for b in meta["moving"]]
        self._last = np.full((len(self._ops), 7), np.nan, dtype=np.float32)
        self._pending = {}
        for _ in range(5):
            app.update()
        self.load_seconds = time.perf_counter() - started

    def _rgb(self, rgb) -> Gf.Vec3f:
        rgb = srgb_to_linear(rgb[:3]) if self.mujoco_look else rgb[:3]
        return Gf.Vec3f(*(float(v) for v in rgb))

    def _material(self, geom, scene_dir):
        rgba = geom["rgba"]
        maps = {role: os.path.join(scene_dir, name) for role, name in (geom.get("maps") or {}).items()}
        texture_path = os.path.join(scene_dir, geom["texture"]) if geom.get("texture") else None
        roughness = 0.7 if geom.get("roughness") is None else float(geom["roughness"])
        metallic = 0.0 if geom.get("metallic") is None else float(geom["metallic"])
        subsurface = geom.get("subsurface")
        alpha_mask = bool(geom.get("alpha_mask"))
        key = (
            tuple(round(v, 4) for v in rgba),
            texture_path,
            tuple(sorted(maps.items())),
            round(roughness, 4),
            round(metallic, 4),
            None if subsurface is None else json.dumps(subsurface, sort_keys=True),
            alpha_mask,
        )
        if key in self._materials:
            return self._materials[key]
        path = f"/World/materials/m{len(self._materials)}"
        material = UsdShade.Material.Define(self.stage, path)
        if subsurface is not None:
            self._subsurface_shader(material, path, rgba, texture_path, maps, roughness, subsurface)
        else:
            self._preview_shader(material, path, rgba, texture_path, maps, roughness, metallic, alpha_mask)
        self._materials[key] = material
        return material

    def _texture_reader(self, path, name, file_path, color_space, scale=None, bias=None):
        """A UsdUVTexture node sampling ``file_path`` with the mesh's ``st`` primvar."""
        reader = UsdShade.Shader.Define(self.stage, f"{path}/st_{name}")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        texture = UsdShade.Shader.Define(self.stage, f"{path}/{name}")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(file_path))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(color_space)
        texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        if scale is not None:
            texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
        if bias is not None:
            texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*bias))
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        )
        return texture

    def _preview_shader(self, material, path, rgba, texture_path, maps, roughness, metallic, alpha_mask=False):
        """UsdPreviewSurface with the color, normal and occlusion/roughness/metallic maps the exporter wrote."""
        shader = UsdShade.Shader.Define(self.stage, f"{path}/surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        roughness_input = shader.CreateInput("roughness", Sdf.ValueTypeNames.Float)
        metallic_input = shader.CreateInput("metallic", Sdf.ValueTypeNames.Float)
        roughness_input.Set(roughness)
        metallic_input.Set(metallic)
        if rgba[3] < 1.0:
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
            if not self.mujoco_look:
                shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.0)
        diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        if texture_path is None:
            diffuse.Set(self._rgb(rgba))
        else:
            albedo = self._texture_reader(path, "albedo", texture_path, "sRGB", scale=(*self._rgb(rgba), 1.0))
            diffuse.ConnectToSource(albedo.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
            if alpha_mask:
                shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(
                    albedo.CreateOutput("a", Sdf.ValueTypeNames.Float)
                )
                shader.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
        if "orm" in maps:
            orm = self._texture_reader(path, "orm", maps["orm"], "raw", scale=(1.0, roughness, metallic, 1.0))
            shader.CreateInput("occlusion", Sdf.ValueTypeNames.Float).ConnectToSource(
                orm.CreateOutput("r", Sdf.ValueTypeNames.Float)
            )
            roughness_input.ConnectToSource(orm.CreateOutput("g", Sdf.ValueTypeNames.Float))
            metallic_input.ConnectToSource(orm.CreateOutput("b", Sdf.ValueTypeNames.Float))
        if "normal" in maps:
            normal = self._texture_reader(
                path, "normal", maps["normal"], "raw", scale=(2.0, 2.0, 2.0, 1.0), bias=(-1.0, -1.0, -1.0, 0.0)
            )
            shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
                normal.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            )
        if "emissive" in maps:
            emissive = self._texture_reader(path, "emissive", maps["emissive"], "sRGB")
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                emissive.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            )
        material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
        return shader

    def _subsurface_shader(self, material, path, rgba, texture_path, maps, roughness, subsurface):
        """OmniSurface (MDL) with subsurface scattering for food; textures bind through its *_image inputs."""
        shader = UsdShade.Shader.Define(self.stage, f"{path}/surface")
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath("OmniSurface.mdl"), "mdl")
        shader.SetSourceAssetSubIdentifier("OmniSurface", "mdl")
        shader.CreateInput("diffuse_reflection_weight", Sdf.ValueTypeNames.Float).Set(1.0)
        shader.CreateInput("diffuse_reflection_color", Sdf.ValueTypeNames.Color3f).Set(self._rgb(rgba))
        if texture_path is not None:
            shader.CreateInput("diffuse_reflection_color_image", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(texture_path)
            )
        if "normal" in maps:
            shader.CreateInput("geometry_normal_image", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(maps["normal"]))
        shader.CreateInput("specular_reflection_roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        shader.CreateInput("enable_subsurface", Sdf.ValueTypeNames.Bool).Set(True)
        shader.CreateInput("subsurface_weight", Sdf.ValueTypeNames.Float).Set(float(subsurface["weight"]))
        shader.CreateInput("subsurface_scattering_color", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*subsurface["scattering_color"])
        )
        shader.CreateInput("subsurface_transmission_color", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*subsurface["transmission_color"])
        )
        shader.CreateInput("subsurface_scale", Sdf.ValueTypeNames.Float).Set(float(subsurface["scale"]))
        output = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput("mdl").ConnectToSource(output)
        material.CreateDisplacementOutput("mdl").ConnectToSource(output)
        material.CreateVolumeOutput("mdl").ConnectToSource(output)

    def _dynamic_material(self, geom, scene_dir):
        """An unshared UsdPreviewSurface whose colour and opacity change per frame (a dynamic geom)."""
        path = f"/World/materials/dyn{geom['id']}"
        material = UsdShade.Material.Define(self.stage, path)
        rgba = geom["rgba"]
        texture_path = os.path.join(scene_dir, geom["texture"]) if geom.get("texture") else None
        roughness = 0.7 if geom.get("roughness") is None else float(geom["roughness"])
        metallic = 0.0 if geom.get("metallic") is None else float(geom["metallic"])
        shader = self._preview_shader(material, path, [*rgba[:3], 1.0], texture_path, {}, roughness, metallic)
        opacity = shader.CreateInput("opacity", Sdf.ValueTypeNames.Float)
        opacity.Set(float(max(rgba[3], 0.0)) if rgba[3] < 1.0 else 1.0)
        color = shader.GetInput("diffuseColor") if texture_path is None else None
        return material, color, opacity

    def mdl_material(self, mdl_path: str, material_name: str, name: str, inputs: dict | None = None):
        """A material running the MDL ``material_name`` of the file ``mdl_path`` (as Kit's CreateMdlMaterialPrim,
        which RoboDojo's create_mdl_material calls); one per (file, material, inputs). ``inputs``: colour parameters
        (name -> rgb) set over the MDL's defaults, e.g. a scenario's tint as diffuse_tint."""
        inputs = inputs or {}
        key = ("mdl", mdl_path, material_name, json.dumps(inputs, sort_keys=True))
        if key in self._materials:
            return self._materials[key]
        path = f"/World/materials/{name}"
        material = UsdShade.Material.Define(self.stage, path)
        shader = UsdShade.Shader.Define(self.stage, f"{path}/Shader")
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath(mdl_path), "mdl")
        shader.SetSourceAssetSubIdentifier(material_name, "mdl")
        for input_name, rgb in inputs.items():
            shader.CreateInput(input_name, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(float(v) for v in rgb)))
        output = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput("mdl").ConnectToSource(output)
        material.CreateDisplacementOutput("mdl").ConnectToSource(output)
        material.CreateVolumeOutput("mdl").ConnectToSource(output)
        self._materials[key] = material
        return material

    def _add_geom(self, geom, meshes, scene_dir) -> None:
        geom_id = geom["id"]
        if geom_id in self._hidden and not geom.get("dynamic"):
            return
        faces = meshes[f"f{geom_id}"]
        mesh = UsdGeom.Mesh.Define(self.stage, f"/World/scene/b{geom['body']}/g{geom_id}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(meshes[f"v{geom_id}"]))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(meshes[f"n{geom_id}"]))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        if geom["texture"] is not None:
            st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
            )
            st.Set(Vt.Vec2fArray.FromNumpy(meshes[f"uv{geom_id}"]))
        translate = mesh.AddTranslateOp()
        translate.Set(Gf.Vec3d(*geom["pos"]))
        w, x, y, z = geom["quat"]
        mesh.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))
        if geom.get("dynamic"):
            scale = mesh.AddScaleOp()
            scale.Set(Gf.Vec3f(1.0, 1.0, 1.0))
            material, color, opacity = self._dynamic_material(geom, scene_dir)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            imageable = UsdGeom.Imageable(mesh.GetPrim())
            if geom["rgba"][3] <= 0:
                imageable.MakeInvisible()
            self._dynamic[geom_id] = (imageable, translate, scale, color, opacity)
            return
        mdl = self._mdl_geoms.get(str(geom_id))
        if mdl:
            material = self.mdl_material(
                mdl["mdl"], mdl["material"], mdl.get("name") or f"mdl{geom_id}", mdl.get("inputs")
            )
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            return
        override = self._surfaces.get(str(geom_id))
        if override:
            maps = dict(geom.get("maps") or {})
            if override.get("normal"):
                maps["normal"] = override["normal"]
            geom = dict(geom, roughness=override["roughness"], metallic=override["metallic"], maps=maps)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self._material(geom, scene_dir))

    def queue(self, start: int, poses: np.ndarray) -> None:
        self._pending[start] = poses

    def apply(self) -> None:
        if not self._pending:
            return
        for start, poses in self._pending.items():
            self._write_poses(start, poses[: max(0, len(self._ops) - start)])
        self._pending.clear()

    def _write_poses(self, start: int, poses: np.ndarray) -> None:
        """``poses`` (n, 7) = x y z qw qx qy qz for moving slots ``start..start+n``; unchanged bodies are skipped."""
        last = self._last[start : start + len(poses)]
        for offset in np.flatnonzero(~(np.abs(poses - last) < 1e-6).all(axis=1)):
            x, y, z, qw, qx, qy, qz = (float(v) for v in poses[offset])
            translate, orient = self._ops[start + offset]
            translate.Set(Gf.Vec3d(x, y, z))
            orient.Set(Gf.Quatd(qw, qx, qy, qz))
        last[:] = poses

    def set_body_poses(self, pos: np.ndarray, quat: np.ndarray) -> None:
        """World poses of every moving body (scene.json ``moving`` order): ``pos`` (M, 3), ``quat`` (M, 4) wxyz."""
        self._write_poses(0, np.hstack([pos, quat]).astype(np.float32))

    def set_dynamic(self, ids, rgba: np.ndarray, pos: np.ndarray, scale: np.ndarray) -> None:
        """Colour, parent-frame offset and mesh scale of the dynamic geoms ``ids`` (arrays in ``ids`` order).

        Alpha <= 0 makes a geom invisible; only values that changed since the last call are written.
        """
        if self._dyn_order is None or self._dyn_order[0] != tuple(ids):
            handles = [self._dynamic.get(int(g)) for g in ids]
            n = len(handles)
            self._dyn_order = (
                tuple(ids),
                handles,
                np.full((n, 4), np.nan),
                np.full((n, 3), np.nan),
                np.full((n, 3), np.nan),
            )
        _, handles, last_rgba, last_pos, last_scale = self._dyn_order
        rgba, pos, scale = np.asarray(rgba), np.asarray(pos), np.asarray(scale)
        for i in np.flatnonzero(~(np.abs(rgba - last_rgba) < 1e-6).all(axis=1)):
            if handles[i] is None:
                continue
            imageable, _, _, color, opacity = handles[i]
            r, g, b, a = (float(v) for v in rgba[i])
            if a <= 0:
                imageable.MakeInvisible()
            else:
                if not last_rgba[i, 3] > 0:
                    imageable.MakeVisible()
                if color is not None:
                    color.Set(self._rgb((r, g, b)))
                opacity.Set(min(a, 1.0))
        last_rgba[:] = rgba
        for i in np.flatnonzero(~(np.abs(pos - last_pos) < 1e-7).all(axis=1)):
            if handles[i] is not None:
                handles[i][1].Set(Gf.Vec3d(*(float(v) for v in pos[i])))
        last_pos[:] = pos
        for i in np.flatnonzero(~(np.abs(scale - last_scale) < 1e-6).all(axis=1)):
            if handles[i] is not None:
                handles[i][2].Set(Gf.Vec3f(*(float(v) for v in scale[i])))
        last_scale[:] = scale

    def set_subtree_visible(self, body_ids, visible: bool) -> None:
        """Show or hide the geoms of these bodies (the GR1 head in its own camera)."""
        for body in body_ids:
            if int(body) not in self.body_ids:
                continue
            imageable = UsdGeom.Imageable(self.stage.GetPrimAtPath(f"/World/scene/b{int(body)}"))
            imageable.MakeVisible() if visible else imageable.MakeInvisible()

    def add_camera(self, name: str, fovy_degrees: float, width: int, height: int) -> str:
        """A pinhole camera matching an OpenCV K with square pixels and a centred principal point; returns its path."""
        path = f"/World/episode_cameras/{name}"
        camera = UsdGeom.Camera.Define(self.stage, path)
        focal = 18.0
        vertical = 2.0 * focal * np.tan(np.deg2rad(float(fovy_degrees)) / 2.0)
        camera.CreateProjectionAttr(UsdGeom.Tokens.perspective)
        camera.CreateFocalLengthAttr(focal)
        camera.CreateVerticalApertureAttr(float(vertical))
        camera.CreateHorizontalApertureAttr(float(vertical * width / height))
        camera.CreateHorizontalApertureOffsetAttr(0.0)
        camera.CreateVerticalApertureOffsetAttr(0.0)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
        camera.ClearXformOpOrder()
        self._cameras[name] = camera.AddTransformOp(UsdGeom.XformOp.PrecisionDouble)
        return path

    def set_camera_pose(self, name: str, T_world_camera: np.ndarray) -> None:
        """Place a camera from an OpenCV ``T_world_camera`` (frames.jsonl calibration): R_usd = R_cv @ diag(1,-1,-1)."""
        transform = np.array(T_world_camera, dtype=float)
        transform[:3, :3] = transform[:3, :3] @ OPENCV_TO_USD
        self._cameras[name].Set(Gf.Matrix4d(transform.T.tolist()))

    def set_camera_intrinsics(self, name: str, fovy_degrees: float, width: int, height: int) -> None:
        """Change an added camera's vertical field of view and aspect."""
        camera = UsdGeom.Camera(self.stage.GetPrimAtPath(f"/World/episode_cameras/{name}"))
        vertical = 2.0 * float(camera.GetFocalLengthAttr().Get()) * np.tan(np.deg2rad(float(fovy_degrees)) / 2.0)
        camera.GetVerticalApertureAttr().Set(float(vertical))
        camera.GetHorizontalApertureAttr().Set(float(vertical * width / height))


STUDIO_RTX = {
    "/rtx/reflections/enabled": True,
    "/rtx/translucency/enabled": True,
    "/rtx/indirectDiffuse/enabled": True,
    "/rtx/ambientOcclusion/enabled": True,
    "/rtx/shadows/enabled": True,
    "/rtx/directLighting/sampledLighting/enabled": True,
}
ANTIALIASING_OPS = {"none": 0, "taa": 1, "fxaa": 2, "dlss": 3, "dlaa": 4}
RECORD_DOME_INTENSITY = 600.0
RECORD_LIGHT_INTENSITY = 1400.0
RECORD_SUN_SCALE = 0.0
HISTORY_RESET_SETTING = "/rtx-transient/post/dlss/forceParamReset"


def reset_temporal_history() -> None:
    """Render the next step without the temporal history of earlier steps: its image then depends only on the stage
    as posed now (each live observation; each offline frame of a job with ``reset_history``)."""
    import carb.settings

    carb.settings.get_settings().set(HISTORY_RESET_SETTING, True)


def configure_renderer(
    app, renderer: str, antialiasing: str, look: dict | None, *, spp: int = 64, rt_subframes: int = 8
) -> dict:
    """Renderer settings of the episode look. Reapplied after each stage load: a new stage's render settings can
    override SimulationApp's renderer. Returns the STUDIO_RTX values (and the look's own ``rtx`` settings, the
    robodojo look's RoboDojo quality preset) found before the look changed them."""
    import carb.settings

    settings = carb.settings.get_settings()
    if settings.get("/rtx/rendermode") != renderer:
        app.reset_render_settings()
    extra = dict((look or {}).get("rtx") or {})
    found = {key: settings.get(key) for key in (*STUDIO_RTX, *extra)}
    if look:
        for key, value in {**STUDIO_RTX, **extra}.items():
            settings.set(key, value)
    settings.set("/rtx/raytracing/fractionalCutoutOpacity", True)
    settings.set("/rtx/post/aa/op", ANTIALIASING_OPS[antialiasing])
    if renderer == "PathTracing":
        per_subframe = max(1, -(-spp // rt_subframes))
        settings.set("/rtx/pathtracing/spp", per_subframe)
        settings.set("/rtx/pathtracing/totalSpp", spp)
        settings.set("/rtx/pathtracing/clampSpp", spp)
    try:
        import omni.replicator.core as rep

        rep.orchestrator.set_capture_on_play(False)
    except Exception:
        pass
    return found


def adjust_template_lights(scene, dome_intensity: float, sun_scale: float) -> list:
    """Dome and template sun intensities; returns [(path, type, intensity)] of every light."""
    found = []
    for prim in scene.stage.Traverse():
        if not prim.HasAPI(UsdLux.LightAPI):
            continue
        light = UsdLux.LightAPI(prim)
        path = str(prim.GetPath())
        if path == "/World/mirror_dome":
            light.GetIntensityAttr().Set(float(dome_intensity))
        elif prim.GetTypeName() == "DistantLight" and not path.startswith("/World/episode_lights"):
            light.GetIntensityAttr().Set(float(light.GetIntensityAttr().Get() or 0.0) * sun_scale)
        found.append((path, prim.GetTypeName(), light.GetIntensityAttr().Get()))
    return found


def add_mujoco_lights(scene, lights, light_intensity: float) -> int:
    """One DistantLight per active MuJoCo light, pointing along its direction; kept in scene.key_lights with its
    base intensity for apply_look."""
    count = 0
    scene.key_lights = []
    for i, light in enumerate(lights):
        if not light.get("active", True):
            continue
        direction = np.asarray(light["dir"], dtype=float)
        if np.linalg.norm(direction) < 1e-9:
            continue
        distant = UsdLux.DistantLight.Define(scene.stage, f"/World/episode_lights/l{i}")
        distant.CreateIntensityAttr(float(light_intensity * np.mean(light["diffuse"])))
        distant.CreateAngleAttr(1.0)
        rotation = Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*(direction / np.linalg.norm(direction))))
        quat = rotation.GetQuat()
        distant.AddOrientOp().Set(Gf.Quatf(quat.GetReal(), Gf.Vec3f(quat.GetImaginary())))
        scene.key_lights.append((distant, float(light_intensity * np.mean(light["diffuse"]))))
        count += 1
    return count


def add_backdrop(scene, backdrop: dict) -> list:
    """The robodojo look's stage content around the recorded scene (isaac_look.robodojo_stage): each of
    ``references`` (RoboDojo's room USD) referenced at its world pose and scale, and the ``ground`` cube with its MDL,
    built as RoboDojo's objects/ground.py builds it (a 2 m mesh cube, one 0..1 UV square per face, scaled to size).
    Returns the prim paths added."""
    added = []

    def place(xformable, pose, scale) -> None:
        x, y, z, qw, qx, qy, qz = (float(v) for v in pose)
        xformable.ClearXformOpOrder()
        xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(x, y, z))
        xformable.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(qw, qx, qy, qz))
        xformable.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*(float(v) for v in scale)))

    for reference in backdrop.get("references") or []:
        path = f"/World/backdrop/{reference['name']}"
        prim = scene.stage.DefinePrim(path, "Xform")
        prim.GetReferences().AddReference(reference["usd"])
        place(UsdGeom.Xformable(prim), reference["pose"], reference.get("scale", (1.0, 1.0, 1.0)))
        added.append(path)
    ground = backdrop.get("ground")
    if ground:
        path = f"/World/backdrop/{ground['name']}"
        mesh = UsdGeom.Mesh.Define(scene.stage, path)
        corners = [(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
        mesh.CreatePointsAttr([Gf.Vec3f(*c) for c in corners])
        mesh.CreateFaceVertexCountsAttr([4] * 6)
        mesh.CreateFaceVertexIndicesAttr([4, 5, 7, 6, 1, 0, 2, 3, 2, 6, 7, 3, 0, 1, 5, 4, 5, 1, 3, 7, 0, 4, 6, 2])
        mesh.CreateNormalsAttr(
            [Gf.Vec3f(*n) for n in ((0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0))]
        )
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        )
        st.Set(Vt.Vec2fArray([Gf.Vec2f(*uv) for uv in ((0, 0), (1, 0), (1, 1), (0, 1))] * 6))
        place(mesh, ground["pose"], [float(v) / 2.0 for v in ground["size"]])
        material = scene.mdl_material(ground["mdl"], ground["material"], ground["name"])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        added.append(path)
    for _ in range(5):
        scene.app.update()
    scene.backdrop_lights = [
        (UsdLux.LightAPI(prim), float(UsdLux.LightAPI(prim).GetIntensityAttr().Get() or 0.0))
        for prim in scene.stage.Traverse()
        if prim.HasAPI(UsdLux.LightAPI) and str(prim.GetPath()).startswith("/World/backdrop/")
    ]
    return added


def apply_look(scene, look: dict) -> list:
    """The look's lights (per job: a reused stage gets each episode's variant); returns every light. The exposure
    gain scales the dome, the MuJoCo key lights and the backdrop's own lights."""
    lighting, gain = look["lighting"], 2.0 ** float(look.get("exposure", 0.0))
    for backdrop_light, base in getattr(scene, "backdrop_lights", ()):
        backdrop_light.GetIntensityAttr().Set(base * gain)
    dome = scene.stage.GetPrimAtPath("/World/mirror_dome")
    light = UsdLux.DomeLight(dome)
    light.CreateTextureFileAttr().Set(Sdf.AssetPath(look["hdri_path"]))
    light.CreateTextureFormatAttr().Set(UsdLux.Tokens.latlong)
    light.GetIntensityAttr().Set(float(lighting["dome_intensity"]) * gain)
    dome.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(bool(look.get("hdri_background", True)))
    xform = UsdGeom.Xformable(dome)
    ops = {op.GetOpName(): op for op in xform.GetOrderedXformOps()}
    rotate = ops.get("xformOp:rotateZ") or xform.AddRotateZOp()
    rotate.Set(float(lighting["dome_rotation"]))
    for distant, base in scene.key_lights:
        distant.GetIntensityAttr().Set(base * float(lighting["key_scale"]) * gain)
        temperature = lighting.get("key_temperature")
        distant.CreateEnableColorTemperatureAttr().Set(temperature is not None)
        if temperature is not None:
            distant.CreateColorTemperatureAttr().Set(float(temperature))
    found = []
    for prim in scene.stage.Traverse():
        if not prim.HasAPI(UsdLux.LightAPI):
            continue
        path = str(prim.GetPath())
        if prim.GetTypeName() == "DistantLight" and not path.startswith("/World/episode_lights"):
            UsdLux.LightAPI(prim).GetIntensityAttr().Set(0.0)
        found.append((path, prim.GetTypeName(), UsdLux.LightAPI(prim).GetIntensityAttr().Get()))
    return found


def load_record_stage(
    scene_dir: str,
    scene_hash: str,
    app,
    *,
    lights,
    look: dict | None,
    renderer: str,
    antialiasing: str = "dlaa",
    light_intensity: float = RECORD_LIGHT_INTENSITY,
    dome_intensity: float = RECORD_DOME_INTENSITY,
    sun_scale: float = RECORD_SUN_SCALE,
    mirror_look: bool = False,
    spp: int = 64,
    rt_subframes: int = 8,
) -> tuple:
    """(Scene, log) of the episode look: the stage with MuJoCo colours read as sRGB (``mirror_look``: the classic
    materials), the studio look's surfaces, the robodojo look's backdrop (hidden MuJoCo room, RoboDojo's room, ground
    and table material), one distant light per active MuJoCo light, the dome and template sun from the flags and the
    renderer settings. The look's lights are applied separately (:func:`apply_look`), per job. ``log`` holds backdrop,
    lights_added, lights, rtx_defaults and rtx_settings."""
    import carb.settings

    look = look or {}
    backdrop = look.get("stage") or {}
    scene = Scene(
        scene_dir, scene_hash, app, mujoco_look=not mirror_look, surfaces=look.get("surfaces"), backdrop=backdrop
    )
    log = {"backdrop": add_backdrop(scene, backdrop) if backdrop else []}
    log["lights_added"] = add_mujoco_lights(scene, lights, light_intensity)
    log["lights"] = adjust_template_lights(scene, dome_intensity, sun_scale)
    log["rtx_defaults"] = configure_renderer(app, renderer, antialiasing, look, spp=spp, rt_subframes=rt_subframes)
    settings = carb.settings.get_settings()
    keys = ("/rtx/rendermode", "/rtx/post/aa/op", "/rtx/pathtracing/spp", "/rtx/pathtracing/totalSpp")
    log["rtx_settings"] = {key: settings.get(key) for key in (*keys, *STUDIO_RTX, *(look.get("rtx") or {}))}
    return scene, log
