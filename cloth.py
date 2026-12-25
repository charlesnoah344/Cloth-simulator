from dataclasses import dataclass, field
from pathlib import Path
import time
from imgui_bundle import imgui  # Avant rendercanvas (cf. cours)
from rendercanvas.auto import RenderCanvas, loop
from wgpu.utils.imgui import ImguiRenderer
import wgpu
import numpy as np
from camera import Camera
from primitives import sphere, cloth_grid, cloth_lines, cloth_springs

HERE = Path(__file__).parent

FRAME_DT = 1 / 60       # temps simulé par image (s)
WORKGROUP_SIZE = 64     # identique à @workgroup_size dans cloth.wgsl


# ============================================================
# TISSU : pris en compte au lancement et à chaque Reset
# ============================================================
@dataclass
class ClothSetup:
    grid_n: int = 40        # sommets par côté
    size:   float = 4.0     # côté du tissu (m)
    height: float = 1.5     # hauteur de départ (m)


# ============================================================
# SIMULATION ET RENDU : modifiables en direct
# ============================================================
@dataclass
class Params:
    gravity:       list[float] = field(default_factory=lambda: [0.0, -9.81, 0.0])
    sphere_center: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    sphere_radius: float = 1.0
    margin:        float = 0.02     # rayon de collision = sphere_radius + margin
    k_struct:      float = 500.0
    k_shear:       float = 250.0
    k_bend:        float = 200.0
    c_d:           float = 1.0      # amortissement des ressorts
    k_c:           float = 2000.0   # raideur du contact
    c_f:           float = 0.5      # coefficient de frottement
    c_air:         float = 0.01     # frottement de l'air
    mass:          float = 0.01     # masse d'un sommet (kg)
    substeps:      int   = 20       # pas de simulation par image
    paused:        bool  = False
    wireframe:     bool  = False

    def to_array(self) -> np.ndarray:
        """Même ordre que struct SimParams dans cloth.wgsl.

        17 valeurs, complétées à 20 float32 = 80 octets : la taille d'une struct
        uniform est un multiple de 16 octets.
        """
        dt = FRAME_DT / self.substeps
        return np.array([
            *self.gravity, 0.0,
            *self.sphere_center, self.sphere_radius + self.margin,
            self.k_struct, self.k_shear, self.k_bend, self.c_d,
            self.k_c, self.c_f, self.c_air, self.mass,
            dt, 0.0, 0.0, 0.0,
        ], dtype=np.float32)


class App:
    def __init__(self):
        self.setup = ClothSetup()
        self.params = Params()

        self.init_window()
        self.create_sphere_mesh()
        self.create_compute_pipeline()
        self.create_render_pipelines()
        self.build_cloth()

        self.camera = Camera(45, 1024 / 768, 0.1, 100, 8, np.pi / 4, np.pi / 6)
        self.canvas.add_event_handler(
            self.process_event, "pointer_up", "pointer_down", "pointer_move", "wheel"
        )  # type: ignore

        self.last_time = time.perf_counter()
        self.frame_time = 0.0

        # Après context.configure() : Imgui réutilise le même format d'écran
        self.imgui_renderer = ImguiRenderer(self.device, self.canvas)

    # ================================================================
    # Création (une seule fois)
    # ================================================================

    def init_window(self):
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        self.device = adapter.request_device_sync()

        self.canvas = RenderCanvas(
            size=(1024, 768),
            title="Tissu",
            update_mode="continuous",
            max_fps=60,
        )
        self.context = self.canvas.get_wgpu_context()
        self.render_texture_format = self.context.get_preferred_format(self.device.adapter)
        self.context.configure(device=self.device, format=self.render_texture_format)

        self.size = (0, 0)  # taille de la depth texture actuelle (créée dans loop)

    def create_sphere_mesh(self):
        """Sphère de rayon 1 : render.wgsl la place et la met à l'échelle."""
        vertex_data, index_data = sphere(radius=1.0)
        self.sphere_index_count = len(index_data)
        self.sphere_vertex_buffer = self.device.create_buffer_with_data(
            data=vertex_data, usage=wgpu.BufferUsage.VERTEX
        )
        self.sphere_index_buffer = self.device.create_buffer_with_data(
            data=index_data, usage=wgpu.BufferUsage.INDEX
        )

    def create_compute_pipeline(self):
        self.sim_params_buffer = self.device.create_buffer(
            size=20 * 4, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )

        compute = wgpu.ShaderStage.COMPUTE
        uniform = {"type": wgpu.BufferBindingType.uniform}
        read_only = {"type": wgpu.BufferBindingType.read_only_storage}
        read_write = {"type": wgpu.BufferBindingType.storage}
        self.compute_bg_layout = self.device.create_bind_group_layout(
            entries=[
                {"binding": 0, "visibility": compute, "buffer": uniform},     # params
                {"binding": 1, "visibility": compute, "buffer": read_only},   # particles_in
                {"binding": 2, "visibility": compute, "buffer": read_write},  # particles_out
                {"binding": 3, "visibility": compute, "buffer": read_only},   # springs
            ]
        )

        with open(HERE / "cloth.wgsl") as file:
            module = self.device.create_shader_module(code=file.read())

        self.compute_pipeline = self.device.create_compute_pipeline(
            layout=self.device.create_pipeline_layout(
                bind_group_layouts=[self.compute_bg_layout]
            ),
            compute={"module": module, "entry_point": "main"},
        )

    def create_render_pipelines(self):
        bg_layout = self.device.create_bind_group_layout(
            entries=[
                {
                    "binding": 0,
                    "visibility": wgpu.ShaderStage.VERTEX,
                    "buffer": {"type": wgpu.BufferBindingType.uniform},
                },
            ]
        )
        self.render_p_layout = self.device.create_pipeline_layout(
            bind_group_layouts=[bg_layout]
        )

        # view (64 octets) + proj (64 octets) + sphère (vec4, 16 octets)
        self.render_params_buffer = self.device.create_buffer(
            size=2 * 64 + 16,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self.render_bind_group = self.device.create_bind_group(
            layout=bg_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.render_params_buffer}}],
        )

        # Une particule = position, vitesse, normale : seules position et normale sont lues
        particle_layout = {
            "array_stride": 12 * 4,
            "step_mode": wgpu.VertexStepMode.vertex,
            "attributes": [
                {"format": wgpu.VertexFormat.float32x4, "offset": 0, "shader_location": 0},
                {"format": wgpu.VertexFormat.float32x4, "offset": 8 * 4, "shader_location": 1},
            ],
        }
        sphere_layout = {
            "array_stride": 3 * 4,
            "step_mode": wgpu.VertexStepMode.vertex,
            "attributes": [
                {"format": wgpu.VertexFormat.float32x3, "offset": 0, "shader_location": 0},
            ],
        }

        with open(HERE / "render.wgsl") as file:
            module = self.device.create_shader_module(code=file.read())

        self.cloth_pipeline = self.make_render_pipeline(
            module, "vs_cloth", "fs_cloth", particle_layout,
            wgpu.PrimitiveTopology.triangle_list, wgpu.CullMode.none,
        )
        self.wire_pipeline = self.make_render_pipeline(
            module, "vs_cloth", "fs_wire", particle_layout,
            wgpu.PrimitiveTopology.line_list, wgpu.CullMode.none,
        )
        self.sphere_pipeline = self.make_render_pipeline(
            module, "vs_sphere", "fs_sphere", sphere_layout,
            wgpu.PrimitiveTopology.triangle_list, wgpu.CullMode.back,
        )

    def make_render_pipeline(self, module, vs_entry, fs_entry, vertex_layout, topology, cull_mode):
        return self.device.create_render_pipeline(
            layout=self.render_p_layout,
            vertex={"module": module, "entry_point": vs_entry, "buffers": [vertex_layout]},
            primitive={
                "topology": topology,
                "front_face": wgpu.FrontFace.ccw,
                "cull_mode": cull_mode,
            },
            depth_stencil={
                "format": wgpu.TextureFormat.depth32float,
                "depth_write_enabled": True,
                "depth_compare": wgpu.CompareFunction.less,
            },
            multisample=None,
            fragment={
                "module": module,
                "entry_point": fs_entry,
                "targets": [
                    {
                        "format": self.render_texture_format,
                        "blend": {"color": {}, "alpha": {}},
                    },
                ],
            },
        )

    # ================================================================
    # Tissu : au lancement et à chaque Reset
    # ================================================================

    def build_cloth(self):
        n = self.setup.grid_n
        positions, triangles = cloth_grid(n, self.setup.size, self.setup.height)
        springs = cloth_springs(n, positions)
        lines = cloth_lines(n)
        self.n_vertices = len(positions)

        # struct Particle : position (x, y, z, 1), vitesse (0, 0, 0, 0), normale (0, 1, 0, 0)
        particles = np.zeros((self.n_vertices, 12), dtype=np.float32)
        particles[:, 0:3] = positions
        particles[:, 3] = 1.0
        particles[:, 9] = 1.0

        # Ping-pong : chaque sous-pas lit un buffer et écrit dans l'autre
        self.particle_buffers = [
            self.device.create_buffer_with_data(
                data=particles, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.VERTEX
            )
            for _ in range(2)
        ]
        self.current = 0  # indice du buffer qui contient le dernier état

        springs_buffer = self.device.create_buffer_with_data(
            data=springs.tobytes(), usage=wgpu.BufferUsage.STORAGE
        )
        # compute_bind_groups[k] lit particle_buffers[k] et écrit dans l'autre
        self.compute_bind_groups = [
            self.make_compute_bind_group(
                self.particle_buffers[k], self.particle_buffers[1 - k], springs_buffer
            )
            for k in range(2)
        ]

        self.cloth_index_count = len(triangles)
        self.cloth_index_buffer = self.device.create_buffer_with_data(
            data=triangles, usage=wgpu.BufferUsage.INDEX
        )
        self.cloth_line_count = len(lines)
        self.cloth_line_buffer = self.device.create_buffer_with_data(
            data=lines, usage=wgpu.BufferUsage.INDEX
        )

    def make_compute_bind_group(self, particles_in, particles_out, springs):
        return self.device.create_bind_group(
            layout=self.compute_bg_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": self.sim_params_buffer}},
                {"binding": 1, "resource": {"buffer": particles_in}},
                {"binding": 2, "resource": {"buffer": particles_out}},
                {"binding": 3, "resource": {"buffer": springs}},
            ],
        )

    # ================================================================
    # Chaque image
    # ================================================================

    def update_gui(self):
        """Appelée à chaque image par imgui_renderer.render()."""
        s, p = self.setup, self.params
        log = imgui.SliderFlags_.logarithmic
        imgui.set_next_window_size((340, 0), imgui.Cond_.once)
        imgui.begin("Parametres", None)
        imgui.text(f"Frame time : {self.frame_time * 1000:.2f} ms")

        imgui.separator_text("Tissu (pris en compte au Reset)")
        _, s.grid_n = imgui.slider_int("sommets par cote", s.grid_n, 3, 150)
        _, s.size   = imgui.slider_float("taille", s.size, 0.5, 6.0)
        _, s.height = imgui.slider_float("hauteur", s.height, 0.0, 4.0)
        if imgui.button("Reset"):
            self.build_cloth()
        imgui.same_line()
        _, p.paused = imgui.checkbox("Pause", p.paused)
        imgui.same_line()
        imgui.text(f"({self.n_vertices} sommets)")

        imgui.separator_text("Ressorts")
        _, p.k_struct = imgui.slider_float("k structural", p.k_struct, 1.0, 10000.0, "%.0f", log)
        _, p.k_shear  = imgui.slider_float("k shear",      p.k_shear,  0.0, 10000.0, "%.0f", log)
        _, p.k_bend   = imgui.slider_float("k bend",       p.k_bend,   0.0, 10000.0, "%.0f", log)
        _, p.c_d      = imgui.slider_float("c_d",          p.c_d,      0.0, 3.0)
        _, p.c_air    = imgui.slider_float("c_air",        p.c_air,    0.0, 0.1)
        _, p.mass     = imgui.slider_float("masse",        p.mass,     0.001, 0.1, "%.4f", log)

        imgui.separator_text("Sphere")
        _, p.sphere_center = imgui.slider_float3("centre", p.sphere_center, -2.0, 2.0)
        _, p.sphere_radius = imgui.slider_float("rayon",   p.sphere_radius, 0.1, 2.0)
        _, p.margin        = imgui.slider_float("marge",   p.margin, 0.0, 0.1)
        _, p.k_c = imgui.slider_float("k_c contact",    p.k_c, 10.0, 10000.0, "%.0f", log)
        _, p.c_f = imgui.slider_float("c_f frottement", p.c_f, 0.0, 2.0)

        imgui.separator_text("Simulation")
        _, p.gravity  = imgui.slider_float3("gravite", p.gravity, -20.0, 20.0)
        _, p.substeps = imgui.slider_int("sous-pas", p.substeps, 1, 50)

        imgui.separator_text("Rendu")
        _, p.wireframe = imgui.checkbox("Filaire", p.wireframe)
        imgui.end()

    def process_event(self, event):
        self.camera.process_event(event)

    def write_uniforms(self):
        self.device.queue.write_buffer(
            buffer=self.sim_params_buffer, data=self.params.to_array(), buffer_offset=0
        )

        # Même ordre que struct RenderParams dans render.wgsl
        proj_matrix, view_matrix = self.camera.get_matrices()
        sphere_data = np.array(
            [*self.params.sphere_center, self.params.sphere_radius], dtype=np.float32
        )
        # .T : le GPU attend les matrices colonne par colonne
        render_params_data = (
            view_matrix.T.tobytes() + proj_matrix.T.tobytes() + sphere_data.tobytes()
        )
        self.device.queue.write_buffer(
            buffer=self.render_params_buffer, data=render_params_data, buffer_offset=0
        )

    def simulate(self, encoder):
        """substeps pas de simulation, en alternant les deux buffers (ping-pong)."""
        workgroups = (self.n_vertices + WORKGROUP_SIZE - 1) // WORKGROUP_SIZE
        compute_pass = encoder.begin_compute_pass()
        compute_pass.set_pipeline(self.compute_pipeline)
        for _ in range(self.params.substeps):
            compute_pass.set_bind_group(0, self.compute_bind_groups[self.current])
            compute_pass.dispatch_workgroups(workgroups)
            self.current = 1 - self.current
        compute_pass.end()

    def render(self, encoder, screen_texture):
        render_pass = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": screen_texture.create_view(),
                    "resolve_target": None,
                    "clear_value": (0.9, 0.9, 0.9, 1.0),
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                }
            ],
            depth_stencil_attachment={
                "view": self.depth_texture.create_view(),
                "depth_clear_value": 1.0,
                "depth_load_op": wgpu.LoadOp.clear,
                "depth_store_op": wgpu.StoreOp.store,
            },
        )
        render_pass.set_bind_group(0, self.render_bind_group)

        render_pass.set_vertex_buffer(0, self.particle_buffers[self.current])
        if self.params.wireframe:
            render_pass.set_pipeline(self.wire_pipeline)
            render_pass.set_index_buffer(self.cloth_line_buffer, wgpu.IndexFormat.uint32)
            render_pass.draw_indexed(self.cloth_line_count)
        else:
            render_pass.set_pipeline(self.cloth_pipeline)
            render_pass.set_index_buffer(self.cloth_index_buffer, wgpu.IndexFormat.uint32)
            render_pass.draw_indexed(self.cloth_index_count)

        render_pass.set_pipeline(self.sphere_pipeline)
        render_pass.set_vertex_buffer(0, self.sphere_vertex_buffer)
        render_pass.set_index_buffer(self.sphere_index_buffer, wgpu.IndexFormat.uint32)
        render_pass.draw_indexed(self.sphere_index_count)

        render_pass.end()

    def loop(self):
        now = time.perf_counter()
        self.frame_time = now - self.last_time
        self.last_time = now

        screen_texture: wgpu.GPUTexture = self.context.get_current_texture()  # type: ignore
        size = screen_texture.size
        if size[:2] != self.size:  # 1re image, ou fenêtre redimensionnée
            self.depth_texture = self.device.create_texture(
                size=size,
                format=wgpu.TextureFormat.depth32float,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
            )
            self.size = size[:2]
            self.camera.aspect = size[0] / size[1]

        self.write_uniforms()

        encoder = self.device.create_command_encoder()
        if not self.params.paused:
            self.simulate(encoder)
        self.render(encoder, screen_texture)
        self.device.queue.submit([encoder.finish()])

        # Interface dessinée APRÈS la scène, dans sa propre passe (load_op=load)
        self.imgui_renderer.render()

    def run(self):
        self.canvas.request_draw(self.loop)
        self.imgui_renderer.set_gui(self.update_gui)
        loop.run()


if __name__ == "__main__":
    App().run()
