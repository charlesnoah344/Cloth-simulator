from pathlib import Path
import time
from imgui_bundle import imgui  # Avant rendercanvas (cf. cours)
from rendercanvas.auto import RenderCanvas, loop
from wgpu.utils.imgui import ImguiRenderer
import wgpu
import numpy as np
from primitives import sphere, box_lines
from camera import Camera

HERE = Path(__file__).parent

GRID_N       = 40     # sommets par côté (4 points de la grille d'évaluation)
CLOTH_SIZE   = 3.0
CLOTH_HEIGHT = 1.5

class App:
    def __init__(self, n_particles: int = 10):
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        self.device = adapter.request_device_sync()

        self.size = (0, 0)

        self.canvas = RenderCanvas(
            size=(640, 480),
            title="Particules",
            update_mode="continuous",
            max_fps=60,
        )
        self.context = self.canvas.get_wgpu_context()

        render_texture_format = self.context.get_preferred_format(self.device.adapter)
        self.context.configure(device=self.device, format=render_texture_format)

        # Paramètres de la simulation (envoyés au compute shader à chaque frame)
        self.gravity = np.array([0.0, -9.81, 0.0])
        self.half_size = 2.0  # la boîte va de -half_size à +half_size sur chaque axe
        self.radius = 0.2     # rayon des sphères, utilisé aussi pour les collisions

       
        vertex_data, index_data = sphere(radius=self.radius)
        self.index_count = len(index_data)
        self.vertex_buffer = self.device.create_buffer_with_data(
            data=vertex_data, usage=wgpu.BufferUsage.VERTEX
        )
        self.index_buffer = self.device.create_buffer_with_data(
            data=index_data, usage=wgpu.BufferUsage.INDEX
        )

        box_vertex_data, box_index_data = box_lines(self.half_size)
        self.box_index_count = len(box_index_data)
        self.box_vertex_buffer = self.device.create_buffer_with_data(
            data=box_vertex_data, usage=wgpu.BufferUsage.VERTEX
        )
        self.box_index_buffer = self.device.create_buffer_with_data(
            data=box_index_data, usage=wgpu.BufferUsage.INDEX
        )

       

        self.canvas.add_event_handler(
            self.process_event, "pointer_up", "pointer_down", "pointer_move", "wheel"
        )  # type: ignore

        self.camera = Camera(45, 640 / 480, 0.1, 100, 8, np.pi / 4, np.pi / 4)

        self.last_time = time.perf_counter()
        self.frame_time = 0.0  # temps mesuré entre les deux dernières frames (s)

        # Après context.configure() : Imgui réutilise le même format d'écran
        self.imgui_renderer = ImguiRenderer(self.device, self.canvas)

    def update_gui(self):
        """Décrit l'interface. Appelée à chaque frame par imgui_renderer.render()."""
        imgui.begin("Mesures", None)
        imgui.text(f"Frame time : {self.frame_time * 1000:.2f} ms")
        if self.frame_time > 0:
            imgui.text(f"Soit {1 / self.frame_time:.0f} FPS")
        imgui.end()

    def process_event(self, event):
        self.camera.process_event(event)

    def loop(self):
        # --- Pas de temps réel écoulé depuis la frame précédente ---
        now = time.perf_counter()
        self.frame_time = now - self.last_time  # valeur brute, affichée dans Imgui
        # min() : évite un saut énorme si la fenêtre a été figée (déplacement...)
        dt = min(self.frame_time, 0.1)
        self.last_time = now

        # Même ordre que struct SimParams dans compute.wgsl
        sim_params = np.array(
            [*self.gravity, dt, self.half_size, self.radius, 0.0, 0.0],
            dtype=np.float32,
        )
        self.device.queue.write_buffer(
            buffer=self.sim_params_buffer, data=sim_params, buffer_offset=0
        )

        screen_texture: wgpu.GPUTexture = self.context.get_current_texture()  # type: ignore
        size = screen_texture.size
        if size[:2] != self.size:
            self.depth_texture = self.device.create_texture(
                size=size,
                format=wgpu.TextureFormat.depth32float,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
            )
            self.size = size[:2]
            self.camera.aspect = size[0] / size[1]

        proj_matrix, view_matrix = self.camera.get_matrices()
        # .T : le GPU attend les matrices colonne par colonne
        render_params_data = view_matrix.T.tobytes() + proj_matrix.T.tobytes()
        self.device.queue.write_buffer(
            buffer=self.render_params_buffer, data=render_params_data, buffer_offset=0
        )

        command_encoder = self.device.create_command_encoder()

        # --- 1. Compute pass : un pas de simulation pour toutes les particules ---
        compute_pass = command_encoder.begin_compute_pass()
        compute_pass.set_pipeline(self.compute_pipeline)
        compute_pass.set_bind_group(0, self.compute_bind_group)
        # Arrondi au-dessus : le if du shader écarte les threads en trop
        compute_pass.dispatch_workgroups(
            (self.n_particles + WORKGROUP_SIZE - 1) // WORKGROUP_SIZE
        )
        compute_pass.end()

        # --- 2. Render pass : les sphères puis la boîte ---
        # Même encoder : WebGPU garantit que la compute pass est terminée
        # avant que la render pass ne lise particles_buffer
        render_pass = command_encoder.begin_render_pass(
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

        # view + proj : reste en place pour les deux pipelines (même layout)
        render_pass.set_bind_group(0, self.render_params_bind_group)

        render_pass.set_pipeline(self.render_pipeline)
        render_pass.set_vertex_buffer(0, self.vertex_buffer)
        render_pass.set_vertex_buffer(1, self.particles_buffer)
        render_pass.set_index_buffer(self.index_buffer, wgpu.IndexFormat.uint32)
        # index_count indices de la sphère, répétés pour les n_particles instances
        render_pass.draw_indexed(self.index_count, self.n_particles)

        render_pass.set_pipeline(self.box_pipeline)
        render_pass.set_vertex_buffer(0, self.box_vertex_buffer)
        render_pass.set_index_buffer(self.box_index_buffer, wgpu.IndexFormat.uint32)
        render_pass.draw_indexed(self.box_index_count)

        render_pass.end()

        self.device.queue.submit([command_encoder.finish()])

        # Interface dessinée APRÈS la scène, dans sa propre passe (load_op=load :
        # elle garde l'image des particules et dessine par-dessus)
        self.imgui_renderer.render()

    def run(self):
        self.canvas.request_draw(self.loop)
        self.imgui_renderer.set_gui(self.update_gui)
        loop.run()


if __name__ == "__main__":
    App().run()
