from dataclasses import dataclass, field
import time
from imgui_bundle import imgui  # Avant rendercanvas (cf. cours)
from rendercanvas.auto import RenderCanvas, loop
from wgpu.utils.imgui import ImguiRenderer
import wgpu
import numpy as np
from camera import Camera

# ============================================================
# FIXÉS AU LANCEMENT : ils déterminent la taille des buffers
# ============================================================
GRID_N       = 40       # sommets par côté
CLOTH_SIZE   = 3.0      # côté du tissu (m)
CLOTH_HEIGHT = 1.5      # hauteur de départ (m)
FRAME_DT     = 1 / 60   # temps simulé par image (s)

# ============================================================
# MODIFIABLES EN DIRECT : imgui change ces valeurs pendant l'exécution
# ============================================================
@dataclass
class Params:
    # --- Envoyés au compute shader (struct SimParams) ---
    gravity:       list[float] = field(default_factory=lambda: [0.0, -9.81, 0.0])
    sphere_center: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    sphere_radius: float = 1.0
    margin:        float = 0.02     # rayon de collision = sphere_radius + margin
    k_struct:      float = 500.0
    k_shear:       float = 250.0
    k_bend:        float = 50.0
    c_d:           float = 0.5      # amortissement des ressorts
    k_c:           float = 2000.0   # raideur du contact
    c_f:           float = 0.5      # coefficient de frottement
    mass:          float = 0.01     # masse d'un sommet (kg)
    # --- Côté CPU uniquement (jamais envoyés au GPU) ---
    substeps:      int  = 10        # pas de simulation par image
    paused:        bool = False

    def to_array(self) -> np.ndarray:
        """Même ordre que struct SimParams dans cloth.wgsl : 16 float32 = 64 octets."""
        dt = FRAME_DT / self.substeps
        return np.array([
            *self.gravity, 0.0,                                      # gravity : vec4
            *self.sphere_center, self.sphere_radius + self.margin,   # sphere  : vec4
            self.k_struct, self.k_shear, self.k_bend, self.c_d,
            self.k_c, self.c_f, self.mass, dt,
        ], dtype=np.float32)


class App:
    def __init__(self):
        self.params = Params()
        self.init_window()

        self.camera = Camera(45, 1024 / 768, 0.1, 100, 8, np.pi / 4, np.pi / 4)
        self.canvas.add_event_handler(
            self.process_event, "pointer_up", "pointer_down", "pointer_move", "wheel"
        )  # type: ignore

        self.last_time = time.perf_counter()
        self.frame_time = 0.0  # temps mesuré entre les deux dernières images (s)

        # Après context.configure() : Imgui réutilise le même format d'écran
        self.imgui_renderer = ImguiRenderer(self.device, self.canvas)

    def init_window(self):
        """GPU, fenêtre, et contexte wgpu de la fenêtre."""
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        self.device = adapter.request_device_sync()

        self.canvas = RenderCanvas(
            size=(1024, 768),
            title="Tissu",
            update_mode="continuous",
            max_fps=60,
        )
        self.context = self.canvas.get_wgpu_context()
        # Gardé dans self : les render pipelines en auront besoin
        self.render_texture_format = self.context.get_preferred_format(self.device.adapter)
        self.context.configure(device=self.device, format=self.render_texture_format)

        self.size = (0, 0)  # taille de la depth texture actuelle (créée dans loop)

    def update_gui(self):
        """Décrit l'interface. Appelée à chaque image par imgui_renderer.render()."""
        p = self.params
        log = imgui.SliderFlags_.logarithmic   # pratique pour les raideurs (1 à 10 000)
        # Largeur de départ (hauteur 0 = ajustée au contenu) ; redimensionnable ensuite
        imgui.set_next_window_size((340, 0), imgui.Cond_.once)
        imgui.begin("Parametres", None)
        imgui.text(f"Frame time : {self.frame_time * 1000:.2f} ms")

        imgui.separator_text("Ressorts")
        _, p.k_struct = imgui.slider_float("k structural", p.k_struct, 1.0, 10000.0, flags=log)
        _, p.k_shear  = imgui.slider_float("k shear",      p.k_shear,  0.0, 10000.0, flags=log)
        _, p.k_bend   = imgui.slider_float("k bend",       p.k_bend,   0.0, 10000.0, flags=log)
        _, p.c_d      = imgui.slider_float("c_d",          p.c_d,      0.0, 5.0)
        _, p.mass     = imgui.slider_float("masse",        p.mass,     0.001, 0.1, "%.4f", log)

        imgui.separator_text("Sphere")
        _, p.sphere_center = imgui.slider_float3("centre", p.sphere_center, -2.0, 2.0)
        _, p.sphere_radius = imgui.slider_float("rayon",   p.sphere_radius, 0.1, 2.0)
        _, p.margin        = imgui.slider_float("marge",   p.margin, 0.0, 0.1)
        _, p.k_c = imgui.slider_float("k_c contact",    p.k_c, 10.0, 10000.0, flags=log)
        _, p.c_f = imgui.slider_float("c_f frottement", p.c_f, 0.0, 2.0)

        imgui.separator_text("Simulation")
        _, p.gravity  = imgui.slider_float3("gravite", p.gravity, -20.0, 20.0)
        _, p.substeps = imgui.slider_int("sous-pas",  p.substeps, 1, 50)
        _, p.paused   = imgui.checkbox("Pause", p.paused)
        imgui.end()

    def process_event(self, event):
        self.camera.process_event(event)

    def render(self, encoder, screen_texture):
        """Efface l'écran (couleur + profondeur). Rien à dessiner pour l'instant."""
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
        render_pass.end()

    def loop(self):
        # Temps réel entre deux images : seulement affiché
        # (la physique utilisera un dt fixe, cf. Params.to_array)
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

        encoder = self.device.create_command_encoder()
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
