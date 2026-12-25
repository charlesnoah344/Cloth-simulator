// Même ordre que render_params_data dans cloth.py : 64 + 64 + 16 = 144 octets
struct RenderParams {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    sphere: vec4<f32>,      // xyz = centre, w = rayon (dessiné, sans la marge)
};

@group(0) @binding(0) var<uniform> params: RenderParams;

// Éclairage diffus (Lambert) avec une lumière directionnelle fixe
fn lambert(normal: vec3<f32>) -> f32 {
    let light_dir = normalize(vec3<f32>(-1.0, 1.0, 1.0));
    return clamp(dot(light_dir, normalize(normal)), 0.15, 1.0);
}

// ------------------------------------------------------------------
// Tissu : chaque particule est directement un sommet (step_mode = vertex)
// ------------------------------------------------------------------

struct ClothInput {
    @location(0) position: vec4<f32>,
    @location(1) normal: vec4<f32>,         // calculée par cloth.wgsl
};

struct ClothOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
};

@vertex
fn vs_cloth(in: ClothInput) -> ClothOutput {
    // Les positions sont déjà dans le repère du monde : pas de matrice model
    var out: ClothOutput;
    out.clip = params.proj * params.view * vec4<f32>(in.position.xyz, 1.0);
    out.normal = in.normal.xyz;
    return out;
}

@fragment
fn fs_cloth(in: ClothOutput, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    // Vu de l'envers, la face visible a la normale opposée
    let normal = select(-in.normal, in.normal, front);
    return vec4<f32>(vec3<f32>(0.2, 0.35, 0.65) * lambert(normal), 1.0);
}

// Mode filaire : même vertex shader (vs_cloth), couleur des arêtes
@fragment
fn fs_wire() -> @location(0) vec4<f32> {
    return vec4<f32>(0.1, 0.1, 0.1, 1.0);
}

// ------------------------------------------------------------------
// Sphère : maillage de rayon 1, placé et mis à l'échelle ici
// ------------------------------------------------------------------

struct SphereOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
};

@vertex
fn vs_sphere(@location(0) position: vec3<f32>) -> SphereOutput {
    let world = params.sphere.xyz + params.sphere.w * position;

    var out: SphereOutput;
    out.clip = params.proj * params.view * vec4<f32>(world, 1.0);
    // Sphère de rayon 1 centrée en 0 : la normale est la position elle-même
    out.normal = position;
    return out;
}

@fragment
fn fs_sphere(in: SphereOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(vec3<f32>(0.8, 0.3, 0.2) * lambert(in.normal), 1.0);
}
