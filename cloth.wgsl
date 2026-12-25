struct Particle {
    position: vec4<f32>,
    velocity: vec4<f32>,
    normal: vec4<f32>,      // pour l'éclairage dans render.wgsl
};

struct Spring {
    neighbor: i32,          // -1 : pas de ressort dans cette case
    rest_length: f32,
};

// Même ordre que Params.to_array() dans cloth.py
struct SimParams {
    gravity: vec4<f32>,
    sphere: vec4<f32>,      // xyz = centre, w = rayon de collision
    k_struct: f32,
    k_shear: f32,
    k_bend: f32,
    c_d: f32,
    k_c: f32,
    c_f: f32,
    c_air: f32,
    mass: f32,
    dt: f32,
};

const SPRINGS_PER_VERTEX = 12u;

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> particles_in: array<Particle>;
@group(0) @binding(2) var<storage, read_write> particles_out: array<Particle>;
@group(0) @binding(3) var<storage, read> springs: array<Spring>;

// Cases 0-3 : structural, 4-7 : shear, 8-11 : bend (cf. SPRING_OFFSETS)
fn stiffness(slot: u32) -> f32 {
    switch slot / 4u {
        case 0u: { return params.k_struct; }
        case 1u: { return params.k_shear; }
        default: { return params.k_bend; }
    }
}

// Somme des F_s (Hooke) et F_d (amortissement) des ressorts du sommet i
fn spring_forces(i: u32, x: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    var force = vec3<f32>(0.0);
    for (var slot = 0u; slot < SPRINGS_PER_VERTEX; slot++) {
        let spring = springs[i * SPRINGS_PER_VERTEX + slot];
        if (spring.neighbor < 0) {
            continue;
        }
        let neighbor = particles_in[spring.neighbor];

        let d = neighbor.position.xyz - x;
        let l = length(d);
        let u = d / l;                                  // de i vers le voisin
        let delta_l = l - spring.rest_length;
        let v_s = dot(neighbor.velocity.xyz - v, u);    // vitesse d'allongement

        force += stiffness(slot) * delta_l * u;         // F_s = -k Δl, vue depuis i
        force += params.c_d * v_s * u;                  // F_d = -c_d v_s, vue depuis i
    }
    return force;
}

// F_c + F_f si le sommet pénètre dans la sphère, 0 sinon.
// r_o : résultante des autres forces (sans le contact)
fn sphere_forces(x: vec3<f32>, v: vec3<f32>, r_o: vec3<f32>) -> vec3<f32> {
    let radius = params.sphere.w;
    let to_x = x - params.sphere.xyz;
    let dist = length(to_x);
    if (dist >= radius) {
        return vec3<f32>(0.0);
    }

    let n = to_x / dist;                                // 1_n
    let d = (radius - dist) * n;                        // profondeur de pénétration
    let f_c = params.k_c * d;                           // F_c = k_c d

    // Frottement du cours, en ajoutant à R_ot la force qui arrêterait le
    // glissement en un pas (m v_t / dt) : un sommet qui adhère reste immobile
    let v_t = v - dot(v, n) * n;
    let r_on = dot(r_o, n) * n;
    let r_ot = r_o - r_on + params.mass * v_t / params.dt;
    let r_ot_len = length(r_ot);
    if (r_ot_len < 1e-6) {
        return f_c;
    }
    let t = r_ot / r_ot_len;                            // 1_t
    let f_f = -min(r_ot_len, params.c_f * length(r_on)) * t;

    return f_c + f_f;
}

// Position du voisin dans la case slot, ou du sommet lui-même au bord du tissu
fn neighbor_position(i: u32, slot: u32) -> vec3<f32> {
    let j = springs[i * SPRINGS_PER_VERTEX + slot].neighbor;
    if (j < 0) {
        return particles_in[i].position.xyz;
    }
    return particles_in[j].position.xyz;
}

// Normale lissée, à partir des 4 voisins structural (cases 0 à 3)
fn vertex_normal(i: u32) -> vec3<f32> {
    let right = neighbor_position(i, 0u);
    let left = neighbor_position(i, 1u);
    let down = neighbor_position(i, 2u);
    let up = neighbor_position(i, 3u);
    return normalize(cross(down - up, right - left));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&particles_in)) {
        return;
    }

    let x_p = particles_in[i].position.xyz;
    let v_p = particles_in[i].velocity.xyz;

    let f_g = params.mass * params.gravity.xyz;
    let f_air = -params.c_air * v_p;
    let r_o = f_g + f_air + spring_forces(i, x_p, v_p);
    let r = r_o + sphere_forces(x_p, v_p, r_o);

    let v_c = v_p + params.dt * r / params.mass;
    let x_c = x_p + params.dt * v_c;

    particles_out[i] = Particle(
        vec4<f32>(x_c, 1.0),
        vec4<f32>(v_c, 0.0),
        vec4<f32>(vertex_normal(i), 0.0),
    );
}
