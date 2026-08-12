import os
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np 
# import Euler_solver as es
import equinox as eqx
import optax

jax.config.update("jax_enable_x64", True)

NUM_POINTS = 200
TIME_STEPS = 800
N_STEPS = 10
GAMMA = 1.4
DT = 0.00025
EPS = 1e-6


class neural_network(eqx.Module):

    MLP : eqx.nn.MLP

    def __init__(self, in_size, out_size, hidden_size, layer_num, key):
            self.MLP = eqx.nn.MLP(
                in_size = in_size,
                out_size = out_size,
                width_size = hidden_size,
                depth = layer_num,
                activation = jax.nn.tanh,           # For hidden layers
                final_activation = jax.nn.sigmoid,  # For output layer 
                key = key
            )

    def __call__(self, dr1, dr2, du1, du2, dp1, dp2):
        input_vec = jnp.stack([dr1, dr2, du1, du2, dp1, dp2])
        return self.MLP(input_vec)

    # def __init__(self, in_size, out_size, num_layers, element):

def get_training_data():
    data = np.load("euler_exact_data.npz")
    x_ref = data["x"]
    t_ref = data["t"]
    U = data["U"]
    rho_ref = U[:, :, 0]
    u_ref = U[:, :, 1]
    p_ref = U[:, :, 2]
    E_ref = U[:, :, 3]

    return x_ref, t_ref, rho_ref, u_ref, p_ref, E_ref


def get_conserved_variables(rho, u, p):
        E = p / (GAMMA - 1.0) + 0.5 * rho * u ** 2
        return jnp.stack([rho, rho * u, E], axis=1)

def get_primitive_variables(U):
    rho = U[:, 0]
    u = U[:, 1] / rho
    E = U[:, 2]
    p = (GAMMA - 1.0) * (E - 0.5 * rho * u ** 2)
    return rho, u, E, p

def field_initialization(x):
    rho = jnp.where(x < 0.5, 1.0, 0.125)
    u = jnp.where(x < 0.5, 0.0, 0.0)
    p = jnp.where(x < 0.5, 1.0, 0.1)
    E = p / (GAMMA - 1.0) + 0.5 * rho * u ** 2
    return rho, u, E, p

def get_interface_gradients(phi):
    # Pad 1 ghost cell on each boundary 
    phi_pad = jnp.pad(phi, (1, 1), mode='edge')
    d_L = phi_pad[1:-2] - phi_pad[0:-3]
    d_R = phi_pad[2:-1] - phi_pad[1:-2]
    avg = (jnp.abs(phi_pad[1:-2]) + jnp.abs(phi_pad[2:-1])) * 0.5 + 1e-6
    return d_L / avg, d_R / avg

def compute_fluxes(rho, u, E, p, dx, dt):
    def update_U(rho, u, E):
        return jnp.stack([rho, rho * u, E], axis=1)

    def update_F(rho, u, E, p):
        return jnp.stack([rho * u, rho * u**2 + p, u * (E + p)], axis=1)

    U = update_U(rho, u, E)
    F = update_F(rho, u, E, p)
    C = jnp.abs(u) + jnp.sqrt(GAMMA * p / rho)
    CC = jnp.stack([C[:-1], C[1:]], axis=1)
    C = jnp.max(CC, axis=1).reshape(-1, 1)

    LF_flux = 0.5 * (F[:-1, :] + F[1:, :]) - 0.5 * C * (U[1:, :] - U[:-1, :])

    U1 = 0.5 * (U[:-1, :] + U[1:, :]) - 0.5 * dt / dx * (F[1:, :] - F[:-1, :])
    rho_mid, u_mid, E_mid, p_mid = get_primitive_variables(U1)
    LW_flux = update_F(rho_mid, u_mid, E_mid, p_mid)

    return LF_flux, LW_flux


def single_step(MLP, carry, dx, dt):

        rho, u, E, p = carry
        U_old = get_conserved_variables(rho, u, p)

        d_rho_L, d_rho_R = get_interface_gradients(rho)
        d_u_L, d_u_R = get_interface_gradients(u)
        d_p_L, d_p_R = get_interface_gradients(p)

        theta = jax.vmap(MLP)(d_rho_L, d_rho_R, d_u_L, d_u_R, d_p_L, d_p_R)

        LF_flux, LW_flux = compute_fluxes(rho, u, E, p, dx, dt)

        F_hybrid = theta * LF_flux + (1.0 - theta) * LW_flux

        d_F = F_hybrid[1:, :] - F_hybrid[:-1, :]

        U_new = U_old[1:-1] - dt / dx  * d_F

        rho_new, u_new, E_new, p_new = get_primitive_variables(U_new)
        rho_new = jnp.pad(rho_new, (1, 1), mode='edge')
        u_new = jnp.pad(u_new, (1, 1), mode='edge')
        E_new = jnp.pad(E_new, (1, 1), mode='edge')
        p_new = jnp.pad(p_new, (1, 1), mode='edge')

        new_carry = (rho_new, u_new, E_new, p_new)

        return new_carry


def simulate_hybrid(MLP, rho_init, u_init, p_init, E_init, dx, dt, steps = TIME_STEPS):
        def scan_fn(carry, _):
            new_carry = single_step(MLP, carry, dx, dt)
            return new_carry, None

        init_carry = (rho_init, u_init, E_init, p_init)
        final_carry, _ = jax.lax.scan(scan_fn, init_carry, None, length=steps)
        return final_carry  

def loss_function(MLP, rho, u, E, p, rho_ref, u_ref, E_ref, p_ref, dx, dt):

    rho_final, u_final, E_final, p_final = simulate_hybrid(MLP, rho, u, p, E, dx, dt, steps=TIME_STEPS)

    loss_rho = jnp.mean((rho_final - rho_ref[-1, :]) ** 2)
    loss_u = jnp.mean((u_final - u_ref[-1, :]) ** 2)
    loss_E = jnp.mean((E_final - E_ref[-1, :]) ** 2)
    loss_p = jnp.mean((p_final - p_ref[-1, :]) ** 2)

    total_loss = loss_rho + loss_u + loss_E + loss_p
  
    return total_loss

@eqx.filter_jit
def training_function(MLP, rho, u, E, p, rho_ref, u_ref, E_ref, p_ref, dx, dt, optimizer, opt_state):
    loss_value, grads = eqx.filter_value_and_grad(loss_function)(MLP, rho, u, E, p, rho_ref, u_ref, E_ref, p_ref, dx, dt)
    updates, opt_state = optimizer.update(grads, opt_state, MLP)
    MLP = eqx.apply_updates(MLP, updates)
    return MLP, opt_state, loss_value

    

if __name__ == "__main__":

    x = jnp.linspace(0,1,NUM_POINTS)
    dx = x[1] - x[0]
    dt = DT

    rho, u, E, p = field_initialization(x)
    x_ref, t_ref, rho_ref, u_ref, p_ref, E_ref = get_training_data()

    # LF_flux, LW_flux = es.time_intergration(rho, u, E, p, dx, dt)

    key = jax.random.PRNGKey(42)
    MLP = neural_network(in_size = 6, out_size = 3, hidden_size = 64, layer_num = 4, key = jax.random.PRNGKey(0))

    optimizer = optax.adam(learning_rate=1e-3)
    opt_state = optimizer.init(eqx.filter(MLP, eqx.is_array))

    NUMBER_EPOCH = 500

    for epoch in range(NUMBER_EPOCH + 1):

        MLP, opt_state, loss = training_function(MLP, rho, u, E, p, rho_ref, u_ref, E_ref, p_ref, dx, dt, optimizer, opt_state)

        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.6f}")


    MODEL_PATH = 'trained_MLP_model.eqx'
    eqx.tree_serialise_leaves(MODEL_PATH, MLP)

    # rho, u, E, p = field_initialization(x)
    # rho_pred, u_pred, E_pred, p_pred = simulate_hybrid(MLP, rho, u, p, E, dx, dt)

    # plt.plot(x, rho_pred, 'b--', label="NN-Hybrid Density (rho)", linewidth=2)
    # plt.plot(x, u_pred, 'g--', label="NN-Hybrid Velocity (u)", linewidth=2)
    # plt.plot(x, p_pred, 'r--', label="NN-Hybrid Pressure (p)", linewidth=2)

    # plt.plot(x_ref, rho_ref[-1, :], 'b-', label="Exact Density")
    # plt.plot(x_ref, u_ref[-1, :], 'g-', label="Exact Velocity")
    # plt.plot(x_ref, p_ref[-1, :], 'r-', label="Exact Pressure")

    # plt.title(f"Sod Shock Tube: NN Hybrid Solver vs Exact (t={TIME_STEPS * DT:.3f}s)")
    # plt.xlabel("x")
    # plt.legend()
    # plt.grid(True)
    # plt.show()
