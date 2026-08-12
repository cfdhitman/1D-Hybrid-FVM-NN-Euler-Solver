import os
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "True"
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np 
import NN_test as nnt
import equinox as eqx

NUM_POINTS = 200
TIME_STEPS = 800
N_STEPS = 10
GAMMA = 1.4
DT = 0.00025
EPS = 1e-6
MODEL_PATH = 'trained_MLP_model.eqx'

MLP = nnt.neural_network(in_size=6, out_size=3, hidden_size=64, layer_num=4, key=jax.random.PRNGKey(42))
MLP = eqx.tree_deserialise_leaves(MODEL_PATH, MLP)

x = jnp.linspace(0,1,NUM_POINTS)
dx = x[1] - x[0]
dt = DT

rho, u, E, p = nnt.field_initialization(x)
rho_pred, u_pred, E_pred, p_pred = nnt.simulate_hybrid(MLP, rho, u, p, E, dx, dt, steps = 800)

LW_data = np.load("LW_test_data.npz")
LF_data = np.load("LF_test_data.npz")
MUSCL_data = np.load("MUSCL_test_data.npz")



plt.rcParams.update({'font.size': 24})
plt.rcParams.update({'font.family': 'Times New Roman'})

plt.figure(figsize=(10, 10))
plt.subplot(3,1,1)
plt.plot(x, rho_pred, 'r-', label=r"FVM-NN $\rho$", linewidth=2)
plt.plot(LF_data['x'], LF_data['rho'], 'g:', label=r"LF $\rho$", linewidth=2)
plt.plot(LW_data['x'], LW_data['rho'], 'b-.', label=r"LW $\rho$", linewidth=2)
plt.plot(MUSCL_data['x'], MUSCL_data['rho'], 'k--', label=r"MUSCL $\rho$", linewidth=2)
plt.xlabel("x")
plt.xlim(0, 1)
plt.ylabel(r"$\rho$")
plt.legend()
plt.grid(True)
#plt.show()


plt.subplot(3,1,2)
plt.plot(x, p_pred, 'r-', label=r"FVM-NN $p$", linewidth=2)
plt.plot(LF_data['x'], LF_data['p'], 'g:', label=r"LF $p$", linewidth=2)
plt.plot(LW_data['x'], LW_data['p'], 'b-.', label=r"LW $p$", linewidth=2)
plt.plot(MUSCL_data['x'], MUSCL_data['p'], 'k--', label=r"MUSCL $p$", linewidth=2)
plt.xlabel("x")
plt.xlim(0, 1)
plt.ylabel(r"$p$")
plt.legend()
plt.grid(True)

plt.subplot(3,1,3)
plt.plot(x, u_pred, 'r-', label=r"FVM-NN $u$", linewidth=2)
plt.plot(LF_data['x'], LF_data['u'], 'g:', label=r"LF $u$", linewidth=2)
plt.plot(LW_data['x'], LW_data['u'], 'b-.', label=r"LW $u$", linewidth=2)
plt.plot(MUSCL_data['x'], MUSCL_data['u'], 'k--', label=r"MUSCL $u$", linewidth=2)
plt.xlabel("x")
plt.xlim(0, 1)
plt.ylabel(r"$u$")
plt.legend()
plt.grid(True)
plt.show()