#%%
import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
from scipy.special import factorial
import tqdm
from matplotlib.animation import FuncAnimation
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # code_src/
import plot_scripts.hue as hue
import plot_scripts.gif_animation as gif_animation


class CalculateFibreModes:
    def __init__(self, k, n0, b, x, R):
        self.k = k
        self.n0 = n0
        self.b = b
        x = np.asarray(x)
        if x.ndim != 1 or x.size < 2:
            raise ValueError("x must be a one-dimensional coordinate axis with at least two points.")
        self.X, self.Y = np.meshgrid(x, x)
        self.x = self.X

        self.r = np.sqrt(self.X**2 + self.Y**2)
        self.phi = np.arctan2(self.Y, self.X)
        self.R = R
        self.alpha = k * n0/b
        # parts of the LG mode that depend only on the grid, shared by all modes
        self.alf_r2 = self.alpha * self.r**2
        self.gauss = np.exp(-self.alf_r2 / 2)
        # self._exp_ilphi_cache = {}   # l -> exp(i*l*phi), filled on demand
        self.modes = np.array(self.allowed_modes())
        self._precalculate_beta_LG()
        self._precalculate_F_radial()
        self._precalculate_LG_modes()
    def allowed_modes(self):
        """
        Calculate allowed modes for given fibre parameters.
        Return only modes with one polarization (the other polarization has the same modes).
        """
        N_limit = self.alpha * self.R**2 / 2 - 1
        N_max = int(np.ceil(N_limit)) - 1
        modes = []
        for l in range(-N_max, N_max + 1):
            p_max = (N_max - abs(l)) // 2

            for p in range(p_max + 1):
                modes.append((p, l))
        print("Number of allowed modes:",len(modes))
        return modes
    
    def beta_LG(self, p, l):
        """Propagation constant; p, l can be scalars or arrays of equal shape."""
        return np.sqrt(self.k**2 * self.n0**2 - 2 * self.alpha*(2*p + np.abs(l) + 1))

    def K_pl(self, l : int, p : int, alpha : float):
        return np.sqrt(alpha * factorial(p) / (np.pi * factorial( p + abs(l))))

    def F_radial(self, p : int, l : int,r_rad) -> np.ndarray:
        F = self.K_pl(l, p, self.alpha)*(self.alpha*r_rad**2)**(abs(l)/2)*\
                np.exp(-self.alpha*r_rad**2 / 2)*\
                sp.special.eval_genlaguerre(p, abs(l), self.alpha*r_rad**2)
        return F

    # def exp_ilphi(self, l : int) -> np.ndarray:
    #     """exp(i*l*phi); computed once per l, then reused from the cache."""
    #     l = int(l)
    #     if l not in self._exp_ilphi_cache:
    #         self._exp_ilphi_cache[l] = np.exp(1j * l * self.phi)
    #     return self._exp_ilphi_cache[l]

    # def LG_mode(self,p : int, l : int) -> np.ndarray:
    #     N = 2*p + abs(l)
    #     if N>=self.alpha*self.R**2/2-1:
    #         raise ValueError(f"Mode (l={l}, p={p}) is not guided for the given parameters.",
    #                         f"{self.alpha=:.3f}, {self.R=:.3f}, {N=}")
        
    #     C = self.K_pl(l, p, self.alpha)

    #     psi_LG = C*self.alf_r2**(abs(l)/2)*\
    #             self.gauss*\
    #             sp.special.eval_genlaguerre(p, abs(l), self.alf_r2)*\
    #             self.exp_ilphi(l)
    #     return psi_LG

    def _precalculate_beta_LG(self):
        p, l = self.modes[:, 0], self.modes[:, 1]
        self.beta_LG_values = self.beta_LG(p, l)
        print("Finished calculating Betas")

    def _precalculate_F_radial(self,Nr=20000):
        self.r_rad = np.linspace(0, 1.5*self.R, Nr)
        self.F_radial_values = np.empty((len(self.modes), Nr))
        for mode_idx, (p, l) in enumerate(self.modes):
            self.F_radial_values[mode_idx] = self.F_radial(p, l, self.r_rad)
        self.rdF_radial_values = self.r_rad * np.gradient(self.F_radial_values, self.r_rad, axis=1)
        print("Finished calculating radial parts of LG modes")

    def _precalculate_LG_modes(self):
        self.LG_modes = np.empty((*self.x.shape, len(self.modes)), dtype=complex)
        index = {(int(p), int(l)): i for i, (p, l) in enumerate(self.modes)}   # (p, l) -> sloupec v LG_modes

        u = self.alf_r2                          # u = alpha r^2
        sqrt_u = np.sqrt(u)
        exp_iphi = np.exp(1j * self.phi)
        u_pow = self.gauss.copy()                # u^{|l|/2} e^{-u/2}, zacina |l| = 0
        exp_ilphi = np.ones_like(exp_iphi)       # e^{i|l|phi}, zacina |l| = 0

        l_max = int(np.abs(self.modes[:, 1]).max())
        for l in tqdm.tqdm(range(l_max + 1), desc="Calculating LG modes"):   # l = |l|
            L_prev = np.zeros_like(u)            # L_{-1}
            L = np.ones_like(u)                  # L_0
            p = 0
            while (p, l) in index:               # vsechna p, ktera jsou vedena
                if p > 0:                        # rekurence: L_p z L_{p-1} a L_{p-2}
                    L_prev, L = L, ((2*p - 1 + l - u) * L - (p - 1 + l) * L_prev) / p
                radial = self.K_pl(l, p, self.alpha) * u_pow * L
                self.LG_modes[..., index[(p, l)]] = radial * exp_ilphi
                if l > 0:                        # psi_{p,-l}: stejna radialni cast, sdruzena faze
                    self.LG_modes[..., index[(p, -l)]] = radial * np.conj(exp_ilphi)
                p += 1
            u_pow *= sqrt_u                      # u^{|l|/2} -> u^{(|l|+1)/2}
            exp_ilphi *= exp_iphi                # e^{i|l|phi} -> e^{i(|l|+1)phi}
        print("Finished calculating LG modes")



class OperatorPropagation:
    def __init__(self, fibre : CalculateFibreModes, E_minus, E_plus):
        """
        Simulations of propagation of a circularly polarized vector field in a GRIN fibre
        """
        self.fibre = fibre
        self.E_minus = E_minus
        self.E_plus = E_plus
        self.N = len(fibre.modes)
        self.c_in = self.c_in_vec()
        self.op_B2()
        self.calculate_eigens()

    def op_B2_0(self):
        b2_0 = self.fibre.beta_LG_values**2
        return np.diag(np.concatenate([b2_0, b2_0])) #2N x 2N diagnoal matrix with beta values on diagonal, twice for each polarization

    def op_Gij(self):
        l = self.fibre.modes[:,1]
        l2 = np.concatenate([l,l])
        sigma2 = np.concatenate([-np.ones(self.N), np.ones(self.N)])

        J = l2 + sigma2
        mask = J[:,None] == J[None, :]
        Gij = np.zeros((2*self.N, 2*self.N))
        for i, j in tqdm.tqdm(np.argwhere(mask), desc="Calculating Gij"):
            n_i, n_j = i % self.N, j % self.N
            integrand = self.fibre.r_rad*\
                (self.fibre.rdF_radial_values[n_i]-\
                l2[i]*sigma2[i]*\
                self.fibre.F_radial_values[n_i])*\
                (self.fibre.F_radial_values[n_j])
            Gij[i, j] = 2*np.pi/self.fibre.b**2 * np.trapezoid(integrand, self.fibre.r_rad)
        self.Gij = Gij
        return Gij

    def op_B2(self):
        B2_0 = self.op_B2_0()
        Gij = self.op_Gij()
        self.B2 = B2_0 + Gij
        return self.B2

    def c_in_vec(self):
        dx = self.fibre.x[0, 1] - self.fibre.x[0, 0]

        self.c_minus = np.einsum("ijk,ij->k",np.conj(self.fibre.LG_modes),self.E_minus)*(dx)**2
        self.c_plus = np.einsum("ijk,ij->k",np.conj(self.fibre.LG_modes),self.E_plus)*(dx)**2
        self.c_in = np.concatenate([self.c_minus, self.c_plus])   # 0..N-1: sigma=-1, N..2N-1: sigma=+1
        return self.c_in

    def calculate_eigens(self):
        beta2, self.V = np.linalg.eig(self.B2)        # B^2 V = V Lambda, sloupec V[:, k] je mod vlakna k
        self.beta = np.sqrt(beta2.astype(complex))    # propagacni konstanty beta_k
        self.a = np.linalg.solve(self.V, self.c_in)   # V a = c_in  ->  sily modu a_k

    def calculate_field(self, z):
        a_z = self.a * np.exp(1j * self.beta * z)     # a_k(z) = a_k exp(i beta_k z)
        c_z = self.V @ a_z                            # c(z) = V a(z), cely vektor delky 2N
        E_minus_z = np.einsum("ijk,k->ij", self.fibre.LG_modes, c_z[:self.N])   # sigma=-1
        E_plus_z  = np.einsum("ijk,k->ij", self.fibre.LG_modes, c_z[self.N:])   # sigma=+1
        return E_minus_z, E_plus_z



# %%
x = np.linspace(-55, 55, 400) #um
X,Y = np.meshgrid(x,x)
# fiber
NA = 0.2
b = 120 #um
R = 50 #um; core-boundary guide for the plots, independent of b
n0 = NA*b/R
lam = 0.532 #um
k = 2*np.pi/lam



Fmodes = CalculateFibreModes(k, n0, b, x, R)
#%%
# plane wave:
theta = np.deg2rad(5)
phi_k = np.deg2rad(0)
kx = k*np.sin(theta)*np.cos(phi_k)
ky = k*np.sin(theta)*np.sin(phi_k)

field = np.exp(1j* (kx*X+ky*Y))
Em = field
Ep = field #initial field

propagator = OperatorPropagation(Fmodes, Em, Ep)
#%%
zf = 13*np.pi*b/2
# z_rot = np.deg2rad(90)*2*k*n0*b**2

E_mz, E_pz = propagator.calculate_field(zf)
#%%

hue.plot_polarization(E_mz, E_pz, R=R, x=x)
plt.show()
hue.plot_hue_amplitude(E_mz, R=R, x=x, cmap="hsv", true_intensity=False)
plt.show()
hue.plot_hue_amplitude(E_pz, R=R, x=x, cmap="hsv", true_intensity=False)
plt.show()
hue.plot(E_mz,R,x=x)
plt.show()

# %%
