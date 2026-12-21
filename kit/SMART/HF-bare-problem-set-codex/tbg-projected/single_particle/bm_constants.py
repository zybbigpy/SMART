import numpy as np

# initialize useful matrices/variables
omega = np.exp(2 * np.pi * 1j / 3)
omegac = np.exp(-2 * np.pi * 1j / 3)
sx = np.array([[0, 1], [1, 0]])
syc = np.array([[0, 1j], [-1j, 0]])
bG1 = 1/2*np.array([3,np.sqrt(3)]) #monolayer RLV, with kD scaled out
bG2 = 1/2*np.array([3,-np.sqrt(3)])

# fundamental constants
CCa = 1.42 * 10 ** -10  # C-C distance in m
vkD = 9.905  # v_0 * hbar * k_dirac in eV
kD = 4 * np.pi / (3 * np.sqrt(3) * CCa) # k_dirac in m^-1
vhbar = vkD/kD # v_0 * hbar in eV m
Poisson = 0.16 #Poisson ratio of graphene
Beta = 3.14 #strain hopping parameter
