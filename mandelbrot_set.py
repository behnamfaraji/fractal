#%%

import numpy as np
import matplotlib.pyplot as plt

#%% UDFs
def mandelbrot(xmin=-2.5, xmax=1.0, ymin=-1.25, ymax=1.25, 
               width=800, height=800, max_iter=100):
    """
    Returns a 2D array of iteration counts for the Mandelbrot set.
    """
    # create grid in complex plane
    real = np.linspace(xmin, xmax, width)
    imag = np.linspace(ymin, ymax, height)
    C = real[np.newaxis, :] + 1j * imag[:, np.newaxis]
    
    Z = np.zeros_like(C, dtype=complex)
    it_counts = np.zeros(C.shape, dtype=int)
    
    mask = np.ones(C.shape, dtype=bool)
    
    for k in range(max_iter):
        Z[mask] = Z[mask]**2 + C[mask]
        escaped = np.abs(Z) > 2
        newly_escaped = escaped & mask
        it_counts[newly_escaped] = k
        mask &= ~escaped

    return it_counts

def plot_mandelbrot():
    it_counts = mandelbrot(max_iter=200)
    plt.figure(figsize=(6, 6))
    plt.imshow(it_counts, extent=(-2.5, 1, -1.25, 1.25), origin='lower')
    plt.xlabel("Re(c)")
    plt.ylabel("Im(c)")
    plt.title("Mandelbrot Set")
    plt.colorbar(label="Escape iteration")
    plt.show()

#%% main
plot_mandelbrot()
# %%
