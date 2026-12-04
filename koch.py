#%% imports

import numpy as np
import matplotlib.pyplot as plt

#%% koch curve function

def koch_curve(p1, p2, depth):
    """
    Returns list of points for Koch curve between p1 and p2.
    p1, p2 : complex numbers or 2D points
    depth  : recursion depth
    """
    if depth == 0:
        return [p1, p2]
    
    p1 = complex(p1)
    p2 = complex(p2)
    
    # divide into thirds
    one_third = p1 + (p2 - p1) / 3
    two_third = p1 + 2 * (p2 - p1) / 3
    
    # peak point (equilateral triangle)
    peak = one_third + (two_third - one_third) * complex(0.5, np.sqrt(3)/2)
    
    # recursively build
    seg1 = koch_curve(p1, one_third, depth-1)
    seg2 = koch_curve(one_third, peak, depth-1)
    seg3 = koch_curve(peak, two_third, depth-1)
    seg4 = koch_curve(two_third, p2, depth-1)
    
    # stitch, avoid duplicating end points
    return seg1[:-1] + seg2[:-1] + seg3[:-1] + seg4

def plot_koch(depth=4):
    p1 = 0 + 0j
    p2 = 1 + 0j
    points = koch_curve(p1, p2, depth)
    xs = [p.real for p in points]
    ys = [p.imag for p in points]

    plt.figure(figsize=(8, 3))
    plt.plot(xs, ys)
    plt.axis("equal")
    plt.axis("off")
    plt.title(f"Koch Curve (depth={depth})")
    plt.show()
    
#%% main
plot_koch(depth=5)