import numpy as np


for i in range(4):
    for j in range(4):
        
        displacement = np.abs(i - j)
        if displacement >= 3:
            displacement = 1
        # displacement = np.abs(displacement)
        # displacement = (i - j - 4) % 4

        print(f"{i+1}, {j+1} {displacement=}")