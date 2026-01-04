import os

import numpy as np
import pandas as pd

# data = np.random.randint(low=0, high=1, size=(1000, 42))
#
# os.makedirs("data_loader/KDD/",exist_ok=True)
# np.save("data_loader/KDD/Features.npy",data)


import numpy as np

labels = np.random.randint(0, 2, size=(1000,))
os.makedirs("data_loader/NAB/", exist_ok=True)
np.save("data_loader/NAB/Labels.npy", labels)
