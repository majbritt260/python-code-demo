import numpy as np
import matplotlib.pyplot as plt
import os

class CompareLists:
    """
    Class for comparing energy histograms from two files and plotting their ratio.
    Returns: np.ndarray
    """
    def __init__(self, filepaths, labels, energylim = (0, 4000), bin_size = 50):
        """
        filepaths --> list of two file paths
        labels    --> list of two corresponding labels
        energylim --> energy filter (lower, upper)
        bin_size  --> bin size in eV
        """
        assert len(filepaths) == 2 and len(labels) == 2, "must provide two filepaths and two labels"
        assert all(isinstance(f, str) for f in filepaths), "filepaths must be strings"
        assert all(isinstance(l, str) for l in labels), "labels must be strings"

        self.filepaths = filepaths
        self.labels = labels
        self.energylim = energylim
        self.bin_size = bin_size
        self.data_cache = {}

    def load_energy_data(self, path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} does not exist")

        if path in self.data_cache:
            return self.data_cache[path]

        with open(path, "r") as f:
            header = f.readline().strip().split("\t")
            lines = f.readlines()[1:]  # skip header
            data = np.array([line.strip().split("\t") for line in lines], dtype = float)
            energy_col = header.index("Energy_eV")
            energy = data[:, energy_col]

        lower, upper = self.energylim
        energy = energy[(energy >= lower) & (energy <= upper)]
        self.data_cache[path] = energy
        return energy

    def plot_ratio(self, ax = None):
        if ax is None:
            fig, ax = plt.subplots(figsize = (8, 3))

        ax.axhline(y = 1, color = "C3", ls = "--", lw = 1)

        energy1 = self.load_energy_data(self.filepaths[0])
        energy2 = self.load_energy_data(self.filepaths[1])

        lower, upper = self.energylim
        bins = np.arange(lower, upper + 1, self.bin_size)

        hist1, _ = np.histogram(energy1, bins=bins, density=True)
        hist2, _ = np.histogram(energy2, bins=bins, density=True)

        ratio = np.divide(hist2, hist1, out = np.zeros_like(hist2), where = hist1 != 0)
        bin_centers = (bins[:-1] + bins[1:]) / 2

        ax.plot(bin_centers, ratio, drawstyle = 'steps-mid',
                label = f"{self.labels[1]} / {self.labels[0]}", color = "royalblue")
        
        
        ax.set_ylim(-0.2, 2.3)
        ax.set_xlabel(r"$\varepsilon$ [eV]")
        ax.set_ylabel("Ratio")
        ax.legend(frameon = False)
        ax.minorticks_on()