import numpy as np
import matplotlib.pyplot as plt
import os


class Plotter:
    """
    Class for plotting simulation data. 
    Works with data files containing energy and ionization yield information (column names: "Energy_eV", "IonYield").
    """
    def __init__(self, filepaths, labels, energylim = None, verbose = True):
        """
        Initialize the plotting class. 
        filepaths  --> list of file paths to simulation data.
        labels     --> list of corresponding labels for the data.
        data_cache --> for saving loaded data.
        """
        self.simulations = {filepaths[i]: labels[i] for i in range(len(filepaths))}
        self.energylim = energylim
        self.data_cache = {} 
        self.energy_idx = None
        self.ion_idx = None
        self.verbose = verbose
    
    def load_data(self, file_path):
        """
        Load data from a given file path and cache it.
        Apply energy cut if energylim is set.
        """
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"The file {file_path} does not exist.")
        
        # Avoid reloading data if already cached
        if file_path in self.data_cache:
            return self.data_cache[file_path]
        
        with open(file_path, "r") as file:
            lines = file.readlines()
        
        header = lines[0].strip().split("\t")
        data = np.array([line.strip().split("\t") for line in lines[1:]], dtype = float)

        # Find indices for energy and ionization yield, only first time loading data
        # Assumes header is consistet across all files
        if self.energy_idx is None:
            try:
                self.energy_idx = header.index("Energy_eV")
            except ValueError:
                raise ValueError("'Energy_eV' column not found in header")

        if self.ion_idx is None:
            try:
                self.ion_idx = header.index("IonYield")
            except ValueError:
                raise ValueError("'IonYield' column not found in header")

        # Apply energy cut if energylim is set
        if self.energylim is not None:
            lower, upper = self.energylim
            energy = data[:, self.energy_idx]
            mask = (energy >= lower) & (energy <= upper)
            data = data[mask]

        self.data_cache[file_path] = data 
        return data

    # Helper function to clean up axes 
    def _clean_axes(self, ax):
        ax.legend(loc = "upper right", bbox_to_anchor = (1.0, 1.0))
        ax.minorticks_on()
    
    def plot_energy_distribution(self, ax = None, bins = None):
        """Generate a histogram plot of energy distributions."""
        if ax is None:
            fig, ax = plt.subplots(figsize = (5, 4))

        for file_path, label in self.simulations.items():

            data = self.load_data(file_path)
            energy_ev = data[:, self.energy_idx]

            # Total energy
            total_energy = np.sum(energy_ev)
            if self.verbose:
                print(f"Total deposited energy in {label}: {total_energy / 1000:.0f} keV")

            bins = np.linspace(min(energy_ev), max(energy_ev), int(max(energy_ev))) # 1 eV sized bins
            hist, bin_edges = np.histogram(energy_ev, bins=bins, density=True) # density = True for PDF
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

            # Most probable non-zero energy
            most_probable_energy = bin_centers[np.argmax(hist[1:] + 1)]  # skip zero bin
            if self.verbose:
                print(f"Most probable non-zero energy in {label}: {most_probable_energy:.2f} eV")

            ax.plot(bin_centers, hist, drawstyle = 'steps-mid', label=label, alpha=0.6)

        ax.set_yscale("log")
        ax.set_ylabel(r"$f(\varepsilon)$ [$eV^{-1}$]")
        ax.set_xlabel(r"$\varepsilon$ [eV]")

        self._clean_axes(ax)