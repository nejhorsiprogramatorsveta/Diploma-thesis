from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from matplotlib.animation import FuncAnimation

# Slozka plot_scripts/plots/ odvozena od umisteni tohoto souboru,
# takze nezalezi na tom, odkud se skript spousti.
PLOTS_DIR = Path(__file__).resolve().parent / "plots"


class GifAnimation:
    def __init__(self, intensities : np.ndarray,
                 x : np.ndarray | None = None,
                 y : np.ndarray | None = None,
                 unit : str = "um"):
        """
        intensities : pole tvaru (Nz, Ny, Nx)
        x, y        : 1D osy mrizky (napr. np.linspace(-10, 10, 1000)); y = x, pokud neni zadano.
                      Bez x se osy kresli v pixelech.
        unit        : jednotka os x, y (popisky a polomer jadra)
        """
        self.intensities = intensities
        self.unit = unit
        if x is None:
            ny, nx = intensities.shape[1:]
            self.extent = (0, nx, 0, ny)
            self.axis_unit = "px"
        else:
            y = x if y is None else y
            self.extent = (x[0], x[-1], y[0], y[-1])
            self.axis_unit = unit

    def z_evolution_gif(self, z_values :np.ndarray,
                        R : float,
                        filename : str = "intensity_evolution.gif",
                        save : bool = True,
                        true_intensity : bool = False):
        """
        true_intensity : False -> intenzita normovana globalnim maximem pres vsechny snimky (colorbar 0 az 1),
                         True  -> skutecne hodnoty |psi|^2 (colorbar 0 az globalni maximum).
        V obou pripadech je skala pro vsechny snimky stejna, takze je videt pokles intenzity v case.
        """
        global_max = np.max(self.intensities)

        if global_max == 0:
            raise ValueError("Intenzita je ve všech snímcích nulová.")
        if filename is None:
            filename = "intensity_evolution.gif"

        if true_intensity:
            plotted_intensities = self.intensities
            vmax = global_max
            colorbar_label = r"Intenzita $|\psi|^2$"
            title_text = "Intenzita"
        else:
            plotted_intensities = self.intensities / global_max
            vmax = 1
            colorbar_label = "Relativní intenzita"
            title_text = "Relativní intenzita"

        # 3. Připravíme obrázek a barevnou škálu.
        fig, ax = plt.subplots(figsize=(7, 6))

        image = ax.imshow(
            plotted_intensities[0],
            extent=self.extent,
            origin="lower",
            cmap="viridis",
            vmin=0,
            vmax=vmax,
            interpolation="nearest",
        )

        # Červená kružnice vyznačuje poloměr jádra.
        core_boundary = plt.Circle(
            (0, 0), R,
            color="red",
            fill=False,
            linewidth=2,
            label=f"Poloměr jádra R = {R} {self.unit}",
        )
        ax.add_patch(core_boundary)

        ax.set_xlabel(f"x ({self.axis_unit})")
        ax.set_ylabel(f"y ({self.axis_unit})")
        ax.set_aspect("equal")
        ax.legend(loc="upper right")

        title = ax.set_title(f"{title_text}, z = {z_values[0]:.1f} um")
        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label(colorbar_label)

        # 4. Při každém snímku změníme pouze data obrázku a titulek.
        def update(frame):
            image.set_data(plotted_intensities[frame])
            title.set_text(f"{title_text}, z = {z_values[frame]:.1f} um")
            return image, title

        animation = FuncAnimation(
            fig,
            update,
            frames=len(z_values),
            interval=80,       # prodleva mezi snímky v ms
            blit=False,
            repeat=True,
        )
        if save:
            PLOTS_DIR.mkdir(exist_ok=True)
            save_path = PLOTS_DIR / filename
            animation.save(save_path, writer="pillow", fps=12)
        plt.show()