"""
Vykresleni komplexniho pole: faze = barva (cyklicka colormapa), amplituda = jas.

Funkce kresli do zadanych os (jako matplotlib) a nevolaji plt.show(),
o zobrazeni nebo ulozeni obrazku rozhoduje volajici.

    plot(field, ...)                        jedno pole do jedne osy
    plot_hue_amplitude(field, ...)          vlevo amplituda, vpravo hue
    plot_polarization(E_minus, E_plus, ...) E_- a E_+ vedle sebe se spolecnou skalou
"""
import numpy as np
import matplotlib.pyplot as plt


def _extent_from(x, extent):
    """Z 1D osy mrizky x udela extent (xmin, xmax, ymin, ymax); jinak vrati zadany extent."""
    if x is not None:
        return (x[0], x[-1], x[0], x[-1])
    return extent


def _decorate(ax, R, x, extent):
    """Kruznice jadra, popisky a meze os, spolecne pro vsechny panely."""
    if R is not None:
        ax.add_patch(plt.Circle(
            (0, 0), R, fill=False, edgecolor="white", linestyle="--", linewidth=1.5,
            label=f"Core boundary (R = {R:g} um)",
        ))
    if extent is not None:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    if x is not None:
        ax.set_xlabel("x (um)")
        ax.set_ylabel("y (um)")


def plot(field, R=None, x=None, extent=None, ax=None, cmap="hsv", vmax=None, colorbar=True):
    """
    Komplexni pole jako obrazek: faze = barva (cmap), amplituda = jas.
    Kresli do ax (bez ax do aktualni osy, jako plt.imshow). plt.show() nevola.

    field    : 2D komplexni pole z mrizky np.meshgrid(x, x)
    R        : polomer jadra (bila kruznice); None = bez kruznice
    x        : 1D osa mrizky; z ni se dopocita extent
    extent   : (xmin, xmax, ymin, ymax), jen kdyz neni zadano x; bez obou jsou osy v pixelech
    ax       : osa matplotlibu, do ktere se kresli
    cmap     : kruhova barevna mapa pro fazi ("hsv", "twilight", ...)
    vmax     : amplituda, ktera odpovida plnemu jasu; None = maximum tohoto pole
    colorbar : jestli pridat stupnici faze

    Vraci objekt obrazku z ax.imshow.
    """
    if ax is None:
        ax = plt.gca()
    extent = _extent_from(x, extent)

    # jas: amplituda normovana na vmax (stejne vmax pro vic poli = spolecna skala)
    amplitude = np.abs(field)
    if vmax is None:
        vmax = amplitude.max()
    brightness = np.clip(amplitude / vmax, 0, 1) if vmax > 0 else amplitude

    # barva: faze z intervalu (-pi, pi) prevedena na (0, 1) a poslana do cmap
    phase = np.angle(field)
    colormap = plt.get_cmap(cmap)
    rgb = colormap((phase + np.pi) / (2*np.pi))[..., :3]   # (Ny, Nx, 3), plna barva
    rgb = rgb * brightness[..., None]                      # ztmaveni podle amplitudy

    # origin="lower": radek 0 pole (nejmensi y) je dole, jako v meshgrid
    image = ax.imshow(rgb, extent=extent, origin="lower", interpolation="nearest")

    if colorbar:
        phase_key = plt.cm.ScalarMappable(norm=plt.Normalize(-np.pi, np.pi), cmap=colormap)
        cbar = ax.figure.colorbar(phase_key, ax=ax, label="Phase (rad; full brightness)")
        cbar.set_ticks([-np.pi, 0, np.pi], labels=[r"$-\pi$", "0", r"$\pi$"])

    _decorate(ax, R, x, extent)
    return image


def plot_hue_amplitude(field, R=None, x=None, extent=None, axes=None, cmap="hsv",
                       true_intensity=False, vmax=None):
    """
    Vlevo amplituda pole (viridis), vpravo hue obrazek (faze = barva, amplituda = jas).

    axes           : dvojice os (ax_amplituda, ax_hue); None = vytvori novy obrazek 1 x 2
    true_intensity : False -> vlevo |psi| / vmax (colorbar 0 az 1),
                     True  -> vlevo nenormovane |psi| (colorbar 0 az vmax)
    vmax           : amplituda pro plny jas / horni mez colorbaru; None = maximum pole
    ostatni argumenty jako u plot()

    Vraci (fig, axes).
    """
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
        fig.suptitle("Hue and amplitude visualization")
    else:
        fig = axes[0].figure
    extent = _extent_from(x, extent)

    amplitude = np.abs(field)
    if vmax is None:
        vmax = amplitude.max()

    if true_intensity:
        plotted_amplitude = amplitude
        amplitude_vmax = vmax
        amplitude_title = "Wave amplitude"
        amplitude_label = r"$|\psi|$"
    else:
        plotted_amplitude = amplitude / vmax if vmax > 0 else amplitude
        amplitude_vmax = 1
        amplitude_title = "Relative wave amplitude"
        amplitude_label = r"$|\psi| / \max|\psi|$"

    amplitude_image = axes[0].imshow(
        plotted_amplitude, extent=extent, origin="lower",
        cmap="viridis", vmin=0, vmax=amplitude_vmax, interpolation="nearest",
    )
    axes[0].set_title(amplitude_title)
    fig.colorbar(amplitude_image, ax=axes[0], label=amplitude_label)
    _decorate(axes[0], R, x, extent)

    plot(field, R=R, x=x, extent=extent, ax=axes[1], cmap=cmap, vmax=vmax)
    axes[1].set_title("Hue: phase | Brightness: relative amplitude")
    if R is not None:
        axes[1].legend(loc="upper right", fontsize=8, facecolor="0.15", labelcolor="white")

    return fig, axes


def plot_polarization(E_minus, E_plus, R=None, x=None, extent=None, axes=None, cmap="hsv",
                      vmax=None):
    """
    Kruhove slozky vektoroveho pole vedle sebe se SPOLECNOU skalou jasu,
    takze je videt, ktera polarizace je slabsi.

    E_minus, E_plus : 2D komplexni pole slozek sigma = -1 a sigma = +1
    axes            : dvojice os (ax_minus, ax_plus); None = vytvori novy obrazek 1 x 2
    vmax            : amplituda pro plny jas; None = maximum z obou slozek
    ostatni argumenty jako u plot()

    Vraci (fig, axes).
    """
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    else:
        fig = axes[0].figure
    extent = _extent_from(x, extent)

    if vmax is None:
        vmax = max(np.abs(E_minus).max(), np.abs(E_plus).max())

    plot(E_minus, R=R, x=x, extent=extent, ax=axes[0], cmap=cmap, vmax=vmax)
    axes[0].set_title(r"$E_{-}$  ($\sigma=-1$)")
    plot(E_plus, R=R, x=x, extent=extent, ax=axes[1], cmap=cmap, vmax=vmax)
    axes[1].set_title(r"$E_{+}$  ($\sigma=+1$)")

    return fig, axes
