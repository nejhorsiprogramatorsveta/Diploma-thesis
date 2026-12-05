"""
Plotting of complex 2D fields: phase -> colour (cyclic colormap), amplitude -> brightness.

All functions draw into the given Axes (matplotlib style), never call ``plt.show()``
and leave displaying / saving to the caller.

Public API
----------
to_rgb(field, vmax, cmap)
    Complex array -> RGB image. Used by ``plot`` and by ``gif_animation.hue_gif``.
plot(field, ...)
    One field into one Axes.
plot_hue_amplitude(field, ...)
    One field in two panels: amplitude (left) and hue image (right).
plot_polarization(E_minus, E_plus, ...)
    Hue images of both circular components side by side.

Colour-scale reference
----------------------
Every image is scaled against a reference value ``vmax``:

* hue images: brightness = ``clip(|field| / vmax, 0, 1)`` (linear in amplitude),
* amplitude panel: colour scale ``0 .. vmax`` (or ``0 .. 1`` after dividing by ``vmax``).

``vmax`` is either passed explicitly (always wins) or computed from the data.
Functions with several panels choose how it is computed via ``scale``:

* ``"global"`` -- one ``vmax`` = maximum over all panels; panels are directly comparable
  (a weaker field is darker),
* ``"panel"``  -- every panel uses its own maximum; every field is fully visible,
  but brightness cannot be compared between panels.
"""
import numpy as np
import matplotlib.pyplot as plt

STATIC_SCALES = ("global", "panel")


def _extent_from(x, extent):
    """Return ``(x[0], x[-1], x[0], x[-1])`` if ``x`` is given (square grid), else ``extent``."""
    if x is not None:
        return (x[0], x[-1], x[0], x[-1])
    return extent


def _decorate(ax, R, x, extent):
    """Draw the core circle (radius ``R``, if given), set axis limits and axis labels."""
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


def _check_scale(scale, allowed):
    """Raise ``ValueError`` if ``scale`` is not one of ``allowed``."""
    if scale not in allowed:
        raise ValueError(f"scale must be one of {allowed}, got {scale!r}.")


def to_rgb(field, vmax=None, cmap="hsv"):
    """
    Convert a complex array to an RGB image (phase -> colour, amplitude -> brightness).

    Parameters
    ----------
    field : ndarray of complex, shape (Ny, Nx)
        Field to colour. A real array is accepted (phase is then 0 or pi).
    vmax : float or None, default None
        Reference amplitude. Brightness = ``clip(|field| / vmax, 0, 1)``, i.e. linear in
        amplitude (not intensity); pixels with ``|field| >= vmax`` get full brightness.
        ``None``: ``vmax = max(|field|)`` of this array. If ``vmax == 0`` the image is black.
    cmap : str, default "hsv"
        Matplotlib colormap name used for the phase. Phase -pi maps to the start of the
        colormap, +pi to its end, so the colormap should be cyclic
        ("hsv", "twilight", "twilight_shifted").

    Returns
    -------
    ndarray of float, shape (Ny, Nx, 3), values in [0, 1]
        RGB image for ``ax.imshow`` / ``AxesImage.set_data``.
    """
    amplitude = np.abs(field)
    if vmax is None:
        vmax = amplitude.max()
    brightness = np.clip(amplitude / vmax, 0, 1) if vmax > 0 else np.zeros_like(amplitude)

    # phase in (-pi, pi] -> (0, 1] -> colour at full brightness, then darkened by amplitude
    phase = np.angle(field)
    rgb = plt.get_cmap(cmap)((phase + np.pi) / (2*np.pi))[..., :3]
    return rgb * brightness[..., None]


def plot(field, R=None, x=None, extent=None, ax=None, cmap="hsv", vmax=None, colorbar=True):
    """
    Draw one complex field into one Axes as a hue image (phase -> colour, amplitude -> brightness).

    Behaves like ``plt.imshow``: draws into ``ax``, creates no figure of its own
    (unless none exists) and does not call ``plt.show()``.

    Parameters
    ----------
    field : ndarray of complex, shape (Ny, Nx)
        Field sampled on ``np.meshgrid(x, x)``: row index = y, column index = x.
        Drawn with ``origin="lower"``, i.e. row 0 (smallest y) at the bottom.
    R : float or None, default None
        Core radius in the units of ``x``; draws a white dashed circle centred at (0, 0)
        with a legend label. ``None``: no circle.
    x : 1D ndarray or None, default None
        Grid axis the field was sampled on. Sets ``extent = (x[0], x[-1], x[0], x[-1])``
        (square grid assumed) and the axis labels "x (um)", "y (um)". Overrides ``extent``.
    extent : tuple (xmin, xmax, ymin, ymax) or None, default None
        Axis range, used only if ``x is None``. If both are ``None`` the axes are in pixels
        and unlabelled.
    ax : matplotlib.axes.Axes or None, default None
        Target Axes. ``None``: ``plt.gca()``.
    cmap : str, default "hsv"
        Cyclic colormap for the phase (see ``to_rgb``); also used for the phase colorbar.
    vmax : float or None, default None
        Reference amplitude for full brightness (see ``to_rgb``).
        ``None``: maximum of ``|field|``. Pass the same value to several calls to make
        their brightness comparable.
    colorbar : bool, default True
        Add a phase colorbar (-pi .. pi, colours at full brightness) next to ``ax``.

    Returns
    -------
    matplotlib.image.AxesImage
        The drawn image; update it with ``image.set_data(to_rgb(new_field, vmax, cmap))``.

    Examples
    --------
    >>> hue.plot(E_mz, R=R, x=x)
    >>> plt.show()
    """
    if ax is None:
        ax = plt.gca()
    extent = _extent_from(x, extent)

    rgb = to_rgb(field, vmax=vmax, cmap=cmap)
    image = ax.imshow(rgb, extent=extent, origin="lower", interpolation="nearest")

    if colorbar:
        phase_key = plt.cm.ScalarMappable(norm=plt.Normalize(-np.pi, np.pi), cmap=cmap)
        cbar = ax.figure.colorbar(phase_key, ax=ax, label="Phase (rad; full brightness)")
        cbar.set_ticks([-np.pi, 0, np.pi], labels=[r"$-\pi$", "0", r"$\pi$"])

    _decorate(ax, R, x, extent)
    return image


def plot_hue_amplitude(field, R=None, x=None, extent=None, axes=None, cmap="hsv",
                       normalize=True, vmax=None):
    """
    Draw one complex field in two panels: amplitude ``|field|`` (left) and hue image (right).

    Both panels use the same reference amplitude ``vmax``. Does not call ``plt.show()``.

    Parameters
    ----------
    field : ndarray of complex, shape (Ny, Nx)
        Field sampled on ``np.meshgrid(x, x)`` (see ``plot``).
    R : float or None, default None
        Core radius; dashed circle in both panels, legend in the right panel.
        ``None``: no circle, no legend.
    x : 1D ndarray or None, default None
        Grid axis; sets ``extent`` and axis labels (see ``plot``). Overrides ``extent``.
    extent : tuple (xmin, xmax, ymin, ymax) or None, default None
        Axis range, used only if ``x is None``; pixels if both are ``None``.
    axes : sequence of two Axes or None, default None
        ``(ax_amplitude, ax_hue)``. ``None``: new 1 x 2 figure (11 x 4.5 in) with the
        title "Hue and amplitude visualization".
    cmap : str, default "hsv"
        Cyclic colormap for the phase in the right panel. The left panel is always "viridis".
    normalize : bool, default True
        Units of the left (amplitude) panel only. Note that it shows the amplitude
        ``|field|``, not the intensity ``|field|**2``.

        * ``True``  -- plots ``|field| / vmax``; colour scale 0 .. 1.
        * ``False`` -- plots ``|field|`` in the field's own units; colour scale 0 .. vmax.

        The image looks the same in both cases; only the colorbar values differ.
        The hue panel is always relative to ``vmax``.
    vmax : float or None, default None
        Reference amplitude for both panels: top of the left colour scale (larger values
        saturate) and full brightness in the right panel. ``None``: maximum of ``|field|``.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : sequence of two Axes
        ``(ax_amplitude, ax_hue)``.

    Examples
    --------
    >>> hue.plot_hue_amplitude(E_mz, R=R, x=x, normalize=False)
    >>> plt.show()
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
    ref = vmax if vmax > 0 else 1.0           # all-zero field: avoid division by zero

    if normalize:
        plotted, top = amplitude / ref, 1.0
        title, label = "Relative wave amplitude", r"$|\psi| / v_{max}$"
    else:
        plotted, top = amplitude, ref
        title, label = "Wave amplitude", r"$|\psi|$"

    amplitude_image = axes[0].imshow(
        plotted, extent=extent, origin="lower",
        cmap="viridis", vmin=0, vmax=top, interpolation="nearest",
    )
    axes[0].set_title(title)
    fig.colorbar(amplitude_image, ax=axes[0], label=label)
    _decorate(axes[0], R, x, extent)

    plot(field, R=R, x=x, extent=extent, ax=axes[1], cmap=cmap, vmax=vmax)
    axes[1].set_title("Hue: phase | Brightness: relative amplitude")
    if R is not None:
        axes[1].legend(loc="upper right", fontsize=8, facecolor="0.15", labelcolor="white")

    return fig, axes


def plot_polarization(E_minus, E_plus, R=None, x=None, extent=None, axes=None, cmap="hsv",
                      scale="global", vmax=None):
    """
    Draw both circular components of a vector field side by side as hue images.

    Left panel: ``E_minus`` (sigma = -1), right panel: ``E_plus`` (sigma = +1).
    Does not call ``plt.show()``.

    Parameters
    ----------
    E_minus : ndarray of complex, shape (Ny, Nx)
        Component along ``e_- = (x_hat - i y_hat) / sqrt(2)``,
        i.e. ``E_minus = (Ex + i Ey) / sqrt(2)``.
    E_plus : ndarray of complex, shape (Ny, Nx)
        Component along ``e_+ = (x_hat + i y_hat) / sqrt(2)``,
        i.e. ``E_plus = (Ex - i Ey) / sqrt(2)``. Same shape as ``E_minus``.
    R : float or None, default None
        Core radius; dashed circle in both panels. ``None``: no circle.
    x : 1D ndarray or None, default None
        Grid axis; sets ``extent`` and axis labels (see ``plot``). Overrides ``extent``.
    extent : tuple (xmin, xmax, ymin, ymax) or None, default None
        Axis range, used only if ``x is None``; pixels if both are ``None``.
    axes : sequence of two Axes or None, default None
        ``(ax_minus, ax_plus)``. ``None``: new 1 x 2 figure (11 x 4.5 in).
    cmap : str, default "hsv"
        Cyclic colormap for the phase (see ``to_rgb``).
    scale : {"global", "panel"}, default "global"
        How the reference amplitude (full brightness) is chosen when ``vmax is None``:

        * ``"global"`` -- ``max(|E_minus|.max(), |E_plus|.max())`` for both panels;
          the weaker polarization is visibly darker.
        * ``"panel"``  -- each panel uses its own maximum; both components are fully
          bright, their brightness is not comparable.
    vmax : float or None, default None
        Explicit reference amplitude for both panels; overrides ``scale``.
        Useful to keep brightness comparable across several calls (e.g. different z).

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : sequence of two Axes
        ``(ax_minus, ax_plus)``.

    Raises
    ------
    ValueError
        If ``scale`` is not "global" or "panel".

    Examples
    --------
    >>> hue.plot_polarization(E_mz, E_pz, R=R, x=x)                  # comparable brightness
    >>> hue.plot_polarization(E_mz, E_pz, R=R, x=x, scale="panel")   # each fully visible
    >>> plt.show()
    """
    _check_scale(scale, STATIC_SCALES)
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    else:
        fig = axes[0].figure
    extent = _extent_from(x, extent)

    if vmax is not None:
        refs = (vmax, vmax)
    elif scale == "global":
        common = max(np.abs(E_minus).max(), np.abs(E_plus).max())
        refs = (common, common)
    else:  # "panel"
        refs = (np.abs(E_minus).max(), np.abs(E_plus).max())

    plot(E_minus, R=R, x=x, extent=extent, ax=axes[0], cmap=cmap, vmax=refs[0])
    axes[0].set_title(r"$E_{-}$  ($\sigma=-1$)")
    plot(E_plus, R=R, x=x, extent=extent, ax=axes[1], cmap=cmap, vmax=refs[1])
    axes[1].set_title(r"$E_{+}$  ($\sigma=+1$)")

    return fig, axes
