"""
GIF animations of a field evolving along the fibre (one frame per z position).

Public API
----------
intensity_gif(intensities, z_values, ...)
    Intensity ``|E|**2`` with a sequential colormap.
hue_gif(fields, z_values, ...)
    Complex field: phase -> colour, amplitude -> brightness (see ``hue.to_rgb``).

Both functions animate one field (``field_num=1``, default) or several fields in
side-by-side panels (``field_num=n``). The panel layout is chosen automatically:
1-3 panels in one row, more panels in the most square grid (4 -> 2x2, 5-6 -> 2x3,
7-9 -> 3x3, ...). Neither function calls ``plt.show()``; both return ``(fig, animation)``.

Colour-scale reference (``scale``)
----------------------------------
Every frame of every panel is scaled against a reference value ``ref`` (an intensity
for ``intensity_gif``, an amplitude for ``hue_gif``). ``scale`` selects what ``ref`` is
the maximum *over*:

==========  ==============================  ==========================================
scale       ref for panel p, frame n        what you can compare
==========  ==============================  ==========================================
"global"    max over all panels and frames  brightness between panels and over z
"panel"     max of panel p over all frames  brightness over z within a panel
"frame"     max of panel p in frame n       nothing; every frame is fully bright
==========  ==============================  ==========================================

GIFs are written to ``plot_scripts/plots/``.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from plot_scripts import hue

# plot_scripts/plots/, resolved from this file's location (independent of the working directory)
PLOTS_DIR = Path(__file__).resolve().parent / "plots"

GIF_SCALES = ("global", "panel", "frame")


def _as_field_list(data, field_num):
    """
    Normalise the input to a list of ``field_num`` arrays of shape (Nz, Ny, Nx).

    Accepts one array (Nz, Ny, Nx), a list/tuple of such arrays, or one array
    (field_num, Nz, Ny, Nx). Raises ``ValueError`` on a count or shape mismatch.
    """
    if isinstance(data, (list, tuple)) or np.ndim(data) == 4:
        fields = [np.asarray(d) for d in data]
    else:
        fields = [np.asarray(data)]
    if len(fields) != field_num:
        raise ValueError(f"field_num={field_num}, but {len(fields)} fields were given.")
    for f in fields:
        if f.ndim != 3:
            raise ValueError(f"Every field must have shape (Nz, Ny, Nx), got {f.shape}.")
    return fields


def _check_frames(fields, z_values):
    """Raise ``ValueError`` if any field has a different number of frames than ``z_values``."""
    for f in fields:
        if len(f) != len(z_values):
            raise ValueError(f"Field has {len(f)} frames, but len(z_values) = {len(z_values)}.")


def _reference(fields, scale, frame_max):
    """
    Colour-scale reference for every panel and frame.

    Parameters
    ----------
    fields : list of ndarray, each of shape (Nz, Ny, Nx)
    scale : {"global", "panel", "frame"}
        See the module docstring.
    frame_max : callable
        ``frame_max(frame) -> float``, the maximum of one 2D frame
        (e.g. ``np.max`` for intensities, ``lambda f: np.abs(f).max()`` for complex fields).

    Returns
    -------
    ndarray of float, shape (n_panels, Nz)
        ``ref[p, n]``. Zeros (all-zero frames) are replaced by 1 so that such
        frames are drawn black instead of dividing by zero.
    """
    if scale not in GIF_SCALES:
        raise ValueError(f"scale must be one of {GIF_SCALES}, got {scale!r}.")
    per_frame = np.array([[frame_max(frame) for frame in f] for f in fields], dtype=float)
    if scale == "global":
        ref = np.full_like(per_frame, per_frame.max())
    elif scale == "panel":
        ref = np.broadcast_to(per_frame.max(axis=1, keepdims=True), per_frame.shape).copy()
    else:  # "frame"
        ref = per_frame
    ref[ref == 0] = 1.0
    return ref


def _subplot_grid(n):
    """
    Create a figure with ``n`` panels: 1-3 in one row, more in the most square grid.

    Unused grid positions are hidden. Returns ``(fig, axes)`` with ``len(axes) == n``.
    """
    ncols = n if n <= 3 else int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6*ncols, 5*nrows),
                             constrained_layout=True, squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes[:n]


def _panel_titles(titles, n, default):
    """Return ``titles`` (checked to have length ``n``) or ``default`` (numbered if ``n > 1``)."""
    if titles is not None:
        if len(titles) != n:
            raise ValueError(f"len(titles) = {len(titles)} does not match field_num = {n}.")
        return list(titles)
    return [default] if n == 1 else [f"{default} {i+1}" for i in range(n)]


def _finish(fig, update, z_values, filename, save, fps):
    """Build the ``FuncAnimation`` and optionally save it to ``PLOTS_DIR / filename``."""
    animation = FuncAnimation(fig, update, frames=len(z_values),
                              interval=1000/fps, blit=False, repeat=True)
    if save:
        PLOTS_DIR.mkdir(exist_ok=True)
        save_path = PLOTS_DIR / filename
        animation.save(save_path, writer="pillow", fps=fps)
        print(f"GIF saved: {save_path}")
    return fig, animation


def intensity_gif(intensities, z_values, R=None, x=None, extent=None, field_num=1,
                  titles=None, normalize=True, scale="global", cmap="viridis",
                  filename="intensity_evolution.gif", save=True, fps=12):
    """
    Animate intensity frames along z; one or several fields in side-by-side panels.

    Parameters
    ----------
    intensities : ndarray or sequence of ndarray, real, non-negative
        Intensities ``|E|**2``. Frame n of a panel is ``field[n]`` and belongs to ``z_values[n]``.

        * ``field_num == 1``: one array of shape (Nz, Ny, Nx).
        * ``field_num > 1``: list/tuple of ``field_num`` arrays of shape (Nz, Ny, Nx),
          or one array of shape (field_num, Nz, Ny, Nx).
    z_values : 1D ndarray, length Nz
        z positions in um. Used only for the per-frame title "z = ... um";
        the number of frames is ``len(z_values)``.
    R : float or None, default None
        Core radius in the units of ``x``; solid red circle centred at (0, 0) in every
        panel, legend in the first panel. ``None``: no circle.
    x : 1D ndarray or None, default None
        Grid axis the fields were sampled on. Sets ``extent = (x[0], x[-1], x[0], x[-1])``
        (square grid assumed) and axis labels in um. Overrides ``extent``.
    extent : tuple (xmin, xmax, ymin, ymax) or None, default None
        Axis range, used only if ``x is None``. If both are ``None`` the axes are in pixels.
    field_num : int, default 1
        Number of panels; must equal the number of fields given.
    titles : sequence of str or None, default None
        Panel titles, length ``field_num``; LaTeX allowed (e.g. ``r"$|E_{-}|^2$"``).
        ``None``: "Relativní intenzita" (``normalize=True``) or "Intenzita" (``False``),
        numbered if ``field_num > 1``.
    normalize : bool, default True
        Units of the displayed values (``ref`` is chosen by ``scale``):

        * ``True``  -- displays ``I / ref``; colour scale fixed to 0 .. 1.
          With ``scale="global"`` a weaker panel stays below 1.
        * ``False`` -- displays ``I`` in its own units; colour scale 0 .. ref
          (with ``scale="frame"`` the colorbar limits change every frame).

        The rendered colours are identical in both cases; only the colorbar values differ.
    scale : {"global", "panel", "frame"}, default "global"
        What the reference ``ref`` (top of the colour scale) is the maximum over:

        * ``"global"`` -- all panels and all frames; brightness is comparable between
          panels and along z (e.g. E_+ vs E_-, decay of intensity).
        * ``"panel"``  -- all frames of the given panel; comparable along z within a panel,
          not between panels.
        * ``"frame"``  -- the given panel in the given frame; every frame uses the full
          colour range, so absolute changes are hidden.
    cmap : str, default "viridis"
        Sequential colormap for the intensity ("viridis", "inferno", "gray", ...).
    filename : str, default "intensity_evolution.gif"
        Output file name inside ``plot_scripts/plots/`` (created if missing).
        An existing file is overwritten.
    save : bool, default True
        Write the GIF. ``False``: only build and return the animation.
    fps : float, default 12
        Frames per second; the GIF lasts ``len(z_values) / fps`` seconds.

    Returns
    -------
    fig : matplotlib.figure.Figure
    animation : matplotlib.animation.FuncAnimation
        Keep a reference to it if it should play interactively.

    Raises
    ------
    ValueError
        Wrong number of fields for ``field_num``, a field not of shape (Nz, Ny, Nx),
        number of frames != ``len(z_values)``, ``len(titles) != field_num``,
        or an unknown ``scale``.

    Examples
    --------
    >>> gif_animation.intensity_gif([I_mz, I_pz], z_values, R=R, x=x, field_num=2,
    ...                             titles=[r"$|E_{-}|^2$", r"$|E_{+}|^2$"],
    ...                             filename="intensity_polarization.gif")
    >>> plt.show()
    """
    fields = _as_field_list(intensities, field_num)
    _check_frames(fields, z_values)
    extent = hue._extent_from(x, extent)
    ref = _reference(fields, scale, np.max)                # (field_num, Nz)

    if normalize:
        default_title, colorbar_label = "Relativní intenzita", "Relativní intenzita"
    else:
        default_title, colorbar_label = "Intenzita", r"Intenzita $|\psi|^2$"
    titles = _panel_titles(titles, field_num, default_title)

    def frame_data(p, n):
        """Displayed array and colour-scale top for panel p, frame n."""
        if normalize:
            return fields[p][n] / ref[p, n], 1.0
        return fields[p][n], ref[p, n]

    fig, axes = _subplot_grid(field_num)
    images = []
    unit = "um" if extent is not None else "px"
    for p, (ax, title) in enumerate(zip(axes, titles)):
        data, top = frame_data(p, 0)
        image = ax.imshow(data, extent=extent, origin="lower", cmap=cmap,
                          vmin=0, vmax=top, interpolation="nearest")
        fig.colorbar(image, ax=ax, label=colorbar_label)
        if R is not None:
            ax.add_patch(plt.Circle((0, 0), R, color="red", fill=False, linewidth=2,
                                    label=f"Poloměr jádra R = {R} um"))
        ax.set_xlabel(f"x ({unit})")
        ax.set_ylabel(f"y ({unit})")
        ax.set_aspect("equal")
        ax.set_title(title)
        images.append(image)
    if R is not None:
        axes[0].legend(loc="upper right")
    suptitle = fig.suptitle(f"z = {z_values[0]:.1f} um")

    def update(n):
        for p, image in enumerate(images):
            data, top = frame_data(p, n)
            image.set_data(data)
            image.set_clim(0, top)
        suptitle.set_text(f"z = {z_values[n]:.1f} um")
        return (*images, suptitle)

    return _finish(fig, update, z_values, filename, save, fps)


def hue_gif(fields, z_values, R=None, x=None, extent=None, field_num=1, titles=None,
            scale="global", cmap="hsv", filename="hue_evolution.gif", save=True, fps=12):
    """
    Animate complex field frames along z as hue images (phase -> colour, amplitude -> brightness).

    Every frame is drawn like ``hue.plot``; brightness = ``clip(|E| / ref, 0, 1)``.
    One or several fields in side-by-side panels.

    Parameters
    ----------
    fields : ndarray or sequence of ndarray, complex
        * ``field_num == 1``: one array of shape (Nz, Ny, Nx).
        * ``field_num > 1``: list/tuple of ``field_num`` arrays of shape (Nz, Ny, Nx),
          or one array of shape (field_num, Nz, Ny, Nx).

        E.g. the output of ``OperatorPropagation.calculate_fields(z_values)``.
    z_values : 1D ndarray, length Nz
        z positions in um; only for the per-frame title. Number of frames = ``len(z_values)``.
    R : float or None, default None
        Core radius; white dashed circle in every panel. ``None``: no circle.
    x : 1D ndarray or None, default None
        Grid axis; sets ``extent`` and axis labels (see ``hue.plot``). Overrides ``extent``.
    extent : tuple (xmin, xmax, ymin, ymax) or None, default None
        Axis range, used only if ``x is None``; pixels if both are ``None``.
    field_num : int, default 1
        Number of panels; must equal the number of fields given.
    titles : sequence of str or None, default None
        Panel titles, length ``field_num``; LaTeX allowed (e.g. ``r"$E_{-}$"``).
        ``None``: "Pole", numbered if ``field_num > 1``.
    scale : {"global", "panel", "frame"}, default "global"
        What the reference amplitude ``ref`` (full brightness) is the maximum over;
        same meaning as in ``intensity_gif`` (applied to ``|E|`` instead of ``|E|**2``).
        Hue images are always relative, so there is no ``normalize`` option.
    cmap : str, default "hsv"
        Cyclic colormap for the phase (see ``hue.to_rgb``). Every panel gets a phase colorbar.
    filename : str, default "hue_evolution.gif"
        Output file name inside ``plot_scripts/plots/``; an existing file is overwritten.
    save : bool, default True
        Write the GIF. ``False``: only build and return the animation.
    fps : float, default 12
        Frames per second; the GIF lasts ``len(z_values) / fps`` seconds.

    Returns
    -------
    fig : matplotlib.figure.Figure
    animation : matplotlib.animation.FuncAnimation
        Keep a reference to it if it should play interactively.

    Raises
    ------
    ValueError
        Wrong number of fields for ``field_num``, a field not of shape (Nz, Ny, Nx),
        number of frames != ``len(z_values)``, ``len(titles) != field_num``,
        or an unknown ``scale``.

    Examples
    --------
    >>> E_m_all, E_p_all = propagator.calculate_fields(z_values)
    >>> gif_animation.hue_gif([E_m_all, E_p_all], z_values, R=R, x=x, field_num=2,
    ...                       titles=[r"$E_{-}$", r"$E_{+}$"], filename="hue_polarization.gif")
    >>> plt.show()
    """
    fields = _as_field_list(fields, field_num)
    _check_frames(fields, z_values)
    ref = _reference(fields, scale, lambda frame: np.abs(frame).max())   # (field_num, Nz)
    titles = _panel_titles(titles, field_num, "Pole")

    fig, axes = _subplot_grid(field_num)
    images = []
    for p, (ax, title) in enumerate(zip(axes, titles)):
        images.append(hue.plot(fields[p][0], R=R, x=x, extent=extent, ax=ax,
                               cmap=cmap, vmax=ref[p, 0]))
        ax.set_title(title)
    suptitle = fig.suptitle(f"z = {z_values[0]:.1f} um")

    def update(n):
        for p, image in enumerate(images):
            image.set_data(hue.to_rgb(fields[p][n], vmax=ref[p, n], cmap=cmap))
        suptitle.set_text(f"z = {z_values[n]:.1f} um")
        return (*images, suptitle)

    return _finish(fig, update, z_values, filename, save, fps)
