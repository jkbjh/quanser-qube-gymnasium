from warnings import warn

try:
    import OpenGL as _

    AVAILABLE_OPENGL = True
except ImportError:
    warn("Could not import OpenGL, QubeRendererEGL not available.")
    AVAILABLE_OPENGL = False

try:
    import vpython as _  # NOQA

    AVAILABLE_VPYTHON = True
except ImportError:
    warn("Could not import vpython, QubeRendererVPython not available.")
    AVAILABLE_VPYTHON = False

try:
    import pygame as _  # NOQA

    AVAILABLE_PYGAME = True
except ImportError:
    warn("Could not import pygame, QubeRenderer2D not available.")
    AVAILABLE_PYGAME = False


from .qube_render import QubeRenderer2D, QubeRendererVPython, QubeRendererEGL

_default_renderer = (
    QubeRendererEGL
    if AVAILABLE_OPENGL
    else QubeRendererVPython
    if AVAILABLE_VPYTHON
    else QubeRenderer2D
    if AVAILABLE_PYGAME
    else None
)


def make_default_renderer(theta, alpha, frequency, width=640, height=480):
    return _default_renderer(theta, alpha, frequency, width, height)
