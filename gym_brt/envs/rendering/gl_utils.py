import numpy as np
import ctypes
from OpenGL import GL


def _setup_gl(width, height):
    GL.glEnable(GL.GL_LIGHTING)
    GL.glEnable(GL.GL_LIGHT0)
    GL.glEnable(GL.GL_DEPTH_TEST)
    GL.glEnable(GL.GL_COLOR_MATERIAL)
    GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, (GL.GLfloat * 4)(1, 2, 1, 0))
    GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, (GL.GLfloat * 4)(1, 1, 1, 1))
    GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, (GL.GLfloat * 4)(0.3, 0.3, 0.3, 1))

    fov, near, far = 45.0, 0.001, 10.0
    aspect = width / height
    f = 1.0 / np.tan(np.radians(fov) / 2)
    proj = np.array(
        [
            [f / aspect, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, (far + near) / (near - far), (2 * far * near) / (near - far)],
            [0, 0, -1, 0],
        ],
        dtype=np.float64,
    )
    GL.glMatrixMode(GL.GL_PROJECTION)
    GL.glLoadMatrixd(proj.T.flatten())
    GL.glMatrixMode(GL.GL_MODELVIEW)


def _lookat(eye, target, up):
    f = np.array(target) - np.array(eye)
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4)
    m[0, :3] = r
    m[1, :3] = u
    m[2, :3] = -f
    t = np.eye(4)
    t[:3, 3] = -np.array(eye)
    return (m @ t).astype(np.float64)


# in _draw_scene, replace gluLookAt with:
view = _lookat([0, 0.15, 0.45], [0, 0, 0], [0, 1, 0])
GL.glLoadMatrixd(view.T.flatten())


def _make_egl_context(width, height):
    from OpenGL import EGL

    display = EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)
    EGL.eglInitialize(display, None, None)
    attribs = (EGL.EGLint * 14)(
        EGL.EGL_SURFACE_TYPE,
        EGL.EGL_PBUFFER_BIT,
        EGL.EGL_RED_SIZE,
        8,
        EGL.EGL_GREEN_SIZE,
        8,
        EGL.EGL_BLUE_SIZE,
        8,
        EGL.EGL_DEPTH_SIZE,
        24,
        EGL.EGL_RENDERABLE_TYPE,
        EGL.EGL_OPENGL_BIT,
        EGL.EGL_NONE,
    )
    configs = (EGL.EGLConfig * 1)()
    n = EGL.EGLint(0)
    EGL.eglChooseConfig(display, attribs, configs, 1, ctypes.byref(n))
    pbuf = (EGL.EGLint * 6)(EGL.EGL_WIDTH, width, EGL.EGL_HEIGHT, height, EGL.EGL_NONE)
    surface = EGL.eglCreatePbufferSurface(display, configs[0], pbuf)
    EGL.eglBindAPI(EGL.EGL_OPENGL_API)
    ctx = EGL.eglCreateContext(display, configs[0], EGL.EGL_NO_CONTEXT, None)
    EGL.eglMakeCurrent(display, surface, surface, ctx)
    return display, surface, ctx


def _make_pygame_context(width, height):
    import pygame
    from pygame.locals import DOUBLEBUF, OPENGL

    pygame.init()
    pygame.display.set_mode((width, height), DOUBLEBUF | OPENGL)
    pygame.display.set_caption("QubeServo2 rotary pendulum")


def _draw_cylinder(length, radius, color, segments=20):
    GL.glColor3f(*color)
    angles = [2 * np.pi * i / segments for i in range(segments + 1)]
    GL.glBegin(GL.GL_TRIANGLE_STRIP)
    for a in angles:
        c, s = np.cos(a), np.sin(a)
        GL.glNormal3f(c, s, 0)
        GL.glVertex3f(c * radius, s * radius, 0)
        GL.glVertex3f(c * radius, s * radius, length)
    GL.glEnd()
    for z, nz in ((0, -1), (length, 1)):
        GL.glBegin(GL.GL_TRIANGLE_FAN)
        GL.glNormal3f(0, 0, nz)
        GL.glVertex3f(0, 0, z)
        for a in angles if nz > 0 else reversed(angles):
            GL.glVertex3f(np.cos(a) * radius, np.sin(a) * radius, z)
        GL.glEnd()


def _draw_box(sx, sy, sz, color):
    GL.glColor3f(*color)
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    faces = [
        (0, 0, -1, [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz)]),
        (0, 0, 1, [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        (-1, 0, 0, [(-hx, -hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (-hx, -hy, hz)]),
        (1, 0, 0, [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)]),
        (0, -1, 0, [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
        (0, 1, 0, [(-hx, hy, -hz), (hx, hy, -hz), (hx, hy, hz), (-hx, hy, hz)]),
    ]
    GL.glBegin(GL.GL_QUADS)
    for nx, ny, nz, verts in faces:
        GL.glNormal3f(nx, ny, nz)
        for v in verts:
            GL.glVertex3f(*v)
    GL.glEnd()


def _draw_scene(theta, alpha, arm_l, pen_l, pen_d):
    # from OpenGL import GLU
    GL.glClearColor(0.15, 0.15, 0.15, 1)
    GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

    GL.glLoadIdentity()
    # GLU.gluLookAt(0, 0.15, 0.45,  0, 0, 0,  0, 1, 0)
    view = _lookat([0, 0.15, 0.45], [0, 0, 0], [0, 1, 0])
    GL.glLoadMatrixd(view.T.flatten())

    base_w, base_h, base_d = 0.102, 0.101, 0.102
    rotor_d, rotor_h = 0.0202, 0.01
    rotary_top_l, rotary_top_d = 0.032, 0.012
    rotor_y = -(rotor_h + rotary_top_d / 2 - 0.0035)

    # Base
    GL.glPushMatrix()
    GL.glTranslatef(0, rotor_y - base_h / 2, 0)
    _draw_box(base_w, base_h, base_d, (0.45, 0.45, 0.45))
    GL.glPopMatrix()

    # Rotor (cylinder along Y)
    GL.glPushMatrix()
    GL.glTranslatef(0, rotor_y, 0)
    GL.glRotatef(-90, 1, 0, 0)
    _draw_cylinder(rotor_h, rotor_d / 2, (1, 1, 0))
    GL.glPopMatrix()

    # Rotary top + arm + pendulum all share the theta rotation
    GL.glPushMatrix()
    GL.glRotatef(np.degrees(theta), 0, 1, 0)

    GL.glPushMatrix()
    GL.glTranslatef(0, 0, -rotary_top_l / 2)
    _draw_cylinder(rotary_top_l, rotary_top_d / 2, (0.9, 0.1, 0.1))
    GL.glPopMatrix()

    _draw_cylinder(arm_l, 0.00325 / 2, (0.7, 0.7, 0.7))

    GL.glTranslatef(0, 0, arm_l)
    GL.glRotatef(np.degrees(alpha), 0, 0, 1)
    GL.glRotatef(-90, 1, 0, 0)
    _draw_cylinder(pen_l, pen_d / 2, (0.9, 0.1, 0.1))

    GL.glPopMatrix()
