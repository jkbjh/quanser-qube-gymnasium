import numpy as np
from OpenGL import GL
from .gl_utils import _setup_gl, _make_egl_context, _make_pygame_context, _draw_scene


class QubeRendererEGL:
    WIDTH, HEIGHT = 1000, 600

    def __init__(self, theta, alpha, frequency, width=None, height=None):
        self.frequency = frequency
        self.theta, self.alpha = theta, alpha
        self.arm_l = 0.085
        self.pen_l = 0.129
        self.pen_d = 0.00475
        self._egl = None  # lazily initialised per mode
        self._pygame = False
        self.width = self.WIDTH if width is None else width
        self.height = self.HEIGHT if height is None else height

    def _ensure_context(self, mode):
        if mode == "rgb_array" and self._egl is None:
            self._egl = _make_egl_context(self.width, self.height)
            # offscreen FBO
            self._fbo = GL.glGenFramebuffers(1)
            rbo_col, rbo_dep = GL.glGenRenderbuffers(2)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo)
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, rbo_col)
            GL.glRenderbufferStorage(
                GL.GL_RENDERBUFFER, GL.GL_RGB8, self.width, self.height
            )
            GL.glFramebufferRenderbuffer(
                GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, rbo_col
            )
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, rbo_dep)
            GL.glRenderbufferStorage(
                GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24, self.width, self.height
            )
            GL.glFramebufferRenderbuffer(
                GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, rbo_dep
            )
            _setup_gl(self.width, self.height)

        elif mode == "human" and not self._pygame:
            _make_pygame_context(self.width, self.height)
            self._pygame = True
            _setup_gl(self.width, self.height)

    def render(self, theta, alpha, mode="human"):
        self.theta, self.alpha = theta, alpha
        self._ensure_context(mode)

        if mode == "rgb_array":
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo)
            GL.glViewport(0, 0, self.width, self.height)
            _draw_scene(theta, alpha, self.arm_l, self.pen_l, self.pen_d)
            buf = GL.glReadPixels(
                0, 0, self.width, self.height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE
            )
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            return np.flipud(
                np.frombuffer(buf, dtype=np.uint8).reshape(self.height, self.width, 3)
            )

        elif mode == "human":
            import pygame

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
                    return
            GL.glViewport(0, 0, self.width, self.height)
            _draw_scene(theta, alpha, self.arm_l, self.pen_l, self.pen_d)
            pygame.display.flip()
            pygame.time.Clock().tick(self.frequency * 1.5)

    def close(self):
        if self._pygame:
            import pygame

            pygame.quit()
            self._pygame = False
        if self._egl:
            from OpenGL import EGL

            display, surface, ctx = self._egl
            EGL.eglDestroyContext(display, ctx)
            EGL.eglDestroySurface(display, surface)
            EGL.eglTerminate(display)
            self._egl = None


class QubeRendererVPython:
    def __init__(self, theta, alpha, frequency, width=1000, height=600):
        import vpython as vp

        self.frequency = frequency
        vp.scene.width, vp.scene.height = width, height
        vp.scene.range = 0.25
        vp.scene.title = "QubeServo2-USB rotary pendulum"

        # Dimensions of the rotary pendulum parts
        base_w, base_h, base_d = 0.102, 0.101, 0.102  # width, height, & len of base
        rotor_d, rotor_h = 0.0202, 0.01  # height, diameter of the rotor platform
        rotary_top_l, rotary_top_d = 0.032, 0.012  # height, diameter of the rotary top
        self.arm_l, arm_d = 0.085, 0.00325  # height, diameter of the arm
        self.pen_l, self.pen_d = 0.129, 0.00475  # height, diameter of the pendulum

        # Origin of parts
        arm_origin = vp.vec(0, 0, 0)
        self.rotary_top_origin = vp.vec(0, 0, -rotary_top_l / 2)
        rotor_origin = arm_origin - vp.vec(0, rotor_h + rotary_top_d / 2 - 0.0035, 0)
        base_origin = rotor_origin - vp.vec(0, base_h / 2, 0)

        # Create the part objects
        self._base = vp.box(
            pos=base_origin,
            size=vp.vec(base_w, base_h, base_d),
            color=vp.vec(0.45, 0.45, 0.45),
        )
        self._rotor = vp.cylinder(
            pos=rotor_origin,
            axis=vp.vec(0, 1, 0),
            size=vp.vec(rotor_h, rotor_d, rotor_d),
            color=vp.color.yellow,
        )
        self._rotary_top = vp.cylinder(
            pos=self.rotary_top_origin,
            axis=vp.vec(0, 0, 1),
            size=vp.vec(rotary_top_l, rotary_top_d, rotary_top_d),
            color=vp.color.red,
        )
        self._arm = vp.cylinder(
            pos=arm_origin,
            axis=vp.vec(0, 0, 1),
            size=vp.vec(self.arm_l, arm_d, arm_d),
            color=vp.vec(0.7, 0.7, 0.7),
        )
        self._pendulum = vp.cylinder(
            pos=self.pendulum_origin(theta),
            axis=vp.vec(0, 1, 0),
            size=vp.vec(self.pen_l, self.pen_d, self.pen_d),
            color=vp.color.red,
        )

        # Rotate parts to their init orientations
        self._rotary_top.rotate(angle=theta, axis=vp.vec(0, 1, 0), origin=arm_origin)
        self._arm.rotate(angle=theta, axis=vp.vec(0, 1, 0), origin=arm_origin)
        self._pendulum.rotate(
            angle=alpha,
            axis=self.pendulum_axis(theta),
            origin=self.pendulum_origin(theta),
        )
        self.theta, self.alpha = theta, alpha

    def pendulum_origin(self, theta):
        import vpython as vp

        x = self.arm_l * np.sin(theta)
        y = 0
        z = self.arm_l * np.cos(theta)
        return vp.vec(x, y, z)

    def pendulum_axis(self, theta):
        import vpython as vp

        x = np.sin(theta)
        y = 0
        z = np.cos(theta)
        return vp.vec(x, y, z)

    def render(self, theta, alpha):
        import vpython as vp

        dtheta = theta - self.theta
        self.theta = theta

        self._arm.rotate(angle=dtheta, axis=vp.vec(0, 1, 0), origin=vp.vec(0, 0, 0))
        self._rotary_top.rotate(
            angle=dtheta, axis=vp.vec(0, 1, 0), origin=vp.vec(0, 0, 0)
        )
        self._pendulum.origin = self.pendulum_origin(theta)
        self._pendulum.pos = self.pendulum_origin(theta)
        self._pendulum.axis = vp.vec(0, 1, 0)
        self._pendulum.size = vp.vec(self.pen_l, self.pen_d, self.pen_d)
        self._pendulum.rotate(
            angle=alpha,
            axis=self.pendulum_axis(theta),
            origin=self.pendulum_origin(theta),
        )
        vp.rate(self.frequency)

    def close(self, *args, **kwargs):
        pass


class QubeRenderer2D:
    def __init__(self, theta, alpha, frequency, width=640, height=240):
        self._width, self._height = width, height
        self._theta_origin = (self._width // 2 - 150, self._height // 2)
        self._alpha_origin = (self._width // 2 + 150, self._height // 2)
        self._arm_length = 100
        self._frequency = frequency

        self._window = None
        self._clock = None

    def _draw_arm(self, surface, origin, angle, color):
        import pygame

        half_w = 2
        corners = np.array(
            [
                [-half_w, 0],
                [half_w, 0],
                [half_w, self._arm_length],
                [-half_w, self._arm_length],
            ],
            dtype=float,
        )
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        rotated = (rot @ corners.T).T
        rotated[:, 1] *= -1  # flip y for pygame
        rotated += np.array(origin)
        pygame.draw.polygon(surface, color, rotated.tolist())

    def render(self, theta, alpha, mode="human"):
        import pygame

        if self._window is None and mode == "human":
            pygame.init()
            pygame.display.init()
            self._window = pygame.display.set_mode((self._width, self._height))
            pygame.display.set_caption("Qube 2D")
        if self._clock is None and mode == "human":
            self._clock = pygame.time.Clock()

        # Always draw to an offscreen canvas
        canvas = pygame.Surface((self._width, self._height))
        canvas.fill((255, 255, 255))

        pygame.draw.circle(
            canvas, (128, 128, 128), self._theta_origin, self._arm_length, width=1
        )
        pygame.draw.circle(
            canvas, (204, 0, 0), self._alpha_origin, self._arm_length, width=1
        )
        self._draw_arm(canvas, self._theta_origin, theta + np.pi, (128, 128, 128))
        self._draw_arm(canvas, self._alpha_origin, alpha, (204, 0, 0))

        if mode == "human":
            self._window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            # self._clock.tick(self._frequency)
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        if self._window is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
            self._window = None
            self._clock = None
