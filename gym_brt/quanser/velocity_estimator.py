import numpy as np


def wrap_angle(diff):
    """Wrap an angle difference to (-pi, pi]."""
    return (diff + np.pi) % (2 * np.pi) - np.pi


class RLSVelocityEstimator:
    def __init__(self, lambda_=0.3, v0=0.0, P0=1e6):
        """
        Initialize the RLS velocity estimator.

        Parameters:
        - lambda_: Forgetting factor (0 < lambda_ <= 1).
        - v0: Initial velocity estimate.
        - P0: Initial inverse covariance matrix.
        """
        self.v0 = v0
        self.P0 = P0
        self.lambda_ = lambda_
        self.v = self.v0
        self.P = self.P0
        self.x_prev = None

    def reset(self):
        self.v = self.v0
        self.P = self.P0
        self.x_prev = None

    def update(self, x_k, delta_t):
        """
        Update the velocity estimate with new position and time delta.

        Parameters:
        - x_k: Current position measurement.
        - delta_t: Time since last measurement.

        Returns:
        - Current velocity estimate.
        """
        if self.x_prev is None:
            # First call: just store the initial position and time
            self.x_prev = x_k
            return self.v

        # Kalman gain
        K = (self.P * delta_t) / (self.lambda_ + (delta_t**2) * self.P)

        # Update velocity estimate (wrap angular displacement to handle wraparound)
        angular_displacement = wrap_angle(x_k - self.x_prev)
        self.v = self.v + K * (angular_displacement - self.v * delta_t)

        # Update inverse covariance matrix
        self.P = (1 / self.lambda_) * (self.P - K * delta_t * self.P)

        # Store current position for next update
        self.x_prev = x_k

        return self.v


class LowpassVelocityEstimator:
    def __init__(self, alpha=50):
        self.alpha = alpha  # fixed: was hardcoded to 50, ignoring the parameter
        self.v = None
        self._v_cstate = 0.0
        self._x_prev = None

    def reset(self):
        self.v = None
        self._v_cstate = 0.0
        self._x_prev = None

    def update(self, x_k, delta_t):
        alpha = self.alpha

        if self._x_prev is None:
            self._x_prev = x_k
            self._v_cstate = 0.0
            self.v = 0.0
            return self.v

        # Unwrap angle locally to keep the filter input continuous across wraparound
        x_unwrapped = self._x_prev + wrap_angle(x_k - self._x_prev)

        self.v = -(alpha**2) * self._v_cstate + alpha * x_unwrapped
        self._v_cstate += (-alpha * self._v_cstate + x_unwrapped) * delta_t
        self._x_prev = x_k
        return self.v
