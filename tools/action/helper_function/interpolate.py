"""A two-keyframe clamped cubic, normalized to the interval [0, 1]."""
try:
    from scipy.interpolate import CubicSpline
except ModuleNotFoundError as error:
    if error.name != "scipy":
        raise
    CubicSpline = None


if CubicSpline is None:
    def clamped_progress(u):
        """Exact two-keyframe solution for installations without SciPy."""
        return u * u * (3. - 2. * u)
else:
    _curve = CubicSpline([0., 1.], [0., 1.], bc_type="clamped")

    def clamped_progress(u):
        """Interpolation weight at normalized time u, with zero endpoint velocity."""
        return float(_curve(u))
