"""Render-only USD geometry and a switchable version of the Webots direction disc."""
from collections import deque
import math

from configuration import SIM

RADIUS = 2.0
SPEED_SCALE = 3.0  # A speed of 0.1 m/s occupies 0.3 m on the floor.
ROOT = '/World/PolicyVisualization'


def heading_vector(vx, vy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * vx - s * vy, s * vx + c * vy)


def draw_disc(path, options):
    from PIL import Image, ImageDraw, ImageFont
    size = 2048
    center = size / 2
    px = (center - 3) / RADIUS
    image = Image.new('RGB', (size, size), '#142332')
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype('arial.ttf', 29)
    except OSError:
        font = ImageFont.truetype('DejaVuSans.ttf', 29)
    def point(x, y):
        return center + px*x, center - px*y

    draw.ellipse((2, 2, size-3, size-3), fill='#233a4a')
    if options['distance_scale']:
        step = options['ring_spacing_m']
        for index in range(1, int(RADIUS/step + 1e-8) + 1):
            r = index * step
            draw.ellipse((*point(-r, r), *point(r, -r)), outline='#7896a4', width=3)
            x, y = point(r*.9239, r*.3827)
            draw.text((x-5, y+3), f'{r:g} m', font=font, fill='white', anchor='rt')
    if options['angle_scale']:
        for deg in range(0, 360, 10):
            c, s = heading_vector(1., 0., math.radians(deg))
            draw.line((point(0., 0.), point(RADIUS*c, RADIUS*s)), fill='#536e80', width=2)
            inner = RADIUS - (.12 if deg % 30 == 0 else .065)
            draw.line((point(inner*c, inner*s), point(RADIUS*c, RADIUS*s)), fill='#a7bec8', width=4)
            if deg % 30 == 0:
                draw.text(point(1.76*c, 1.76*s), f'{deg}°', font=font, fill='white',
                          stroke_width=3, stroke_fill='#192a38', anchor='mm')
    if options['axes']:
        for x, y, label in ((1., 0., '+X'), (0., 1., '+Y')):
            draw.line((point(-RADIUS*x, -RADIUS*y), point(RADIUS*x, RADIUS*y)), fill='#eec77c', width=3)
            tip = point(1.55*x, 1.55*y)
            draw.polygon([tip, point(1.47*x-.03*y, 1.47*y+.03*x),
                          point(1.47*x+.03*y, 1.47*y-.03*x)], fill='#eec77c')
            draw.text(point(1.40*x+.06*y, 1.40*y+.06*x), label, font=font, fill='white', anchor='mm')
    if options['start_marker']:
        draw.ellipse((*point(-.035, .035), *point(.035, -.035)), fill='#ffbf4d')
        draw.text(point(.045, -.045), 'START', font=font, fill='white')
    image.save(path)


class SceneOverlay:
    def __init__(self, stage, folder, options):
        from pxr import Sdf, UsdGeom, UsdShade
        self.options = options
        self.history = deque(maxlen=8192)
        self.curves = {}
        root = UsdGeom.Xform.Define(stage, ROOT)
        self.origin_op = root.AddTranslateOp()
        if any(options[k] for k in ('angle_scale', 'distance_scale', 'axes', 'start_marker')):
            texture = folder/'direction_disc.png'
            draw_disc(texture, options)
            floor = UsdGeom.Xform.Define(stage, ROOT+'/Disc')
            floor.GetPrim().GetReferences().AddReference((SIM/'assets/walk_ground_scale.usda').as_posix())
            shader = UsdShade.Shader.Get(stage, ROOT+'/Disc/Ink/Texture')
            shader.GetInput('file').Set(Sdf.AssetPath(texture.as_posix()))

    def create_motion_curves(self, stage):
        from pxr import UsdGeom
        styles = [('Trajectory', 'trajectory', (.1, .85, .95), .012),
                  ('Heading', 'heading', (1., .82, .18), .018),
                  ('Command', 'velocity_arrows', (.20, 1., .25), .019),
                  ('Actual', 'velocity_arrows', (1., .25, .15), .012)]
        for name, option, color, width in styles:
            if self.options[option]:
                curve = UsdGeom.BasisCurves.Define(stage, ROOT+'/'+name)
                curve.CreateTypeAttr('linear')
                curve.CreateWidthsAttr([width])
                curve.SetWidthsInterpolation('constant')
                curve.CreateDisplayColorAttr([color])
                self.curves[name] = curve

    def reset(self, position):
        self.origin = tuple(map(float, position[:2]))
        self.origin_op.Set((*self.origin, 0.))
        self.history.clear()

    def line(self, name, points, counts):
        curve = self.curves[name]
        curve.GetPointsAttr().Set(list(points))
        curve.GetCurveVertexCountsAttr().Set(counts)

    def arrow(self, name, x, y, vector, z):
        dx, dy = vector
        length = math.hypot(dx, dy)
        if length < 1e-5:
            self.line(name, [], [])
            return
        tip = (x+dx, y+dy, z)
        scale = min(.08/length, .32)
        left = (tip[0]-scale*(dx+.5*dy), tip[1]-scale*(dy-.5*dx), z)
        right = (tip[0]-scale*(dx-.5*dy), tip[1]-scale*(dy+.5*dx), z)
        self.line(name, [(x,y,z), tip, left, tip, right], [2,3])

    def update(self, pos, yaw, command, world_velocity):
        # All curve coordinates are local to the fixed post-settle origin.
        x, y = float(pos[0])-self.origin[0], float(pos[1])-self.origin[1]
        if 'Trajectory' in self.curves:
            point = (x, y, .014)
            if not self.history or math.dist(point, self.history[-1]) >= .004:
                self.history.append(point)
                count = len(self.history)
                self.line('Trajectory', self.history if count > 1 else [], [count] if count > 1 else [])
        if 'Heading' in self.curves:
            self.arrow('Heading', x, y, heading_vector(.29, 0., yaw), float(pos[2])+.23)
        if 'Command' in self.curves:
            self.arrow('Command', x, y, heading_vector(command[0]*SPEED_SCALE, command[1]*SPEED_SCALE, yaw), .060)
            self.arrow('Actual', x, y, (world_velocity[0]*SPEED_SCALE, world_velocity[1]*SPEED_SCALE), .087)
