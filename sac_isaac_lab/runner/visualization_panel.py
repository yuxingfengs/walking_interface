"""Isaac Sim controls; UI callbacks never step or reset physics directly."""
import math


class ControlPanel:
    def __init__(self, command, limits, telemetry, model_name):
        import omni.ui as ui
        self.reset_requested = False
        self.quit_requested = False
        self.models = []
        self.labels = {}
        self.window = ui.Window('NAO Policy Visualization', width=465, height=420 if telemetry else 190)
        with self.window.frame:
            with ui.VStack(spacing=4, height=0):
                ui.Label(model_name)
                ui.Label('Body command   +vx forward   +vy left   +yaw counterclockwise')
                for label, initial, (low, high) in zip(('vx (m/s)', 'vy (m/s)', 'yaw rate (rad/s)'), command, limits):
                    with ui.HStack(height=23):
                        ui.Label(label, width=123)
                        slider = ui.FloatSlider(min=low, max=high, step=.001, precision=3)
                        slider.model.set_value(float(initial))
                        self.models.append(slider.model)
                with ui.HStack(height=26):
                    ui.Button('Reset episode', clicked_fn=self.request_reset)
                    ui.Button('Exit viewer', clicked_fn=self.request_quit)
                if telemetry:
                    for key in ('body_x', 'body_y', 'yaw_rate', 'world', 'pose', 'status'):
                        self.labels[key] = ui.Label('')
                    ui.Label('Heading: yellow    Command: green    Actual: red    Path: cyan')
        self.window.deferred_dock_in('Stage', ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)

    def request_reset(self):
        self.reset_requested = True

    def request_quit(self):
        self.quit_requested = True

    def command(self):
        return [model.as_float for model in self.models]

    def update(self, step, status, yaw, displacement, command, body, world):
        if self.labels:
            for key, axis, unit, target, actual in zip(('body_x','body_y','yaw_rate'),
                    ('Body vx','Body vy','Yaw rate'), ('m/s','m/s','rad/s'), command, body):
                self.labels[key].text = f'{axis}    Command {target:+.3f}    Actual {actual:+.3f} {unit}'
            self.labels['world'].text = f'World actual    vx {world[0]:+.3f}    vy {world[1]:+.3f} m/s'
            self.labels['pose'].text = f'World yaw {math.degrees(yaw):+.1f}°    Displacement {displacement:.3f} m'
            self.labels['status'].text = f'Episode step {step}    Robot status: {status}'
