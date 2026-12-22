"""리더암 (OMX-L): 사람이 손으로 움직이는 팔. 관절 각도와 그리퍼 손잡이만 읽음.

관절 모터 1~5는 토크를 끄고, 손잡이 모터 6은 약한 힘으로 펴진 자리로 돌아가게 함 (LeRobot omx_leader와 같은 방식)."""
import os

import numpy as np

from .omx import CURRENT_POSITION, RES, VOLTAGE_ERROR, MotorError, OmxMotors, raw_to_deg

ARM, GRIP = (1, 2, 3, 4, 5), 6


class Leader(OmxMotors):
    ids, models = (*ARM, GRIP), {1: 1200, 2: 1200, 3: 1200, 4: 1200, 5: 1200, 6: 1190}       # XL330-M288, 손잡이는 M077

    def __init__(self, port, follower="", sdk=None):
        if follower and os.path.exists(port) and os.path.realpath(port) == os.path.realpath(follower):
            raise MotorError(f"리더암 포트 {port}가 로봇(팔로워) 포트와 같아요. config.yaml의 leader.port를 고치세요")
        super().__init__(port, sdk)
        self.open_raw = self.shut_raw = None

    def open_port(self):
        try:
            super().open_port()
        except MotorError as e:
            raise MotorError(f"리더암: {e}\n  config.yaml의 leader.port를 확인하세요 (ls -l /dev/serial/by-id/)") from e

    def check(self):
        bad = {i: e for i, e in self.errors().items() if e != VOLTAGE_ERROR}
        if bad:
            raise MotorError(f"리더암 모터 하드웨어 오류 {{ID: 코드}}: {bad}. 리더암 전원을 껐다 켜세요")
        self.clear_voltage_error()
        self.set("Torque_Enable", 0)
        self.sign = np.array([-1.0 if self.get("Drive_Mode")[i] & 1 else 1.0 for i in ARM])

    def setup_grip(self, ask, spring):
        """손잡이의 펴진 위치와 쥔 위치를 재고, 펴진 자리로 돌아가는 힘을 켬."""
        self.set("Torque_Enable", 0, (GRIP,))
        while True:
            ask("리더암 그리퍼 손잡이를 활짝 편 채로 Enter > ")
            self.open_raw = self.get("Present_Position", (GRIP,))[GRIP]
            ask("손잡이를 끝까지 쥔 채로 Enter > ")
            self.shut_raw = self.get("Present_Position", (GRIP,))[GRIP]
            if 100 < abs(self.shut_raw - self.open_raw) < 2048:          # 9도 ~ 180도
                break
            print(f"편 위치와 쥔 위치의 차이가 이상해요 ({abs(self.shut_raw - self.open_raw) * 360 / RES:.0f}°). 다시 해주세요")
        self.set("Operating_Mode", CURRENT_POSITION, (GRIP,))
        now = self.get("Present_Position", (GRIP,))[GRIP]                # 모드를 바꾸면 바퀴 수가 달라질 수 있음
        turn = round((now - self.shut_raw) / 4096) * 4096
        self.open_raw, self.shut_raw = self.open_raw + turn, self.shut_raw + turn
        self.set("Goal_Current", int(spring), (GRIP,))
        self.set("Goal_Position", self.open_raw, (GRIP,))
        self.set("Torque_Enable", 1, (GRIP,))

    def read(self):
        """관절 5개의 모터 각도 [deg], 손잡이 (0 = 폄 .. 1 = 끝까지 쥠)."""
        raw = self.get("Present_Position")
        squeeze = (raw[GRIP] - self.open_raw) / (self.shut_raw - self.open_raw)
        return self.sign * raw_to_deg([raw[i] for i in ARM]), float(np.clip((squeeze - 0.05) / 0.9, 0, 1))      # 양 끝 5%는 여유

    def close(self):
        try:
            self.set("Torque_Enable", 0, (GRIP,))
        except MotorError:
            pass
        self.port.closePort()
