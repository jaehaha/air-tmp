"""OMX 모터 통신 (Dynamixel protocol 2.0, ROBOTIS SDK).

모터 값과의 변환은 LeRobot omx_follower와 같습니다: 팔 = (raw - 2047.5) * 360 / 4095 [deg], 그리퍼 = raw / 4095 * 100 [%]."""
import time

import numpy as np

ARM_IDS = (11, 12, 13, 14, 15)
GRIP_ID = 16
IDS = (*ARM_IDS, GRIP_ID)
MODELS = {11: 1060, 12: 1060, 13: 1060, 14: 1200, 15: 1200, 16: 1200}       # XL430-W250, XL330-M288
BAUD = 1_000_000
RES = 4095
VOLTAGE_ERROR = 1                          # Hardware_Error_Status 비트
EXTENDED_POSITION, CURRENT_POSITION = 4, 5
MODES = {i: CURRENT_POSITION if i == GRIP_ID else EXTENDED_POSITION for i in IDS}

REG = {                                    # 이름: (주소, 바이트, 부호 있음)
    "Return_Delay_Time": (9, 1, False), "Drive_Mode": (10, 1, False), "Operating_Mode": (11, 1, False),
    "Homing_Offset": (20, 4, True), "Max_Voltage_Limit": (32, 2, False), "Min_Voltage_Limit": (34, 2, False),
    "Torque_Enable": (64, 1, False), "Hardware_Error_Status": (70, 1, False),
    "Position_D_Gain": (80, 2, False), "Position_I_Gain": (82, 2, False), "Position_P_Gain": (84, 2, False),
    "Goal_Current": (102, 2, True), "Goal_Position": (116, 4, True), "Present_Current": (126, 2, True), "Present_Position": (132, 4, True),
    "Present_Input_Voltage": (144, 2, False), "Present_Temperature": (146, 1, False),
}


class MotorError(Exception):
    pass


def raw_to_deg(raw):
    return (np.asarray(raw, float) - RES / 2) * 360 / RES


def deg_to_raw(deg):
    return [int(v * RES / 360 + RES / 2) for v in deg]


def raw_to_pct(raw):
    return float(min(max(raw, 0), RES)) / RES * 100


def pct_to_raw(pct):
    return int(min(max(pct, 0.0), 100.0) / 100 * RES)


class OmxMotors:
    realtime = True
    ids, models = IDS, MODELS

    def __init__(self, port, sdk=None):
        if sdk is None:
            import dynamixel_sdk as sdk
        self.sdk, self.name = sdk, port
        self.port, self.pkt = sdk.PortHandler(port), sdk.PacketHandler(2.0)

    # ------------------------------------------------------------ 레지스터
    def get(self, reg, ids=None):
        addr, size, signed = REG[reg]
        ids = ids or self.ids
        rd = self.sdk.GroupSyncRead(self.port, self.pkt, addr, size)
        for i in ids:
            rd.addParam(i)
        for _ in range(3):
            comm = rd.txRxPacket()
            if comm == self.sdk.COMM_SUCCESS:
                break
        else:
            raise MotorError(f"모터 읽기 실패 ({reg}): {self.pkt.getTxRxResult(comm)}")
        out = {i: rd.getData(i, addr, size) for i in ids}
        return {i: v - (1 << 8 * size) if signed and v >> (8 * size - 1) else v for i, v in out.items()}

    def set(self, reg, value, ids=None):
        """모터마다 쓰고 응답 확인."""
        addr, size, _ = REG[reg]
        fn = {1: self.pkt.write1ByteTxRx, 2: self.pkt.write2ByteTxRx, 4: self.pkt.write4ByteTxRx}[size]
        for i in ids or self.ids:
            v = value[i] if isinstance(value, dict) else value
            comm, err = fn(self.port, i, addr, v & ((1 << 8 * size) - 1))
            if comm != self.sdk.COMM_SUCCESS:
                raise MotorError(f"모터 {i} 쓰기 실패 ({reg}): {self.pkt.getTxRxResult(comm)}")
            if err:
                raise MotorError(f"모터 {i} 오류 ({reg}): {self.pkt.getRxPacketError(err)}")

    def set_goal(self, goals):
        """모든 모터에 목표 위치를 한 번에 보냄 (응답 없음)."""
        addr, size, _ = REG["Goal_Position"]
        wr = self.sdk.GroupSyncWrite(self.port, self.pkt, addr, size)
        for i, v in goals.items():
            wr.addParam(i, list(int(v).to_bytes(size, "little", signed=True)))
        comm = wr.txPacket()
        if comm != self.sdk.COMM_SUCCESS:
            raise MotorError(f"목표 위치 보내기 실패: {self.pkt.getTxRxResult(comm)}")

    # ------------------------------------------------------------ 연결
    def open_port(self):
        try:
            if not (self.port.openPort() and self.port.setBaudRate(BAUD)):
                raise OSError("포트를 열지 못함")
        except OSError as e:                                  # SerialException 포함
            raise MotorError(f"로봇 포트를 열 수 없어요: {self.name}\n  USB 케이블과 다른 프로그램이 쓰는 중인지 확인하세요 ({e})") from e

    def open(self):
        """포트를 열고 모터를 확인. 모터에는 아무것도 쓰지 않음."""
        self.open_port()
        found = {}
        for i in self.ids:
            model, comm, _ = self.pkt.ping(self.port, i)
            if comm == self.sdk.COMM_SUCCESS:
                found[i] = model
        if not found:
            raise MotorError("USB는 연결됐지만 모터가 하나도 응답하지 않아요. 로봇 전원(어댑터, 스위치)을 확인하세요")
        if found != self.models:
            raise MotorError(f"모터 구성이 달라요. 응답한 모터 {{ID: 모델}}: {found}, 필요한 구성: {self.models}")
        self.check()

    def check(self):
        homing, drive = self.get("Homing_Offset"), self.get("Drive_Mode")
        if any(homing.values()) or any(v & 1 for v in drive.values()):        # 영점 이동 / 방향 반전: 각도 변환이 틀림
            raise MotorError(f"모터 영점이나 방향이 공장 기본값이 아니라 각도를 믿을 수 없어요: Homing_Offset {homing}, Drive_Mode {drive}")
        err = {i: e for i, e in self.errors().items() if e != VOLTAGE_ERROR}
        if err:
            raise MotorError(f"모터 하드웨어 오류 {{ID: 코드}}: {err}. 원인(과부하, 과열, 전압)을 없애고 로봇 전원을 껐다 켜세요")

    def errors(self):
        return {i: e for i, e in self.get("Hardware_Error_Status").items() if e}

    def clear_voltage_error(self):
        """남아 있는 전압 오류 기록을 모터 재시작으로 지움. 기록이 있으면 모터가 모든 쓰기에 오류를 돌려줌.

        재시작하면 토크가 꺼지므로 팔을 받친 상태에서만 부를 것."""
        ids = list(self.errors())
        if not ids:
            return
        volt, lo, hi = (self.get(r) for r in ("Present_Input_Voltage", "Min_Voltage_Limit", "Max_Voltage_Limit"))
        bad = {i: volt[i] / 10 for i in ids if not lo[i] <= volt[i] <= hi[i]}
        if bad:
            raise MotorError(f"모터 전압이 범위를 벗어났어요 {{ID: V}}: {bad}. 전원 어댑터를 확인하세요")
        for i in ids:
            self.pkt.reboot(self.port, i)
        time.sleep(1.0)
        if self.errors():
            raise MotorError(f"모터를 재시작해도 오류가 남아요 {{ID: 코드}}: {self.errors()}. 로봇 전원을 껐다 켜세요")
        print(f"모터 {ids}의 전압 오류 기록을 지웠어요 (지금 {[volt[i] / 10 for i in ids]} V, 정상)")

    def holding(self):
        """이미 토크가 켜져 있고 설정도 맞으면 True (토크를 끄지 않고 이어받을 수 있음)."""
        return (not self.errors() and all(self.get("Torque_Enable").values()) and self.get("Operating_Mode") == MODES
                and not any(self.get("Drive_Mode").values()))

    def enable(self):
        """모터 설정 후 토크를 켬. 설정하는 동안 토크가 꺼져 팔이 처짐."""
        self.clear_voltage_error()
        self.set("Torque_Enable", 0)
        self.set("Return_Delay_Time", 0)
        self.set("Drive_Mode", 0)                             # 정방향, 속도 기준 프로파일
        self.set("Operating_Mode", MODES)
        for reg, v in (("Position_P_Gain", 1500), ("Position_I_Gain", 0), ("Position_D_Gain", 600)):
            self.set(reg, v, ids=(13,))                       # 팔꿈치
        self.set_goal(self.get("Present_Position"))           # 예전 목표로 튀지 않게
        self.set("Torque_Enable", 1)

    def release(self):
        """모든 모터의 토크를 끔. 오류가 난 모터가 있어도 나머지까지 전부 시도하고 결과를 확인."""
        addr = REG["Torque_Enable"][0]
        for i in IDS:
            for _ in range(3):
                if self.pkt.write1ByteTxRx(self.port, i, addr, 0)[0] == self.sdk.COMM_SUCCESS:
                    break
        on = [i for i, v in self.get("Torque_Enable").items() if v]
        if on:
            raise MotorError(f"모터 {on}의 토크가 안 꺼졌어요. 팔을 받치고 로봇 전원을 끄세요")

    # ------------------------------------------------------------ 제어 (deg, %)
    def read(self):
        raw = self.get("Present_Position")
        return raw_to_deg([raw[i] for i in ARM_IDS]), raw_to_pct(raw[GRIP_ID])

    def grip_goal(self):
        return raw_to_pct(self.get("Goal_Position", (GRIP_ID,))[GRIP_ID])

    def write(self, arm_deg, grip_pct):
        self.set_goal({**dict(zip(ARM_IDS, deg_to_raw(arm_deg))), GRIP_ID: pct_to_raw(grip_pct)})

    def close(self):
        """포트만 닫음. 토크는 그대로 둬서 자세를 유지."""
        self.port.closePort()
