import argparse
import math
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None

try:
    import pywinusb.hid as hid
except ImportError:
    hid = None

VID, PID = 0x64BD, 0x74E3
CMD_ATIVACAO = [0x00, 0xB3, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]
_LIXO = bytes(set(range(256)) - {48, 49})
_TABELA = [format(i, "08b").encode("ascii") for i in range(256)]

CAMPOS_JANELA = ["window_id", "db_timestamp", "db_value", "unidade", "velocidade",
                 "window_start_timestamp", "window_end_timestamp", "start_bit_index", "end_bit_index",
                 "n_bits", "n_zeros", "n_ones", "p_zero", "p_one", "shannon_entropy", "min_entropy",
                 "lag1_corr", "split", "block_id", "raw_report_hex"]


def agora():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class Estado:
    def __init__(self):
        self.parar = threading.Event()
        self.primeira_leitura = threading.Event()
        self.concluido = threading.Event()
        self.gravando = False
        self.pedir_reset = False
        self.alvo_bits = 0
        self.n_local = 0
        self.buf = bytearray()
        self.leituras = []
        self.ultima = None                    
        self.hist = deque(maxlen=4000)        
        self.ultimo_registro = None
        self.erro = None


st = Estado()

class EstadoSim:
    def __init__(self):
        self.alvo = 45.0
        self.db = 45.0
        self.rng = np.random.default_rng(0)

    def passo(self):
        self.db += (self.alvo - self.db) * 0.35 + self.rng.normal(0, 0.3)
        return self.db

    def p1(self):
        return float(np.clip(0.55 + 0.02 * max(0.0, self.db - 95.0), 0.02, 0.98))   # limiar em 95 dB


class SerialSimulado:

    def __init__(self, taxa, sim):
        self.taxa, self.sim = taxa, sim
        self.t0 = time.monotonic()
        self.entregues = 0
        self.rng = np.random.default_rng(1)

    @property
    def in_waiting(self):
        return max(0, int((time.monotonic() - self.t0) * self.taxa) - self.entregues)

    def read(self, n):
        disp = self.in_waiting
        if disp == 0:
            time.sleep(0.005)
            return b""
        n = min(n, disp)
        self.entregues += n
        return ((self.rng.random(n) < self.sim.p1()).astype(np.uint8) + 48).tobytes()

    def reset_input_buffer(self):
        self.entregues = int((time.monotonic() - self.t0) * self.taxa)

    def close(self):
        pass


def hid_simulado(a, sim, callback):
    while not st.parar.is_set():
        v = int(round(sim.passo() * 10))
        callback([0, v // 256, v % 256, 0x40])     
        st.parar.wait(1.0 / 8.0)


def serial_worker(ser, a):
    try:
        while not st.parar.is_set():
            if st.pedir_reset:                    
                ser.reset_input_buffer()
                st.pedir_reset = False
                st.gravando = True
            chunk = ser.read(ser.in_waiting or 1)
            if not chunk or not st.gravando or not st.primeira_leitura.is_set():
                continue                          
            if a.formato == "ascii":
                bits = chunk.translate(None, _LIXO)
            else:
                bits = b"".join(map(_TABELA.__getitem__, chunk))
            bits = bits[: st.alvo_bits - st.n_local]
            if bits:
                st.buf += bits
                st.n_local += len(bits)           
            if st.n_local >= st.alvo_bits:
                st.gravando = False
                st.concluido.set()
    except Exception as e:
        st.erro = f"Erro na leitura serial: {e}"
        st.parar.set()


def decodificar(data):
    return {"db": (data[1] * 256 + data[2]) * 0.1,
            "unidade": "dBC" if data[3] & 16 else "dBA",
            "velocidade": "Fast" if data[3] & 64 else "Slow",
            "raw_hex": bytes(data).hex(" ")}


def ao_receber_factory(a):
    intervalo_min = (1.0 / a.db_hz) if a.db_hz > 0 else 0.0

    def ao_receber(data):
        if len(data) < 4:
            return
        t = time.monotonic()
        r = decodificar(data)
        r["timestamp"] = agora()
        st.ultima = r
        st.hist.append((t, r["db"]))
        if not st.gravando:
            return
        if st.ultimo_registro is not None and intervalo_min > 0 and (t - st.ultimo_registro) < intervalo_min:
            return                                
        r["bit"] = st.n_local                     
        st.leituras.append(r)
        st.primeira_leitura.set()

    return ao_receber


def hid_worker(a, ao_receber):
    if hid is None:
        st.erro = "Pacote pywinusb ausente: py -m pip install pywinusb"
        st.parar.set()
        return
    disp = None
    try:
        achados = [d for d in hid.find_all_hid_devices() if d.vendor_id == a.vid and d.product_id == a.pid]
        if not achados:
            st.erro = f"Decibelimetro nao encontrado (VID={a.vid:#06x}, PID={a.pid:#06x})."
            st.parar.set()
            return
        disp = achados[0]
        disp.open()
        print(f"[INFO] Decibelimetro conectado: {disp.product_name}")
        disp.set_raw_data_handler(ao_receber)
        while not st.parar.is_set():
            disp.send_output_report(CMD_ATIVACAO)
            st.parar.wait(a.poll)
    except Exception as e:
        st.erro = f"Erro no decibelimetro: {e}"
        st.parar.set()
    finally:
        if disp is not None:
            try:
                disp.close()
            except Exception:
                pass

def metricas(seg):
    n = int(seg.size)
    vazio = dict(n_bits=n, n_zeros="", n_ones="", p_zero="", p_one="", shannon_entropy="", min_entropy="", lag1_corr="")
    if n == 0:
        return vazio
    n1 = int(seg.sum())
    n0 = n - n1
    p0, p1 = n0 / n, n1 / n
    h = -sum(p * math.log2(p) for p in (p0, p1) if p > 0)
    hmin = -math.log2(max(p0, p1))
    corr = ""
    if n > 2:
        m = n - 1
        n11 = int(np.count_nonzero((seg[:-1] == 1) & (seg[1:] == 1)))
        px, py = (n1 - int(seg[-1])) / m, (n1 - int(seg[0])) / m
        vx, vy = px * (1 - px), py * (1 - py)
        if vx > 0 and vy > 0:
            corr = f"{(n11 / m - px * py) / math.sqrt(vx * vy):.8f}"
    return dict(n_bits=n, n_zeros=n0, n_ones=n1, p_zero=f"{p0:.8f}", p_one=f"{p1:.8f}",
                shannon_entropy=f"{h:.8f}", min_entropy=f"{hmin:.8f}", lag1_corr=corr)


def iniciar_gravacao(bits_alvo):
    st.buf = bytearray()
    st.n_local = 0
    st.leituras = []
    st.ultimo_registro = None
    st.primeira_leitura.clear()
    st.concluido.clear()
    st.alvo_bits = bits_alvo
    st.pedir_reset = True                         
    t0 = time.monotonic()
    while not st.gravando and time.monotonic() - t0 < 5:
        time.sleep(0.01)
