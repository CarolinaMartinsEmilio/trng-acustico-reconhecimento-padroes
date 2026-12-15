import argparse
import csv
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import coletor_patamares as cp
from coletor_patamares import st, agora, metricas

CAMPOS = cp.CAMPOS_JANELA[:20] + ["segmento"]


class EstadoSimC(cp.EstadoSim):
    def __init__(self):
        super().__init__()
        self.t_troca = 0.0

    def passo(self):
        if time.monotonic() > self.t_troca:
            self.alvo = float(self.rng.choice([50, 60, 70, 88, 92, 96, 100, 104]))
            self.t_troca = time.monotonic() + float(self.rng.uniform(2, 8))
        return super().passo()


def montar_janelas_c(seg, leituras, buf, desloc, id0, ts_fim):
    arr = np.frombuffer(bytes(buf), dtype=np.uint8) - 48
    total = len(arr)
    linhas = []
    for i, l in enumerate(leituras):
        prox = leituras[i + 1] if i + 1 < len(leituras) else None
        ini = l["bit"] + 1
        fim = prox["bit"] if prox else total
        if fim < ini:
            continue
        linhas.append({
            "window_id": id0 + len(linhas) + 1, "db_timestamp": l["timestamp"], "db_value": f'{l["db"]:.1f}',
            "unidade": l["unidade"], "velocidade": l["velocidade"],
            "window_start_timestamp": l["timestamp"],
            "window_end_timestamp": prox["timestamp"] if prox else ts_fim,
            "start_bit_index": desloc + ini, "end_bit_index": desloc + fim,
            **metricas(arr[ini - 1:fim]),
            "split": "treino", "block_id": (desloc + ini - 1) // 1_000_000 + 1,
            "raw_report_hex": l["raw_hex"],
            "segmento": seg,
        })
    return linhas


def fechar_segmento(D, seg, ts_fim):
    st.gravando = False
    n_bits = len(st.buf)
    linhas = montar_janelas_c(seg, list(st.leituras), st.buf, D.n_bits_total, D.n_janelas_total, ts_fim)
    if n_bits:
        D.f_bits.write(bytes(st.buf))
        D.f_bits.flush()
    for l in linhas:
        D.w.writerow(l)
        D.cobertura_add(float(l["db_value"]))
    D.f_jan.flush()
    D.n_bits_total += n_bits
    D.n_janelas_total += len(linhas)
    st.buf = bytearray()
    st.leituras = []
    st.n_local = 0
    return n_bits, len(linhas)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    g = ap.add_argument_group("sessao")
    g.add_argument("--duracao-min", type=float, default=120.0, help="encerra sozinho apos X min (Ctrl+C encerra antes)")
    g.add_argument("--bits-segmento", type=int, default=1_000_000, help="gravacao em segmentos (queda perde so o segmento atual)")
    g.add_argument("--controle-cada-min", type=float, default=10.0, help="lembrete de ~1 min de ambiente silencioso (0 = sem)")
    g.add_argument("--parar-ao-cobrir", action="store_true", help="encerra quando todas as faixas-alvo atingirem a meta")
    g = ap.add_argument_group("cobertura de dB")
    g.add_argument("--faixa-min", type=float, default=85.0, help="inicio das faixas-alvo")
    g.add_argument("--faixa-max", type=float, default=105.0, help="fim das faixas-alvo")
    g.add_argument("--largura-faixa", type=float, default=2.5)
    g.add_argument("--meta-min-faixa", type=float, default=5.0, help="minutos de janelas desejados por faixa-alvo")
    g = ap.add_argument_group("hardware")
    g.add_argument("--port", default="COM3")
    g.add_argument("--baud", type=int, default=250000)
    g.add_argument("--formato", choices=["ascii", "binario"], default="binario")
    g.add_argument("--vid", type=lambda x: int(x, 0), default=cp.VID)
    g.add_argument("--pid", type=lambda x: int(x, 0), default=cp.PID)
    g.add_argument("--poll", type=float, default=0.01)
    g.add_argument("--db-hz", type=float, default=8.0)
    g = ap.add_argument_group("anotacoes")
    g.add_argument("--ganho", default="")
    g.add_argument("--temperatura", default="")
    g.add_argument("--nota", default="")
    g = ap.add_argument_group("ensaio sem hardware")
    g.add_argument("--simular", action="store_true")
    g.add_argument("--sim-taxa", type=float, default=50000.0)
    a = ap.parse_args()

    if not a.simular and (cp.serial is None or cp.hid is None):
        sys.exit("Faltam pacotes: py -m pip install pyserial pywinusb  (ou use --simular para ensaiar)")

    out = Path(a.out or f"continua_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    (out / "bits").mkdir(parents=True, exist_ok=True)

    D = type("Sessao", (), {})()
    D.a = a
    D.n_bits_total, D.n_janelas_total = 0, 0
    D.f_bits = open(out / "bits" / "treino.txt", "wb", buffering=1 << 20)
    open(out / "bits" / "teste.txt", "wb").close()
    D.f_jan = open(out / "janelas_decibelimetro.csv", "w", newline="", encoding="utf-8-sig")
    D.w = csv.DictWriter(D.f_jan, fieldnames=CAMPOS, delimiter=";")
    D.w.writeheader()
    w = a.largura_faixa
    bordas = np.arange(30.0, 120.0 + w, w)
    n_f = len(bordas) - 1
    cont = {"todas": np.zeros(n_f)}
    alvo_idx = [i for i in range(n_f) if bordas[i] >= a.faixa_min - 1e-9 and bordas[i + 1] <= a.faixa_max + 1e-9]
    janelas_por_min = 60.0 * a.db_hz

    def faixa_de(db):
        return int(np.clip(np.searchsorted(bordas, db, side="right") - 1, 0, n_f - 1))

    def cobertura_add(db):
        cont["todas"][faixa_de(db)] += 1

    D.cobertura_add = cobertura_add

    def minutos(i):
        return cont["todas"][i] / janelas_por_min

    def faltam():
        return [i for i in alvo_idx if minutos(i) < a.meta_min_faixa]

    def tabela(com_barra=True):
        lin = ["   faixa dB      janelas   minutos   meta"]
        for i in range(n_f):
            if cont["todas"][i] == 0 and i not in alvo_idx:
                continue
            m = minutos(i)
            pct = min(1.0, m / a.meta_min_faixa) if i in alvo_idx else 0
            barra = ("#" * int(round(pct * 20))).ljust(20) if (com_barra and i in alvo_idx) else ""
            lin.append(f"  {bordas[i]:5.1f}-{bordas[i + 1]:5.1f}  {int(cont['todas'][i]):9d}   {m:7.1f}      "
                       f"{'alvo ' + barra + f' {100 * pct:3.0f}%' if i in alvo_idx else ''}")
        return "\n".join(lin)

    meta = {"inicio": agora(), "parametros": {k: v for k, v in vars(a).items()}, "status": "em andamento"}

    def salvar_meta():
        (out / "sessao.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    salvar_meta()

    sim = None
    if a.simular:
        sim = EstadoSimC()
        ser = cp.SerialSimulado(a.sim_taxa, sim)
        ao_receber = cp.ao_receber_factory(a)
        t_hid = threading.Thread(target=cp.hid_simulado, args=(a, sim, ao_receber), daemon=True)
        print("[SIMULACAO] sem hardware: bits e dB sao gerados artificialmente.")
    else:
        for p_ in cp.list_ports.comports():
            print(f"   porta {p_.device}: {p_.description}")
        ser = cp.serial.Serial(a.port, a.baud, timeout=0.05)
        try:
            ser.set_buffer_size(rx_size=1 << 20, tx_size=4096)
        except Exception:
            pass
        ao_receber = cp.ao_receber_factory(a)
        t_hid = threading.Thread(target=cp.hid_worker, args=(a, ao_receber), daemon=True)
    t_ser = threading.Thread(target=cp.serial_worker, args=(ser, a), daemon=True)
    t_ser.start()
    t_hid.start()

    print(f"Sessao em {out.resolve()}")
    print(f"Meta: {a.meta_min_faixa:g} min de janelas em cada faixa de {a.largura_faixa:g} dB entre "
          f"{a.faixa_min:g} e {a.faixa_max:g} dB. Duracao: ate {a.duracao_min:g} min.")
    print("Faca os ruidos em ordem/duracao IMPREVISIVEIS.")
    print("Aguardando leituras do decibelimetro ...")
    t0 = time.monotonic()
    while st.ultima is None and not st.parar.is_set() and time.monotonic() - t0 < 15:
        time.sleep(0.2)
    if st.ultima is None:
        print(st.erro or "Nenhuma leitura do decibelimetro em 15 s. Verifique o USB.")
        st.parar.set()

    seg, ativo = 0, False
    t_ini = time.monotonic()
    prox_ctl = a.controle_cada_min * 60 if a.controle_cada_min > 0 else None
    ctl_ate = 0.0
    motivo = "completo"
    try:
        while not st.parar.is_set():
            seg += 1
            ativo = True
            cp.iniciar_gravacao(a.bits_segmento)
            while not st.concluido.wait(1.0) and not st.parar.is_set():
                dec = time.monotonic() - t_ini
                if prox_ctl is not None and dec >= prox_ctl:
                    print("\n   >>> CONTROLE: deixe ~1 min do ambiente mais SILENCIOSO possivel (pare os ruidos). <<<\a")
                    ctl_ate = dec + 60
                    prox_ctl += a.controle_cada_min * 60
                db = st.ultima["db"] if st.ultima else float("nan")
                f = faltam()
                falta_txt = (", ".join(f"{bordas[i]:g}-{bordas[i + 1]:g}" for i in f[:4]) + (" ..." if len(f) > 4 else "")) if f else "nenhuma (meta atingida)"
                ctl_txt = " | CONTROLE: silencio" if dec < ctl_ate else ""
                sys.stdout.write(f"\r   {int(dec // 3600):d}:{int(dec % 3600 // 60):02d}:{int(dec % 60):02d} | seg {seg} "
                                 f"{100 * st.n_local / a.bits_segmento:3.0f}% | dB {db:6.1f} | faltam: {falta_txt}{ctl_txt}      ")
                sys.stdout.flush()
                if dec >= a.duracao_min * 60:
                    motivo = "tempo"
                    st.parar.set()
            n_b, n_j = fechar_segmento(D, seg, agora())
            ativo = False
            if st.parar.is_set():
                break
            if time.monotonic() - t_ini >= a.duracao_min * 60:
                motivo = "tempo"
                break
            print(f"\n   segmento {seg}: {n_b:,} bits, {n_j} janelas | total {D.n_bits_total:,} bits")
            print(tabela())
            if a.parar_ao_cobrir and not faltam():
                motivo = "cobertura completa"
                break
    except KeyboardInterrupt:
        print("\nInterrompido; salvando o segmento em curso ...")
        motivo = "interrompido"
    finally:
        st.parar.set()
        if ativo and len(st.buf) > 0:
            try:
                fechar_segmento(D, seg, agora())
            except Exception as e:
                print("Falha ao salvar o segmento parcial:", e)
        for f_ in (D.f_bits, D.f_jan):
            try:
                f_.close()
            except Exception:
                pass
        t_ser.join(timeout=2)
        with open(out / "cobertura.csv", "w", newline="", encoding="utf-8-sig") as fh:
            wc = csv.writer(fh, delimiter=";")
            wc.writerow(["faixa_ini", "faixa_fim", "alvo", "janelas", "minutos"])
            for i in range(n_f):
                wc.writerow([bordas[i], bordas[i + 1], int(i in alvo_idx), int(cont["todas"][i]),
                             f"{minutos(i):.2f}"])
        meta.update(fim=agora(), status=motivo, bits_gravados=D.n_bits_total, janelas=D.n_janelas_total,
                    segmentos=seg, erro=st.erro, faixas_alvo_incompletas=[f"{bordas[i]:g}-{bordas[i + 1]:g}" for i in faltam()])
        salvar_meta()

    if st.erro:
        print("[ERRO]", st.erro)
    print(f"\n\nSessao encerrada ({motivo}): {D.n_bits_total:,} bits, {D.n_janelas_total} janelas.")
    print(tabela())
    f = faltam()
    if f:
        print("\nFaixas-alvo abaixo da meta: " + ", ".join(f"{bordas[i]:g}-{bordas[i + 1]:g} ({minutos(i):.1f} min)" for i in f))
        print("Rode outra sessao (--out continua2) focando nessas faixas; as sessoes se somam na analise.")
    print(f"Pasta: {out.resolve()}")


if __name__ == "__main__":
    main()
