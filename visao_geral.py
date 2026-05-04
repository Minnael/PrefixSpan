import kagglehub
import pandas as pd
import os
from prefixspan import PrefixSpan

def main():

    # ── 1. CARREGAR OS DADOS ──────────────────────────────────
    path = kagglehub.dataset_download(
        "arnabbiswas1/microsoft-azure-predictive-maintenance"
    )
    print("Arquivos disponíveis:", os.listdir(path))

    errors   = pd.read_csv(f"{path}/PdM_errors.csv")
    failures = pd.read_csv(f"{path}/PdM_failures.csv")
    maint    = pd.read_csv(f"{path}/PdM_maint.csv")

    # datas eram texto (string) daí eu passo elas para objetos de tempo
    errors['datetime']   = pd.to_datetime(errors['datetime'])
    failures['datetime'] = pd.to_datetime(failures['datetime'])
    maint['datetime']    = pd.to_datetime(maint['datetime'])

    print(f"\nErros carregados:       {len(errors):,} registros")
    print(f"Falhas carregadas:      {len(failures):,} registros")
    print(f"Manutenções carregadas: {len(maint):,} registros")

    # ── EXEMPLO: linha do tempo completa da Máquina 1 ─────────
    MID = 1
    print(f"\n{'='*55}")
    print(f"  LINHA DO TEMPO COMPLETA — MÁQUINA {MID}")
    print(f"{'='*55}")

    # Coletar todos os eventos da máquina 1 nos 3 arquivos
    eventos = []

    for _, r in errors[errors['machineID'] == MID].iterrows():
        eventos.append((r['datetime'], 'ERRO', r['errorID']))

    for _, r in failures[failures['machineID'] == MID].iterrows():
        eventos.append((r['datetime'], '💥 FALHA', r['failure']))

    for _, r in maint[maint['machineID'] == MID].iterrows():
        eventos.append((r['datetime'], '🔧 MANUTENÇÃO', r['comp']))

    # Ordenar tudo por data
    eventos.sort(key=lambda x: x[0])

    print(f"\n  {'Data':<15} {'Evento':<16} {'Detalhe'}")
    print(f"  {'-'*45}")
    for dt, tipo, detalhe in eventos:
        print(f"  {str(dt.date()):<15} {tipo:<20} {detalhe}")

if __name__ == "__main__":
    main()