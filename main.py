import kagglehub
import pandas as pd
import os
from prefixspan import PrefixSpan


# ===========================================================================
# CONFIGURAÇÕES
# ===========================================================================

# Janela temporal: quantos dias ANTES de cada falha serão analisados.
#
# Por que 30 dias?
# O dataset real tem ~39 erros por máquina por ano (~0.75 erros/semana).
# Com janela de 7 dias, a maioria das janelas teria menos de 1 erro —
# insuficiente para o PrefixSpan encontrar padrões. Com 30 dias temos
# em média 3+ erros por janela, o que já permite sequências significativas.
WINDOW_DAYS = 30

# Suporte mínimo: o padrão precisa aparecer em pelo menos X% das janelas
# de um determinado componente para ser considerado frequente.
MIN_SUPPORT_PCT = 0.30


# ===========================================================================
# FUNÇÕES AUXILIARES
# ===========================================================================

def build_pre_failure_sequences(errors: pd.DataFrame,
                                failures: pd.DataFrame,
                                window_days: int) -> dict:
    """
    Para cada evento de falha registrado, extrai a sequência cronológica
    de erros que ocorreu nos `window_days` dias imediatamente anteriores.

    Retorna um dicionário:
        { 'comp1': [[seq_falha_1], [seq_falha_2], ...],
          'comp2': [...],
          ... }

    Janelas com menos de 2 erros são descartadas — um único erro
    não forma uma sequência e seria ruído para o PrefixSpan.
    """
    sequences_by_failure = {ft: [] for ft in failures["failure"].unique()}

    for _, row in failures.iterrows():
        machine_id   = row["machineID"]
        fail_time    = row["datetime"]
        fail_type    = row["failure"]
        window_start = fail_time - pd.Timedelta(days=window_days)

        # Filtra erros da mesma máquina dentro da janela temporal
        mask = (
            (errors["machineID"] == machine_id) &
            (errors["datetime"]  >= window_start) &
            (errors["datetime"]  <  fail_time)
        )
        window_errors = errors[mask].sort_values("datetime")

        if len(window_errors) >= 2:
            sequences_by_failure[fail_type].append(
                window_errors["errorID"].tolist()
            )

    return sequences_by_failure


def build_control_sequences(errors: pd.DataFrame,
                            failures: pd.DataFrame,
                            window_days: int) -> list:
    """
    Cria sequências de referência (grupo controle) a partir de máquinas
    que NUNCA falharam ao longo de todo o período observado.

    Para cada máquina saudável, extrai uma janela aleatória de `window_days`
    dias. Isso nos permite perguntar: "este padrão aparece ANTES DE FALHAS
    mas NÃO em operação normal?" — padrões exclusivos têm maior poder preditivo.
    """
    healthy_machines = (
        set(errors["machineID"].unique()) - set(failures["machineID"].unique())
    )
    control_sequences = []

    for machine_id in healthy_machines:
        machine_errors = (
            errors[errors["machineID"] == machine_id].sort_values("datetime")
        )
        if len(machine_errors) < 2:
            continue

        # Escolhe um ponto de início aleatório dentro do histórico da máquina
        start = machine_errors["datetime"].iloc[0]
        end   = machine_errors["datetime"].iloc[-1] - pd.Timedelta(days=window_days)
        if start >= end:
            continue

        rand_start = start + (end - start) * 0.5    # meio do histórico
        rand_end   = rand_start + pd.Timedelta(days=window_days)

        mask = (
            (machine_errors["datetime"] >= rand_start) &
            (machine_errors["datetime"] <  rand_end)
        )
        window_errors = machine_errors[mask]

        if len(window_errors) >= 2:
            control_sequences.append(window_errors["errorID"].tolist())

    return control_sequences


def run_prefixspan(sequences: list,
                   min_support_pct: float = 0.30,
                   maxlen: int = 4) -> tuple:
    """
    Executa o PrefixSpan sobre uma lista de sequências.

    Retorna:
        useful     - lista de (frequência, padrão), somente padrões com 2+ itens
        min_support - valor absoluto de suporte usado
        total       - número total de sequências analisadas
    """
    if len(sequences) < 2:
        return [], 0, 0

    ps = PrefixSpan(sequences)
    ps.maxlen = maxlen

    # Garante suporte mínimo absoluto de 2 (evita padrões vistos apenas 1 vez)
    min_support = max(2, int(len(sequences) * min_support_pct))

    frequent = ps.frequent(min_support)
    useful = [s for s in frequent if len(s[1]) >= 2]
    useful.sort(key=lambda x: x[0], reverse=True)

    return useful, min_support, len(sequences)


# ===========================================================================
# PIPELINE PRINCIPAL
# ===========================================================================

def main():

    # -----------------------------------------------------------------------
    # 1. AQUISIÇÃO DOS DADOS
    # -----------------------------------------------------------------------
    path = kagglehub.dataset_download(
        "arnabbiswas1/microsoft-azure-predictive-maintenance"
    )
    print("Path to dataset files:", path)
    print(os.listdir(path))

    errors   = pd.read_csv(f"{path}/PdM_errors.csv")
    failures = pd.read_csv(f"{path}/PdM_failures.csv")

    errors["datetime"]   = pd.to_datetime(errors["datetime"])
    failures["datetime"] = pd.to_datetime(failures["datetime"])


    # -----------------------------------------------------------------------
    # 2. VISÃO GERAL DOS DADOS
    # -----------------------------------------------------------------------
    print("\n" + "=" * 65)
    print("  VISÃO GERAL DO DATASET")
    print("=" * 65)
    print(f"\n  Erros registrados:   {len(errors):,}")
    print(f"  Falhas registradas:  {len(failures):,}")
    print(f"  Máquinas:            {errors['machineID'].nunique()}")
    print(f"  Período:             {errors['datetime'].min().date()} "
          f"→ {errors['datetime'].max().date()}")

    print(f"\n  Distribuição de erros:")
    for err, cnt in errors["errorID"].value_counts().items():
        print(f"    {err}: {cnt:>5} ({cnt/len(errors)*100:.1f}%)")

    print(f"\n  Falhas por componente:")
    for comp, cnt in failures["failure"].value_counts().items():
        print(f"    {comp}: {cnt:>3} falhas")

    print(f"\n  Máquinas que falharam:     {failures['machineID'].nunique()}")
    print(f"  Máquinas sem falha (ctrl): "
          f"{errors['machineID'].nunique() - failures['machineID'].nunique()}")


    # -----------------------------------------------------------------------
    # 3. ALINHAMENTO 1 — JANELA TEMPORAL
    #    Em vez do histórico anual inteiro, cada sequência representa apenas
    #    os erros dos WINDOW_DAYS dias anteriores a uma falha real.
    # -----------------------------------------------------------------------
    print(f"\n{'=' * 65}")
    print(f"  CONSTRUINDO SEQUÊNCIAS (janela: {WINDOW_DAYS} dias antes de cada falha)")
    print("=" * 65)

    pre_failure_seqs = build_pre_failure_sequences(errors, failures, WINDOW_DAYS)
    control_seqs     = build_control_sequences(errors, failures, WINDOW_DAYS)

    for comp, seqs in sorted(pre_failure_seqs.items()):
        lens = [len(s) for s in seqs]
        print(f"\n  {comp}: {len(seqs)} janelas válidas | "
              f"erros/janela → min={min(lens) if lens else 0}  "
              f"med={pd.Series(lens).mean():.1f}  "
              f"max={max(lens) if lens else 0}")

    print(f"\n  Grupo controle: {len(control_seqs)} janelas de máquinas saudáveis")


    # -----------------------------------------------------------------------
    # 4. ALINHAMENTO 2 — PREFIXSPAN POR TIPO DE FALHA
    #    Mineramos padrões separadamente para cada componente e comparamos
    #    com o grupo controle para identificar padrões exclusivos (preditivos).
    # -----------------------------------------------------------------------
    print(f"\n{'=' * 65}")
    print(f"  MINERAÇÃO DE PADRÕES — PrefixSpan")
    print(f"  Suporte mínimo: {int(MIN_SUPPORT_PCT*100)}% das janelas do componente")
    print("=" * 65)

    # Padrões que aparecem em operação NORMAL (grupo controle)
    ctrl_useful, _, ctrl_total = run_prefixspan(
        control_seqs, min_support_pct=MIN_SUPPORT_PCT
    )
    normal_patterns = {tuple(p) for _, p in ctrl_useful}

    # Resultado por componente
    for comp in sorted(pre_failure_seqs.keys()):
        seqs = pre_failure_seqs[comp]

        print(f"\n --- EXIBINDO AS 10 PRIMEIRAS SEQUÊNCIAS DE {comp.upper()} ---")
        for i in range(min(10, len(seqs))):
            print(f" Sequência {i+1}: {seqs[i]}")

        useful, min_sup, total = run_prefixspan(seqs, min_support_pct=MIN_SUPPORT_PCT)

        print(f"\n  ┌─ {comp.upper()}  "
              f"({total} janelas | suporte mínimo: {min_sup} janelas)")

        if not useful:
            print("  │  Nenhum padrão frequente encontrado neste componente.")
            print("  └" + "─" * 52)
            continue

        for freq, pattern in useful[:8]:
            pct = freq / total * 100
            pat_str  = " → ".join(pattern)
            # Marca padrões que NÃO aparecem em máquinas saudáveis
            exclusive = "  ★" if tuple(pattern) not in normal_patterns else ""
            print(f"  │  {freq:>3}/{total} ({pct:>4.0f}%)  {pat_str}{exclusive}")

        print("  └" + "─" * 52)

    # Grupo controle (referência)
    print(f"\n  ┌─ OPERAÇÃO NORMAL — máquinas saudáveis ({ctrl_total} janelas)")
    if not ctrl_useful:
        print("  │  Nenhum padrão frequente encontrado.")
    for freq, pattern in ctrl_useful[:5]:
        pct = freq / ctrl_total * 100
        print(f"  │  {freq:>3}/{ctrl_total} ({pct:>4.0f}%)  {' → '.join(pattern)}")
    print("  └" + "─" * 52)


    # -----------------------------------------------------------------------
    # 5. RESUMO FINAL
    # -----------------------------------------------------------------------
    print(f"\n{'=' * 65}")
    print("  RESUMO")
    print("=" * 65)
    print(f"\n  Padrões na operação NORMAL:  {len(normal_patterns)}")
    for comp in sorted(pre_failure_seqs.keys()):
        seqs = pre_failure_seqs[comp]
        useful, _, _ = run_prefixspan(seqs, min_support_pct=MIN_SUPPORT_PCT)
        exclusivos = [p for _, p in useful if tuple(p) not in normal_patterns]
        print(f"  Padrões exclusivos de {comp}:  {len(exclusivos)}"
              + (" ★" if exclusivos else ""))

    print(f"\n  ★ = padrão que aparece antes da falha mas NÃO em operação normal")
    print(f"      → maior poder preditivo para manutenção preventiva\n")


if __name__ == "__main__":
    main()