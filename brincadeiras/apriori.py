# Se quiser usar o apriori  basta jogar este código abaixo pós print(errors.head()) que está contido em main.py




'''  #################################################################################################

    # 1. Extrair apenas a data (removendo a hora) para agrupar por dia
    errors['date'] = errors['datetime'].dt.date

    # 2. Criar a "cesta" contando as ocorrências de cada erro por máquina por dia
    basket = (errors.groupby(['machineID', 'date', 'errorID'])['errorID']
            .count().unstack().reset_index().fillna(0)
            .set_index(['machineID', 'date']))

    # 3. Converter contagens para formato Binário (1 = ocorreu, 0 = não ocorreu)
    def encode_units(x):
        return 1 if x >= 1 else 0

    # Nota: Em versões mais recentes do pandas, use .map() em vez de .applymap()
    basket_sets = basket.map(encode_units)

    print("Matriz pronta para o Apriori:")
    print(basket_sets.head())

    # 1. Aplicar o algoritmo Apriori
    # min_support=0.01 significa que queremos padrões que aparecem em pelo menos 1% dos dias
    frequent_itemsets = apriori(basket_sets, min_support=0.01, use_colnames=True)

    # 2. Gerar as Regras de Associação a partir dos conjuntos frequentes
    # Usaremos a métrica "lift" para garantir que pegamos correlações reais e não coincidências
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)

    # 3. Limpar e ordenar para ver as regras mais fortes no topo
    # Ordenamos pela 'confidence' (Confiança da regra)
    top_rules = rules.sort_values(by='confidence', ascending=False)

    print("As regras de associação mais fortes encontradas:")
    print(top_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))

    #################################################################################################'''