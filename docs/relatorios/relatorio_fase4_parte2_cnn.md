# Relatório – Parte 2: Classificação de radiografias com CNN

**Projeto:** CardioIA – Fase 4: Coração em Imagens (Visão Computacional)
**Notebook:** [`notebooks/02_cnn_classificacao.ipynb`](../../notebooks/02_cnn_classificacao.ipynb)
**Protótipo:** interface web Flask ([`src/api`](../../src/api)), app React Native ([`mobile`](../../mobile)) e notebook interativo (seção 9 do notebook 02)

## 1. Abordagens comparadas

| | **Modelo A – CNN do zero** | **Modelo B – Transfer Learning (ResNet50)** |
|---|---|---|
| Arquitetura | *Stem* conv 5×5 com stride 2, quatro blocos Conv → BatchNorm → ReLU → MaxPool (64, 128, 128 e 256 filtros), conv final de 256, GAP, Dropout 0,4, saída sigmoide | ResNet50 pré-treinada no ImageNet, sem o topo, + GAP, Dropout 0,4, saída sigmoide |
| Parâmetros | ~1,1 milhão | ~23,6 milhões |
| Entrada | 224×224×1, z-score com média e desvio do treino | 224×224×1 replicada em 3 canais, normalização do ImageNet (média BGR) |
| Treino | 20 épocas, Adam 1e-3, *ReduceLROnPlateau* | **Etapa 1:** base congelada, cabeça treinada sobre as features pré-calculadas (30 épocas, 1e-3). **Etapa 2:** *fine-tuning* do bloco `conv5` com BatchNorm congelado (5 épocas, 1e-4) |

**Comum aos dois modelos:**
- perda *binary cross-entropy* com **pesos de classe** (1,5 para cardiomegalia), para compensar a proporção 1:2;
- *early stopping* pela AUC de validação;
- aumento de dados (rotação ±7°, zoom ±10%, translação ±5%, contraste ±10%) **sem espelhamento horizontal**, porque o coração fica à esquerda.

O **limiar de decisão** de cada modelo foi escolhido no conjunto de **validação** (o que maximiza o F1) e aplicado sem mudanças no teste.

Na etapa 1 da ResNet, a base congelada produz sempre a mesma saída para cada imagem. Por isso calculamos as features uma única vez (10 min) em vez de refazer a passagem pela rede a cada época (~15 min por época em CPU).

## 2. Resultados no conjunto de teste (1.248 imagens, 416 com cardiomegalia)

| Métrica | CNN do zero | ResNet50 (TL) |
|---|---|---|
| Acurácia | **0,822** | 0,814 |
| Precisão | 0,683 | **0,691** |
| Recall / sensibilidade | **0,870** | 0,800 |
| Especificidade | 0,798 | **0,821** |
| F1-score | **0,765** | 0,742 |
| AUC-ROC | **0,918** | 0,898 |
| AUC-PR | **0,846** | 0,820 |
| Matriz (VP / FP / VN / FN) | 362 / 168 / 664 / 54 | 333 / 149 / 683 / 83 |
| Limiar (escolhido na validação) | 0,802 | 0,367 |
| Tempo de treino (CPU, 12 núcleos) | 52 min | 60 min |

Prints das métricas em [`docs/prints/fase4`](../prints/fase4): `02_matrizes_confusao.png`, `02_curvas_roc_pr.png`, `02_comparativo_metricas.png`, `02_curvas_treino.png` e `02_gradcam.png`.

## 3. Análise

**A CNN do zero ficou ligeiramente à frente nas métricas.** A tarefa depende de uma característica visual relativamente grosseira, o tamanho da silhueta cardíaca em relação ao tórax. Com ~5.800 imagens de treino, uma rede pequena e dedicada aprende isso bem. Já os filtros do ImageNet, congelados, renderam só AUC 0,84 na validação. Uma explicação provável é que filtros aprendidos com fotos de objetos transferem só em parte para radiografias. O *fine-tuning* levou a ResNet a 0,905 na validação, e a curva ainda subia na última época. Não testamos mais épocas de *fine-tuning* (cada uma levou de 6 a 15 min em CPU), então não sabemos se a diferença se manteria.

**O Grad-CAM levanta uma hipótese, não uma conclusão.** Nos exemplos de Grad-CAM do notebook (6 exames do teste), a ResNet50 concentra a atenção na silhueta cardíaca, e a CNN do zero às vezes destaca bordas e laterais da imagem. Isso levanta a hipótese de que parte do desempenho da CNN do zero venha de atalhos (posicionamento, marcadores de filme, tipo de aparelho), mas 6 exemplos não bastam para afirmar isso: os exames foram escolhidos a partir das previsões da ResNet, e uma medida objetiva em mais exames da validação é o próximo passo. O falso positivo mostrado é um exame marcado como "PORTABLE AP", o que é coerente com a hipótese de confusão por incidência investigada no Ir Além 1.

**Decisão para o protótipo:** deixamos a **ResNet50 como modelo padrão** da interface web e do app, mesmo com AUC 0,02 menor, pelo foco mais plausível no Grad-CAM. É uma escolha qualitativa e feita observando exames do teste; o ideal seria decidir com uma medida na validação. A CNN do zero continua disponível nas duas interfaces para comparação.

**Erros:**
- Os falsos positivos da ResNet se concentram em incidência **AP**: 88 contra 61 em PA, embora o teste tenha menos exames AP. Na incidência AP o coração aparece ampliado pela geometria do exame.
- A sensibilidade é maior em AP (0,85) que em PA (0,76). As cardiomegalias em PA são as que o modelo mais deixa passar.

Como ferramenta de triagem, preferimos limiares que mantêm a **sensibilidade em 80–87%**: um falso positivo segue para revisão médica, mas um falso negativo pode atrasar a investigação de insuficiência cardíaca.

## 4. Protótipo de apresentação dos resultados

O mesmo fluxo de inferência (pré-processamento igual ao do notebook 01, inferência e Grad-CAM) está disponível em três formas:

1. **Notebook interativo** (seção 9 do notebook 02): upload com `ipywidgets`, seletor de modelo e painel com imagem, Grad-CAM, probabilidades e aviso.
2. **Interface web Flask** (`python src/api/app.py` → <http://localhost:5000>): arrastar e soltar a imagem, galeria de exames de teste, troca de modelo, barras de probabilidade com o limiar, Grad-CAM liga/desliga, tabela de métricas e aviso de uso responsável. Prints: `04_web_cardiomegalia.png` e `04_web_normal.png`.
3. **App React Native** (Ir Além 2): telas de envio e de resultado, consumindo a mesma API. Prints: `05_mobile_envio.png` e `05_mobile_resultado.png`.

**Falhas e histórico (aprendizado do feedback da Fase 3).** O modelo sempre devolve uma probabilidade, mesmo para uma foto que não é radiografia. Por isso a API verifica a entrada (imagem colorida, contraste muito baixo, resolução abaixo de 224 px, proporção muito diferente de um tórax) e devolve `leitura_confiavel` e `alertas_qualidade`. A web e o app mostram o aviso e esmaecem o resultado, em vez de exibir o número como válido. Nenhuma das 2.000 radiografias da coorte testadas gerou alerta, e logotipos, ECGs e prints de tela foram sinalizados. Se uma análise falha, o resultado anterior não fica na tela como se fosse atual. Todas as análises ficam registradas e podem ser consultadas (`GET /api/historico`, tabela na web e lista no app).

A confiança mostrada ao usuário é derivada da distância entre a probabilidade e o limiar: *alta* acima de 0,30, *moderada* entre 0,12 e 0,30, *baixa* abaixo disso. Ela indica quando o resultado merece mais atenção do médico.
