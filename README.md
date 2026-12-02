# FIAP - Faculdade de Informática e Administração Paulista

<p align="center">
<a href="https://www.fiap.com.br/">
  <img src="assets/logo-fiap.png" 
       alt="FIAP - Faculdade de Informática e Administração Paulista" 
       width="40%">
</a>
</p>

<br>

# CardioIA — Fase 4: Coração em Imagens (Visão Computacional)

## Ecossistema de Cardiologia Inteligente (Graduação ON em Inteligência Artificial)

## 👨‍🎓 Integrantes: 
- <a href="https://www.linkedin.com/in/bernardo-doti/">Bernardo Naves Doti Avelar - RM566867</a>
- <a href="https://www.linkedin.com/in/eduardo-correia-29327631/">David Eduardo da Silva Correia - RM567525</a>
- <a href="https://www.linkedin.com/in/laura-castilho/">Laura de Andrade Castilho - RM568507</a> 
- <a href="https://www.linkedin.com/in/leticiagdornelas/">Leticia Grossi Dornelas - RM568172</a> 
- <a href="https://www.linkedin.com/in/leonardo-borges-alves-da-mota-649703177/">Leonardo Borges Alves da Mota - RM566939</a>

## 👩‍🏫 Professores:
### Tutor
- <a href="https://www.linkedin.com/in/leonardoorabona/">Leonardo Orabona</a>
### Coordenador
- <a href="https://www.linkedin.com/in/andregodoichiovato/">André Godoi Chiovato</a>


## 📜 Descrição

Depois de montar a base de dados (Fase 1) e o monitoramento contínuo com IoT (Fase 3), o CardioIA passa a analisar **imagens médicas**. Nesta **Fase 4** construímos um **Assistente Cardiológico Virtual** que recebe uma radiografia de tórax e indica se há sinais de **cardiomegalia** (aumento da área cardíaca), um achado associado a insuficiência cardíaca, hipertensão e doenças valvares.

Usamos o dataset público **NIH ChestX-ray14**, sugerido no enunciado: 112.120 radiografias de 30.805 pacientes. Dele extraímos uma coorte de **8.328 imagens**, sendo 2.776 com cardiomegalia e 5.552 sem achados. O trabalho cobre o ciclo completo de Visão Computacional:

1. **Parte 1 – Pré-processamento:** conversão de formato, redimensionamento, normalização e divisão treino/validação/teste **por paciente**.
2. **Parte 2 – Classificação com CNN:** uma **CNN treinada do zero** comparada a **transfer learning com ResNet50**, avaliadas com acurácia, precisão, recall, F1-score, matriz de confusão e AUC, mais **Grad-CAM** para mostrar onde o modelo olhou.
3. **Protótipo:** os resultados aparecem em um **notebook interativo**, em uma **interface web Flask** e em um **app React Native**.
4. **Ir Além 1 e 2:** análise de **vieses e fairness** por sexo, idade e incidência do exame, e integração **mobile** com o backend.

```mermaid
flowchart LR
    A[NIH ChestX-ray14<br/>112 mil radiografias] --> B[Notebook 01<br/>coorte · 8 bits · 224×224<br/>split por paciente · z-score]
    B --> C[Notebook 02<br/>CNN do zero × ResNet50 TL<br/>métricas · Grad-CAM]
    C --> D[(modelos/<br/>.keras + limiares)]
    C --> E[Notebook 03<br/>fairness · mitigação]
    D --> F[API Flask<br/>src/api]
    F --> G[Interface web]
    F --> H[App React Native<br/>mobile/]
```


## 📁 Estrutura de pastas

- <b>notebooks</b>: os três notebooks da fase, já executados e com as saídas salvas.
    - `01_preprocessamento.ipynb`: Parte 1, pipeline de preparação das imagens.
    - `02_cnn_classificacao.ipynb`: Parte 2, CNN do zero, ResNet50, métricas, Grad-CAM e protótipo interativo.
    - `03_fairness_etica.ipynb`: Ir Além 1, limitações do dataset, métricas de fairness e mitigação.
- <b>modelos</b>: modelos treinados (`resnet50_tl.keras` e `cnn_do_zero.keras`), limiares e métricas (`config_modelos.json`), históricos de treino e previsões usadas na análise de fairness.
- <b>src/api</b>: backend Flask (API REST e interface web) do Assistente Cardiológico Virtual.
- <b>mobile</b>: app React Native (Expo) do Ir Além 2.
- <b>docs/relatorios</b>: relatório da Fase 4 (`relatorio_fase4.md`), que cobre pré-processamento, CNN, protótipo e Ir Além, e sua versão em PDF (2 páginas) em `docs/relatorios/pdf`. Os relatórios `relatorio_parte*` sem "fase4" no nome são da Fase 3.
- <b>docs/prints/fase4</b>: prints das métricas, do Grad-CAM, da interface web e do app.
- <b>docs/amostras_raiox</b>: 8 radiografias do conjunto de teste usadas como exemplo na interface web e no app.
- <b>data</b>, <b>src/esp32</b>, <b>src/node-red</b> e os demais arquivos de `docs/`: material das fases anteriores (ver "Fases anteriores").

O dataset processado (`data/raiox_processado`, 190 MB) não vai para o repositório. Ele é recriado pelo notebook 01 em cerca de 30 minutos.


---

## 🩻 Parte 1 — Pré-processamento e organização das imagens

**Notebook:** [`notebooks/01_preprocessamento.ipynb`](notebooks/01_preprocessamento.ipynb)
**Relatório da Fase 4 (único, 2 páginas):** [`docs/relatorios/relatorio_fase4.md`](docs/relatorios/relatorio_fase4.md) · [PDF](docs/relatorios/pdf/relatorio_fase4.pdf)

| Etapa | O que fizemos |
|---|---|
| Coorte | Todas as 2.776 imagens com cardiomegalia + amostra de 5.552 "sem achados" (1:2) |
| Divisão | 70/15/15 com `StratifiedGroupKFold`: **nenhum paciente aparece em dois conjuntos** e cada conjunto tem 33,3% de cardiomegalia |
| Conversão de formato | PNG em escala de cinza, 8 bits, 1 canal (32 imagens vinham em RGBA) |
| Redimensionamento | 1024×1024 → 224×224 com filtro Lanczos |
| Normalização | Média e desvio calculados **só no treino** (sem vazamento) e salvos em `normalizacao.json` |
| Organização | `treino/`, `validacao/` e `teste/`, cada uma com `cardiomegalia/` e `normal/`, + `indice.csv` com idade, sexo e incidência |

| Conjunto | Cardiomegalia | Normal | Total | Pacientes |
|---|---|---|---|---|
| Treino | 1.943 | 3.887 | 5.830 | 3.965 |
| Validação | 417 | 833 | 1.250 | 868 |
| Teste | 416 | 832 | 1.248 | 842 |

| Antes e depois | Distribuições da coorte |
|---|---|
| ![Antes e depois](docs/prints/fase4/01_antes_depois.png) | ![Distribuições](docs/prints/fase4/01_distribuicoes.png) |


## 🧠 Parte 2 — Classificação com CNN

**Notebook:** [`notebooks/02_cnn_classificacao.ipynb`](notebooks/02_cnn_classificacao.ipynb)
**Relatório da Fase 4 (único, 2 páginas):** [`docs/relatorios/relatorio_fase4.md`](docs/relatorios/relatorio_fase4.md) · [PDF](docs/relatorios/pdf/relatorio_fase4.pdf)

- **CNN do zero:** quatro blocos convolucionais (mais um *stem* e uma convolução final) com BatchNorm e cerca de 1,1 milhão de parâmetros.
- **Transfer learning:** ResNet50 do ImageNet, treinada em duas etapas. Primeiro só a cabeça nova, com a base congelada; depois o *fine-tuning* do bloco `conv5`.
- **Treino:** os dois modelos usam pesos de classe e aumento de dados sem espelhamento horizontal, porque espelhar colocaria o coração do lado direito.
- **Limiar de decisão:** escolhido na validação.

| Métrica (teste, 1.248 imagens) | CNN do zero | ResNet50 (TL) |
|---|---|---|
| Acurácia | **0,822** | 0,814 |
| Precisão | 0,683 | **0,691** |
| Recall (sensibilidade) | **0,870** | 0,800 |
| Especificidade | 0,798 | **0,821** |
| F1-score | **0,765** | 0,742 |
| AUC-ROC | **0,918** | 0,898 |

**Leitura dos resultados:**
- A CNN do zero ficou um pouco à frente nas métricas.
- Nos exemplos de **Grad-CAM**, a ResNet50 foca a silhueta cardíaca, e a CNN do zero às vezes reage a bordas da imagem. Com poucos exemplos, isso é uma hipótese de atalho, não uma conclusão.
- Deixamos a ResNet50 como modelo padrão do protótipo por esse foco mais plausível. É uma escolha qualitativa, e a CNN do zero fica disponível para comparação.
- O *fine-tuning* da ResNet ainda melhorava na última época. Não testamos mais épocas, então não sabemos se a diferença se manteria.

| Matrizes de confusão | Curvas ROC e precisão × recall |
|---|---|
| ![Matrizes de confusão](docs/prints/fase4/02_matrizes_confusao.png) | ![Curvas ROC e PR](docs/prints/fase4/02_curvas_roc_pr.png) |

| Comparativo de métricas | Curvas de treino |
|---|---|
| ![Comparativo](docs/prints/fase4/02_comparativo_metricas.png) | ![Curvas de treino](docs/prints/fase4/02_curvas_treino.png) |

![Grad-CAM](docs/prints/fase4/02_gradcam.png)


## 💻 Protótipo — Assistente Cardiológico Virtual

O protótipo funciona de três formas:

1. **Notebook interativo**, na seção 9 do notebook 02.
2. **Interface web Flask**, com envio da radiografia, escolha do modelo, barras de probabilidade com o limiar, Grad-CAM liga/desliga e tabela de métricas.
3. **App React Native** (Ir Além 2).

A web e o app sempre mostram o aviso de que o resultado é apoio à decisão e não substitui o médico.

| Interface web — cardiomegalia | Interface web — normal |
|---|---|
| ![Web cardiomegalia](docs/prints/fase4/04_web_cardiomegalia.png) | ![Web normal](docs/prints/fase4/04_web_normal.png) |

### API REST (`src/api/app.py`)

| Rota | Descrição |
|---|---|
| `GET /` | Interface web |
| `GET /api/saude` | Status e modelos carregados |
| `GET /api/modelos` | Modelos, limiares e métricas de teste |
| `GET /api/amostras` | Radiografias de exemplo |
| `GET /api/historico?limite=20` | Últimas análises (data/hora, imagem, modelo, resultado, probabilidade, alertas), mais recentes primeiro |
| `POST /api/classificar` | `multipart/form-data` com `imagem` (PNG/JPG) ou `amostra`, e `modelo` opcional (`resnet50_tl` ou `cnn_do_zero`) |

Exemplo de resposta de `POST /api/classificar`:

```json
{
  "classe": "cardiomegalia",
  "descricao": "Sinais de aumento da área cardíaca (cardiomegalia)",
  "probabilidades": { "normal": 0.1352, "cardiomegalia": 0.8648 },
  "limiar": 0.367,
  "confianca": "alta",
  "modelo": { "id": "resnet50_tl", "nome": "ResNet50 (TL)" },
  "gradcam_png_base64": "iVBORw0KGgo...",
  "leitura_confiavel": true,
  "alertas_qualidade": [],
  "tempo_ms": 747,
  "aviso": "Resultado gerado por um protótipo acadêmico de IA..."
}
```


### Ajustes a partir do feedback da Fase 3

O feedback da fase anterior pedia três cuidados: não bloquear o processamento, representar explicitamente as falhas e lacunas em vez de exibir valores antigos, e deixar o histórico consultável. Aplicamos os mesmos princípios ao protótipo:

| Feedback da Fase 3 | Como tratamos na Fase 4 |
|---|---|
| Separar a aquisição das operações demoradas | Os modelos são carregados e "aquecidos" ao iniciar a API, então a primeira análise não fica presa no carregamento. O app usa tempo limite de 30 s em todas as chamadas e avisa o usuário em vez de ficar travado |
| Medidores devem indicar "sem leitura" nas falhas | A API verifica a imagem (cores, contraste, resolução e proporção) e devolve `leitura_confiavel` e `alertas_qualidade`. A web e o app mostram o alerta e esmaecem o resultado. Em 2.000 radiografias da coorte não houve nenhum falso alerta; logotipos, ECGs e prints foram sinalizados |
| Não transmitir continuidade que não existiu | Se uma análise falha, a web apaga o resultado anterior em vez de mantê-lo na tela. No app, ao trocar de modelo, o resultado antigo fica esmaecido e marcado como "da análise anterior" até chegar a resposta nova |
| Histórico consultável, não só contado | Toda análise fica registrada (`GET /api/historico`, gravado em `historico_analises.jsonl`) e aparece em uma tabela na web e na lista "Últimas análises" do app, com resultado, probabilidade e alertas |


## ⚖️ Ir Além 1 — Ética e governança em Visão Computacional

**Notebook:** [`notebooks/03_fairness_etica.ipynb`](notebooks/03_fairness_etica.ipynb)
**Relatório da Fase 4 (único, 2 páginas):** [`docs/relatorios/relatorio_fase4.md`](docs/relatorios/relatorio_fase4.md) · [PDF](docs/relatorios/pdf/relatorio_fase4.pdf)

**Limitações do dataset identificadas:**
- desbalanceamento de classes;
- **confusão por incidência**: exames AP, feitos à beira do leito, ampliam o coração e são mais comuns entre os positivos;
- marcadores "PORTABLE"/"AP" gravados nas imagens;
- prevalência diferente entre os sexos;
- poucas crianças;
- um único hospital norte-americano;
- rótulos extraídos por NLP;
- ausência de raça/etnia, o que impede auditar esse eixo.

**Métricas de fairness (fairlearn, IC 95% por bootstrap de pacientes):**
- **Não há diferença estatisticamente consistente de sensibilidade** entre os grupos (TPR: 0,014 entre os sexos, 0,081 entre as incidências), mas os intervalos são largos (AP − PA: −0,009 a +0,155), o que não comprova igualdade.
- O modelo gera **mais falsos alarmes em exames AP** (FPR 0,31 × 0,11) **e em mulheres** (0,22 × 0,15). As duas diferenças são estatisticamente consistentes.

**Mitigação:**
- Limiares por incidência (`ThresholdOptimizer`, ajustados na validação) reduziram a diferença de TPR entre AP e PA de 0,081 para 0,023 e subiram o recall de 0,80 para 0,85, com F1 praticamente igual. Por sexo, o resultado foi misto: a diferença de FPR caiu (0,074 → 0,056), mas a de TPR subiu (0,014 → 0,028).
- O viés de FPR, que vem dos dados, só diminuiu um pouco. O relatório propõe práticas de dados, treino, avaliação e governança, incluindo LGPD e a RDC ANVISA 657/2022.

| Métricas por grupo | Mitigação por limiar |
|---|---|
| ![Métricas por grupo](docs/prints/fase4/03_metricas_por_grupo.png) | ![Mitigação](docs/prints/fase4/03_mitigacao.png) |


## 📱 Ir Além 2 — Integração com aplicativo mobile

**Código:** [`mobile/`](mobile) · **Instruções:** [`mobile/README.md`](mobile/README.md)

App em **React Native (Expo)** com duas telas:
- **Envio:** escolha da radiografia (galeria, câmera ou exemplos), do modelo e do endereço da API.
- **Resultado:** **categoria detectada** em destaque, probabilidade de cada categoria com o limiar, Grad-CAM liga/desliga, confiança e tempo, troca de modelo para comparar e aviso de uso responsável.

O app consome a mesma API Flask da interface web.

Prints da versão web do app (`npx expo start --web`), em largura de celular:

| Tela de envio | Tela de resultado |
|---|---|
| ![App envio](docs/prints/fase4/05_mobile_envio.png) | ![App resultado](docs/prints/fase4/05_mobile_resultado.png) |


## 🔧 Como executar o código

### Notebooks (Google Colab ou local)

| Notebook | Colab | Tempo aproximado |
|---|---|---|
| 01 – Pré-processamento | [Abrir no Colab](https://colab.research.google.com/github/LauraCastilho/2TIAOR-CardioIA-Fase4-Cap1/blob/main/notebooks/01_preprocessamento.ipynb) | ~30 min (baixa 45 GB e mantém 190 MB) |
| 02 – CNN | [Abrir no Colab](https://colab.research.google.com/github/LauraCastilho/2TIAOR-CardioIA-Fase4-Cap1/blob/main/notebooks/02_cnn_classificacao.ipynb) | ~2 h em CPU (12 núcleos) |
| 03 – Fairness | [Abrir no Colab](https://colab.research.google.com/github/LauraCastilho/2TIAOR-CardioIA-Fase4-Cap1/blob/main/notebooks/03_fairness_etica.ipynb) | ~1 min |

- Os notebooks entregues foram executados localmente, em CPU.
- **No Colab:** os notebooks montam o Google Drive e trocam arquivos pela pasta `MyDrive/CardioIA-Fase4`. Rode-os em ordem e, no notebook 02, use **Ambiente de execução → Alterar tipo → GPU**.
- **Localmente** (Python 3.10–3.12):

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r notebooks/requirements.txt
jupyter notebook notebooks/
```

Para um teste rápido do notebook 01, defina `CARDIOIA_N_ZIPS=1` (só o primeiro zip, ~440 imagens). Para o notebook 02, `CARDIOIA_RAPIDO=1` roda 1 época por etapa.

### Interface web e API Flask

Os modelos treinados já estão em `modelos/`, então não é preciso treinar de novo.

```bash
pip install -r src/api/requirements.txt
python src/api/app.py
```

Abra <http://localhost:5000>. Para ver um resultado direto: <http://localhost:5000/?amostra=00020922_002.png>.

### App mobile

Com a API rodando:

```bash
cd mobile
npm install
npx expo start          # leia o QR code com o Expo Go (mesma rede Wi-Fi)
```

No app, informe `http://IP-DO-COMPUTADOR:5000` em **Servidor**. Sem celular, use `npx expo start --web`. Detalhes em [`mobile/README.md`](mobile/README.md).


## 🗂 Fases anteriores

- **Fase 1 – Batimentos de Dados:** dataset numérico em `data/`, textos para NLP em `docs/textos/`, amostras de ECG em `docs/amostras_ecg/` e scripts geradores em `src/`. README da entrega: <https://github.com/LauraCastilho/2TIAOR-CardioIA-Fase4-Cap1/blob/f5064d3/README.md>.
- **Fase 3 – Monitoramento Contínuo (IoT):** firmware do ESP32 em `src/esp32/`, fluxo do Node-RED em `src/node-red/`, relatórios `docs/relatorios/relatorio_parte1_edge.md` e `relatorio_parte2_mqtt_dashboard.md`, e prints em `docs/prints/`. README da entrega: <https://github.com/LauraCastilho/2TIAOR-CardioIA-Fase4-Cap1/blob/0886f56/README.md>.


## 📎 Links e Observações

- <b>Repositório GitHub</b>: <https://github.com/LauraCastilho/2TIAOR-CardioIA-Fase4-Cap1>
- <b>Dataset</b>: NIH ChestX-ray14 — [Kaggle](https://www.kaggle.com/datasets/nih-chest-xrays/data) · espelho usado no download: [Hugging Face](https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset). Wang et al., *ChestX-ray8*, CVPR 2017.
- <b>Explicação de decisões técnicas</b>: ver o relatório da Fase 4 em `docs/relatorios/relatorio_fase4.md`.
- <b>Observações gerais</b>: atividade acadêmica, sem vínculo com competição externa. O protótipo **não é um dispositivo médico** e não deve ser usado para diagnóstico. As imagens são de um dataset público e anonimizado, e nenhum dado de paciente real do grupo foi usado.


## 🗃 Histórico de lançamentos

* 0.4.0 - 02/12/2026
    * Entrega da Fase 4 – Coração em Imagens (Visão Computacional).
    * Parte 1: pipeline de pré-processamento do NIH ChestX-ray14 para detecção de cardiomegalia, com 8.328 radiografias convertidas para 8 bits / 1 canal, redimensionadas para 224×224, divididas em treino, validação e teste (70/15/15) por paciente e normalizadas com estatísticas do treino.
    * Parte 2: CNN treinada do zero e transfer learning com ResNet50 (base congelada + fine-tuning do bloco conv5), avaliadas com acurácia, precisão, recall, F1-score, especificidade, AUC-ROC e matriz de confusão, com Grad-CAM para interpretabilidade.
    * Resultados no teste: CNN do zero com AUC 0,918 e F1 0,765; ResNet50 com AUC 0,898 e F1 0,742, adotada como modelo padrão por focar a silhueta cardíaca no Grad-CAM.
    * Protótipo: Assistente Cardiológico Virtual em notebook interativo e em interface web com API Flask.
    * Ir Além 1: análise de vieses por sexo, faixa etária e incidência (PA/AP) com métricas de fairness, intervalos de confiança por bootstrap e mitigação por limiares por grupo.
    * Ir Além 2: app React Native (Expo) com upload de imagem e exibição da categoria detectada, integrado ao backend Flask.
    * Ajustes do feedback da Fase 3 aplicados ao protótipo: verificação de qualidade da imagem com aviso de leitura não confiável, histórico de análises consultável e tempo limite nas chamadas do app.
    * Documentação: relatório único da Fase 4 (PDF de 2 páginas) e repositório renomeado de Fase3-Cap1 para Fase4-Cap1.
* 0.3.0 - 29/10/2026
    * Entrega da Fase 3 – Monitoramento Contínuo (IoT na Saúde).
    * Parte 1: wearable simulado no Wokwi com ESP32, DHT22 e botão de batimentos, avaliação de limites clínicos na borda e resiliência offline com buffer de 4.320 leituras (6 h) espelhado no SPIFFS.
    * Parte 2: publicação MQTT no broker da HiveMQ com Last Will e sincronização do buffer, e dashboard no Node-RED com gráfico de BPM, gauges de temperatura e umidade, LED de alerta e status do dispositivo.
    * Documentação: relatórios das Partes 1 e 2, prints do Wokwi e do dashboard, e repositório renomeado de Fase1-Cap1 para Fase3-Cap1.
* 0.1.0 - 18/08/2026
    * Entrega da Fase 1 – Batimentos de Dados: dataset numérico simulado (300 pacientes), dois textos reais para NLP e 150 imagens de ECG sintéticas.

---


## 📋 Licença

<img style="height:22px!important;margin-left:3px;vertical-align:text-bottom;" src="https://mirrors.creativecommons.org/presskit/icons/cc.svg?ref=chooser-v1"><img style="height:22px!important;margin-left:3px;vertical-align:text-bottom;" src="https://mirrors.creativecommons.org/presskit/icons/by.svg?ref=chooser-v1"><p xmlns:cc="http://creativecommons.org/ns#" xmlns:dct="http://purl.org/dc/terms/"><a property="dct:title" rel="cc:attributionURL" href="https://github.com/SabrinaOtoni/TEMPLATE-FIAP-GRAD-ON-IA">MODELO GIT FIAP</a> por <a rel="cc:attributionURL dct:creator" property="cc:attributionName" href="https://fiap.com.br">FIAP</a> está licenciado sobre <a href="http://creativecommons.org/licenses/by/4.0/?ref=chooser-v1" target="_blank" rel="license noopener noreferrer" style="display:inline-block;">Attribution 4.0 International</a>.</p>
