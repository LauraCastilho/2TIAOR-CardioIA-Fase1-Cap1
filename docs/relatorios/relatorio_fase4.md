# CardioIA – Fase 4: Coração em Imagens (Visão Computacional)

**FIAP – Graduação em Inteligência Artificial · Turma 2TIAOR**
**Integrantes:** Bernardo Naves Doti Avelar (RM566867), David Eduardo da Silva Correia (RM567525), Laura de Andrade Castilho (RM568507), Leticia Grossi Dornelas (RM568172) e Leonardo Borges Alves da Mota (RM566939)
**Tutor:** Leonardo Orabona · **Coordenador:** André Godoi Chiovato
**Repositório:** <https://github.com/LauraCastilho/2TIAOR-CardioIA-Fase4-Cap1>

## 1. Problema e dataset

Usamos o **NIH ChestX-ray14** (112.120 radiografias de tórax de 30.805 pacientes) e escolhemos a **cardiomegalia**, o achado mais ligado ao tema cardiológico do CardioIA. O problema é binário, **cardiomegalia × normal** ("No Finding"): todas as 2.776 imagens com cardiomegalia (1.566 pacientes) e 5.552 normais sorteadas (semente 42), na proporção 1:2. Mantivemos esse desbalanceamento, mais próximo da realidade, e o compensamos no treino com pesos de classe. Os dados vêm do espelho público do Hugging Face, que dispensa login e funciona igual no Colab e localmente.

## 2. Parte 1 – Pré-processamento (`notebooks/01_preprocessamento.ipynb`)

| Etapa | Como fizemos | Justificativa |
|---|---|---|
| Divisão | `StratifiedGroupKFold` com o **paciente** como grupo: 70% treino, 15% validação, 15% teste | Alguns pacientes têm dezenas de exames. Dividir por imagem colocaria a mesma pessoa no treino e no teste e inflaria as métricas. Um `assert` confirma que não há paciente repetido |
| Download seletivo | Cada zip é baixado, só as imagens da coorte são lidas e o zip é apagado | 45 GB originais viram 190 MB processados |
| Formato | PNG em escala de cinza, 8 bits, 1 canal | 32 imagens vinham em RGBA; padronizar evita entradas inconsistentes |
| Redimensionamento | 1024×1024 → 224×224, filtro Lanczos | Entrada nativa da ResNet50 e treino viável em CPU; o Lanczos preserva o contorno do coração |
| Organização | Pastas `treino/validacao/teste` × `cardiomegalia/normal` + `indice.csv` | Leitura direta pelo Keras; o índice guarda sexo, idade e incidência (PA/AP) para a análise de vieses |
| Normalização | Média 0,499 e desvio 0,250 calculados **só no treino** | Usar validação ou teste no cálculo seria vazamento de informação |

Resultado: treino 5.830, validação 1.250 e teste 1.248 imagens, todos com 33,3% de cardiomegalia. Não usamos **espelhamento horizontal** no aumento de dados, porque o coração fica à esquerda e a imagem espelhada seria anatomicamente irreal.

## 3. Parte 2 – Classificação com CNN (`notebooks/02_cnn_classificacao.ipynb`)

- **CNN do zero (~1,1 M parâmetros):** quatro blocos Conv → BatchNorm → ReLU → MaxPool, *global average pooling*, Dropout 0,4 e saída sigmoide; 20 épocas com Adam.
- **Transfer Learning (ResNet50, ImageNet):** primeiro treinamos só a cabeça sobre a base congelada; depois fizemos *fine-tuning* do bloco `conv5` com taxa de aprendizado baixa (1e-4).
- Nos dois: pesos de classe, *early stopping* pela AUC de validação e **limiar escolhido na validação** (maior F1), aplicado sem mudanças no teste.

| Teste (1.248 imagens) | Acurácia | Precisão | Recall | Especificidade | F1 | AUC-ROC |
|---|---|---|---|---|---|---|
| CNN do zero | **0,822** | 0,683 | **0,870** | 0,798 | **0,765** | **0,918** |
| ResNet50 (TL) | 0,814 | **0,691** | 0,800 | **0,821** | 0,742 | 0,898 |

A CNN do zero ficou um pouco à frente: a tarefa depende de uma característica visual grosseira (o tamanho da silhueta cardíaca) e ~5.800 imagens bastam para uma rede pequena aprendê-la. Os filtros do ImageNet congelados chegaram só a AUC 0,84 na validação, e o *fine-tuning* foi limitado pelo tempo de CPU. No **Grad-CAM**, porém, a ResNet50 concentrou a atenção na área cardíaca, enquanto a CNN do zero às vezes destacou bordas da imagem, o que sugere possíveis atalhos (com a ressalva de que observamos poucos exemplos). Por isso a ResNet50 é o modelo padrão do protótipo, e a CNN do zero fica disponível para comparação. Como ferramenta de triagem, priorizamos a sensibilidade: um falso positivo vai para revisão médica, um falso negativo pode atrasar o diagnóstico.

**Protótipo:** a imagem enviada passa pelo mesmo pré-processamento do notebook 01 e retorna classe, probabilidade, confiança e Grad-CAM, em três formas: seção interativa do notebook 02, interface web Flask (`src/api`) e app React Native (`mobile`). Aplicando o feedback da Fase 3, a API sinaliza entradas suspeitas (imagem colorida, baixo contraste, resolução ou proporção fora do esperado) em vez de exibir o número como válido, não deixa um resultado antigo na tela após uma falha e guarda o histórico de análises para consulta.

## 4. Ir Além 1 – Ética e vieses (`notebooks/03_fairness_etica.ipynb`)

Avaliamos a ResNet50 por sexo, faixa etária e incidência com o `fairlearn`, com intervalos de confiança por *bootstrap* no nível do paciente. A sensibilidade não teve diferença consistente entre os grupos, mas o modelo gera **mais falsos positivos em exames AP** (FPR 0,31 contra 0,11 em PA) **e em mulheres** (0,22 contra 0,15). Na incidência AP o coração aparece ampliado e o filme traz marcadores como "PORTABLE", um risco de atalho. Limiares por grupo (`ThresholdOptimizer`) reduziram a diferença de sensibilidade entre AP e PA de 0,081 para 0,023, mas pouco mudaram os falsos positivos. Propomos dados de hospitais brasileiros, auditoria por subgrupo em cada novo modelo, médico sempre no circuito e conformidade com LGPD e ANVISA. O **Ir Além 2** é o app React Native citado acima, consumindo a API Flask.

## 5. Limitações

Os rótulos do NIH foram extraídos automaticamente dos laudos e têm erros; o dataset vem de um único hospital dos EUA e não registra raça/etnia. O treino foi feito em CPU, o que limitou as épocas de *fine-tuning*. O protótipo é acadêmico e não substitui a avaliação médica.
